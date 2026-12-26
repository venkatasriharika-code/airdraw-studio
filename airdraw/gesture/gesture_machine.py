"""
Gestures with hysteresis so the pen does not lift every time MediaPipe flickers.

POINT  = index up, middle+ring down (pinky ignored so drawing stays stable)
PALM   = four fingers up
ROCK   = index + pinky, middle+ring down  -> image
THUMBS = fist + thumb up                  -> video
FIST   = closed, held ~1s                 -> clear
"""
import time


class GestureStateMachine:
    def __init__(self, fist_hold_time=1.0):
        self.pinch_enabled = False
        self._pinched = False
        self._pinch_seen = None
        self.fist_hold_time = fist_hold_time
        self.fist_start_time = None
        self.state = "IDLE"
        self._prev_fire = None
        self._index_up_streak = 0
        self._fist_fired = False
        self._last_fist_time = None

    @staticmethod
    def _extended(points, tip, pip):
        # Measure the bend at the PIP joint in hand-relative geometry. Screen
        # y coordinates alone mistake curled fingers for extended ones when
        # the hand is rotated or held sideways.
        a = (points[pip-2][0] - points[pip][0], points[pip-2][1] - points[pip][1])
        b = (points[tip][0] - points[pip][0], points[tip][1] - points[pip][1])
        lengths = ((a[0]**2 + a[1]**2) * (b[0]**2 + b[1]**2)) ** .5
        if lengths < 1e-6:
            return False
        straight = (a[0]*b[0] + a[1]*b[1]) / lengths < -.55
        d_tip = sum((points[tip][i] - points[0][i])**2 for i in (0, 1))
        d_pip = sum((points[pip][i] - points[0][i])**2 for i in (0, 1))
        return straight and d_tip > d_pip * 1.05

    def classify(self, points):
        if not points or len(points) < 21:
            return "NONE"
        if self.pinch_enabled:
            scale = max(1.0, sum((points[9][i]-points[0][i])**2 for i in (0, 1)) ** .5)
            gap = sum((points[4][i]-points[8][i])**2 for i in (0, 1)) ** .5 / scale
            self._pinched = gap < (.38 if self._pinched else .25)
            if self._pinched:
                return "PINCH"
        index_ext = self._extended(points, 8, 6)
        middle_ext = self._extended(points, 12, 10)
        ring_ext = self._extended(points, 16, 14)
        pinky_ext = self._extended(points, 20, 18)
        d_thumb_tip = (points[4][0] - points[0][0]) ** 2 + (points[4][1] - points[0][1]) ** 2
        d_thumb_ip = (points[3][0] - points[0][0]) ** 2 + (points[3][1] - points[0][1]) ** 2
        palm_scale = sum((points[9][i] - points[0][i])**2 for i in (0, 1))
        thumb_up = (d_thumb_tip > d_thumb_ip * 1.25 and
                    d_thumb_tip > palm_scale * 1.45)

        if index_ext and pinky_ext and not middle_ext and not ring_ext:
            return "ROCK"
        if index_ext and not middle_ext and not ring_ext:
            return "POINT"
        if all([index_ext, middle_ext, ring_ext, pinky_ext]):
            return "PALM"
        if not any([index_ext, middle_ext, ring_ext, pinky_ext]):
            return "THUMBS_UP" if thumb_up else "FIST"
        if index_ext:
            return "POINT_LOOSE"
        return "OTHER"

    def update(self, points, gesture=None):
        if points is None or len(points) == 0:
            self._pinched = False
            self.fist_start_time = None
            self._last_fist_time = None
            self._fist_fired = False
            self._prev_fire = None
            self._index_up_streak = 0
            if self.state == "DRAWING":
                self.state = "IDLE"
                return "pen_up"
            return None

        if gesture is None:
            gesture = self.classify(points)
        now = time.time()
        # Briefly bridge landmark flicker while the pinch is held.
        if self.pinch_enabled and gesture == "PINCH":
            self._pinch_seen = now
        elif (self.pinch_enabled and self.state == "DRAWING"
              and self._pinch_seen is not None and now - self._pinch_seen < .14
              and gesture not in ("ROCK", "THUMBS_UP", "FIST")):
            gesture = "PINCH"
        index_up = gesture in ("POINT", "POINT_LOOSE", "ROCK")

        if index_up:
            self._index_up_streak = min(10, self._index_up_streak + 1)
        else:
            self._index_up_streak = max(0, self._index_up_streak - 2)

        if gesture == "FIST":
            was_drawing = self.state == "DRAWING"
            self.state = "IDLE"
            self._prev_fire = None
            if self.fist_start_time is None:
                self.fist_start_time = now
                self._fist_fired = False
            elif not self._fist_fired and now - self.fist_start_time > self.fist_hold_time:
                self._fist_fired = True
                self._last_fist_time = now
                return "clear"
            self._last_fist_time = now
            return "pen_up" if was_drawing else None
        # Allow brief tracking flicker while holding a fist.
        if gesture == "OTHER" and self._last_fist_time is not None and now - self._last_fist_time <= .25:
            if self.state == "DRAWING":
                self.state = "IDLE"
                return "pen_up"
            return None
        self.fist_start_time = None
        self._last_fist_time = None
        self._fist_fired = False

        if gesture in ("THUMBS_UP", "ROCK"):
            if self._prev_fire == gesture:
                return None
            self._prev_fire = gesture
            if self.state == "DRAWING":
                self.state = "IDLE"
                # Lift first; caller also submits.
            return "submit_video" if gesture == "THUMBS_UP" else "submit"
        self._prev_fire = None

        # Hysteresis: once drawing, stay drawing while the index is still up.
        keep_drawing = (
            gesture == "PINCH" or (not self.pinch_enabled and gesture in ("POINT", "POINT_LOOSE"))
            or (not self.pinch_enabled and self.state == "DRAWING" and self._index_up_streak > 0)
        )
        if keep_drawing and len(points) > 8:
            self.state = "DRAWING"
            return ("draw_point", points[8])

        if gesture == "PALM":
            if self.state == "DRAWING":
                self.state = "IDLE"
                return "pen_up"
            return None

        if self.state == "DRAWING":
            self.state = "IDLE"
            return "pen_up"
        return None
