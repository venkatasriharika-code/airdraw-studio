"""
Smooth ink canvas.

Control points stay as floats. The live stroke is redrawn every frame as a
Catmull-Rom spline so webcam jitter never gets baked in as a jagged polyline.
"""
import cv2
import numpy as np


def _catmull_rom(pts, samples=10):
    if len(pts) < 2:
        return [(float(p[0]), float(p[1])) for p in pts]
    pts = [(float(p[0]), float(p[1])) for p in pts]
    out = []
    n = len(pts)
    for i in range(n - 1):
        p0 = pts[i - 1] if i > 0 else pts[i]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[i + 2] if i + 2 < n else p2
        for s in range(samples):
            t = s / float(samples)
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2.0 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2.0 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    out.append(pts[-1])
    return out


def _polyline(img, pts, color, thickness, mask=None):
    if len(pts) < 2:
        if pts:
            p = (int(round(pts[0][0])), int(round(pts[0][1])))
            cv2.circle(img, p, max(1, thickness // 2), color, -1, cv2.LINE_AA)
            if mask is not None:
                cv2.circle(mask, p, max(1, thickness // 2), 255, -1, cv2.LINE_AA)
        return
    arr = np.array([[int(round(x)), int(round(y))] for x, y in pts], dtype=np.int32)
    cv2.polylines(img, [arr], False, color, thickness, cv2.LINE_AA)
    # Round caps so joins look like ink, not squares
    r = max(1, thickness // 2)
    cv2.circle(img, tuple(arr[0]), r, color, -1, cv2.LINE_AA)
    cv2.circle(img, tuple(arr[-1]), r, color, -1, cv2.LINE_AA)
    if mask is not None:
        mcol = 255 if color != (255, 255, 255) else 0
        cv2.polylines(mask, [arr], False, mcol, thickness, cv2.LINE_AA)
        cv2.circle(mask, tuple(arr[0]), r, mcol, -1, cv2.LINE_AA)
        cv2.circle(mask, tuple(arr[-1]), r, mcol, -1, cv2.LINE_AA)


class SketchCanvas:
    def __init__(self, width=1024, height=1024):
        self.width = width
        self.height = height
        self.canvas = np.ones((height, width, 3), dtype=np.uint8) * 255
        self.mask = np.zeros((height, width), dtype=np.uint8)
        self.live = np.zeros((height, width, 3), dtype=np.uint8)
        self.live_mask = np.zeros((height, width), dtype=np.uint8)
        self.current_stroke = []
        self.current_color = (28, 28, 28)
        self.thickness = 7
        self.brush = "Pen"
        self._erase = False
        self._preview_bases = {}
        self.stroke_smoothing = 0.65
        self._stroke_points = []
        self._stroke_base = None

    def invalidate_preview(self):
        """Call after changing the committed canvas directly."""
        self._preview_bases.clear()

    def preview(self, size):
        """Render a display-sized preview without full-size float arrays."""
        size = tuple(max(1, int(v)) for v in size)
        if size not in self._preview_bases:
            if len(self._preview_bases) >= 4:
                self._preview_bases.clear()
            self._preview_bases[size] = cv2.resize(self.canvas, size, interpolation=cv2.INTER_AREA)
        base = self._preview_bases[size]
        if not self.current_stroke:
            return base
        mask = cv2.resize(self.live_mask, size, interpolation=cv2.INTER_AREA)
        mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        background = cv2.multiply(base, 255 - mask, scale=1/255)
        if self._erase:
            return cv2.add(background, mask)
        ink = cv2.resize(self.live, size, interpolation=cv2.INTER_AREA)
        return cv2.add(background, cv2.multiply(ink, mask, scale=1/255))

    def set_color(self, bgr_color):
        self.current_color = tuple(int(c) for c in bgr_color)

    def set_eraser(self, enabled):
        self._erase = bool(enabled)

    def frame_to_canvas(self, point, frame_w, frame_h, origin=(0, 0), size=None):
        ox, oy = origin
        sw, sh = size if size is not None else (frame_w, frame_h)
        x = (point[0] - ox) / max(1.0, sw) * self.width
        y = (point[1] - oy) / max(1.0, sh) * self.height
        return x, y

    def stroke_settings(self):
        """Return the color and width for the selected brush."""
        width = self.thickness
        color = self.current_color
        if self.brush == 'Pencil':
            width = max(2, round(width * .45))
            color = tuple(round(c * .75 + 255 * .25) for c in color)
        elif self.brush == 'Marker':
            width = max(3, round(width * 1.8))
        elif self.brush == 'Brush':
            width = max(3, round(width * 1.35))
        return color, width

    def erase_width(self):
        return max(4, round(self.thickness * 3))

    def _rebuild_live(self):
        self.live[:] = 0
        self.live_mask[:] = 0
        if len(self.current_stroke) < 1:
            return
        spline = _catmull_rom(self.current_stroke, samples=12)
        if self._erase:
            # Eraser previews as a pale stroke on the live layer; baked on pen-up.
            _polyline(self.live, spline, (40, 40, 40), self.erase_width(), self.live_mask)
        else:
            _polyline(self.live, spline, *self.stroke_settings(), self.live_mask)

    def erase(self, point, frame_w, frame_h, origin=(0, 0), size=None):
        self.add_point(point, frame_w, frame_h, origin, size, erase=True)

    def add_point(self, point, frame_w, frame_h, origin=(0, 0), size=None, erase=False):
        self._erase = erase
        x, y = self.frame_to_canvas(point, frame_w, frame_h, origin, size)
        x = float(np.clip(x, 0, self.width - 1))
        y = float(np.clip(y, 0, self.height - 1))
        if self._stroke_base is None:
            self._stroke_base = (self.canvas.copy(), self.mask.copy())
        if not self._stroke_points or np.hypot(x-self._stroke_points[-1][0], y-self._stroke_points[-1][1]) >= 2:
            self._stroke_points.append((x, y))
        if self.current_stroke:
            lx, ly = self.current_stroke[-1]
            if (x - lx) ** 2 + (y - ly) ** 2 < 1.8 ** 2:
                return
        self.current_stroke.append((x, y))
        # Commit older segments periodically so a long air stroke stays responsive.
        # Keep trailing control points for the next spline and the live preview.
        if len(self.current_stroke) >= 32:
            cut = 24
            spline = _catmull_rom(self.current_stroke[:cut+2], samples=12)[:cut*12+1]
            if self._erase:
                _polyline(self.canvas, spline, (255, 255, 255), self.erase_width(), self.mask)
            else:
                _polyline(self.canvas, spline, *self.stroke_settings(), self.mask)
            self.invalidate_preview()
            self.current_stroke = self.current_stroke[cut:]
            self._rebuild_live()
            return
        # Draw the newest segment into the live layer without clearing and
        # rebuilding the entire canvas on every camera frame.
        pts = self.current_stroke
        if len(pts) == 1:
            spline = pts
        else:
            tail = pts[-3:]
            spline = _catmull_rom(tail, samples=6)[-7:]
        if self._erase:
            _polyline(self.live, spline, (40, 40, 40), self.erase_width(), self.live_mask)
        else:
            _polyline(self.live, spline, *self.stroke_settings(), self.live_mask)

    def flood_fill(self, point, frame_w, frame_h, color, origin=(0, 0), size=None, tolerance=18):
        x, y = self.frame_to_canvas(point, frame_w, frame_h, origin, size)
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < self.width and 0 <= yi < self.height):
            return
        m = np.zeros((self.height + 2, self.width + 2), np.uint8)
        cv2.floodFill(
            self.canvas, m, (xi, yi), color,
            loDiff=(tolerance,) * 3, upDiff=(tolerance,) * 3,
        )
        channels = cv2.split(self.canvas)
        darkest = cv2.min(cv2.min(channels[0], channels[1]), channels[2])
        cv2.compare(darkest, 250, cv2.CMP_LT, dst=self.mask)
        self.invalidate_preview()

    def _smooth_stroke(self, points):
        """Resample and gently filter a stroke, keeping its endpoints fixed."""
        pts = np.asarray(points, dtype=np.float32)
        if len(pts) < 4:
            return points
        distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        if distances[-1] < 8:
            return points
        samples = np.linspace(0, distances[-1], max(4, int(distances[-1] / 2) + 1))
        curve = np.column_stack([np.interp(samples, distances, pts[:, i]) for i in range(2)])
        strength = float(np.clip(self.stroke_smoothing, 0, 1))
        radius = max(1, round(1 + strength * 5))
        weights = np.exp(-0.5 * (np.arange(-radius, radius+1) / max(1, radius/2))**2)
        weights /= weights.sum()
        padded = np.pad(curve, ((radius, radius), (0, 0)), mode='edge')
        filtered = np.column_stack([np.convolve(padded[:, i], weights, mode='valid') for i in range(2)])
        filtered[0], filtered[-1] = curve[0], curve[-1]
        return [tuple(p) for p in filtered]

    def pen_up(self):
        if len(self.current_stroke) >= 1:
            spline = _catmull_rom(self.current_stroke, samples=12)
            if self._erase:
                _polyline(self.canvas, spline, (255, 255, 255), self.erase_width(), self.mask)
            else:
                _polyline(self.canvas, spline, *self.stroke_settings(), self.mask)
            self.invalidate_preview()
        if (self._stroke_base is not None and not self._erase
                and self.stroke_smoothing > 0 and len(self._stroke_points) >= 4):
            self.canvas[:], self.mask[:] = self._stroke_base
            _polyline(self.canvas, self._smooth_stroke(self._stroke_points),
                      *self.stroke_settings(), self.mask)
            self.invalidate_preview()
        self._stroke_base = None
        self._stroke_points = []
        self.current_stroke = []
        self.live[:] = 0
        self.live_mask[:] = 0
        self._erase = False

    def clear(self):
        self._stroke_base = None
        self._stroke_points = []
        self.invalidate_preview()
        self.canvas[:] = 255
        self.mask[:] = 0
        self.live[:] = 0
        self.live_mask[:] = 0
        self.current_stroke = []
        self._erase = False

    def is_empty(self):
        return int(self.mask.max()) < 8 and int(self.live_mask.max()) < 8

    def get_sketch(self):
        if int(self.live_mask.max()) < 8:
            return self.canvas.copy()
        out = self.canvas.copy()
        a = (self.live_mask.astype(np.float32) / 255.0)[:, :, None]
        if self._erase:
            white = np.ones_like(out) * 255
            out = (out.astype(np.float32) * (1.0 - a) + white * a).astype(np.uint8)
        else:
            live = self.live
            out = (out.astype(np.float32) * (1.0 - a) + live.astype(np.float32) * a).astype(np.uint8)
        return out

    def get_overlay(self, frame, origin=(0, 0), size=None):
        h, w = frame.shape[:2]
        ox, oy = origin
        sw, sh = size if size is not None else (w, h)
        sketch = self.get_sketch()
        resized = cv2.resize(sketch, (sw, sh), interpolation=cv2.INTER_CUBIC)
        mask = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        _, binm = cv2.threshold(mask, 248, 255, cv2.THRESH_BINARY_INV)
        alpha = (binm.astype(np.float32) / 255.0)[:, :, None]
        region = frame[oy:oy + sh, ox:ox + sw].astype(np.float32)
        blended = region * (1.0 - alpha) + resized.astype(np.float32) * alpha
        frame[oy:oy + sh, ox:ox + sw] = np.clip(blended, 0, 255).astype(np.uint8)
        return frame
