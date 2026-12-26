"""Camera negotiation and bounded-size hand-tracking input."""
import sys
import math
import cv2
import numpy as np

CAMERA_MODES = {'1080p export': (1280,720), 'Auto': (1280,720),
                '720p': (1280,720), '480p': (640,480)}


def open_camera(mode='Auto', index=0):
    """Prefer a verified native HD frame over a driver's default low-res frame."""
    width, height = CAMERA_MODES.get(mode, CAMERA_MODES['Auto'])
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform == 'win32' else [cv2.CAP_ANY]
    def attempt(backend, initial):
        cap = None
        try:
            if initial:
                cap = cv2.VideoCapture(index, backend, [cv2.CAP_PROP_FRAME_WIDTH, width,
                                                        cv2.CAP_PROP_FRAME_HEIGHT, height])
            else:
                cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                return None
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for _ in range(5):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size and not is_blank_frame(frame):
                    return cap, frame
        except cv2.error:
            pass
        if cap is not None:
            cap.release()
        return None

    for backend in backends:
        # Try the requested format and the driver's default. Avoid repeatedly
        # reopening the same device at many resolutions when it is busy.
        for initial in (True, False):
            result = attempt(backend, initial)
            if result is not None:
                cap, frame = result
                ah, aw = frame.shape[:2]
                return cap, frame, (aw, ah)
    raise RuntimeError('No usable camera frames. Stop the camera in other AirDraw windows or camera apps, then retry.')


def is_blank_frame(frame):
    """Detect solid black or white driver placeholders using a small sample."""
    if frame is None or not frame.size:
        return True
    sample = cv2.resize(frame, (32, 24), interpolation=cv2.INTER_AREA)
    mean, deviation = float(sample.mean()), float(sample.std())
    return deviation < 2 and (mean < 3 or mean > 252)


def tracking_frame(frame, max_side=640):
    h,w=frame.shape[:2]
    scale=min(1.,max_side/max(h,w))
    if scale<1:
        frame=cv2.resize(frame,(max(1,round(w*scale)),max(1,round(h*scale))),
                         interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)



def export_camera_frame(frame, mode='1080p export'):
    """Resize a snapshot for export; the camera's native detail is unchanged."""
    if frame is None or frame.ndim != 3 or frame.size == 0:
        raise ValueError('Start the camera first.')
    if mode != '1080p export':
        return frame.copy()
    h, w = frame.shape[:2]
    scale = min(1920 / w, 1080 / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    interpolation = cv2.INTER_LANCZOS4 if scale > 1 else cv2.INTER_AREA
    resized = cv2.resize(frame, (nw, nh), interpolation=interpolation)
    if scale > 1:
        blurred = cv2.GaussianBlur(resized, (0, 0), 1.0)
        resized = cv2.addWeighted(resized, 1.25, blurred, -0.25, 0)
    left = (1920 - nw) // 2
    top = (1080 - nh) // 2
    return cv2.copyMakeBorder(resized, top, 1080-nh-top, left, 1920-nw-left,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


def camera_preview(frame, width, height, fill=True):
    """Render a mirrored camera frame without stretching or transparency."""
    if frame is None or frame.size == 0:
        raise ValueError('A camera frame is required.')
    width, height = max(1, int(width)), max(1, int(height))
    h, w = frame.shape[:2]
    scale = (max if fill else min)(width / w, height / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(frame, (nw, nh),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    if fill:
        x, y = max(0, (nw-width)//2), max(0, (nh-height)//2)
        return resized[y:y+height, x:x+width].copy()
    left, top = (width-nw)//2, (height-nh)//2
    return cv2.copyMakeBorder(resized, top, height-nh-top, left, width-nw-left,
                              cv2.BORDER_CONSTANT, value=(0,0,0))


class CameraEnhancer:
    """Lightweight preview-only lighting and edge correction."""
    def __init__(self):
        self.gamma = 1.0
        self.clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
        self.tables = {}

    def apply(self, frame):
        if frame is None or frame.size == 0 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError('A BGR camera frame is required.')
        ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y = ycc[:, :, 0]
        # Estimate exposure on a small image to keep preview latency low.
        mean = float(cv2.resize(y, (64, 48), interpolation=cv2.INTER_AREA).mean())
        target = 1.0
        if 1 < mean < 105:
            target = max(0.78, min(1.0, math.log(112 / 255) / math.log(mean / 255)))
        self.gamma = 0.88 * self.gamma + 0.12 * target
        key = round(self.gamma, 2)
        if key not in self.tables:
            self.tables[key] = np.clip((np.arange(256) / 255.0) ** key * 255, 0, 255).astype('uint8')
        y = cv2.LUT(y, self.tables[key])
        # Smooth luminance while retaining strong edges around eyes and hands.
        small = cv2.resize(y, (max(1, y.shape[1]//2), max(1, y.shape[0]//2)),
                           interpolation=cv2.INTER_AREA)
        smooth = cv2.bilateralFilter(small, 5, 18, 3)
        smooth = cv2.resize(smooth, (y.shape[1], y.shape[0]), interpolation=cv2.INTER_LINEAR)
        y = cv2.addWeighted(y, .55, smooth, .45, 0)
        ycc[:, :, 0] = y
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
