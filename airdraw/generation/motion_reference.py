"""Prepare a short, time-sampled reference sequence for LTX conditioning."""
from pathlib import Path
import cv2
import numpy as np

FRAME_COUNT = 33
FPS = 24
MAX_CLIP_BYTES = 64 * 1024 * 1024


def sample_motion_clip(path, start_seconds=0):
    """Return 33 JPEG frames at 24 fps, keeping the original time direction."""
    path = Path(path)
    if path.stat().st_size > MAX_CLIP_BYTES:
        raise ValueError('Motion clips must be under 64 MB.')
    if not np.isfinite(start_seconds) or not 0 <= start_seconds <= 86400:
        raise ValueError('Start time must be between 0 and 86400 seconds.')
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not capture.isOpened() or not np.isfinite(fps) or not 1 <= fps <= 240:
            raise ValueError('Could not read the clip frame rate.')
        times = start_seconds + np.arange(FRAME_COUNT) / FPS
        indices = np.rint(times * fps).astype(int)
        if np.isfinite(count) and count > 0 and indices[-1] >= count:
            raise ValueError('Choose a clip with at least 1.33 seconds after the start time.')
        frames = []
        target = 0
        first = int(indices[0])
        if first and (not capture.set(cv2.CAP_PROP_POS_FRAMES, first) or
                      abs(capture.get(cv2.CAP_PROP_POS_FRAMES) - first) > 1):
            raise ValueError('Could not seek to the requested start time. Try an earlier start.')
        # Decode sequentially after seeking to keep adjacent frames in order.
        for index in range(first, int(indices[-1]) + 1):
            ok, frame = capture.read()
            if not ok:
                break
            while target < FRAME_COUNT and index == indices[target]:
                h, w = frame.shape[:2]
                scale = min(1.0, 640 / max(h, w))
                resized = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))),
                                     interpolation=cv2.INTER_AREA) if scale < 1 else frame
                ok, encoded = cv2.imencode('.jpg', resized, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if not ok:
                    raise RuntimeError('Could not encode a motion reference frame.')
                frames.append(encoded.tobytes())
                target += 1
            if target == FRAME_COUNT:
                return frames
        raise ValueError('The clip ended before the requested sequence was decoded.')
    finally:
        capture.release()
