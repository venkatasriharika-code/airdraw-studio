"""Generate a motion video with Replicate's official Wan image-to-video model."""
import base64
import tempfile
from pathlib import Path

import cv2

MODEL_URL = 'https://api.replicate.com/v1/models/wan-video/wan-2.2-i2v-fast/predictions'
PREDICTION_URL = 'https://api.replicate.com/v1/predictions/'


def image_data_uri(image):
    if image is None or image.ndim != 3:
        raise ValueError('A color image is required.')
    h, w = image.shape[:2]
    scale = min(1, 640 / max(h, w))
    if scale < 1:
        image = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))),
                           interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode('.png', image)
    if ok and encoded.nbytes <= 256 * 1024:
        return 'data:image/png;base64,' + base64.b64encode(encoded).decode('ascii')
    for quality in (90, 80, 65, 45):
        ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok and encoded.nbytes <= 256 * 1024:
            return 'data:image/jpeg;base64,' + base64.b64encode(encoded).decode('ascii')
    raise ValueError('Could not encode the input image within the upload limit.')


def decode_video(data, extension='.mp4'):
    """Decode small preview frames while preserving the original MP4 for saving."""
    if not data:
        raise RuntimeError('The video provider returned an empty file.')
    with tempfile.TemporaryDirectory() as folder:
        if extension not in ('.mp4', '.webm', '.ogv'):
            raise ValueError('Unsupported video format.')
        path = Path(folder) / ('output' + extension)
        path.write_bytes(data)
        capture = cv2.VideoCapture(str(path))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not 1 <= fps <= 60:
                fps = 16
            long_preview = capture.get(cv2.CAP_PROP_FRAME_COUNT) > 150
            frames = []
            while len(frames) < 600:
                ok, frame = capture.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                scale = min(1, (400 if long_preview else 640) / max(h, w))
                if scale < 1:
                    frame = cv2.resize(frame, (round(w*scale), round(h*scale)),
                                       interpolation=cv2.INTER_AREA)
                frames.append(frame)
        finally:
            capture.release()
    if len(frames) < 2:
        raise RuntimeError('The provider output could not be decoded as a video.')
    return frames, fps


def generate_motion(image, prompt, token=None, session=None, timeout=300):
    """Return (original MP4 bytes, preview frames, fps). Creates a paid prediction."""
    from airdraw.generation.replicate_api import predict_file
    if not prompt.strip():
        raise ValueError('Describe the motion before generating.')
    data = predict_file('wan-video/wan-2.2-i2v-fast',
                        {'image': image_data_uri(image), 'prompt': prompt.strip()},
                        token=token, session=session, timeout=timeout)
    frames, fps = decode_video(data)
    return data, frames, fps
