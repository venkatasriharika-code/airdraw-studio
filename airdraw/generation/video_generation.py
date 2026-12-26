"""Prepare a free Kaggle image-to-video job from Studio."""
from pathlib import Path
from uuid import uuid4
import cv2
from airdraw.generation.free_video_job import write_job_bundle
from airdraw.generation.motion_guidance import suggest_motion


def prepare_video_job(subject, image, folder, credit=''):
    if image is None or image.ndim != 3 or not subject.strip():
        raise ValueError('A subject and image are required.')
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('Could not encode the scene.')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ('airdraw_video_' + uuid4().hex[:12] + '.zip')
    files = {'scene.png': encoded.tobytes(), 'prompt.txt': suggest_motion(subject)}
    if credit:
        files['credits.txt'] = credit
    write_job_bundle(path, files)
    return path
