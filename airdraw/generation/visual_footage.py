"""Find a licensed Commons clip using the generated scene as a visual reference."""
from airdraw.paths import PROJECT_ROOT
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import queue
import re
import threading

import cv2
import numpy as np
import requests

from airdraw.recognition.clip_sketch import VISION_PATH, MEAN, STD
import airdraw.generation.free_footage as free_footage
import airdraw.generation.archive_footage as archive_footage

CACHE = PROJECT_ROOT / 'assets' / 'footage_cache'


def _cache_key(subject, image):
    small = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
    digest = hashlib.sha256(subject.strip().casefold().encode() + small.tobytes())
    return digest.hexdigest()


def _cached(key):
    from airdraw.generation.generated_video import decode_video
    try:
        meta = json.loads((CACHE / (key + '.json')).read_text(encoding='utf-8'))
        data = (CACHE / (key + meta['ext'])).read_bytes()
        frames, fps = decode_video(data, meta['ext'])
        return (meta['title'], frames, data, fps, meta['ext'], meta['credit'])
    except (OSError, ValueError, KeyError, RuntimeError):
        return None


def _save_cached(key, result):
    from airdraw.generation.safe_output import write_bytes_atomic
    title, frames, data, fps, ext, credit = result
    if ext not in free_footage.FORMATS.values():
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(CACHE / (key + ext), data)
    write_bytes_atomic(CACHE / (key + '.json'),
                       json.dumps({'title': title, 'ext': ext, 'credit': credit}).encode('utf-8'))


@lru_cache(maxsize=1)
def _session():
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(VISION_PATH), sess_options=options,
                                providers=['CPUExecutionProvider'])


def _vector(image):
    # Preserve the entire photograph when embedding it.
    h, w = image.shape[:2]
    side = max(h, w)
    square = cv2.copyMakeBorder(image, (side-h)//2, side-h-(side-h)//2,
                                (side-w)//2, side-w-(side-w)//2,
                                cv2.BORDER_CONSTANT, value=(127, 127, 127))
    rgb = cv2.cvtColor(cv2.resize(square, (224, 224), interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2RGB)
    tensor = ((rgb.astype(np.float32)/255 - MEAN)/STD).transpose(2, 0, 1)[None]
    vector = _session().run(None, {'pixel_values': tensor})[0][0]
    return vector / max(1e-8, float(np.linalg.norm(vector)))


def find_matching_video(subject, image):
    """Return a playable credited clip only when its title and frames match."""
    words = set(re.findall(r'[a-z]+', subject.casefold()))
    if not words:
        return None
    try:
        key = _cache_key(subject, image)
        cached = _cached(key)
        if cached is not None:
            return cached
        reference = _vector(image)
        best, best_score = None, .75
        for source in (free_footage, archive_footage):
            try:
                items = source.search(subject)
            except (OSError, ValueError, RuntimeError, requests.RequestException):
                continue
            for item in items[:4]:
                title_words = set(re.findall(r'[a-z]+', item['title'].casefold()))
                if not words.issubset(title_words):
                    continue
                try:
                    result = source.download(item)
                    frames = result[1]
                    samples = [frames[i] for i in sorted({0, len(frames)//2, len(frames)-1})]
                    score = float(np.mean([np.dot(reference, _vector(frame)) for frame in samples]))
                    if score > best_score:
                        best, best_score = result, score
                except (OSError, ValueError, RuntimeError, requests.RequestException):
                    continue
            if best is not None:
                break
        if best is not None:
            result = ('Video · ' + subject.title(), *best[1:])
            try:
                _save_cached(key, result)
            except OSError:
                pass
            return result
    except (OSError, ValueError, RuntimeError, requests.RequestException, ImportError):
        return None
    return None


def find_matching_video_fast(subject, image, timeout=6):
    """Give online search a short head start before continuing to generation."""
    results = queue.Queue(maxsize=1)
    def search():
        try:
            results.put(find_matching_video(subject, image))
        except Exception:
            results.put(None)
    threading.Thread(target=search, daemon=True).start()
    try:
        return results.get(timeout=timeout)
    except queue.Empty:
        return None
