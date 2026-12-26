"""Small, reviewed library of real AI clips produced for this project.

Clips are selected only for a recognized subject with compatible prominent
colors. A manifest can grow to five reviewed clips per subject over time.
"""
from airdraw.paths import PROJECT_ROOT
import json
import re
from pathlib import Path

import cv2
import numpy as np

ROOT = PROJECT_ROOT / 'assets' / 'videos'
MAX_CLIP_BYTES = 64 * 1024 * 1024


def drawing_colors(sketch):
    """Return prominent saturated ink colors, excluding the white canvas."""
    hsv = cv2.cvtColor(cv2.resize(sketch, (192, 192)), cv2.COLOR_BGR2HSV)
    hue, sat, value = cv2.split(hsv)
    ink = (sat > 65) & (value > 50) & (value < 250)
    if ink.sum() < 120:
        return set()
    colors = {
        'red': (hue < 8) | (hue >= 170),
        'orange': (hue >= 8) & (hue < 20),
        'yellow': (hue >= 20) & (hue < 36),
        'green': (hue >= 36) & (hue < 85),
        'blue': (hue >= 85) & (hue < 135),
        'purple': (hue >= 135) & (hue < 170),
    }
    return {name for name, region in colors.items() if (ink & region).sum() >= ink.sum() * .16}


def _words(value):
    return set(re.findall(r'[a-z]+', value.casefold()))


def choose_clip(subject, sketch, manifest=None):
    """Choose a reviewed clip or return None when its appearance is uncertain."""
    if manifest is None:
        path = ROOT / 'library.json'
        if not path.is_file():
            return None
        entries = json.loads(path.read_text(encoding='utf-8'))
    else:
        entries = manifest
    subject_words = _words(subject)
    ink_colors = drawing_colors(sketch)
    candidates = []
    for entry in entries:
        names = [entry['subject'], *entry.get('tags', [])]
        if not any(subject_words == _words(name) for name in names):
            continue
        file = entry.get('file', '')
        path = (ROOT / file).resolve()
        if path.parent != ROOT.resolve() or path.suffix.lower() != '.mp4' or not path.is_file():
            continue
        if path.stat().st_size > MAX_CLIP_BYTES:
            continue
        clip_colors = set(entry.get('colors', []))
        # A clearly different dominant color makes the clip a poor match.
        if ink_colors and clip_colors and not ink_colors.intersection(clip_colors):
            continue
        score = len(ink_colors.intersection(clip_colors))
        candidates.append((score, path.name, entry, path))
    if not candidates:
        return None
    _, _, entry, path = max(candidates, key=lambda item: (item[0], item[1]))
    return entry, path


def load_clip(subject, sketch):
    match = choose_clip(subject, sketch)
    if match is None:
        return None
    entry, path = match
    from airdraw.generation.generated_video import decode_video
    data = path.read_bytes()
    frames, fps = decode_video(data)
    # Preserve source attribution when saving reviewed footage.
    return ('Video · ' + entry['subject'].title(), frames, data, fps, '.mp4', entry.get('credit', ''))
