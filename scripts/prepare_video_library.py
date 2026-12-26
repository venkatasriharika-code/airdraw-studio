"""Prepare resumable video candidates for every trained category.

Candidates stay outside the live library until their contents are reviewed.
Uses the existing free image and video services and their available quotas.
"""
from airdraw.paths import PROJECT_ROOT
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from airdraw.generation.direct_generation import generate_image
from airdraw.generation.ltx_video import generate_ai_video, VideoGenerationError
from airdraw.generation.safe_output import write_bytes_atomic

ROOT = PROJECT_ROOT
OUT = ROOT / 'assets' / 'video_candidates'
VARIANTS = (
    'natural daylight, side view',
    'soft studio light, three quarter view',
    'outdoor setting, close view',
    'warm light, front view',
    'cool daylight, wide view',
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=0, help='Maximum new candidates, 0 means all')
    args = parser.parse_args()
    checkpoint = torch.load(ROOT / 'models/checkpoints/sketch_classifier_best.pth',
                            map_location='cpu', weights_only=False)
    names = sorted(checkpoint['label_map'])
    OUT.mkdir(parents=True, exist_ok=True)
    blank = np.full((512, 512, 3), 255, np.uint8)
    completed = 0
    for index, subject in enumerate(names):
        for variant, description in enumerate(VARIANTS, 1):
            path = OUT / f'{index:03d}_{variant}.mp4'
            if path.exists():
                continue
            try:
                try:
                    scene, credit = generate_image(f'{subject}, {description}', blank)
                except RuntimeError:
                    scene, credit = None, ''
                if scene is None or credit:
                    # QuickDraw supplies a visual reference when the image
                    # service cannot produce a suitable scene.
                    samples = np.load(ROOT / 'data/quickdraw' / (subject + '.npy'), mmap_mode='r')
                    sample = samples[(variant * 37) % len(samples)].reshape(28, 28)
                    scene = cv2.resize(255 - sample, (512, 512), interpolation=cv2.INTER_CUBIC)
                    scene = cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR)
                    try:
                        data, frames, fps = generate_ai_video(scene, subject, provider='sketch', timeout=150)
                    except VideoGenerationError:
                        data, frames, fps = generate_ai_video(scene, subject, provider='sketch23', timeout=180)
                else:
                    try:
                        data, frames, fps = generate_ai_video(scene, subject, timeout=150)
                    except VideoGenerationError:
                        data, frames, fps = generate_ai_video(scene, subject, provider='ltx23', timeout=180)
                write_bytes_atomic(path, data)
                metadata = {'subject': subject, 'variant': variant, 'description': description,
                            'frames': len(frames), 'fps': fps, 'reviewed': False}
                write_bytes_atomic(path.with_suffix('.json'), json.dumps(metadata, indent=2).encode())
                completed += 1
                print(f'Prepared {subject} {variant}/5 for review', flush=True)
                if args.limit and completed >= args.limit:
                    return
            except (VideoGenerationError, RuntimeError, OSError, ValueError) as exc:
                print(f'Paused at {subject} {variant}/5: {exc}', flush=True)
                return
    print(f'Preparation pass finished. {completed} new candidates.', flush=True)


if __name__ == '__main__':
    main()
