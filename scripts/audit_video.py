"""Inspect motion and sharpness in a local video without modifying it."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def audit_video(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError('Could not open the video.')
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        stride = max(1, count // 24)
        previous = None
        differences, sharpness = [], []
        read = 0
        while read < 600:
            ok, frame = capture.read()
            if not ok:
                break
            if read % stride == 0:
                gray = cv2.cvtColor(cv2.resize(frame, (320, 200)), cv2.COLOR_BGR2GRAY)
                sharpness.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
                if previous is not None:
                    differences.append(float(cv2.absdiff(gray, previous).mean()))
                previous = gray
            read += 1
        if len(sharpness) < 2:
            raise ValueError('Video needs at least two readable frames.')
        return {'frames_read': read, 'fps': round(fps, 2), 'samples': len(sharpness),
                'mean_frame_change': round(float(np.mean(differences)), 2),
                'mean_sharpness': round(float(np.mean(sharpness)), 2),
                'near_static': bool(np.mean(differences) < 1.0)}
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    args = parser.parse_args()
    for name, value in audit_video(args.video).items():
        print(f'{name}: {value}')
    print('Review playback for subject identity and motion direction.')


if __name__ == '__main__':
    main()
