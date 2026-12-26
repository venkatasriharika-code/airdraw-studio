"""Local runtime checks. Camera access is opt-in; no frames are saved."""
import argparse
import statistics
import time

import cv2

from airdraw.ui.demo_sketches import make_sample
from airdraw.generation.generated_video import image_data_uri


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', action='store_true', help='Measure webcam tracking locally without saving frames')
    parser.add_argument('--seconds', type=float, default=5, help='Camera test duration, up to 30 seconds')
    args = parser.parse_args()
    if not 0 < args.seconds <= 30:
        parser.error('--seconds must be between 0 and 30')
    image = make_sample('House', 256)
    if not image_data_uri(image).startswith(('data:image/png;base64,', 'data:image/jpeg;base64,')):
        raise RuntimeError('Video input encoding failed')
    print('Video input encoding: PASS (no provider call)')
    if args.camera:
        from airdraw.gesture.camera_capture import open_camera, tracking_frame
        from airdraw.gesture.hand_tracker import HandTracker
        capture, _, size = open_camera('Auto')
        tracker = None
        try:
            tracker = HandTracker()
            start = time.monotonic()
            timings, hands = [], 0
            while time.monotonic() - start < args.seconds:
                t = time.perf_counter()
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError('Camera stopped returning frames')
                result = tracker.process(tracking_frame(frame))
                hands += bool(tracker.get_landmarks(result, frame.shape))
                timings.append(time.perf_counter() - t)
            if not timings:
                raise RuntimeError('No camera frames were captured')
            fps = len(timings) / (time.monotonic() - start)
            print(f'Camera: {size[0]}x{size[1]}, {fps:.1f} FPS, '
                  f'{statistics.median(timings)*1000:.1f} ms median, hands in {hands}/{len(timings)} frames')
        finally:
            if tracker:
                tracker.close()
            capture.release()


if __name__ == '__main__':
    main()
