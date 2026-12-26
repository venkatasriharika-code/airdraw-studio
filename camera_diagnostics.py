"""Check webcam frame availability without saving camera images."""
import json
import subprocess
import sys


def probe(backend, index=0):
    import cv2
    cap = cv2.VideoCapture(index, backend)
    try:
        frames = []
        for _ in range(6):
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(frame)
        if not frames:
            return {'opened': cap.isOpened(), 'frames': 0}
        frame = frames[-1]
        return {'opened': True, 'frames': len(frames), 'shape': list(frame.shape),
                'mean': round(float(frame.mean()), 1), 'std': round(float(frame.std()), 1)}
    finally:
        cap.release()


if __name__ == '__main__':
    if len(sys.argv) > 1:
        print(json.dumps(probe(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 0)), flush=True)
    else:
        for backend in (1400, 700, 0):
            try:
                result = subprocess.run([sys.executable, __file__, str(backend)], capture_output=True,
                                        text=True, timeout=15)
                print(backend, result.stdout.strip() or 'failed', flush=True)
            except subprocess.TimeoutExpired:
                print(backend, 'timeout', flush=True)
