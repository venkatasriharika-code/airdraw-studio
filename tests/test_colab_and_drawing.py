import io
import json
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from airdraw.gesture.air_controls import overlay_camera_ink
from airdraw.generation.colab_jobs import write_colab_job
from airdraw.gesture.gesture_machine import GestureStateMachine

ROOT = Path(__file__).resolve().parents[1]


class DrawingAndColabTests(unittest.TestCase):
    def test_camera_ink_preserves_background_and_input(self):
        camera = np.full((40, 60, 3), 90, np.uint8)
        ink = np.full_like(camera, 255)
        ink[10:20, 20:30] = (0, 0, 255)
        output = overlay_camera_ink(camera, ink)
        self.assertTrue(np.array_equal(output[0, 0], camera[0, 0]))
        self.assertEqual(tuple(output[15, 25]), (0, 0, 255))
        self.assertTrue(np.all(camera == 90))

    def test_point_starts_drawing_immediately(self):
        points = [(50, 90)] * 21
        points[5:9] = [(50, 65), (50, 50), (50, 35), (50, 20)]
        for start in (9, 13, 17):
            points[start:start+4] = [(45, 65), (45, 55), (46, 65), (48, 72)]
        machine = GestureStateMachine()
        self.assertEqual(machine.classify(points), 'POINT')
        self.assertEqual(machine.update(points), ('draw_point', points[8]))
        self.assertEqual(machine.update(None), 'pen_up')

    def test_every_fingertip_has_a_violet_marker(self):
        from airdraw.gesture.hand_tracker import HandTracker
        landmarks = [SimpleNamespace(x=(i % 7 + 1)/9, y=(i // 7 + 1)/5) for i in range(21)]
        result = SimpleNamespace(hand_landmarks=[landmarks])
        frame = np.zeros((250, 360, 3), np.uint8)
        HandTracker.__new__(HandTracker).draw_landmarks(frame, result)
        for tip in (4, 8, 12, 16, 20):
            x, y = int(landmarks[tip].x * 360), int(landmarks[tip].y * 250)
            self.assertGreater(int(frame[y-8:y+9, x-8:x+9, 2].max()), 100)

    def test_colab_job_and_notebook(self):
        import tempfile
        sketch = np.full((100, 100, 3), 255, np.uint8)
        cv2.circle(sketch, (50, 50), 25, (0, 200, 255), -1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'job.zip'
            write_colab_job(path, sketch, 'sunflower')
            with zipfile.ZipFile(path) as job:
                self.assertEqual(set(job.namelist()), {'sketch.png', 'prompt.txt', 'motion.txt'})
                self.assertIn(b'sunflower', job.read('prompt.txt'))
                decoded = cv2.imdecode(np.frombuffer(job.read('sketch.png'), np.uint8), 1)
                self.assertTrue(np.array_equal(decoded, sketch))
        notebook = json.loads((ROOT / 'notebooks/airdraw_colab.ipynb').read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), '<colab>', 'exec')
