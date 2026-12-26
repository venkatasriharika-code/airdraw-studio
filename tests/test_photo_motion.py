import unittest
from pathlib import Path

import cv2
import numpy as np

from airdraw.generation.photo_motion import motion_frames, render_motion

ROOT = Path(__file__).resolve().parents[1]


class PhotoMotionTests(unittest.TestCase):
    def test_computer_has_fixed_camera_and_moving_cursor(self):
        image = cv2.imread(str(ROOT/'assets/references/desktop_computer.jpg'))
        frames = list(motion_frames(image, 'computer', count=5))
        self.assertEqual(len(frames), 5)
        self.assertGreater(np.abs(frames[0].astype(int)-frames[2].astype(int)).sum(), 0)
        self.assertTrue(np.array_equal(frames[0][-30:], frames[2][-30:]))

    def test_video_encodes(self):
        image = cv2.imread(str(ROOT/'assets/references/desktop_computer.jpg'))
        data, frames, fps = render_motion(image, 'computer')
        self.assertGreater(len(data), 1000)
        self.assertEqual(len(frames), 72)
        self.assertEqual(fps, 24)
