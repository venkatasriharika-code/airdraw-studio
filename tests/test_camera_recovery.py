import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from airdraw.gesture.camera_capture import is_blank_frame, open_camera


class CameraRecoveryTests(unittest.TestCase):
    def test_detects_driver_placeholder(self):
        self.assertTrue(is_blank_frame(np.zeros((480, 640, 3), np.uint8)))
        self.assertTrue(is_blank_frame(np.full((480, 640, 3), 255, np.uint8)))
        self.assertFalse(is_blank_frame(np.full((480, 640, 3), 80, np.uint8)))

    def test_switches_backend_after_blank_frames(self):
        bad, good = Mock(), Mock()
        bad.isOpened.return_value = good.isOpened.return_value = True
        bad.read.return_value = (True, np.zeros((48, 64, 3), np.uint8))
        good.read.return_value = (True, np.full((48, 64, 3), 80, np.uint8))
        with patch('airdraw.gesture.camera_capture.sys.platform', 'win32'), \
             patch('airdraw.gesture.camera_capture.cv2.VideoCapture', side_effect=[bad, bad, good]):
            cap, _, size = open_camera()
        self.assertIs(cap, good)
        self.assertEqual(size, (64, 48))
        self.assertEqual(bad.release.call_count, 2)
