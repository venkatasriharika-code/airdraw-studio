import unittest
import cv2
import numpy as np
from airdraw.gesture.gesture_machine import GestureStateMachine
from airdraw.recognition.shape_correction import correct_shapes


class DrawingImprovementTests(unittest.TestCase):
    def test_pinch_hysteresis_and_release(self):
        machine = GestureStateMachine()
        machine.pinch_enabled = True
        pts = [(0, 0)] * 21
        pts[9] = (100, 0)
        pts[4], pts[8] = (50, 50), (65, 50)
        self.assertEqual(machine.classify(pts), 'PINCH')
        self.assertEqual(machine.update(pts, 'PINCH')[0], 'draw_point')
        pts[8] = (100, 50)
        self.assertNotEqual(machine.classify(pts), 'PINCH')
        machine._pinch_seen -= 1
        self.assertEqual(machine.update(pts, 'OTHER'), 'pen_up')

    def test_circle_correction_preserves_input(self):
        image = np.full((300, 300, 3), 255, np.uint8)
        cv2.ellipse(image, (150, 150), (75, 70), 0, 0, 360, (0, 0, 255), 5)
        original = image.copy()
        result, count = correct_shapes(image)
        self.assertGreater(count, 0)
        self.assertTrue(np.array_equal(image, original))
        self.assertEqual(result.shape, image.shape)
