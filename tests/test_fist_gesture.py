import unittest
from unittest.mock import patch

from airdraw.gesture.gesture_machine import GestureStateMachine


def fist_points():
    points = [(100, 180), (75, 155), (68, 133), (82, 122), (99, 127)]
    for x, y in ((80, 105), (100, 100), (120, 105), (137, 115)):
        points.extend(((x, y), (x, y-22), (x+8, y-15), (x+10, y+2)))
    return points


class FistTests(unittest.TestCase):
    def test_fist_at_different_rotations(self):
        machine = GestureStateMachine()
        for turn in range(4):
            points = fist_points()
            for _ in range(turn):
                points = [(-y, x) for x, y in points]
            self.assertEqual(machine.classify(points), 'FIST', turn)

    def test_brief_flicker_does_not_cancel_hold(self):
        machine = GestureStateMachine()
        points = fist_points()
        with patch('airdraw.gesture.gesture_machine.time.time', side_effect=[10, 10.9, 10.95, 11.1]):
            self.assertIsNone(machine.update(points, 'FIST'))
            self.assertIsNone(machine.update(points, 'FIST'))
            self.assertIsNone(machine.update(points, 'OTHER'))
            self.assertEqual(machine.update(points, 'FIST'), 'clear')

    def test_fist_lifts_pen_immediately(self):
        machine = GestureStateMachine()
        machine.update(fist_points(), 'POINT')
        self.assertEqual(machine.update(fist_points(), 'FIST'), 'pen_up')
