import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from airdraw.recognition.sketch_retrieval import normalize_ink, sketch_views, SketchRetrieval


class VisualTrackingTests(unittest.TestCase):
    def test_all_five_fingertips_are_violet(self):
        from airdraw.gesture.hand_tracker import HandTracker
        points = [SimpleNamespace(x=(i%5+1)/7, y=(i//5+1)/7) for i in range(21)]
        result = SimpleNamespace(hand_landmarks=[points])
        frame = np.zeros((280,280,3), np.uint8)
        HandTracker.__new__(HandTracker).draw_landmarks(frame, result)
        for i in (4,8,12,16,20):
            x,y = int(points[i].x*280),int(points[i].y*280)
            area = frame[y-6:y+7,x-6:x+7]
            self.assertTrue(np.any(np.all(area == (250,139,167),axis=2)))

    def test_normalization_keeps_light_color_and_position(self):
        a = np.full((300,300,3),255,np.uint8)
        b = a.copy()
        cv2.rectangle(a,(20,30),(70,110),(40,220,250),5)
        cv2.rectangle(b,(120,130),(170,210),(40,220,250),5)
        ta,_ = sketch_views(a)
        tb,_ = sketch_views(b)
        self.assertTrue(ta.any())
        self.assertTrue(np.array_equal(ta,tb))
        self.assertFalse(normalize_ink(np.zeros((20,20),np.uint8)).any())

    def test_line_drawing_and_fill_are_distinguished(self):
        line = np.full((300,300,3),255,np.uint8)
        cv2.circle(line,(150,150),85,(0,0,0),12,cv2.LINE_AA)
        self.assertIsNone(sketch_views(line)[1])
        fill = np.full_like(line,255)
        cv2.rectangle(fill,(65,75),(235,225),(40,180,240),-1)
        self.assertIsNotNone(sketch_views(fill)[1])

    def test_index_recognizes_airplane_example(self):
        from airdraw.ui.demo_sketches import make_sample
        guesses = SketchRetrieval().classify(make_sample('Airplane'),3)
        self.assertIn('airplane',[name for name,_ in guesses])

    def test_colored_examples_offer_expected_categories(self):
        from airdraw.ui.demo_sketches import make_sample
        from airdraw.recognition.sketch_classifier import SketchClassifier
        root = Path(__file__).resolve().parents[1]
        classifier = SketchClassifier(str(root/'models/checkpoints/sketch_classifier_best.pth'))
        for sample, category in [('Airplane','airplane'), ('House','house'), ('Sunflower','flower')]:
            classifier.classify(make_sample(sample))
            self.assertIn(category, [name for name,_ in classifier.top_predictions])
