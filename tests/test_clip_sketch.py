import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from airdraw.recognition.clip_sketch import preprocess, blend_probabilities, open_label_suggestion


class ClipSketchTests(unittest.TestCase):
    def test_open_vocabulary_requires_a_clear_margin(self):
        names = ['computer', 'water bottle', 'chair']
        self.assertEqual(open_label_suggestion([.25, .31, .20], names, ['computer', 'chair']), 'water bottle')
        self.assertIsNone(open_label_suggestion([.25, .26, .20], names, ['computer', 'chair']))
        self.assertIsNone(open_label_suggestion([.10, .19, .12], names, ['computer', 'chair']))

    def test_preprocessing_and_blend(self):
        image=np.full((100,200,3),255,np.uint8)
        image[30:70,60:140]=(20,100,220)
        tensor=preprocess(image)
        self.assertEqual(tensor.shape,(3,224,224))
        self.assertTrue(np.isfinite(tensor).all())
        result=blend_probabilities([.8,.2],['house','airplane'],
                                   [.1,.4,.3],['house','airplane','flower'])
        self.assertAlmostEqual(float(result.sum()),1,places=5)
        self.assertTrue(np.all(result>=0))

    def test_filled_suggestions_and_fallback(self):
        from airdraw.recognition.sketch_classifier import SketchClassifier
        from airdraw.ui.demo_sketches import make_sample
        root=Path(__file__).resolve().parents[1]
        model=SketchClassifier(str(root/'models/checkpoints/sketch_classifier_best.pth'))
        model.classify(make_sample('Sunflower'))
        self.assertIn('sunflower',[n for n,_ in model.top_predictions])
        fallback=SketchClassifier(str(root/'models/checkpoints/sketch_classifier_best.pth'))
        with patch('airdraw.recognition.clip_sketch.ClipSketch',side_effect=RuntimeError('Unavailable')):
            self.assertIsNotNone(fallback.classify(make_sample('House'))[0])
