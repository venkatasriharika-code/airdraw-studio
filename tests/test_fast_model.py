import unittest
from unittest.mock import Mock

import torch
from airdraw.recognition.sketch_classifier import SketchClassifier


class FastModelTests(unittest.TestCase):
    def test_failed_fast_inference_uses_original_model(self):
        classifier = SketchClassifier.__new__(SketchClassifier)
        classifier.fast_model = Mock(side_effect=RuntimeError('unsupported CPU'))
        classifier.model = Mock(return_value=torch.tensor([1.0]))
        inputs = torch.zeros(1, 1, 28, 28)
        self.assertEqual(classifier._infer(inputs).item(), 1.0)
        self.assertIsNone(classifier.fast_model)
        classifier.model.assert_called_once_with(inputs)
