import sys
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visual_footage import find_matching_video


class VisualFootageTests(unittest.TestCase):
    def test_cached_video_works_when_search_is_down(self):
        image = np.zeros((32, 32, 3), np.uint8)
        cached = ('Video · House', [image, image], b'video', 24, '.mp4', 'credit')
        with patch('visual_footage._cached', return_value=cached), \
             patch('visual_footage.free_footage.search') as search:
            self.assertEqual(find_matching_video('house', image)[2], b'video')
        search.assert_not_called()

    def test_rejects_unrelated_and_picks_visual_match(self):
        image = np.zeros((32, 32, 3), np.uint8)
        items = [{'title': 'Dog running'}, {'title': 'House front'}]
        result = ('House front', [image, image], b'video', 24, '.webm', 'credits')
        with patch('visual_footage.free_footage.search', return_value=items), \
             patch('visual_footage._cached', return_value=None), \
             patch('visual_footage._save_cached'), \
             patch('visual_footage.free_footage.download', return_value=result) as download, \
             patch('visual_footage._vector', return_value=np.array([1., 0.])):
            match = find_matching_video('house', image)
        self.assertEqual(match[2], b'video')
        download.assert_called_once_with(items[1])

    def test_rejects_low_visual_similarity(self):
        image = np.zeros((32, 32, 3), np.uint8)
        with patch('visual_footage.free_footage.search', return_value=[{'title': 'House'}]), \
             patch('visual_footage._cached', return_value=None), \
             patch('visual_footage.archive_footage.search', return_value=[]), \
             patch('visual_footage.free_footage.download', return_value=('House', [image], b'v', 24, '.mp4', '')), \
             patch('visual_footage._vector', side_effect=[np.array([1., 0.]), np.array([0., 1.])]):
            self.assertIsNone(find_matching_video('house', image))
