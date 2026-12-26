"""Optional, local examples explicitly saved by the user."""
from airdraw.paths import PROJECT_ROOT
import base64
import json
import os
import tempfile
from pathlib import Path
import numpy as np
from airdraw.recognition.sketch_retrieval import normalize_ink, feature

PERSONAL_PATH = PROJECT_ROOT / 'data' / 'airdraw.recognition.personal_sketches.json'


def tile_for(image):
    ink = 255 - (image.min(axis=2) if image.ndim == 3 else image)
    return normalize_ink(ink, extent=26)


class PersonalSketches:
    def __init__(self, path=PERSONAL_PATH):
        self.path = Path(path)

    def _read(self):
        if not self.path.exists():
            return []
        with self.path.open(encoding='utf-8') as f:
            return json.load(f)

    def _write(self, records):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent,
                                         delete=False) as f:
            tmp = f.name
            json.dump(records, f, ensure_ascii=False)
        try:
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def save(self, image, label):
        label = ' '.join(label.strip().split())
        tile = tile_for(image)
        if not label or len(label) > 80 or not tile.any():
            raise ValueError('Enter a short subject name and draw something first.')
        encoded = base64.b64encode(tile.tobytes()).decode('ascii')
        records = [r for r in self._read() if r['tile'] != encoded]
        records.append({'label': label, 'tile': encoded})
        self._write(records[-500:])

    def clear(self):
        self._write([])

    def match(self, image):
        if not self.path.exists():
            return None
        query = feature(tile_for(image))
        if not query.any():
            return None
        scores = {}
        for record in self._read():
            tile = np.frombuffer(base64.b64decode(record['tile']), np.uint8).reshape(28,28)
            score = float(feature(tile) @ query)
            label = record['label']
            scores[label] = max(scores.get(label, 0), score)
        ranked = sorted(scores.items(), key=lambda item: -item[1])
        if not ranked:
            return None
        label, score = ranked[0]
        if score >= .97 and (len(ranked) == 1 or score-ranked[1][1] >= .025):
            return label
        return None
