"""Build and validate an optional CPU int8 sketch model from local QuickDraw data."""
from airdraw.paths import PROJECT_ROOT
import copy
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from airdraw.recognition.sketch_classifier import SketchClassifier
from airdraw.recognition.sketch_retrieval import normalize_ink

ROOT = PROJECT_ROOT
TARGET = ROOT / 'models/checkpoints' / 'sketch_classifier_int8.ts'


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx

    if 'onednn' not in torch.backends.quantized.supported_engines:
        raise RuntimeError('This build requires the oneDNN quantization engine.')
    torch.backends.quantized.engine = 'onednn'
    torch.set_num_threads(min(4, torch.get_num_threads()))
    checkpoint = ROOT / 'models/checkpoints' / 'sketch_classifier_best.pth'
    classifier = SketchClassifier(str(checkpoint))
    if classifier.model is None:
        raise RuntimeError('Original model could not be loaded.')
    files = sorted((ROOT / 'data' / 'quickdraw').glob('*.npy'))
    labels = {name: index for index, name in classifier.label_map.items()}
    calibration, validation, targets = [], [], []
    for path in files:
        if path.stem not in labels:
            continue
        rows = np.load(path, mmap_mode='r', allow_pickle=False)
        for i in range(4):
            calibration.append(normalize_ink(rows[i].reshape(28, 28), 26))
        for i in (-6, -5):
            validation.append(normalize_ink(rows[i].reshape(28, 28), 26))
            targets.append(labels[path.stem])
    if len(targets) != 2 * len(labels):
        raise RuntimeError('QuickDraw files are missing for one or more classes.')
    def tensor(tiles):
        return torch.from_numpy(np.stack(tiles).astype(np.float32) / 255)[:, None]
    train, test = tensor(calibration), tensor(validation)
    prepared = prepare_fx(copy.deepcopy(classifier.model), get_default_qconfig_mapping('onednn'),
                          (train[:1],))
    with torch.inference_mode():
        for batch in train.split(16):
            prepared(batch)
        quantized = convert_fx(prepared).eval()
        traced = torch.jit.trace(quantized, train[:1])
        with tempfile.TemporaryDirectory(dir=TARGET.parent) as tmp:
            path = Path(tmp) / TARGET.name
            traced.save(str(path))
            loaded = torch.jit.load(str(path)).eval()
            scores = []
            for model in (classifier.model, loaded):
                predictions = torch.cat([model(batch) for batch in test.split(8)])
                top = predictions.topk(3).indices.numpy()
                scores.append((int((top[:, 0] == targets).sum()),
                               int(np.any(top == np.array(targets)[:, None], axis=1).sum())))
            print('Float top-1/top-3:', scores[0], 'Int8:', scores[1], 'of', len(targets), flush=True)
            if any((a-b)/len(targets) > .015 for a, b in zip(scores[0], scores[1])):
                raise RuntimeError('Quantized accuracy dropped by over 1.5 percentage points; model not installed.')
            path.replace(TARGET)
    metadata = {'checkpoint_sha256': file_hash(checkpoint), 'engine': 'onednn',
                'validation_count': len(targets), 'float': scores[0], 'int8': scores[1]}
    TARGET.with_suffix('.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Saved', TARGET, flush=True)


if __name__ == '__main__':
    main()
