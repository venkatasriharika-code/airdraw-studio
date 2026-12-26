"""Compare 22-pixel single-view and current recognition on held-out QuickDraw."""
from airdraw.paths import PROJECT_ROOT
import argparse
import contextlib
import io
from pathlib import Path
import cv2
import numpy as np
import torch
from airdraw.recognition.sketch_classifier import SketchClassifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--classes', type=int, default=60)
    args = parser.parse_args()
    root = PROJECT_ROOT
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    model = SketchClassifier(str(root/'models/checkpoints/sketch_classifier_best.pth'))
    if model.model is None:
        raise RuntimeError('Sketch checkpoint unavailable')
    lookup = {name: idx for idx, name in model.label_map.items()}
    files = [p for p in sorted((root/'data/quickdraw').glob('*.npy')) if p.stem in lookup]
    rng = np.random.default_rng(932)
    indices = sorted(rng.choice(len(files), min(max(1,args.classes),len(files)), replace=False))
    counts = np.zeros((2,2), dtype=int)
    total = 0
    with torch.inference_mode(), contextlib.redirect_stdout(io.StringIO()):
        for i in indices:
            path = files[i]
            rows = np.load(path, mmap_mode='r')
            if len(rows) < 10:
                continue
            # Reserved held-out row, separate from earlier tuning samples.
            tile = rows[-6].reshape(28,28)
            side = int(rng.integers(110,220))
            ink = cv2.resize(tile,(side,side),interpolation=cv2.INTER_LINEAR)
            canvas = np.full((420,420,3),255,np.uint8)
            x,y = int(rng.integers(0,420-side)),int(rng.integers(0,420-side))
            color = [(30,190,230),(220,100,60),(25,25,25)][int(rng.integers(0,3))]
            for channel, value in enumerate(color):
                canvas[y:y+side,x:x+side,channel] = 255 - (ink.astype(np.float32)*(255-value)/255).astype(np.uint8)
            probs = model.model(model.preprocess_canvas(canvas, extent=22)).softmax(1)[0]
            old = [model.label_map[j] for j in probs.topk(3).indices.tolist()]
            model.classify(canvas, use_personal=False)
            new = [name for name, _ in model.top_predictions[:3]]
            for row, predictions in enumerate((old,new)):
                counts[row,0] += predictions[0] == path.stem
                counts[row,1] += path.stem in predictions
            total += 1
    print(f'Held-out simulated colored sketches: {total}')
    print(f'Single-view baseline: top-1 {counts[0,0]}/{total}, top-3 {counts[0,1]}/{total}')
    print(f'Current recognition: top-1 {counts[1,0]}/{total}, top-3 {counts[1,1]}/{total}')


if __name__ == '__main__':
    main()
