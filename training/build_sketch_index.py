"""Build the local example index from the installed QuickDraw arrays."""
from airdraw.paths import PROJECT_ROOT
from pathlib import Path
import argparse
import numpy as np
from airdraw.recognition.sketch_retrieval import INDEX_PATH, normalize_ink


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--per-class', type=int, default=64)
    parser.add_argument('--output', type=Path, default=INDEX_PATH)
    args = parser.parse_args()
    if args.per_class < 3:
        parser.error('--per-class must be at least 3')
    names, tiles = [], []
    root = PROJECT_ROOT / 'data' / 'quickdraw'
    for path in sorted(root.glob('*.npy')):
        data = np.load(path, mmap_mode='r', allow_pickle=False)
        if data.ndim != 2 or data.shape[1] != 784 or len(data) < 80:
            continue
        # Keep the last 20% available for evaluation.
        count = min(args.per_class, int(len(data)*.8))
        indices = np.linspace(0, int(len(data)*.8)-1, count, dtype=int)
        names.append(path.stem)
        tiles.append(np.stack([normalize_ink(data[i].reshape(28,28)) for i in indices]))
    if not names:
        raise RuntimeError('No QuickDraw arrays found')
    np.savez_compressed(args.output, names=np.array(names), tiles=np.stack(tiles))
    print(f'Built {len(names)} classes at {args.output}')


if __name__ == '__main__':
    main()
