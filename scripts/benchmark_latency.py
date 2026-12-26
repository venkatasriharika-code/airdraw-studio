"""Measure local recognition latency on built-in synthetic sketches."""
import argparse
import statistics
import time

from airdraw.ui.demo_sketches import make_sample
from airdraw.recognition.sketch_classifier import SketchClassifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    samples = [make_sample(name, 420) for name in ('House', 'Airplane', 'Sunflower',
                                                  'Computer', 'Water bottle', 'Spectacles', 'Remote control')]
    start = time.perf_counter()
    model = SketchClassifier()
    model.classify(samples[0], use_personal=False)
    print(f'Cold load and first prediction: {time.perf_counter() - start:.2f}s')
    times = []
    for _ in range(args.repeats):
        for image in samples:
            start = time.perf_counter()
            model.classify(image, use_personal=False)
            times.append(time.perf_counter() - start)
    print(f'Warm median: {statistics.median(times):.2f}s; slowest: {max(times):.2f}s')
    print('Synthetic drawings only. Live hand drawings may differ.')


if __name__ == '__main__':
    main()
