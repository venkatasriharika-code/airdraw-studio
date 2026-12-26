"""Audit prepared videos against every category in the trained checkpoint."""
from airdraw.paths import PROJECT_ROOT
import json
from collections import Counter
from pathlib import Path

import torch

ROOT = PROJECT_ROOT


def audit():
    checkpoint = torch.load(ROOT / 'models/checkpoints' / 'sketch_classifier_best.pth',
                            map_location='cpu', weights_only=False)
    labels = checkpoint['label_map']
    names = sorted(str(name) for name in labels)
    library = json.loads((ROOT / 'assets' / 'videos' / 'library.json').read_text(encoding='utf-8'))
    counts = Counter()
    invalid = []
    extras = []
    for entry in library:
        name = entry['subject']
        path = (ROOT / 'assets' / 'videos' / entry['file']).resolve()
        if path.parent != (ROOT / 'assets' / 'videos').resolve() or not path.is_file():
            invalid.append(entry)
            continue
        if name not in names:
            extras.append(name)
            continue
        counts[name] += 1
    return {
        'trained_categories': len(names),
        'target_per_category': 5,
        'target_clips': len(names) * 5,
        'prepared_clips': sum(counts.values()),
        'other_prepared_clips': len(extras),
        'categories_with_five': sum(counts[name] >= 5 for name in names),
        'categories_with_any': sum(counts[name] > 0 for name in names),
        'missing_clips': sum(max(0, 5 - counts[name]) for name in names),
        'invalid_entries': invalid,
        'categories': [{'name': name, 'prepared': counts[name], 'missing': max(0, 5 - counts[name])}
                       for name in names],
    }


if __name__ == '__main__':
    report = audit()
    output = ROOT / 'evaluation_results' / 'video_library_coverage.json'
    output.parent.mkdir(exist_ok=True)
    from airdraw.generation.safe_output import write_bytes_atomic
    write_bytes_atomic(output, json.dumps(report, indent=2).encode('utf-8'))
    print({key: value for key, value in report.items() if key != 'categories'})
    print(output)
