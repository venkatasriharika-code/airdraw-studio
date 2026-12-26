"""Run repeatable, local AirDraw release checks without paid services."""
from airdraw.paths import PROJECT_ROOT
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from airdraw.generation.safe_output import write_bytes_atomic

ROOT = PROJECT_ROOT


def check_sources():
    failures = []
    files = sorted(ROOT.glob('*.pyw')) + [path for folder in ('airdraw', 'scripts', 'training', 'tests')
                                        for path in sorted((ROOT / folder).rglob('*.py'))]
    files += sorted((ROOT / 'scripts').glob('*.pyw'))
    for path in files:
        try:
            compile(path.read_bytes(), str(path), 'exec')
        except (SyntaxError, ValueError, OSError) as exc:
            failures.append(f'{path.name}: {exc}')
    return {'files': len(files), 'failures': failures}


def check_notebooks():
    failures = []
    paths = sorted((ROOT / 'notebooks').glob('*.ipynb'))
    for path in paths:
        try:
            notebook = json.loads(path.read_text(encoding='utf-8'))
            for index, cell in enumerate(notebook['cells']):
                if cell['cell_type'] != 'code':
                    continue
                source = ''.join(cell['source'])
                # The training notebook contains a standalone %pip command.
                # Check Python around it without requiring IPython locally.
                lines = source.splitlines(keepends=True)
                source = ''.join('pass\n' if line.lstrip().startswith('%pip ') else line
                                 for line in lines)
                compile(source, f'{path.name}:cell {index}', 'exec')
        except (OSError, ValueError, KeyError, ImportError, SyntaxError) as exc:
            failures.append(f'{path.name}: {exc}')
    return {'files': len(paths), 'failures': failures}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', action='store_true', help='Also probe the webcam locally')
    args = parser.parse_args()
    base = ROOT / 'evaluation_results'
    base.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='release_check_', dir=base))
    report = {'time': datetime.now().astimezone().isoformat(),
              'sources': check_sources(), 'notebooks': check_notebooks(),
              'free_disk_bytes': shutil.disk_usage(ROOT).free}
    commands = [('tests', [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v']),
                ('runtime', [sys.executable, '-m', 'scripts.verify_runtime'] + (['--camera'] if args.camera else []))]
    for name, command in commands:
        try:
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                    encoding='utf-8', errors='replace', timeout=600)
            log = result.stdout + '\n' + result.stderr
            report[name] = {'exit_code': result.returncode, 'log': name + '.log'}
        except subprocess.TimeoutExpired:
            log = 'Check timed out.'
            report[name] = {'exit_code': 1, 'log': name + '.log'}
        write_bytes_atomic(out / (name + '.log'), log.encode('utf-8'))
    passed = (not report['sources']['failures'] and not report['notebooks']['failures']
              and all(report[name]['exit_code'] == 0 for name, _ in commands))
    report['passed'] = passed
    write_bytes_atomic(out / 'report.json', json.dumps(report, indent=2).encode('utf-8'))
    print(json.dumps(report, indent=2))
    print(f'Report: {out}')
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
