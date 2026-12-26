"""Extend the three demo clips to ten seconds using reversible motion."""
from airdraw.paths import PROJECT_ROOT
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg

ROOT = PROJECT_ROOT / 'assets' / 'videos'

for name in ('water_bottle_3d', 'butterfly', 'sunflower'):
    source = ROOT / (name + '.mp4')
    target = ROOT / (name + '_10s.mp4')
    with tempfile.TemporaryDirectory() as folder:
        loop = Path(folder) / 'cycle.mp4'
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-i', str(source),
            '-filter_complex', '[0:v]fps=24,split[a][b];[b]reverse[r];[a][r]concat=n=2:v=1:a=0[v]',
            '-map', '[v]', '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            '-preset', 'fast', '-crf', '19', str(loop)], check=True, capture_output=True)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-stream_loop', '-1',
            '-i', str(loop), '-t', '10', '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            '-preset', 'fast', '-crf', '19', '-movflags', '+faststart', str(target)],
            check=True, capture_output=True)
    print(target.name)
