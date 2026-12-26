"""Reverse an AI-generated clip for manual direction correction. Output has no audio."""
from pathlib import Path
import os
import subprocess
import tempfile
import cv2
from airdraw.generation.generated_video import decode_video


def reverse_ai_video(data):
    if not data or len(data) > 64 * 1024 * 1024:
        raise ValueError('Choose an AI clip under 64 MB.')
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError('Install imageio-ffmpeg from requirements.txt to reverse clips.') from exc
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / 'source.mp4'
        target = Path(folder) / 'reversed.mp4'
        source.write_bytes(data)
        cap = cv2.VideoCapture(str(source))
        try:
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            cap.release()
        if count < 2 or width < 2 or height < 2:
            raise ValueError('Could not read video dimensions.')
        if count > 300 or count * width * height > 200_000_000:
            raise ValueError('Choose a shorter or smaller AI clip for reversal.')
        command = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error',
                   '-i', str(source), '-vf', 'reverse,scale=trunc(iw/2)*2:trunc(ih/2)*2',
                   '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
                   '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(target)]
        flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        try:
            subprocess.run(command, check=True, timeout=120, capture_output=True, creationflags=flags)
        except (subprocess.SubprocessError, OSError) as exc:
            raise RuntimeError('Could not reverse this video.') from exc
        output = target.read_bytes()
    frames, fps = decode_video(output)
    return output, frames, fps
