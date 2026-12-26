"""Render a fixed-camera motion preview from a photograph or generated still.

This is a lightweight 2D preview. It does not synthesize new 3D views or anatomy.
"""
from pathlib import Path
import os
import subprocess
import tempfile

import cv2
import numpy as np


def _screen_path(image):
    """Find a blue-lit screen for a moving cursor in a computer scene."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (90, 70, 45), (135, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = image.shape[:2]
    choices = []
    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        if .025 * w * h < cw * ch < .65 * w * h and cw > ch * .9:
            choices.append((cv2.contourArea(contour), (x, y, cw, ch)))
    return max(choices)[1] if choices else None


def motion_frames(image, subject, count=72):
    """Move the subject layer against a fixed background, or a cursor on a screen."""
    if image is None or image.ndim != 3 or min(image.shape[:2]) < 32:
        raise ValueError('A usable scene image is required.')
    h, w = image.shape[:2]
    scale = min(1, 640 / max(w, h))
    w, h = max(32, round(w * scale) // 2 * 2), max(32, round(h * scale) // 2 * 2)
    image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    words = set(subject.casefold().split())
    if words & {'computer', 'pc', 'laptop', 'monitor', 'screen'}:
        screen = _screen_path(image)
        if screen:
            x, y, sw, sh = screen
            for t in np.linspace(0, 1, count):
                frame = image.copy()
                cx = int(x + sw * (.25 + .48 * t))
                cy = int(y + sh * (.32 + .22 * np.sin(t * np.pi * 2)))
                size = max(5, round(w / 95))
                pointer = np.array([(cx, cy), (cx, cy+size), (cx+size//3, cy+size*2//3),
                                    (cx+size*2//3, cy+size*2//3)], np.int32)
                cv2.fillPoly(frame, [pointer], (255, 255, 255), cv2.LINE_AA)
                cv2.polylines(frame, [pointer], True, (25, 25, 25), 1, cv2.LINE_AA)
                yield frame
            return
        raise ValueError('No clear screen was found in the scene image.')

    mask = np.zeros((h, w), np.uint8)
    rect = (max(2, w//12), max(2, h//12), w-2*max(2, w//12), h-2*max(2, h//12))
    cv2.grabCut(image, mask, rect, np.zeros((1, 65), np.float64),
                np.zeros((1, 65), np.float64), 3, cv2.GC_INIT_WITH_RECT)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    area = np.count_nonzero(fg) / (w * h)
    if not .025 < area < .75:
        raise ValueError('The subject could not be separated from the background.')
    x, y, bw, bh = cv2.boundingRect(fg)
    hole = cv2.dilate(fg, np.ones((5, 5), np.uint8))
    background = cv2.inpaint(image, hole, 5, cv2.INPAINT_TELEA)
    alpha = cv2.GaussianBlur(fg, (5, 5), 1).astype(np.float32) / 255
    layer = image.astype(np.float32) * alpha[..., None]
    left = np.count_nonzero(fg[y:y+bh, x:x+max(1, bw//8)])
    right = np.count_nonzero(fg[y:y+bh, x+bw-max(1, bw//8):x+bw])
    direction = -1 if left < right else 1
    flying = bool(words & {'airplane', 'plane', 'jet', 'aircraft', 'car', 'boat', 'fish', 'bird'})
    for t in np.linspace(0, 1, count):
        if flying:
            travel = min(w*.09, (x if direction < 0 else w-x-bw)*.7)
            dx, dy, angle = direction*travel*t, 0, 0
        else:
            dx, dy, angle = 0, 0, 2.0*np.sin(t*np.pi*2)
        transform = cv2.getRotationMatrix2D((x+bw/2, y+bh), angle, 1)
        transform[0, 2] += dx
        transform[1, 2] += dy
        a = cv2.warpAffine(alpha, transform, (w, h), flags=cv2.INTER_LINEAR)
        moving = cv2.warpAffine(layer, transform, (w, h), flags=cv2.INTER_LINEAR)
        yield np.clip(moving + background.astype(np.float32)*(1-a[..., None]), 0, 255).astype(np.uint8)


def render_motion(image, subject):
    import imageio_ffmpeg
    from airdraw.generation.generated_video import decode_video
    frames = iter(motion_frames(image, subject))
    first = next(frames)
    h, w = first.shape[:2]
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder)/'motion.mp4'
        command = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error',
                   '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', '24',
                   '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '19',
                   '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output)]
        flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                              creationflags=flags) as process:
            try:
                process.stdin.write(first.tobytes())
                for frame in frames:
                    process.stdin.write(frame.tobytes())
            finally:
                process.stdin.close()
            error = process.stderr.read()
            if process.wait(timeout=30):
                raise RuntimeError('Video encoding failed: ' + error.decode(errors='replace')[:120])
        data = output.read_bytes()
    preview, fps = decode_video(data)
    return data, preview, fps
