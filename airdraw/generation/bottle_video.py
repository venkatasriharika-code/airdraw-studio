"""Render a moving water bottle locally using a shaded 3D surface."""
import tempfile
from pathlib import Path

import cv2
import numpy as np


def render_bottle_video():
    width, height, fps, count = 640, 512, 24, 72
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    wx = (xx - width/2) / 175
    wy = (height*.51 - yy) / 175
    background = np.zeros((height, width, 3), np.uint8)
    gradient = np.clip(1 - ((xx-width*.42)/width)**2 - ((yy-height*.34)/height)**2, 0, 1)
    for channel, base in enumerate((73, 62, 49)):
        background[:, :, channel] = np.clip(base + gradient*50, 0, 255)
    frames = []
    for i in range(count):
        phase = 2*np.pi*i/count
        angle = .24*np.sin(phase)
        # Transform screen coordinates into the bottle's local coordinates.
        x = np.cos(angle)*wx + np.sin(angle)*wy
        y = -np.sin(angle)*wx + np.cos(angle)*wy
        radius = np.interp(y, [-1.02, -.96, -.88, .35, .50, .65, .80, .87, .94, 1.0],
                            [0, .25, .31, .31, .29, .16, .15, .18, .18, 0]).astype(np.float32)
        ribs = 1 + .025*np.cos(y*55) * ((y > -.85) & (y < -.35))
        radius *= ribs
        mask = (radius > 0) & (np.abs(x) < radius) & (y > -1.02) & (y < 1)
        z = np.sqrt(np.maximum(0, radius*radius - x*x))
        nx = x / np.maximum(radius, .001)
        nz = z / np.maximum(radius, .001)
        shine = np.exp(-((nx+.60)/.12)**2) + .5*np.exp(-((nx-.77)/.10)**2)
        light = np.clip(.48 + .43*nz - .16*nx + .35*shine, .12, 1.6)
        water = wy < (-.10 + .035*np.sin(phase))
        cap = y > .79
        label = (y > -.28) & (y < .06)
        rgb = np.empty_like(background)
        for ch, base in enumerate((155, 122, 82)):
            value = base*light + 45*shine + 22*(1-nz)
            value = np.where(water, value + (20, 11, 0)[ch], value)
            value = np.where(label, (175, 103, 46)[ch]*light, value)
            value = np.where(cap, (188, 111, 48)[ch]*light*(.86+.14*np.cos(x*180)), value)
            rgb[:, :, ch] = np.clip(value, 0, 255)
        shadow = np.exp(-((wx/.57)**2 + ((wy+1.04)/.085)**2)*2)
        frame = (background.astype(np.float32)*(1-.48*shadow[:, :, None])).astype(np.uint8)
        frame[mask] = rgb[mask]
        frames.append(frame)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'bottle.mp4'
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError('Could not encode the bottle video.')
        try:
            for frame in frames:
                writer.write(frame)
        finally:
            writer.release()
        data = path.read_bytes()
    return data, frames, fps
