"""Render a sunflower moving in a light breeze using shaded 3D geometry."""
import tempfile
from pathlib import Path

import cv2
import numpy as np


def render_sunflower_video():
    w, h, fps, count = 640, 512, 24, 72
    rng = np.random.default_rng(12)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    glow = np.clip(1 - ((xx-220)/600)**2 - ((yy-100)/500)**2, 0, 1)
    bg = np.empty((h, w, 3), np.uint8)
    for c, base in enumerate((35, 62, 43)):
        bg[:, :, c] = base + 45*glow
    for _ in range(65):
        x, y = int(rng.integers(w)), int(rng.integers(h))
        r = int(rng.integers(4, 27))
        cv2.circle(bg, (x, y), r, (int(rng.integers(35, 75)), 85, 65), -1, cv2.LINE_AA)
    bg = cv2.GaussianBlur(bg, (0, 0), 14)
    seeds = [(np.sqrt(i/420)*.32, i*2.39996323) for i in range(420)]
    frames = []
    for i in range(count):
        phase = 2*np.pi*i/count
        tilt = .16*np.sin(phase)
        frame = bg.copy()
        cx, cy, scale = 320, 205, 183
        def project(x, y, z=0):
            return (round(cx + scale*(x*np.cos(tilt)+y*np.sin(tilt))),
                    round(cy - scale*(y*np.cos(tilt)-x*np.sin(tilt)) + z*scale*.12))
        stem = [project(.05*np.sin(t*2), -t, -.2) for t in np.linspace(0, 1.65, 28)]
        cv2.polylines(frame, [np.array(stem)], False, (35, 102, 49), 13, cv2.LINE_AA)
        cv2.polylines(frame, [np.array(stem)], False, (54, 143, 66), 5, cv2.LINE_AA)
        for side, level in ((-1, -.85), (1, -1.16)):
            leaf = [(0, level), (side*.33, level+.27), (side*.65, level+.23),
                    (side*.43, level+.02), (side*.16, level-.06)]
            pts = np.array([project(x, y, -.1) for x, y in leaf])
            cv2.fillConvexPoly(frame, pts, (43, 121, 57), cv2.LINE_AA)
            cv2.line(frame, tuple(pts[0]), tuple(pts[2]), (68, 157, 81), 2, cv2.LINE_AA)
        # Two layers of curved petals, drawn from the back toward the center.
        for layer, petals, length, depth in ((0, 24, .86, -.1), (1, 19, .72, -.25)):
            for j in range(petals):
                a = 2*np.pi*(j + layer*.45)/petals
                ca, sa = np.cos(a), np.sin(a)
                left, right, ridge = [], [], []
                for t in np.linspace(0, 1, 20):
                    radius = .23 + t*(length-.23)
                    breadth = .115*np.sin(np.pi*t)**.8
                    bend = .035*np.sin(np.pi*t)*np.sin(a+phase)
                    z = depth + .18*np.sin(np.pi*t)
                    left.append(project(radius*ca-(breadth+bend)*sa, radius*sa+(breadth+bend)*ca, z))
                    right.append(project(radius*ca+(breadth-bend)*sa, radius*sa-(breadth-bend)*ca, z))
                    ridge.append(project(radius*ca-bend*sa, radius*sa+bend*ca, z))
                poly = np.array(left + right[::-1], np.int32)
                shade = int(10*np.cos(a-.8))
                cv2.fillPoly(frame, [poly], (28, 165+shade, 230+shade), cv2.LINE_AA)
                cv2.polylines(frame, [np.array(ridge)], False, (48, 202, 250), 2, cv2.LINE_AA)
        center = project(0, 0, -.4)
        cv2.circle(frame, center, round(.34*scale), (27, 60, 91), -1, cv2.LINE_AA)
        for radius, angle in seeds:
            p = project(radius*np.cos(angle), radius*np.sin(angle), -.4)
            cv2.circle(frame, p, 2, (28, 77, 118) if int(radius*100)%2 else (40, 91, 141),
                       -1, cv2.LINE_AA)
        frames.append(frame)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'sunflower.mp4'
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError('Could not encode sunflower video.')
        try:
            for frame in frames:
                writer.write(frame)
        finally:
            writer.release()
        data = path.read_bytes()
    return data, frames, fps
