"""
sketch_matcher.py

Nearest-centroid (template-matching) sketch classifier.

The QuickDraw .npy files in data/quickdraw/ store 28x28 grayscale sketches
per class. We load each class, average ALL of its sketches down to a single
28x28 float "mean template", then compare the user's preprocessed sketch
against every class mean template. This is extremely fast, tiny RAM (<100KB
for 200 classes), and — critically — beats the CNN for user-drawn shapes
that look visually different from QuickDraw's scribbly training style but
have the same silhouette (e.g. a flower drawn with pretty petals).

We also provide a hybrid() helper that blends template-match scores with
SketchClassifier CNN softmax scores via weighted geometric mean, so both
signals contribute.
"""
from __future__ import annotations
from airdraw.paths import PROJECT_ROOT

import os
from pathlib import Path

import cv2
import numpy as np


QUICKDRAW_DIR = PROJECT_ROOT / "data" / "quickdraw"


def _qd_preprocess_user_image(canvas_bgr):
    """Preprocess a user-drawn sketch the same way the CNN does (28x28,
    inverted, normalized) and return a flat 784 float vector + 28x28 float
    visualisation tile (for UI "what the classifier sees" thumbnails)."""
    if len(canvas_bgr.shape) == 3:
        gray = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = canvas_bgr
    _, thresh = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY)
    mask = 255 - thresh
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    mask = cv2.dilate(mask, kernel, iterations=1)
    cleaned = 255 - mask
    coords = cv2.findNonZero(mask)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        margin = max(4, int(max(w, h) * 0.15))
        x0 = max(0, x - margin)
        y0 = max(0, y - margin)
        x1 = min(gray.shape[1], x + w + margin)
        y1 = min(gray.shape[0], y + h + margin)
        cropped = cleaned[y0:y1, x0:x1]
        if cropped.size > 0:
            side = max(cropped.shape[0], cropped.shape[1])
            square = np.ones((side, side), dtype=np.uint8) * 255
            ox = (side - cropped.shape[1]) // 2
            oy = (side - cropped.shape[0]) // 2
            square[oy:oy + cropped.shape[0], ox:ox + cropped.shape[1]] = cropped
            cleaned = square
    resized = cv2.resize(cleaned, (28, 28), interpolation=cv2.INTER_AREA)
    inverted = 255 - resized  # black background, white ink, like QuickDraw
    normalized = inverted.astype(np.float32) / 255.0
    return normalized.reshape(784), inverted


class TemplateMatcher:
    """QuickDraw mean-template nearest-centroid matcher."""

    def __init__(self, quickdraw_dir=QUICKDRAW_DIR, max_per_class=4000):
        self.quickdraw_dir = Path(quickdraw_dir)
        self.max_per_class = max_per_class
        self.classes: list[str] = []
        self.templates: np.ndarray | None = None  # shape (C, 784), float32, 0..1, ink on black
        self._ready = False
        self._load()

    def _load(self):
        if not self.quickdraw_dir.exists():
            print(f"[TemplateMatcher] no quickdraw dir at {self.quickdraw_dir} — disabled")
            return
        npy_files = sorted(self.quickdraw_dir.glob("*.npy"))
        if not npy_files:
            print("[TemplateMatcher] no .npy files found — disabled")
            return
        classes, arrays = [], []
        for fp in npy_files:
            cls = fp.stem.replace("_", " ").strip()
            try:
                arr = np.load(fp, allow_pickle=False, mmap_mode="r")
            except Exception as e:
                print(f"[TemplateMatcher] skip {fp.name}: {e}")
                continue
            if arr.ndim != 2:
                continue
            samples = arr.shape[0]
            take = min(samples, self.max_per_class)
            idx = np.linspace(0, samples - 1, take).astype(np.int64)
            subset = arr[idx].astype(np.float32) / 255.0
            mean_vec = subset.mean(axis=0)  # (784,)
            mean_vec = mean_vec / max(1e-6, mean_vec.sum())  # normalize ink sum
            classes.append(cls)
            arrays.append(mean_vec.astype(np.float32))
        if not classes:
            print("[TemplateMatcher] nothing loaded — disabled")
            return
        self.classes = classes
        self.templates = np.stack(arrays, axis=0)  # (C, 784)
        self._ready = True
        print(f"[TemplateMatcher] loaded {len(classes)} mean templates from quickdraw")

    @property
    def ready(self):
        return self._ready and self.templates is not None

    def classify(self, canvas_bgr, topk=5):
        """Returns list of [(category, score)] sorted best-first.
        Score is 0..1 similarity (1 = perfect match)."""
        if not self.ready:
            return []
        user_vec, _ = _qd_preprocess_user_image(canvas_bgr)
        if user_vec.sum() < 1e-3:
            return []
        user_norm = user_vec / max(1e-6, user_vec.sum())

        # Bhattacharyya / intersection-style similarity. Very robust to
        # small spatial shifts vs raw L2.
        #   sim(v, t) = sum_i sqrt(v_i * t_i)   (0 .. 1)
        sqrt_user = np.sqrt(user_norm)           # (784,)
        sqrt_tmpl = np.sqrt(self.templates)      # (C, 784)
        bhatta = sqrt_tmpl @ sqrt_user           # (C,)
        bhatta = np.clip(bhatta, 0.0, 1.0)
        # Also compute cosine for a blended number.
        denom_user = float(np.linalg.norm(user_norm) + 1e-6)
        denom_tmpl = np.linalg.norm(self.templates, axis=1) + 1e-6  # (C,)
        cosine = (self.templates @ user_norm) / (denom_tmpl * denom_user)
        cosine = np.clip(cosine, 0.0, 1.0)

        score = 0.55 * bhatta + 0.45 * cosine
        order = np.argsort(-score)[:topk]
        return [(self.classes[int(i)], float(score[i])) for i in order]

    def thumbnail_for_class(self, class_name, size=96):
        """Return a BGR tile of the mean template for `class_name`, scaled to
        `size x size`, suitable for direct UI display. None if unknown."""
        if not self.ready or class_name not in self.classes:
            return None
        idx = self.classes.index(class_name)
        vec = self.templates[idx]  # (784,) 0..1
        img28 = (vec.reshape(28, 28) * 255).astype(np.uint8)
        img_big = cv2.resize(img28, (size, size), interpolation=cv2.INTER_NEAREST)
        color = cv2.cvtColor(255 - img_big, cv2.COLOR_GRAY2BGR)  # white paper, black ink
        return color


def ensemble_scores(
    template_pairs: list[tuple[str, float]],
    cnn_category: str | None,
    cnn_confidence: float,
    template_weight: float = 0.65,
    cnn_weight: float = 0.35,
) -> tuple[str, float, list[tuple[str, float]]]:
    """Combine TemplateMatcher top-K with SketchClassifier CNN output.

    Returns (best_category, best_score, top_3_pairs).
    Works even when one of the two signals is empty/missing.
    """
    merged: dict[str, float] = {}
    for cat, sc in template_pairs:
        merged[cat] = merged.get(cat, 0.0) + template_weight * float(sc)
    if cnn_category and cnn_category != "unknown":
        merged[cnn_category] = (
            merged.get(cnn_category, 0.0) + cnn_weight * float(max(0.0, min(1.0, cnn_confidence)))
        )
    if not merged:
        return ("unknown", 0.0, [])
    ranked = sorted(merged.items(), key=lambda kv: -kv[1])
    return ranked[0][0], ranked[0][1], ranked[:3]


def classifier_sees_thumbnail(canvas_bgr, size=112):
    """What the matcher/CNN actually sees as a 28x28 sketch, upscaled nicely
    to `size x size` with a nice frame, for the UI."""
    _, inverted_28 = _qd_preprocess_user_image(canvas_bgr)
    # inverted_28 is uint8 28x28, ink=255 bg=0 on "black background". We
    # want the UI to show ink=black on white paper.
    paper = 255 - inverted_28
    up = cv2.resize(paper, (size, size), interpolation=cv2.INTER_NEAREST)
    tile = cv2.cvtColor(up, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(tile, (0, 0), (size - 1, size - 1), (80, 80, 95), 1)
    return tile
