"""Shape-based sketch suggestions using a compact QuickDraw example index."""
from airdraw.paths import PROJECT_ROOT
from pathlib import Path
import cv2
import numpy as np

INDEX_PATH = PROJECT_ROOT / 'models/checkpoints' / 'sketch_examples.npz'


def normalize_ink(ink, extent=22):
    """Center ink on a square while preserving its aspect ratio."""
    ink = np.asarray(ink, dtype=np.uint8).copy()
    ink[ink < 24] = 0
    coords = cv2.findNonZero(ink)
    if coords is None:
        return np.zeros((28, 28), np.uint8)
    x, y, w, h = cv2.boundingRect(coords)
    extent = min(28, max(1, int(extent)))
    nw, nh = max(1, round(w*extent/max(w,h))), max(1, round(h*extent/max(w,h)))
    out = np.zeros((28, 28), np.uint8)
    a, b = (28-nw)//2, (28-nh)//2
    out[b:b+nh, a:a+nw] = cv2.resize(ink[y:y+h,x:x+w], (nw,nh), interpolation=cv2.INTER_AREA)
    return out


def feature(tile):
    v = cv2.GaussianBlur(tile.astype(np.float32)/255, (5,5), 1.0).reshape(-1)
    return v / max(1e-6, float(np.linalg.norm(v)))


def sketch_views(image):
    if image.ndim == 3:
        ink = 255 - image.min(axis=2)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
        ink = 255 - image
    tile = normalize_ink(ink)
    # Filled regions carry useful boundaries as well as silhouettes.
    binary = (ink > 24).astype(np.uint8)
    coords = cv2.findNonZero(binary)
    filled = False
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        scale = 128 / max(w, h)
        small = cv2.resize(binary[y:y+h, x:x+w],
                           (max(1, round(w*scale)), max(1, round(h*scale))),
                           interpolation=cv2.INTER_AREA)
        opened = cv2.morphologyEx(small, cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25,25)))
        # Large flat regions distinguish paint fills from thick, antialiased
        # strokes. Use nearest sampling to retain exact flat paint colors.
        crop = image[y:y+h, x:x+w]
        sample = cv2.resize(crop, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
        if sample.ndim == 2:
            sample = sample[:, :, None]
        pixels = sample[sample.min(axis=2) < 230]
        flat = (np.unique(pixels, axis=0, return_counts=True)[1].max() / len(pixels)
                if len(pixels) else 0)
        filled = flat > .30 and np.count_nonzero(opened) > .20 * max(1, np.count_nonzero(small))
    if filled:
        edges = cv2.Canny(gray, 40, 100)
        return tile, normalize_ink(edges)
    return tile, None


class SketchRetrieval:
    def __init__(self, path=INDEX_PATH):
        with np.load(path, allow_pickle=False) as data:
            self.names = data['names'].tolist()
            tiles = data['tiles']
        self.count = tiles.shape[1]
        self.vectors = np.stack([feature(t) for t in tiles.reshape(-1,28,28)])

    def classify(self, image, topk=5, views=None):
        tile, edges = views if views is not None else sketch_views(image)
        self.filled = edges is not None
        if not tile.any():
            return []
        def scores(t):
            q = feature(t)
            similarities = np.einsum('ij,j->i', self.vectors, q, optimize=False).reshape(len(self.names),self.count)
            return np.sort(similarities, axis=1)[:,-3:].mean(axis=1)
        s = scores(tile)
        if edges is not None and edges.any():
            s = .35*s + .65*scores(edges)
        order = np.argsort(-s)[:topk]
        return [(self.names[i], float(s[i])) for i in order]
