"""Free AI image generation. Text guidance and sketch guidance are separate modes."""
import cv2
import numpy as np
from airdraw.generation.free_ai_client import FreeAIClient, _strong_negatives


def color_layout_hint(sketch):
    """Describe coarse color positions without transmitting the drawing."""
    hsv = cv2.cvtColor(sketch, cv2.COLOR_BGR2HSV)
    hue, sat, value = cv2.split(hsv)
    colored = (sat >= 70) & (value >= 60)
    if not colored.any():
        return ''
    points = cv2.findNonZero((sketch.min(axis=2) < 245).astype(np.uint8))
    if points is None:
        return ''
    x, y, w, h = cv2.boundingRect(points)
    minimum = max(16, int(colored.sum() * .03))
    bins = (("red", (hue < 8) | (hue >= 170)), ("orange", (hue >= 8) & (hue < 18)),
            ("yellow", (hue >= 18) & (hue < 35)), ("green", (hue >= 35) & (hue < 85)),
            ("cyan", (hue >= 85) & (hue < 100)), ("blue", (hue >= 100) & (hue < 130)),
            ("purple", (hue >= 130) & (hue < 160)), ("pink", (hue >= 160) & (hue < 170)))
    regions = []
    for name, mask in bins:
        moments = cv2.moments((mask & colored).astype(np.uint8), binaryImage=True)
        count = moments['m00']
        if count < minimum:
            continue
        cx = (moments['m10']/count-x)/max(1,w)
        cy = (moments['m01']/count-y)/max(1,h)
        horizontal = 'left' if cx < 1/3 else 'right' if cx > 2/3 else 'center'
        vertical = 'upper' if cy < 1/3 else 'lower' if cy > 2/3 else 'middle'
        regions.append((count, f'{name} in the {vertical} {horizontal}'))
    if len(regions) < 2:
        return ''
    return ' Color placement: ' + ', '.join(text for _, text in sorted(regions, reverse=True)[:4]) + '.'


def prepare_sketch_reference(sketch):
    """Center the complete drawing on a square white canvas for image conditioning."""
    if sketch is None or sketch.ndim != 3 or sketch.shape[2] != 3 or not sketch.size:
        raise ValueError('A color sketch is required.')
    mask = (sketch.min(axis=2) < 245).astype(np.uint8)
    points = cv2.findNonZero(mask)
    if points is None:
        raise ValueError('Draw something first.')
    x, y, w, h = cv2.boundingRect(points)
    crop = sketch[y:y+h, x:x+w]
    side = max(w, h)
    border = max(8, round(side * .12))
    left = (side - w) // 2 + border
    top = (side - h) // 2 + border
    return cv2.copyMakeBorder(crop, top, side + 2*border - h - top,
                              left, side + 2*border - w - left,
                              cv2.BORDER_CONSTANT, value=(255, 255, 255))


def create_scene(sketch, prompt):
    """Sketch-conditioned generation on the free community queue."""
    if not prompt.strip():
        raise ValueError('Describe the scene first.')
    if sketch is None or sketch.ndim != 3:
        raise ValueError('A color sketch is required.')
    client = FreeAIClient()
    palette = client._palette_names(sketch)
    hint = f" Preserve the original {', '.join(palette)} colors in matching regions." if palette else ''
    reference = prepare_sketch_reference(sketch)
    image = client._horde_img2img(client._encode(reference, 512), prompt + hint +
                                ' Preserve the reference outline, placement and proportions.',
                                _strong_negatives(prompt), timeout=180, strength=.42)
    if image is None:
        raise RuntimeError('Free sketch-guided queue timed out or is unavailable. Try AI image for text guidance.')
    return image, 'AI Horde anonymous'


def create_text_scene(sketch, prompt):
    """Free text-guided generation through the anonymous AI Horde queue."""
    if not prompt.strip() or sketch is None or sketch.ndim != 3:
        raise ValueError('A color sketch and description are required.')
    client = FreeAIClient()
    palette = client._palette_names(sketch)
    hint = f" Use these colors: {', '.join(palette)}." if palette else ''
    description = (prompt.strip() + hint + color_layout_hint(sketch))[:500]
    return _free_text_fallback(description)


def _free_text_fallback(description):
    # Only the text description is sent. No sketch or credentials are uploaded.
    image = FreeAIClient()._horde_img2img(None, description, _strong_negatives(description), timeout=90)
    if image is None:
        raise RuntimeError('Free image queue unavailable or busy. Use Colab → Export drawing job.')
    return image, 'AI Horde anonymous'
