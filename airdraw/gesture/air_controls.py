"""Coordinates and tools for the live hand-drawing toolbar."""
import cv2
import numpy as np
AIR_BAR = .13
AIR_TOOLS = (
    ('Pen', None), ('Erase', None), ('Fill', None),
    ('Ink', '#18191d'), ('Red', '#ff5366'), ('Yellow', '#ffbe22'),
    ('Green', '#36c888'), ('Blue', '#418bff'), ('Purple', '#995aff'),
)


def toolbar_index(x, y, size, count=len(AIR_TOOLS)):
    if size <= 0 or not (0 <= x < size and 0 <= y < size * AIR_BAR):
        return None
    if count <= 0:
        return None
    return min(count-1, int(x * count / size))


def drawing_point(x, y, size):
    """Map the area below the toolbar to the full output canvas."""
    if size <= 0 or not (0 <= x < size and size*AIR_BAR <= y < size):
        return None
    return x, (y-size*AIR_BAR)/(1-AIR_BAR), size


def compose_air_frame(sketch, camera, side):
    """Overlay only sketch ink on the live view. The saved sketch stays untouched."""
    if side < 16:
        raise ValueError('Live view is too small.')
    bar = max(1, round(side * AIR_BAR))
    frame = cv2.resize(camera, (side, side), interpolation=cv2.INTER_AREA)
    ink = cv2.resize(sketch, (side, side-bar), interpolation=cv2.INTER_AREA)
    mask = np.any(ink < 246, axis=2)
    frame[bar:][mask] = ink[mask]
    return frame


def overlay_camera_ink(camera, ink):
    """Show only drawn pixels over the full camera frame."""
    if camera.shape != ink.shape:
        raise ValueError('Camera and ink must have matching dimensions.')
    mask = np.any(ink < 246, axis=2)
    frame = camera.copy()
    frame[mask] = ink[mask]
    return frame
