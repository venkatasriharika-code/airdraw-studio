"""Conservative, explicitly requested correction of isolated ink shapes."""
import cv2
import numpy as np


def correct_shapes(image):
    out = image.copy()
    ink = (image.min(axis=2) < 220).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    count = 0
    for label in range(1, n):
        x, y, w, h, area = stats[label]
        if area < 60 or w < 12 or h < 3:
            continue
        component = (labels == label).astype(np.uint8)
        contours, hierarchy = cv2.findContours(component, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not contours or hierarchy is None:
            continue
        contour = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(contour, True)
        enclosed = cv2.contourArea(contour)
        if perimeter < 30:
            continue
        poly = cv2.approxPolyDP(contour, .035 * perimeter, True)
        holes = sum(1 for entry in hierarchy[0] if entry[3] >= 0)
        rect = cv2.minAreaRect(contour)
        rw, rh = rect[1]
        color = tuple(int(v) for v in np.median(image[component > 0], axis=0))
        thickness = max(2, min(12, round(area / max(1, perimeter) * 2)))
        mask = cv2.dilate(component, np.ones((3, 3), np.uint8))
        drawing = np.zeros_like(ink)
        if holes and enclosed > 100:
            if len(poly) == 4 and rw * rh > 0 and enclosed / (rw * rh) > .78:
                corners = np.rint(cv2.boxPoints(rect)).astype(np.int32)
                cv2.polylines(drawing, [corners], True, 255, thickness, cv2.LINE_AA)
            elif len(poly) >= 6 and len(contour) >= 5 and min(rw, rh) > 8:
                ellipse = cv2.fitEllipse(contour)
                ellipse_area = np.pi * ellipse[1][0] * ellipse[1][1] / 4
                if ellipse_area <= 0 or not .82 < enclosed / ellipse_area < 1.18:
                    continue
                cv2.ellipse(drawing, ellipse, 255, thickness, cv2.LINE_AA)
            else:
                continue
        else:
            if len(poly) != 2 or max(rw, rh) < 5 * max(1, min(rw, rh)):
                continue
            cv2.line(drawing, tuple(poly[0, 0]), tuple(poly[1, 0]), 255, thickness, cv2.LINE_AA)
        out[mask > 0] = 255
        alpha = drawing.astype(np.float32)[:, :, None] / 255
        out = np.rint(out * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
        count += 1
    return out, count
