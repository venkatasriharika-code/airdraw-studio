"""Apply sketch colors to a tracked region of real footage, preserving its geometry."""
from pathlib import Path
from collections import deque
import os
import tempfile
import cv2
import numpy as np


def sketch_color_map(sketch, shape, spatial=False):
    """Map colored sketch pixels into normalized subject coordinates."""
    if sketch is None or sketch.ndim != 3 or sketch.shape[2] != 3:
        raise ValueError('A color sketch is required.')
    hsv = cv2.cvtColor(sketch, cv2.COLOR_BGR2HSV)
    colored = (hsv[..., 1] >= 70) & (hsv[..., 2] >= 60)
    points = cv2.findNonZero(colored.astype(np.uint8))
    if points is None or len(points) < 16:
        raise ValueError('Add some color to the sketch first.')
    if not spatial:
        hues = hsv[..., 0][colored].astype(np.int32)
        bins = ((hues + 7) // 15) % 12
        dominant = int(np.argmax(np.bincount(bins, minlength=12)))
        pixels = sketch[colored][bins == dominant]
        color = np.median(pixels, axis=0).astype(np.uint8).reshape(1, 1, 3)
        ab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB)[0, 0, 1:].astype(np.float32)
        return np.broadcast_to(ab, (*shape, 2)).copy(), np.ones(shape, np.float32)
    x, y, w, h = cv2.boundingRect(points)
    crop = sketch[y:y+h, x:x+w]
    valid = colored[y:y+h, x:x+w].astype(np.uint8)
    height, width = shape
    crop = cv2.resize(crop, (width, height), interpolation=cv2.INTER_NEAREST)
    valid = cv2.resize(valid, (width, height), interpolation=cv2.INTER_NEAREST)
    if not valid.any():
        raise ValueError('The sketch colors are too small to transfer.')
    # Extend colors a short distance into gaps between strokes.
    distance, labels = cv2.distanceTransformWithLabels(
        1-valid, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    palette = np.zeros((int(labels.max()) + 1, 3), np.uint8)
    palette[labels[valid > 0]] = crop[valid > 0]
    colors = palette[labels]
    alpha = np.clip(1 - distance / max(2, min(width, height) * .12), 0, 1)
    lab = cv2.cvtColor(colors, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab[..., 1:], alpha.astype(np.float32)


def initial_mask(frame, rect):
    x, y, w, h = map(int, rect)
    height, width = frame.shape[:2]
    if x < 1 or y < 1 or w < 8 or h < 8 or x+w >= width or y+h >= height:
        raise ValueError('Select the subject inside the frame, leaving a little background.')
    mask = np.zeros((height, width), np.uint8)
    bg = np.zeros((1, 65), np.float64)
    fg = np.zeros((1, 65), np.float64)
    cv2.grabCut(frame, mask, (x, y, w, h), bg, fg, 5, cv2.GC_INIT_WITH_RECT)
    mask = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.float32)
    if mask.sum() < 25:
        raise ValueError('Could not isolate the subject. Select a tighter, clearer region.')
    return mask


def fit_color_model(pixels):
    """Fit a small Lab Gaussian mixture to the initial selection."""
    if len(pixels) < 50:
        return None
    pixels = pixels[::max(1, (len(pixels)+1499)//1500)].astype(np.float32)
    model = cv2.ml.EM_create()
    model.setClustersNumber(3)
    model.setCovarianceMatrixType(cv2.ml.EM_COV_MAT_DIAGONAL)
    try:
        ok, _, _, _ = model.trainEM(pixels)
        if not ok:
            return None
        means, covs, weights = model.getMeans(), model.getCovs(), model.getWeights().ravel()
        result = []
        for mean, cov, weight in zip(means, covs, weights):
            cov = cov + np.eye(3) * 4
            sign, logdet = np.linalg.slogdet(cov)
            if sign <= 0 or weight <= 0:
                continue
            result.append((mean, np.linalg.inv(cov), np.log(weight) - .5*logdet))
        return result or None
    except (cv2.error, np.linalg.LinAlgError):
        return None


def color_likelihood(pixels, model):
    values = []
    for mean, inverse, offset in model:
        delta = pixels - mean
        values.append(offset - .5 * np.einsum('...i,ij,...j->...', delta, inverse, delta))
    return np.logaddexp.reduce(values)


class SketchMotionColor:
    def __init__(self, first, rect, sketch, mask=None, spatial=False):
        x, y, w, h = map(int, rect)
        height, width = first.shape[:2]
        if x < 1 or y < 1 or w < 8 or h < 8 or x+w >= width or y+h >= height:
            raise ValueError('Select the subject inside the frame.')
        self.mask = initial_mask(first, rect) if mask is None else (mask > 0).astype(np.float32)
        if self.mask.shape != first.shape[:2] or self.mask.sum() < 25:
            raise ValueError('The subject mask is invalid or empty.')
        self.initial_area = float(self.mask.sum())
        chroma, alpha = sketch_color_map(sketch, (h, w), spatial)
        source_lab = cv2.cvtColor(first, cv2.COLOR_BGR2LAB).astype(np.float32)
        binary = (self.mask > 0).astype(np.uint8)
        ring = (cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0) & (binary == 0)
        self.foreground_model = fit_color_model(source_lab[binary > 0])
        self.background_model = fit_color_model(source_lab[ring])
        source_ab = np.median(source_lab[..., 1:][self.mask > 0], axis=0)
        # Transfer a bounded chroma shift while retaining local color variation.
        chroma = np.clip(chroma - source_ab, -42, 42)
        self.chroma = np.zeros((*first.shape[:2], 2), np.float32)
        self.alpha = np.zeros(first.shape[:2], np.float32)
        self.chroma[y:y+h, x:x+w] = chroma
        self.alpha[y:y+h, x:x+w] = alpha
        self.alpha *= self.mask
        self.chroma *= self.alpha[..., None]
        self.gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.x, self.y = np.meshgrid(np.arange(first.shape[1], dtype=np.float32),
                                     np.arange(first.shape[0], dtype=np.float32))

    def color_gate(self, frame):
        """Suppress color spill using the initial foreground and background colors."""
        gate = np.ones(self.mask.shape, np.float32)
        if not self.foreground_model or not self.background_model:
            return gate
        points = cv2.findNonZero((self.mask > .05).astype(np.uint8))
        if points is None:
            return gate
        x, y, w, h = cv2.boundingRect(points)
        lab = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2LAB).astype(np.float32)
        odds = color_likelihood(lab, self.foreground_model) - color_likelihood(lab, self.background_model)
        probability = 1 / (1 + np.exp(-np.clip((odds + 1) * 1.5, -20, 20)))
        gate[y:y+h, x:x+w] = cv2.GaussianBlur(probability.astype(np.float32), (5, 5), 1)
        return gate

    def render(self, frame, advance=True, correction=None, correction_weight=0):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.shape != self.gray.shape:
            raise ValueError('Video frame size changed.')
        if advance:
            small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
            previous = cv2.resize(self.gray, (160, 90), interpolation=cv2.INTER_AREA)
            hist_a = cv2.calcHist([small], [0], None, [32], [0, 256])
            hist_b = cv2.calcHist([previous], [0], None, [32], [0, 256])
            if (cv2.absdiff(small, previous).mean() > 45 and
                    cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_BHATTACHARYYA) > .5):
                raise ValueError('A scene cut was detected. Use a continuous clip.')
            # Backward flow maps current pixels into the previous frame.
            flow = self.flow.calc(gray, self.gray, None)
            mx, my = self.x + flow[..., 0], self.y + flow[..., 1]
            self.mask = cv2.remap(self.mask, mx, my, cv2.INTER_LINEAR)
            self.alpha = cv2.remap(self.alpha, mx, my, cv2.INTER_LINEAR)
            self.chroma = cv2.remap(self.chroma, mx, my, cv2.INTER_LINEAR)
            if correction is not None:
                mask, alpha, chroma = correction
                t = float(np.clip(correction_weight, 0, 1))
                self.mask = (1-t)*self.mask + t*mask
                self.alpha = (1-t)*self.alpha + t*alpha
                self.chroma = (1-t)*self.chroma + t*chroma
            area = float(self.mask.sum())
            if not .45 * self.initial_area <= area <= 1.8 * self.initial_area:
                raise ValueError('Subject tracking lost its region. Try a shorter or clearer clip.')
        self.gray = gray
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        weight = np.clip(self.alpha, 0, 1) * self.color_gate(frame) * .8
        shift = self.chroma / np.maximum(self.alpha[..., None], 1e-5)
        # Keep original luminance, retaining the footage's shading and detail.
        lab[..., 1:] += shift * weight[..., None]
        return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def preview_frame(source, frame_index=0):
    if not 0 <= frame_index < 240:
        raise ValueError('Choose a frame between 0 and 239.')
    cap = cv2.VideoCapture(str(source))
    try:
        for _ in range(frame_index + 1):
            ok, frame = cap.read()
            if not ok:
                raise ValueError('The clip ended before the selected frame.')
        return fit_frame(frame)
    finally:
        cap.release()


def fit_frame(frame):
    h, w = frame.shape[:2]
    scale = min(1, 960 / max(h, w))
    if scale < 1:
        return cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))),
                          interpolation=cv2.INTER_AREA)
    return frame


def correction_maps(source, correction, sketch, spatial):
    """Track a user-corrected mask backward over a short transition window."""
    index, rect, mask = correction
    if not 1 <= index < 240:
        raise ValueError('Choose a correction frame between 1 and 239.')
    cap = cv2.VideoCapture(str(source))
    recent = deque(maxlen=9)
    try:
        for i in range(index + 1):
            ok, frame = cap.read()
            if not ok:
                raise ValueError('The clip ended before the correction frame.')
            frame = fit_frame(frame)
            recent.append((i, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
    finally:
        cap.release()
    anchor = SketchMotionColor(frame, rect, sketch, mask, spatial)
    maps = {index: (anchor.mask, anchor.alpha, anchor.chroma)}
    next_gray = recent[-1][1]
    values = maps[index]
    height, width = next_gray.shape
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    for i, gray in reversed(list(recent)[:-1]):
        if i == 0:
            break
        flow = anchor.flow.calc(gray, next_gray, None)
        mx, my = x + flow[..., 0], y + flow[..., 1]
        values = tuple(cv2.remap(v, mx, my, cv2.INTER_LINEAR) for v in values)
        maps[i] = values
        next_gray = gray
    return maps


def color_video(source, destination, rect, sketch, max_frames=240, mask=None, spatial=False,
                correction=None):
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError('Choose a different output file.')
    if destination.suffix.lower() != '.mp4' or not 1 <= max_frames <= 240:
        raise ValueError('Choose an MP4 output and at most 240 frames.')
    if source.stat().st_size > 64 * 1024 * 1024:
        raise ValueError('Use a video under 64 MB.')
    if correction is not None and correction[0] >= max_frames:
        raise ValueError('The correction frame is beyond the output length.')
    corrections = correction_maps(source, correction, sketch, spatial) if correction is not None else {}
    cap = cv2.VideoCapture(str(source))
    writer = None
    temporary = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(fps) or not 1 <= fps <= 60:
            raise ValueError('Could not read the video frame rate.')
        ok, first = cap.read()
        if not ok:
            raise ValueError('Could not read the video.')
        first = fit_frame(first)
        h, w = first.shape[:2]
        tracker = SketchMotionColor(first, rect, sketch, mask=mask, spatial=spatial)
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.mp4', delete=False) as tmp:
            temporary = Path(tmp.name)
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError('Could not open the MP4 encoder.')
        writer.write(tracker.render(first, advance=False))
        count = 1
        while count < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            values = corrections.get(count)
            weight = 0
            if values is not None:
                start = min(corrections)
                t = (count-start+1) / (correction[0]-start+1)
                weight = t*t*(3-2*t)
            writer.write(tracker.render(fit_frame(frame), correction=values, correction_weight=weight))
            count += 1
        writer.release()
        writer = None
        check = cv2.VideoCapture(str(temporary))
        decoded = 0
        try:
            while decoded < count:
                ok, _ = check.read()
                if not ok:
                    break
                decoded += 1
        finally:
            check.release()
        if decoded != count:
            raise RuntimeError('The output could not be verified. Check available disk space.')
        os.replace(temporary, destination)
        temporary = None
        return count, fps
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if temporary is not None:
            temporary.unlink(missing_ok=True)
