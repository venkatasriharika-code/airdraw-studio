"""Conservatively align reference colors and adjacent frames in silent AI clips."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def _color_hist(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [30, 16], [0, 180, 0, 256])
    return cv2.normalize(hist, hist, alpha=1, norm_type=cv2.NORM_L1)


def stabilize_frames(frames, reference, color_strength=.65, temporal_strength=.2):
    """Apply bounded global chroma correction when it improves palette similarity.

    Geometry and motion remain unchanged. This cannot repair malformed anatomy.
    """
    if reference is None or reference.ndim != 3:
        raise ValueError('A BGR reference image is required.')
    if not 0 <= color_strength <= 1 or not 0 <= temporal_strength <= 1:
        raise ValueError('Strengths must be between 0 and 1.')
    ref_lab = cv2.cvtColor(reference, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_mean = ref_lab[..., 1:].mean(axis=(0, 1))
    ref_std = ref_lab[..., 1:].std(axis=(0, 1))
    ref_hist = _color_hist(reference)
    previous_shift = None
    for frame in frames:
        if color_strength == 0:
            yield frame.copy()
            continue
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        chroma = lab[..., 1:]
        mean = chroma.mean(axis=(0, 1))
        std = chroma.std(axis=(0, 1))
        gain = np.clip(ref_std / np.maximum(std, 1), .92, 1.08)
        shift = np.clip(ref_mean - mean, -8, 8)
        if previous_shift is not None:
            shift = (1-temporal_strength)*shift + temporal_strength*previous_shift
        previous_shift = shift
        correction = np.clip((chroma-mean)*(gain-1) + shift, -10, 10)
        lab[..., 1:] = chroma + color_strength*correction
        candidate = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
        original_distance = cv2.compareHist(ref_hist, _color_hist(frame), cv2.HISTCMP_BHATTACHARYYA)
        candidate_distance = cv2.compareHist(ref_hist, _color_hist(candidate), cv2.HISTCMP_BHATTACHARYYA)
        yield candidate if candidate_distance + .002 < original_distance else frame.copy()


def stabilize_temporal_colors(frames, strength=.55):
    """Reduce local chroma flicker using motion-aligned, reliable prior pixels.

    Luminance and geometry come from the current frame. Unreliable matches,
    occlusions and scene cuts use the current colors unchanged.
    """
    if not 0 <= strength <= 1:
        raise ValueError('Strength must be between 0 and 1.')
    previous_gray = previous_lab = previous_shape = None
    flow_engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    for frame in frames:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError('Expected BGR color frames.')
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        scale = min(1., 320 / max(h, w))
        size = (max(8, round(w*scale)), max(8, round(h*scale)))
        small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        result = frame.copy()
        if previous_shape is not None and previous_shape != frame.shape:
            raise ValueError('Video frame size changed.')
        if previous_gray is not None and strength > 0:
            # Backward flow maps current coordinates to the previous frame.
            backward = flow_engine.calc(small, previous_gray, None)
            forward = flow_engine.calc(previous_gray, small, None)
            sx, sy = np.meshgrid(np.arange(size[0], dtype=np.float32),
                                 np.arange(size[1], dtype=np.float32))
            bx, by = sx + backward[..., 0], sy + backward[..., 1]
            reverse = cv2.remap(forward, bx, by, cv2.INTER_LINEAR)
            error = np.linalg.norm(backward + reverse, axis=2)
            prior_gray = cv2.remap(previous_gray, bx, by, cv2.INTER_LINEAR)
            difference = cv2.absdiff(small, prior_gray).astype(np.float32)
            valid = ((bx >= 0) & (by >= 0) & (bx < size[0]-1) & (by < size[1]-1))
            confidence = valid * np.clip(1-error/2, 0, 1) * np.clip(1-difference/24, 0, 1)
            # Reject cuts or large appearance changes globally.
            if cv2.absdiff(small, previous_gray).mean() < 35:
                flow = cv2.resize(backward, (w, h), interpolation=cv2.INTER_LINEAR)
                flow[..., 0] *= w/size[0]
                flow[..., 1] *= h/size[1]
                x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
                warped = cv2.remap(previous_lab[..., 1:], x+flow[..., 0], y+flow[..., 1], cv2.INTER_LINEAR)
                weight = cv2.resize(confidence.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                delta = np.clip(warped-lab[..., 1:], -8, 8)
                lab[..., 1:] += strength * weight[..., None] * delta
                result = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
        previous_gray, previous_lab, previous_shape = small, lab, frame.shape
        yield result


def stabilize_video(source, destination):
    """Write and verify a new silent MP4, with a 600-frame processing limit."""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve() or destination.exists():
        raise ValueError('Choose a new output path.')
    cap = cv2.VideoCapture(str(source))
    writer = None
    count = 0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 1 <= fps <= 60:
            raise ValueError('Could not read the video or its frame rate.')
        if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 600:
            raise ValueError('Color stabilization supports at most 600 frames.')
        def frames():
            for _ in range(601):
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame
        for frame in stabilize_temporal_colors(frames()):
            if count >= 600:
                raise ValueError('Color stabilization supports at most 600 frames.')
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                if not writer.isOpened():
                    raise RuntimeError('Could not open the output encoder.')
            writer.write(frame)
            count += 1
        if writer is None or count < 2:
            raise ValueError('The video needs at least two readable frames.')
        writer.release()
        writer = None
        check = cv2.VideoCapture(str(destination))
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
            raise RuntimeError('The stabilized video could not be verified. Check disk space.')
        return count
    except Exception:
        if writer is not None:
            writer.release()
            writer = None
        destination.unlink(missing_ok=True)
        raise
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.resolve() == args.video.resolve() or args.output.exists():
        parser.error('Choose a new output path.')
    reference = cv2.imread(str(args.reference))
    if reference is None:
        parser.error('Could not read the reference image.')
    cap = cv2.VideoCapture(str(args.video))
    writer = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 600:
            parser.error('Choose a clip of at most 600 frames.')
        if not cap.isOpened() or not 1 <= fps <= 60:
            parser.error('Could not read the video or its frame rate.')
        def source():
            for _ in range(600):
                ok, frame = cap.read()
                if not ok: break
                yield frame
        for frame in stabilize_frames(source(), reference):
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                if not writer.isOpened(): raise RuntimeError('Could not open the output encoder.')
            writer.write(frame)
        if writer is None: raise ValueError('No readable frames.')
    finally:
        cap.release()
        if writer is not None: writer.release()
    print('Saved silent, color-stabilized video:', args.output)


if __name__ == '__main__':
    main()
