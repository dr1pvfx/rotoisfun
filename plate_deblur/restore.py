"""Bound model memory independently of plate size and sequence length."""

from itertools import chain, pairwise

import numpy as np

from . import assets


def load(root, mode, device, seed):
    for name in assets.MODES[mode]:
        if not name.endswith(".py"):
            assets.verify(root / name, name)
    if mode == "video":
        from .video import load as video

        return video(root, device, seed)

    from .laformer import load as laformer

    stages = ("motion", "defocus") if mode == "both" else (mode,)
    models = [laformer(root / assets.ARCH, root / assets.WEIGHTS[stage], device) for stage in stages]

    def predict(images, first):
        (image,) = images
        for model in models:
            image = model(image)
        return image[None]

    return predict


def spans(length, size, overlap):
    """Cover an axis with overlapping patches and a full-size final patch."""
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Invalid tile or overlap")
    step = size - overlap
    last_start = max(0, length - size)
    for start in chain(range(0, last_start, step), [last_start]):
        end = min(length, start + size)
        weight = np.ones(end - start, np.float32)
        if start:
            left = ((start - 1) // step) * step + size - start
            weight[:left] *= ramp(left)
        if start < last_start:
            right = end - min(last_start, start + step)
            if right:
                weight[-right:] *= ramp(right)[::-1]
        yield slice(start, end), weight


def ramp(length):
    return np.sin(np.arange(1, length + 1, dtype=np.float32) * (np.pi / (2 * (length + 1)))) ** 2


def tiled(predict, images, first, tile, overlap):
    _, h, w, _ = images.shape
    result = np.zeros_like(images)
    mass = np.zeros((h, w), np.float32)
    for y, wy in spans(h, tile, overlap):
        for x, wx in spans(w, tile, overlap):
            patch = images[:, y, x]
            restored = predict(patch, first)
            if restored.shape != patch.shape or not np.isfinite(restored).all():
                raise ValueError("Model changed geometry or produced non-finite RGB")
            weight = wy[:, None] * wx
            result[:, y, x] += restored * weight[:, :, None]
            mass[y, x] += weight
    result /= mass[:, :, None]
    return np.clip(result, 0, 1, out=result)


def sequence(read, predict, first, last, tile, overlap, window):
    """Read each frame once. Finalize only after the last contributing window."""
    frames, sums, mass = {}, {}, {}
    windows = spans(last - first + 1, window, window // 3)
    for (span, weights), following in pairwise(chain(windows, [None])):
        start, stop = first + span.start, first + span.stop
        for n in range(start, stop):
            if n not in frames:
                frames[n] = read(n)
        images = np.stack([frames[n] for n in range(start, stop)])
        out = tiled(predict, images, start, tile, overlap)
        del images
        for n, value, weight in zip(range(start, stop), out, weights):
            if n in sums:
                sums[n] += value * weight
                mass[n] += weight
            else:
                sums[n] = value * weight
                mass[n] = weight
        del out, value
        flush = first + following[0].start if following else stop
        for n in range(start, flush):
            restored = sums.pop(n)
            restored /= mass.pop(n)
            yield n, frames.pop(n), restored


def stabilize(frames):
    """Average adjacent corrections only where the source motion is reliable."""
    import cv2

    def gray(rgb):
        return np.rint(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) * 255).astype(np.uint8)

    def transfer(src, neighbor, forward, backward):
        h, w = forward.shape[:2]
        grid = forward.copy()
        grid[:, :, 0] += np.arange(w, dtype=np.float32)
        grid[:, :, 1] += np.arange(h, dtype=np.float32)[:, None]

        def warp(field):
            return cv2.remap(field, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        consistent = np.sum((forward + warp(backward)) ** 2, axis=2) < 1
        inside = (
            (grid[:, :, 0] >= 0) & (grid[:, :, 0] <= w - 1) & (grid[:, :, 1] >= 0) & (grid[:, :, 1] <= h - 1)
        )
        error = np.max(np.abs(src[1] - warp(neighbor[1])), axis=2)
        weight = (inside & consistent) * np.clip(1 - error / 0.06, 0, 1)
        return warp(neighbor[2] - neighbor[1]) * weight[:, :, None], weight

    def finish(frame, correction, total):
        number, base, _ = frame
        return number, base, np.clip(base + correction / total[:, :, None], 0, 1)

    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    frames = iter(frames)
    prev = next(frames)
    h, w = prev[1].shape[:2]
    if min(h, w) < 32 or max(h, w) >= 32767:
        raise ValueError("Stabilization needs image axes between 32 and 32766 pixels")
    prev_gray = gray(prev[1])
    correction = prev[2] - prev[1]
    total = np.ones((h, w), np.float32)
    for curr in frames:
        curr_gray = gray(curr[1])
        fwd = flow.calc(prev_gray, curr_gray, None)
        back = flow.calc(curr_gray, prev_gray, None)
        extra, confidence = transfer(prev, curr, fwd, back)
        yield finish(prev, correction + extra, total + confidence)
        extra, confidence = transfer(curr, prev, back, fwd)
        correction = curr[2] - curr[1] + extra
        total = 1 + confidence
        prev, prev_gray = curr, curr_gray
    yield finish(prev, correction, total)
