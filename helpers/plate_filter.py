"""Conservative source-grid estimates. Only motion guides use display-sized codes."""

import cv2 as cv
import numpy as np


def guide(rgb, domain):
    # DIS requires a byte guide. Use a fixed, monotonic signed curve with
    # soft tails. There is no white boundary at 1 or hard ceiling in the
    # highlights. The actual warp samples the original float RGB directly.
    gray = cv.GaussianBlur(rgb[..., :3].mean(axis=2), (5, 5), 1.1)
    scale, mid, width = (.055, .18, 2.) if domain == "linear" else (.25, .42, 1.25)
    log_gray = np.arcsinh(gray / scale)
    angle = np.arctan((log_gray - np.float32(np.arcsinh(mid / scale))) / width)
    return np.rint(127.5 + (255 / np.pi) * angle).astype(np.uint8)


def thumbnail(rgb, domain):
    small = cv.resize(rgb[..., :3], (48, 32), interpolation=cv.INTER_AREA)
    return np.arcsinh(small / .055) / 5 if domain == "linear" else small


def discontinuity(a, b):
    # A safety stop for gross changes, including flashes. Editorial cuts must
    # still be declared. Compare shot content as well as mean exposure.
    diff = np.abs(a - b)
    return np.median(diff) > .16 and np.mean(diff > .10) > .65


def opaque(image):
    if image.shape[2] == 3:
        return np.ones(image.shape[:2], np.uint8)
    return np.ascontiguousarray(image[..., 3] == 1, dtype=np.uint8)


def protected(image):
    # Leave fractional coverage, emission at zero alpha and a filter margin
    # untouched. Never guess a straight/premult convention at a matte edge.
    return cv.erode(opaque(image), np.ones((9, 9), np.uint8)) == 0


def _sample_blocks(img, patch):
    if patch:
        x, y, w, h = patch
        img = img[y:y+h, x:x+w]
    side = 16
    h, w = (s // side for s in img.shape[:2])
    if not h or not w:
        raise ValueError("Noise profiling needs at least 16x16, or supply sigma")
    blocks = img[:h*side, :w*side].reshape(h, side, w, side, -1).swapaxes(1, 2)
    # Bound profiling work even on an 8K or larger scan.
    stride = max(1, int(np.ceil(np.sqrt(h * w / 1536))))
    blocks = blocks[::stride, ::stride].reshape(-1, side, side, img.shape[-1])
    if img.shape[2] == 4:
        blocks = blocks[(blocks[..., 3] == 1).all(axis=(1, 2))]
    if not len(blocks):
        return None
    rgb = blocks[..., :3]
    if patch is None:
        # A directional gradient field is evidence of structure. In particular,
        # repeated fine stripes can dominate an entire brightness bin.
        gray = rgb.mean(axis=-1)
        dx = gray[:, 1:-1, 2:] - gray[:, 1:-1, :-2]
        dy = gray[:, 2:, 1:-1] - gray[:, :-2, 1:-1]
        xx = (dx * dx).sum(axis=(1, 2))
        yy = (dy * dy).sum(axis=(1, 2))
        xy = (dx * dy).sum(axis=(1, 2))
        keep = np.hypot(xx-yy, 2*xy) <= .30 * (xx + yy)
        # Central differences can be zero at Nyquist. A spike carrying a
        # substantial fraction of AC energy suggests screens or halftones.
        power = np.abs(np.fft.fft2(rgb, axes=(1, 2)))**2
        power[:, 0, 0] = 0
        keep &= (power.max((1, 2)) <= .18 * power.sum((1, 2))).all(axis=1)
        rgb = rgb[keep]
        if not len(rgb):
            return None
    # The mixed derivative rejects affine shading. Spacing four is less
    # sensitive to the positive short-range correlation of scanned grain.
    estimates = []
    for d in (1, 4):
        dx = rgb[:, :, d:] - rgb[:, :, :-d]
        hp = dx[:, d:] - dx[:, :-d]
        estimates.append(np.median(np.abs(hp), axis=(1, 2)) / (2 * .67448975))
    return np.median(rgb, axis=(1, 2)), np.maximum(*estimates)


def profile(images, patch=None, sigma=None):
    """Fixed per-shot robust RGB sigma curves in the source encoding."""
    if sigma is not None:
        return dict(mode="manual", sigma=[sigma] * 3)
    samples = [v for im in images if (v := _sample_blocks(im, patch)) is not None]
    if not samples:
        raise ValueError("No suitable profiling blocks. Choose a flat opaque patch or supply sigma")
    levels, noise = (np.concatenate(v) for v in zip(*samples))
    if patch or len(levels) < 32:
        return dict(mode="patch" if patch else "global", blocks=len(levels),
                    sigma=np.median(noise, axis=0).tolist())
    curves = []
    for c in range(3):
        # Prefer smoother samples within each exposure band. Merge duplicate
        # levels before interpolating, including true zero-noise black.
        points = {}
        for indices in np.array_split(np.argsort(levels[:, c]), min(10, len(levels) // 16)):
            x = float(np.median(levels[indices, c]))
            y = float(np.percentile(noise[indices, c], 35))
            points[x] = min(points.get(x, y), y)
        curves.append(list(points.items()))
    return dict(mode="auto", blocks=len(levels), curves=curves)


def noise_map(rgb, model):
    if "sigma" in model:
        return np.array(model["sigma"], np.float32).reshape(1, 1, 3)
    levels = cv.GaussianBlur(rgb, (9, 9), 2.)
    for c, curve in enumerate(model["curves"]):
        levels[..., c] = np.interp(levels[..., c], *zip(*curve))
    return levels


def _coherence(rgb):
    # Structure-tensor anisotropy in a 13px neighborhood. Use original
    # source samples, not the quantized guidance image.
    gray = rgb.mean(axis=2)
    dx = cv.Sobel(gray, -1, 1, 0)
    dy = cv.Sobel(gray, -1, 0, 1)

    def smooth(a):
        return cv.GaussianBlur(a, (13, 13), 3.)

    return np.hypot(smooth(dx*dx - dy*dy), 2*smooth(dx*dy)) / np.maximum(
        smooth(dx*dx + dy*dy), 1e-20)


def _repetition(rgb):
    """High contrast reversals at short lags suggest weave, screens or lettering."""
    gray = rgb.mean(axis=2)
    high = gray - cv.GaussianBlur(gray, (7, 7), 1.25)
    padded = cv.copyMakeBorder(high, 2, 2, 2, 2, cv.BORDER_REFLECT_101)
    h, w = gray.shape
    risk = np.zeros_like(gray)
    for dx, dy in ((1, 0), (0, 1), (2, 0), (0, 2)):
        shifted = padded[2+dy:2+dy+h, 2+dx:2+dx+w]
        cross = cv.GaussianBlur(high * shifted, (13, 13), 3.)
        power = cv.GaussianBlur(high**2 + shifted**2, (13, 13), 3.)
        np.maximum(risk, -2 * cross / np.maximum(power, 1e-20), out=risk)
    return np.clip((risk - .4) / .32, 0, 1)


def flat_confidence(rgb, noise):
    # A still correspondence can be more reliable than unconstrained flow
    # over blank walls. Require low detail and low contrast on both sides.
    z = (rgb - cv.GaussianBlur(rgb, (9, 9), 2)) / np.maximum(noise, 1e-12)
    cost = cv.boxFilter(np.minimum(np.abs(z), 6)**2, -1, (9, 9))
    return np.clip((1.85 - cost.max(axis=2)) / .6, 0, 1)


def warp(center, other, a, b, noise, flat=None):
    """Map original FP32 values to the center with cycle and agreement gates."""
    h, w = a.shape
    if min(h, w) >= 48:
        dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
        fw, bw = dis.calc(a, b, None), dis.calc(b, a, None)
    else:
        def flow(x, y):
            return cv.calcOpticalFlowFarneback(x, y, None, .5, 3, 13, 3, 5, 1.1, 0)
        fw, bw = flow(a, b), flow(b, a)
    if not np.isfinite(fw).all() or not np.isfinite(bw).all():
        raise ValueError("Non-finite optical flow")
    xy = fw.copy()
    xy[..., 0] += np.arange(w, dtype=np.float32)
    xy[..., 1] += np.arange(h, dtype=np.float32)[:, None]
    cycle = fw + cv.remap(bw, xy, None, cv.INTER_LINEAR)
    valid = cv.remap(opaque(other).astype(np.float32), xy, None, cv.INTER_LINEAR) == 1
    del fw, bw
    weight = np.clip((1.3 - np.linalg.norm(cycle, axis=2)) / .9, 0, 1)
    weight[~valid] = 0
    delta = cv.remap(other[..., :3], xy, None, cv.INTER_LINEAR) - center[..., :3]
    if flat is not None:
        stationary = flat * flat_confidence(other[..., :3], noise) * opaque(other)
        use = stationary > weight
        delta[use] = other[use, :3] - center[use, :3]
        weight = np.maximum(weight, stationary)
    # Reject individual color outliers as well as systematic patch changes.
    # A soft edge with low contrast can pass a point test and still ghost.
    z = delta / np.maximum(noise, 1e-12)
    bias = np.abs(cv.GaussianBlur(z, (5, 5), 1.1)).max(axis=2)
    weight *= np.clip((1.65 - bias) / .95, 0, 1)
    weight *= np.clip((5.5 - np.abs(z).max(axis=2)) / 2, 0, 1)
    return delta, weight


def candidates(center, neighbors, model, domain):
    """Yield corrections relative to the original. Never feed an output back."""
    rgb = center[..., :3]
    noise = noise_map(rgb, model)
    total = np.zeros_like(rgb)
    support = np.zeros(rgb.shape[:2], np.float32)
    a = guide(rgb, domain)
    flat = flat_confidence(rgb, noise)
    used = 0
    for other in neighbors:
        if np.array_equal(other, center):
            continue
        diff, weight = warp(center, other, a, guide(other, domain), noise, flat)
        total += weight[..., None] * diff
        support += weight
        used += 1
        del diff, weight
    temporal = total / (1 + support[..., None])
    # Two local Wiener shrinkage scales. Share the most conservative detail
    # gate across RGB so a saturated edge isn't displaced in one component.
    base = rgb + temporal
    sigma = noise / np.sqrt(1 + support[..., None])
    corrections = [temporal]
    for size, sd in ((3, .85), (7, 1.65)):
        diff = cv.GaussianBlur(base, (size, size), sd) - base
        z = np.minimum(np.abs(diff) / np.maximum(sigma, 1e-12), 64)
        power = cv.GaussianBlur(z * z, (5, 5), 1.1).max(axis=2)
        gate = np.minimum(1., .76 / np.maximum(power, .01)) ** 2
        gate *= np.clip((4.25 - z.max(axis=2)) / 1.5, 0, 1)
        corrections.append(temporal + diff * gate[..., None])
    return corrections, support, noise, used


def _edge_filter(rgb, noise):
    """Match small patches along contours instead of averaging across them."""
    h, w = rgb.shape[:2]
    # Accumulate pairs in both directions. No wrap at the picture boundary.
    total = np.zeros_like(rgb)
    count = np.ones((h, w), np.float32)
    for dx, dy in ((1, 0), (0, 1), (2, 0), (0, 2), (1, 1), (-1, 1)):
        sx = max(0, -dx)
        tx = max(0, dx)
        left = np.s_[:h-dy, sx:w-tx]
        right = np.s_[dy:, tx:w-sx]
        diff = rgb[right] - rgb[left]
        scale = noise if noise.shape[0] == 1 else np.minimum(noise[left], noise[right])
        z = np.minimum(np.abs(diff) / np.maximum(scale, 1e-12), 10)
        cost = cv.boxFilter((z*z).mean(axis=2), -1, (5, 5))
        weight = np.clip((3.45-cost) / 1.45, 0, 1) * np.clip((5-z.max(axis=2))/2, 0, 1)
        diff *= weight[..., None]
        total[left] += diff
        total[right] -= diff
        count[left] += weight
        count[right] += weight
    return total / count[..., None]


def estimate(center, neighbors, model, domain, strength, net=None):
    corrections, support, noise, count = candidates(center, neighbors, model, domain)
    if net is None:
        dt, small, large = corrections
        delta = .28 * dt + .53 * small + .19 * large
    else:
        delta = net.predict(corrections, support, noise)
    rgb = center[..., :3]
    # Attenuate corrections over coherent hair, edges and fabric. Apply this
    # after the learned mix as well. A small motion error can erase real lines.
    del corrections
    detail = np.clip((_coherence(rgb) - .26) / .30, 0, 1)[..., None]
    delta = (1 - detail) * delta + detail * (.60 * _edge_filter(rgb, noise))
    delta *= (1 - .90 * _repetition(rgb))[..., None]
    delta = np.clip(delta, -3 * noise, 3 * noise) * strength
    delta[protected(center)] = 0
    clean = rgb + delta
    stats = dict(neighbors=count, mean_support=float(support.mean()),
                 weak_support_fraction=float((support < .25).mean()))
    return clean, stats
