"""Layer-constrained dense flow. All internal displacements are current -> target,
in analysis pixels, top left origin. Only the EXR encoder changes convention.
"""

from dataclasses import dataclass, field

import cv2 as cv
import numpy as np


@dataclass
class Frame:
    gray: np.ndarray
    labels: np.ndarray
    z: np.ndarray | None = None
    anchors: dict = field(default_factory=dict)


def grid(shape):
    y, x = np.indices(shape, dtype=np.float32)
    return np.dstack((x, y))


def sample(field, coords, mode=cv.INTER_LINEAR):
    return cv.remap(field, coords, None, mode, borderMode=cv.BORDER_REPLICATE)


def inside(coords, shape):
    h, w = shape
    x, y = coords[..., 0], coords[..., 1]
    return (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1)


def depth_weight(a, b):
    # Unknown Z (zero) carries no evidence either way.
    error = np.abs(a - b) / np.maximum(np.maximum(a, b), 1e-6)
    return np.where((a > 0) & (b > 0), np.clip(1.5 - 5 * error, 0, 1), 1)


def _depth_bands(a, b):
    """Split only at substantial empty gaps shared by the two depth histograms."""
    if a.z is None:
        return a.labels, b.labels
    zs = np.concatenate([f.z[::3, ::3].ravel() for f in (a, b)])
    zs = np.sort(zs[zs > 0])
    if len(zs) < 64:
        return a.labels, b.labels
    gaps = np.flatnonzero(zs[1:] > 1.35 * zs[:-1])
    gaps = gaps[(gaps > 16) & (gaps < len(zs) - 17)]
    if not len(gaps) or len(gaps) > 5:
        return a.labels, b.labels
    limits = (zs[gaps] + zs[gaps + 1]) / 2
    return tuple(f.labels.astype(np.int32) * 8 + np.searchsorted(limits, f.z).astype(np.int32)
                 for f in (a, b))


def _centroid(mask):
    m = cv.moments(mask, binaryImage=True)
    return np.float32([m["m10"], m["m01"]]) / m["m00"]


def _fit(a, b, region, target, guess):
    """Forward/backward checked, interior-only tracks for a robust affine prior."""
    interior = cv.erode(region, np.ones((9, 9), np.uint8))
    p = cv.goodFeaturesToTrack(a, 600, 0.008, 5, mask=interior, blockSize=5)
    if p is None or len(p) < 6:
        return None
    opts = dict(winSize=(15, 15), maxLevel=3, flags=cv.OPTFLOW_USE_INITIAL_FLOW,
                criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 30, 0.01))
    q, ok, _ = cv.calcOpticalFlowPyrLK(a, b, p, p + guess, **opts)
    rev, back, _ = cv.calcOpticalFlowPyrLK(b, a, q, p.copy(), **opts)
    keep = (ok & back).ravel().astype(bool) & (np.linalg.norm(rev - p, axis=2).ravel() < 0.7)
    keep &= inside(q[:, 0], b.shape) & (sample(target, q, cv.INTER_NEAREST).ravel() != 0)
    if keep.sum() < 6:
        return None
    p, q = p[keep, 0], q[keep, 0]
    affine, inliers = cv.estimateAffine2D(p, q, ransacReprojThreshold=0.8, refineIters=10)
    if affine is None or not np.isfinite(affine).all() or inliers.sum() < max(6, len(p) * 0.45):
        return None
    if not 0.35 < np.linalg.det(affine[:, :2]) < 3 or np.max(np.abs(affine[:, :2])) > 2:
        return None
    # Collinear tracks cannot constrain the orthogonal direction.
    selected = p[inliers.ravel() > 0]
    if np.linalg.eigvalsh(np.cov(selected.T))[0] < 4:
        return None
    return affine.astype(np.float32), float(inliers.mean() * min(len(selected) / 18, 1))


def _shape_motion(a, b, owner, region, target, xy):
    """Try a projective surface only if ordered spline anchors also predict the matte."""
    if owner not in a.anchors or owner not in b.anchors:
        return None
    (source_id, p), (target_id, q) = a.anchors[owner], b.anchors[owner]
    if source_id != target_id or len(p) < 4 or len(p) != len(q):
        return None
    matrix, mask = cv.findHomography(p, q, cv.RANSAC, 0.6)
    if matrix is None or mask.mean() < 0.90 or not np.isfinite(matrix).all():
        return None
    # Reject reflections, singular fits and horizons intersecting the region.
    denom = p @ matrix[2, :2] + matrix[2, 2]
    if np.min(np.abs(denom)) < 1e-5 or np.any(np.linalg.det(matrix) * denom <= 0):
        return None
    warped = cv.warpPerspective(region, matrix, region.shape[::-1], flags=cv.INTER_NEAREST)
    overlap = 2 * np.count_nonzero(warped & target) / max(1, int(warped.sum() + target.sum()))
    if overlap < 0.92:
        return None
    predicted = cv.perspectiveTransform(xy, matrix) - xy
    if not np.isfinite(predicted).all() or np.max(np.abs(predicted[region > 0])) > max(region.shape):
        return None
    return predicted, float(overlap * mask.mean())


def _prior(a, b, groups, other, xy):
    flow = np.zeros_like(xy)
    support = np.zeros_like(a.gray, np.float32)
    # A phase estimate covers coherent camera motion beyond the DIS search radius.
    shift, strength = cv.phaseCorrelate(a.gray.astype(np.float32), b.gray.astype(np.float32))
    camera = np.float32(shift) if strength > 0.15 else np.zeros(2, np.float32)
    for label in np.unique(groups):
        region = (groups == label).astype(np.uint8)
        target = (other == label).astype(np.uint8)
        size, dest = int(region.sum()), int(target.sum())
        if min(size, dest) < 16:
            continue
        # The background centroid moves when foreground covers or reveals it.
        owner = a.labels[region > 0][0]
        enclosed = not (region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any())
        bounded = size < region.size * 0.88 and (owner or enclosed)
        guess = _centroid(target) - _centroid(region) if bounded else camera
        shape = _shape_motion(a, b, owner, region, target, xy)
        if shape is not None:
            prediction, weight = shape
        elif (model := _fit(a.gray, b.gray, region, target, guess)) is not None:
            affine, weight = model
            aff = affine.copy()
            aff[0, 0] -= 1
            aff[1, 1] -= 1
            prediction = cv.transform(xy, aff)
        elif bounded and min(size, dest) / max(size, dest) > 0.8:
            # Even a blank card has measurable motion if its outline translates.
            warped = cv.warpAffine(region, np.float32([[1, 0, guess[0]], [0, 1, guess[1]]]),
                                   region.shape[::-1], flags=cv.INTER_NEAREST)
            overlap = 2 * np.count_nonzero(warped & target) / (size + dest)
            if overlap < 0.85:
                continue
            prediction, weight = guess, 0.65 * overlap
        else:
            continue
        use = region != 0
        flow[use] = prediction[use] if prediction.ndim == 3 else prediction
        support[use] = weight
    return flow, support


def _dense(a, b, prior):
    engine = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    engine.setFinestScale(0)
    engine.setVariationalRefinementIterations(6)
    return engine.calc(a.gray, b.gray, prior.copy())


def evidence(a, b, coords):
    valid = inside(coords, a.gray.shape)
    valid &= sample(b.labels, coords, cv.INTER_NEAREST) == a.labels
    confidence = valid.astype(np.float32)
    if a.z is not None:
        confidence *= depth_weight(a.z, sample(b.z, coords, cv.INTER_NEAREST))
    residual = cv.absdiff(a.gray, sample(b.gray, coords)).astype(np.float32)
    return confidence, residual


def _select(a, b, xy, prior, support, dense, reverse):
    """Use a layer model in weak areas only when projection supports it."""
    pos = xy + dense
    ok, err = evidence(a, b, pos)
    alt, model_err = evidence(a, b, xy + prior)
    cycle = np.linalg.norm(dense + sample(reverse, pos), axis=2)
    distance = np.linalg.norm(dense - prior, axis=2)
    # Leave real non-rigid detail alone. Suppress subpixel wobble if a broadly
    # supported fit predicts the same intensities or DIS loses the surface.
    rigid = (distance < 0.85) & (model_err <= err + 4)
    weak = (ok < 0.5) | (cycle > 0.95) | (err > model_err + 6)
    prefer = (support > 0.25) & (alt > 0.5) & (rigid | (weak & (model_err <= err + 6)))
    # An untextured matte interior gives no photometric preference.
    prefer |= (support > 0.45) & (alt > 0.5) & (model_err < 2) & (err < 2)
    result = np.where(prefer[..., None], prior, dense)
    return result, np.where(prefer | rigid, support, 0)


def _confidence(a, b, xy, flow, inverse, support):
    pos = xy + flow
    ok, error = evidence(a, b, pos)
    closure = np.linalg.norm(flow + sample(inverse, pos), axis=2)
    # Texture and supported layer tracks are independent sources of evidence.
    gray = a.gray.astype(np.float32)
    texture = np.sqrt(np.maximum(0, cv.blur(gray * gray, (7, 7)) - cv.blur(gray, (7, 7)) ** 2))
    texture = np.clip(texture / 12, 0, 1)
    score = ok * np.maximum(texture, support) / (1 + (closure / 1.25) ** 2 + (error / 28) ** 2)
    return np.where(closure > 3, 0, score).astype(np.float32)


def _repair(a, flow, confidence):
    """Edge-aware normalized interpolation. Never propagate between owners."""
    numerator = np.zeros_like(flow)
    mass = np.zeros_like(confidence)
    for dy, dx in ((0, 1), (1, 0), (0, 3), (3, 0), (2, 2), (2, -2)):
        for sign in (-1, 1):
            sy, sx = sign * dy, sign * dx
            dst = (slice(max(0, -sy), a.gray.shape[0] - max(0, sy)),
                   slice(max(0, -sx), a.gray.shape[1] - max(0, sx)))
            src = (slice(max(0, sy), a.gray.shape[0] + min(0, sy)),
                   slice(max(0, sx), a.gray.shape[1] + min(0, sx)))
            w = confidence[src] ** 2 * (a.labels[dst] == a.labels[src])
            if a.z is not None:
                w *= depth_weight(a.z[dst], a.z[src])
            w /= 1 + cv.absdiff(a.gray[dst], a.gray[src]).astype(np.float32) / 24
            numerator[dst] += flow[src] * w[..., None]
            mass[dst] += w
    use = (mass > 0.1) & (confidence < 0.32)
    result = flow.copy()
    result[use] = numerator[use] / mass[use, None]
    return result


def _swept_edge(a, b, flow, inverse, confidence, reverse_confidence):
    """Provide an initial inverse-warp estimate where a nearer layer arrives.

    VectorDistort can start its lookup at the destination coordinate on the
    source frame. Its first sample would otherwise pick up the hidden surface.
    Preserve visible matches and never mark this extrapolation as observed.
    """
    arrives = (b.labels > 0) & ((a.labels == 0) | (b.labels < a.labels))
    if a.z is not None:
        known = (a.z > 0) & (b.z > 0)
        arrives &= ~known | (b.z <= a.z * 1.1)
        arrives |= known & (b.z < a.z * 0.7)
    use = arrives & (confidence < 0.3) & (reverse_confidence > 0.3)
    return np.where(use[..., None], -inverse, flow)


def extend_surface(labels, owner, fields):
    """Pad only a dedicated paint pass for VectorDistort's inverse search.

    A fast edge can move farther than a fixed dilation radius. Use the local
    travel distance plus a small reconstruction margin. Never mark padding
    as a measured match. Leave the independent STMap and other passes alone.
    """
    region = labels == owner
    if not region.any():
        return
    distance, ids = cv.distanceTransformWithLabels(
        (~region).astype(np.uint8), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL)
    lookup = np.zeros(int(ids.max()) + 1, np.int32)
    lookup[ids[region]] = np.flatnonzero(region)
    nearest = lookup[ids]
    for field in fields.values():
        velocity = field.reshape(-1, 3)[nearest, :2]
        # Chamfer distance is approximate. Allow for its diagonal error.
        use = (~region) & (distance <= 3 + 1.1 * np.linalg.norm(velocity, axis=2))
        field[use, :2] = velocity[use]
        field[use, 2] = 0


def solve(a, b):
    """Return both directions as [dx, dy, confidence] with independent visibility."""
    xy = grid(a.gray.shape)
    ga, gb = _depth_bands(a, b)
    pa, sa = _prior(a, b, ga, gb, xy)
    pb, sb = _prior(b, a, gb, ga, xy)
    ab, ba = _dense(a, b, pa), _dense(b, a, pb)
    f, fs = _select(a, b, xy, pa, sa, ab, ba)
    r, rs = _select(b, a, xy, pb, sb, ba, ab)
    fc = _confidence(a, b, xy, f, r, fs)
    rc = _confidence(b, a, xy, r, f, rs)
    f, r = _repair(a, f, fc), _repair(b, r, rc)
    # Rejection survives repair. A plausible fill cannot prove visibility.
    fc = np.minimum(fc, _confidence(a, b, xy, f, r, fs))
    rc = np.minimum(rc, _confidence(b, a, xy, r, f, rs))
    # In hidden areas, continue the surface model instead of assigning the
    # motion of an occluder. Its confidence remains zero.
    f = np.where(((fc == 0) & (sa > 0.45))[..., None], pa, f)
    r = np.where(((rc == 0) & (sb > 0.45))[..., None], pb, r)
    forward = _swept_edge(a, b, f, r, fc, rc)
    reverse = _swept_edge(b, a, r, f, rc, fc)
    return np.dstack((forward, fc)), np.dstack((reverse, rc))
