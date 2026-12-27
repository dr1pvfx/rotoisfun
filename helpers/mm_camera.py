"""Static-scene, calibrated matchmove on a single undistorted shot.

Track in a bounded working image. All input and reported observations are in
OpenCV integer-centre coordinates. Internally P maps world to camera. Return
its rigid inverse so the first camera defines the right/down/forward world.
"""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

_MIN = 12
_LIMIT = 960
_GATE = 2.5
_BUNDLE_LIMIT = 120_000


@dataclass
class _View:
    ids: np.ndarray
    xy: np.ndarray
    z: np.ndarray


def _corners(gray, valid, kept):
    """Enforce a spatial quota so a single detailed patch cannot use every slot."""
    mask = valid.astype(np.uint8)
    h, w = gray.shape
    spacing = max(4, round(np.hypot(w, h) / 150))
    for p in np.rint(kept).astype(int):
        cv.circle(mask, tuple(p), spacing, 0, -1)

    bins = np.zeros((6, 8), int)

    def cell(x, y):
        return min(5, int(y * 6 / h)), min(7, int(x * 8 / w))

    for x, y in kept:
        bins[cell(x, y)] += 1
    fresh = cv.goodFeaturesToTrack(gray, _LIMIT * 3, 0.004, spacing, mask=mask, blockSize=5)
    added = []
    if fresh is not None:
        for x, y in fresh.reshape(-1, 2):
            slot = cell(x, y)
            if bins[slot] < _LIMIT // bins.size:
                bins[slot] += 1
                added.append((x, y))
    return np.asarray(added, np.float32).reshape(-1, 2)


def _follow(previous, gray, points, valid):
    options = dict(
        winSize=(21, 21), maxLevel=4, criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 25, 0.01)
    )
    now, forward, err = cv.calcOpticalFlowPyrLK(previous, gray, points, None, **options)
    back, reverse, _ = cv.calcOpticalFlowPyrLK(gray, previous, now, None, **options)
    good = (forward[:, 0] != 0) & (reverse[:, 0] != 0) & (err[:, 0] < 30)
    good &= np.linalg.norm(points - back, axis=1) < 1.0
    x, y = np.rint(now).astype(int).T
    h, w = gray.shape
    good &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
    good[good] = valid[y[good], x[good]]
    return now[good], good


def _tracks(frames, masks, depths, shape, grid):
    """Track only visible background. Read streamed frame providers once per index."""
    h, w = shape
    gw, gh = grid
    scale = np.array([gw / w, gh / h])
    views = []
    next_id = 0
    ids = np.empty(0, int)
    points = np.empty((0, 2), np.float32)
    previous = None
    margin = np.ones((9, 9), np.uint8)
    for i in range(len(frames)):
        frame = np.asarray(frames[i])
        if frame.shape != (h, w, 3) or frame.dtype != np.uint8:
            raise ValueError(f"Frame {i} needs matching uint8 RGB tracking images")
        mask = np.asarray(masks[i])
        if mask.shape != (h, w):
            raise ValueError(f"Exclusion mask size mismatch at frame {i}")
        gray = cv.cvtColor(frame, cv.COLOR_RGB2GRAY)
        blocked = (mask != 0).astype(np.uint8)
        if (w, h) != grid:
            gray = cv.resize(gray, grid, interpolation=cv.INTER_AREA)
            blocked = cv.resize(blocked * 255, grid, interpolation=cv.INTER_AREA)
        valid = cv.dilate(blocked, margin, borderType=cv.BORDER_CONSTANT, borderValue=255) == 0
        if previous is not None:
            points, good = _follow(previous, gray, points, valid)
            ids = ids[good]
            if len(ids) < _MIN:
                raise ValueError(
                    f"Insufficient background tracks into frame {i} ({len(ids)}). "
                    "Split at cuts, check the static background mask or use a shorter range."
                )
        if len(points) < _LIMIT * 0.85:
            fresh = _corners(gray, valid, points)
            points = np.vstack((points, fresh))
            ids = np.r_[ids, np.arange(next_id, next_id + len(fresh))]
            next_id += len(fresh)
        if len(ids) < _MIN:
            raise ValueError(f"Frame {i} has too few unmasked background features ({len(ids)})")
        xy = points.astype(float)
        z = np.zeros(len(xy))
        if depths is not None:
            depth = np.asarray(depths[i])
            if depth.shape != (h, w):
                raise ValueError(f"Expected registered camera Z at frame {i}")
            x, y = np.rint((xy + 0.5) / scale - 0.5).astype(int).T
            samples = depth[y, x].astype(float)
            ok = np.isfinite(samples) & (samples > 0) & (samples < 1_000_000)
            z[ok] = samples[ok]
        views.append(_View(ids, xy, z))
        previous = gray
    return views, next_id


def _rays(xy, K):
    raw = np.c_[(xy - K[:2, 2]) / K.diagonal()[:2], np.ones(len(xy))]
    return raw


def _project(xyz, K):
    return xyz[:, :2] / np.maximum(xyz[:, 2:], 1e-9) * K.diagonal()[:2] + K[:2, 2]


def _rigid_inverse(P):
    pose = np.eye(4)
    pose[:3, :3] = P[:, :3].T
    pose[:3, 3] = -P[:, :3].T @ P[:, 3]
    return pose


def _pair(a, b):
    ids, ia, ib = np.intersect1d(a.ids, b.ids, assume_unique=True, return_indices=True)
    return ids, a.xy[ia], b.xy[ib]


def _rotation(x, y, K):
    """Fit the closest rotation to paired bearings with robust trimming."""
    a, b = _rays(x, K), _rays(y, K)
    au = a / np.linalg.norm(a, axis=1, keepdims=True)
    bu = b / np.linalg.norm(b, axis=1, keepdims=True)
    good = np.ones(len(a), bool)
    for _ in range(5):
        u, _, vt = np.linalg.svd(bu[good].T @ au[good])
        u[:, -1] *= np.linalg.det(u @ vt)
        R = u @ vt
        delta = _project(a @ R.T, K) - y
        residual = np.linalg.norm(delta, axis=1)
        keep = residual <= max(0.75, np.median(residual) * 2.5)
        if keep.sum() < _MIN or np.array_equal(keep, good):
            break
        good = keep
    return R, delta


def _rotation_sequence(views, K):
    """Accept rotation-only motion only when both short and long tracks agree."""
    poses = [np.eye(4)]
    errors = []
    anchor = 0
    for i in range(1, len(views)):
        _, a, b = _pair(views[anchor], views[i])
        if len(a) < max(_MIN, 0.2 * len(views[i].ids)) and anchor != i - 1:
            anchor = i - 1
            _, a, b = _pair(views[anchor], views[i])
        R, delta = _rotation(a, b, K)
        residual = np.linalg.norm(delta, axis=1)
        if np.median(residual) > 0.45 or np.percentile(residual, 80) > 1.1:
            return None
        good = residual < _GATE
        if good.sum() < _MIN:
            return None
        pose = np.eye(4)
        pose[:3, :3] = poses[anchor][:3, :3] @ R.T
        poses.append(pose)
        if i == 1:
            errors.append((a[good], np.zeros_like(a[good])))
        errors.append((b[good], delta[good]))
    return np.stack(poses), errors


def _triangulate(a, b, Pa, Pb, K):
    """Return world landmarks with cheirality, ray angle and reprojection tests."""
    ra, rb = _rays(a, K), _rays(b, K)
    coords = cv.triangulatePoints(Pa, Pb, ra[:, :2].T, rb[:, :2].T).T
    homogeneous = np.abs(coords[:, 3]) > 1e-10
    xyz = coords[:, :3] / np.where(homogeneous, coords[:, 3], 1)[:, None]
    wa, wb = ra @ Pa[:, :3], rb @ Pb[:, :3]
    sine = np.linalg.norm(np.cross(wa, wb), axis=1) / (
        np.linalg.norm(wa, axis=1) * np.linalg.norm(wb, axis=1)
    )
    good = homogeneous & (sine >= max(0.002, 1.5 / K.diagonal()[:2].mean()))
    for xy, P in ((a, Pa), (b, Pb)):
        local = xyz @ P[:, :3].T + P[:, 3]
        good &= local[:, 2] > 0
        good &= np.linalg.norm(_project(local, K) - xy, axis=1) <= _GATE
    return xyz, good


def _relative_pose(R, t, a, b, K):
    """Refine the five-point seed with robust, pixel-scaled Sampson errors."""
    from scipy.optimize import least_squares

    x, y = _rays(a, K), _rays(b, K)
    f = K.diagonal()[:2]
    base = t[:, 0]
    # Two translations tangent to the unit sphere keep the baseline fixed.
    tangent = np.linalg.svd(t.T)[2][1:]

    def camera(p):
        direction = base + p[3:] @ tangent
        return cv.Rodrigues(p[:3])[0], direction / np.linalg.norm(direction)

    def errors(p):
        rotation, direction = camera(p)
        E = np.cross(direction, rotation.T).T
        left, right = x @ E.T, y @ E
        norm = np.linalg.norm(np.c_[left[:, :2] / f, right[:, :2] / f], axis=1)
        return (y * left).sum(axis=1) / np.maximum(norm, 1e-12)

    initial = np.r_[cv.Rodrigues(R)[0][:, 0], 0.0, 0.0]
    fit = least_squares(errors, initial, loss="soft_l1", f_scale=0.15, max_nfev=20)
    return camera(fit.x)


def _seed(views, K, refine):
    """Find a non-planar overlapping baseline, including after a static lead-in."""
    c = len(views)
    choices = []
    for start in sorted({0, c // 4, c // 2, 3 * c // 4}):
        for stop in sorted({c - 1, *(start + 2**k for k in range(c.bit_length()))}):
            if stop >= c or stop <= start:
                continue
            ids, a, b = _pair(views[start], views[stop])
            if len(ids) < _MIN:
                break
            _, delta = _rotation(a, b, K)
            score = min(25.0, np.median(np.linalg.norm(delta, axis=1))) * np.sqrt(len(ids))
            choices.append((score, start, stop))

    first = np.eye(3, 4)
    for _, start, stop in sorted(choices, reverse=True)[:12]:
        ids, a, b = _pair(views[start], views[stop])
        # Without depth a single homography cannot reliably identify the
        # physical camera path. Do not invent a baseline for a flat target.
        H, hom = cv.findHomography(a, b, cv.RANSAC, 1.35)
        if H is not None and hom.mean() > 0.90:
            continue
        E, inliers = cv.findEssentialMat(a, b, K, method=cv.RANSAC, prob=0.999, threshold=0.6)
        if E is None or E.shape != (3, 3):
            continue
        _, R, t, valid, _ = cv.recoverPose(E, a, b, K, distanceThresh=1e5, mask=inliers)
        support = valid[:, 0] != 0
        if support.sum() < max(_MIN, len(ids) * 0.5):
            continue
        if refine:
            R, t = _relative_pose(R, t, a[support], b[support], K)
        second = np.column_stack((R, t))
        xyz, good = _triangulate(a, b, first, second, K)
        good &= valid[:, 0] != 0
        if good.sum() >= max(_MIN, len(ids) * 0.5):
            return start, stop, second, ids[good], xyz[good]
    raise ValueError(
        "No stable 3D baseline. Motion is planar, parallax is too weak or tracking failed. "
        "Supply registered camera Z, check the lens and roto, or use a longer overlapping interval."
    )


def _pnp(view, cloud, K, index):
    exists = np.isfinite(cloud[view.ids, 0])
    xyz, xy = cloud[view.ids[exists]], view.xy[exists]
    if len(xy) < _MIN:
        raise ValueError(f"Only {len(xy)} tracked 3D points at frame {index}. Cannot resect camera")
    ok, r, t, inliers = cv.solvePnPRansac(
        xyz,
        xy,
        K,
        None,
        iterationsCount=200,
        reprojectionError=_GATE,
        confidence=0.999,
        flags=cv.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < max(_MIN, len(xy) * 0.3):
        raise ValueError(f"Unreliable camera at frame {index}. Check the depth, masks, lens or cuts")
    idx = inliers[:, 0]
    r, t = cv.solvePnPRefineLM(xyz[idx], xy[idx], K, None, r, t)
    P = np.column_stack((cv.Rodrigues(r)[0], t))
    if not np.isfinite(P).all():
        raise ValueError(f"Invalid camera at frame {index}")
    return P


def _initialize(views, count, K, rgbd, refine):
    """Incrementally register new observations against a shared static map."""
    n = len(views)
    Ps = np.zeros((n, 3, 4))
    cloud = np.full((count, 3), np.nan)
    if rgbd:
        start = next((i for i, v in enumerate(views) if np.count_nonzero(v.z) >= _MIN), None)
        if start is None:
            raise ValueError("Too few valid metric Z samples under static background tracks")
        stop = start
    else:
        start, stop, Ps_stop, ids, xyz = _seed(views, K, refine)
        Ps[stop] = Ps_stop
        cloud[ids] = xyz
    Ps[start] = np.eye(3, 4)
    first_view = np.full(count, -1)
    first_xy = np.empty((count, 2))
    order = [start, *range(start + 1, n), *range(start - 1, -1, -1)]
    for i in order:
        v = views[i]
        if i not in (start, stop):
            Ps[i] = _pnp(v, cloud, K, i)
        unknown = ~np.isfinite(cloud[v.ids, 0])
        if rgbd:
            use = unknown & (v.z > 0)
            local = _rays(v.xy[use], K) * v.z[use, None]
            cloud[v.ids[use]] = (local - Ps[i, :, 3]) @ Ps[i, :, :3]
        else:
            fresh = unknown & (first_view[v.ids] == -1)
            first_xy[v.ids[fresh]] = v.xy[fresh]
            first_view[v.ids[fresh]] = i
            new = unknown & ~fresh
            for other in np.unique(first_view[v.ids[new]]):
                idx = new & (first_view[v.ids] == other)
                track = v.ids[idx]
                values, ok = _triangulate(first_xy[track], v.xy[idx], Ps[other], Ps[i], K)
                cloud[track[ok]] = values[ok]
    # The first camera fixes the world origin even if the seed was later.
    origin = Ps[0].copy()
    cloud = cloud @ origin[:, :3].T + origin[:, 3]
    Ps = Ps @ _rigid_inverse(origin)
    Ps[0] = np.eye(3, 4)
    return Ps, cloud, (start, stop)


def _observations(views, Ps, cloud, K):
    """Exclude singleton landmarks, behind-camera samples and geometric outliers."""
    indices, tracks, uv, depths = [], [], [], []
    for i, (v, P) in enumerate(zip(views, Ps)):
        xyz = cloud[v.ids] @ P[:, :3].T + P[:, 3]
        good = (xyz[:, 2] > 0) & (np.linalg.norm(_project(xyz, K) - v.xy, axis=1) < _GATE)
        indices.append(np.full(good.sum(), i))
        tracks.append(v.ids[good])
        uv.append(v.xy[good])
        depths.append(v.z[good])
    key = np.concatenate(tracks)
    keep = np.bincount(key, minlength=len(cloud))[key] > 1
    return np.concatenate(indices)[keep], key[keep], np.vstack(uv)[keep], np.concatenate(depths)[keep]


def _refine_block(Ps, cloud, observations, K, fixed):
    """Joint sparse reprojection and Z refinement with the first fixed cameras locked."""
    from scipy.optimize import least_squares
    from scipy.sparse import coo_matrix
    from scipy.spatial.transform import Rotation

    frames, tracks, xy, depths = observations
    known, local = np.unique(tracks, return_inverse=True)
    camera_vars = (len(Ps) - fixed) * 6
    scale = np.median((cloud[tracks] * Ps[frames, 2, :3]).sum(axis=1) + Ps[frames, 2, 3])
    poses = np.column_stack(
        (Rotation.from_matrix(Ps[fixed:, :, :3]).as_rotvec(), Ps[fixed:, :, 3] / scale)
    )
    x0 = np.r_[poses.ravel(), cloud[known].ravel() / scale]
    # Only each observation's camera and world landmark affect its residual.
    camera_columns = (frames[:, None] - fixed) * 6 + np.arange(6)
    point_columns = camera_vars + local[:, None] * 3 + np.arange(3)
    columns = np.column_stack((camera_columns, point_columns))
    good_depth = depths > 0
    selected = np.r_[np.arange(len(xy)).repeat(2), np.flatnonzero(good_depth)]
    cols = columns[selected].ravel()
    rows = np.arange(len(selected)).repeat(9)
    active = cols >= 0
    jac = coo_matrix(
        (np.ones(active.sum(), dtype=np.uint8), (rows[active], cols[active])),
        shape=(len(selected), len(x0)),
    ).tocsr()
    # Ignore missing Z. A 5% depth residual has the same cost as one working
    # pixel of reprojection error. This discourages chasing predicted Z noise.
    target_z = depths[good_depth] / scale

    def unpack(x):
        poses = x[:camera_vars].reshape(-1, 6)
        P = np.empty_like(Ps)
        P[:fixed] = Ps[:fixed]
        P[:fixed, :, 3] /= scale
        P[fixed:, :, :3] = Rotation.from_rotvec(poses[:, :3]).as_matrix()
        P[fixed:, :, 3] = poses[:, 3:]
        return P, x[camera_vars:].reshape(-1, 3)

    def residual(x):
        P, X = unpack(x)
        xyz = np.einsum("ijk,ik->ij", P[frames, :, :3], X[local]) + P[frames, :, 3]
        pixels = _project(xyz, K) - xy
        z = 20 * (xyz[good_depth, 2] / target_z - 1)
        return np.r_[pixels.ravel(), z]

    initial = residual(x0)
    fit = least_squares(
        residual,
        x0,
        jac_sparsity=jac,
        x_scale="jac",
        loss="soft_l1",
        f_scale=0.65,
        max_nfev=12,
        ftol=1e-5,
        tr_options={"maxiter": 60},
    )
    if not np.isfinite(fit.x).all() or np.linalg.norm(fit.fun[: 2 * len(xy)]) > (
        np.linalg.norm(initial[: 2 * len(xy)]) * 1.05 + 0.01 * np.sqrt(len(xy))
    ):
        return "rejected"
    P, X = unpack(fit.x)
    Ps[fixed:] = P[fixed:]
    Ps[fixed:, :, 3] *= scale
    cloud[known] = X * scale
    return "applied"


def _reconcile_points(cameras, points, observations, K):
    """Refit shared landmarks to the whole track after local camera updates.

    Stream robust Gauss-Newton normal equations. The only dense solves are
    independent 3x3 systems, one per world point, with camera poses held fixed.
    """
    frames, tracks, uv, depths = observations
    for _ in range(3):
        normal = np.zeros((len(points), 3, 3))
        gradient = np.zeros_like(points)
        for offset in range(0, len(frames), _BUNDLE_LIMIT):
            part = slice(offset, offset + _BUNDLE_LIMIT)
            P, idx, measured = cameras[frames[part]], tracks[part], depths[part]
            R = P[:, :, :3]
            xyz = np.einsum("ijk,ik->ij", R, points[idx]) + P[:, :, 3]
            z = np.maximum(1e-9, xyz[:, 2:])
            jac = R.copy()
            jac[:, :2] -= (xyz[:, :2] / z)[:, :, None] * R[:, 2:]
            jac[:, :2] *= (K.diagonal()[:2] / z)[:, :, None]
            depth_weight = np.divide(20.0, measured, where=measured > 0, out=np.zeros_like(measured))
            jac[:, 2] *= depth_weight[:, None]
            residual = np.c_[_project(xyz, K) - uv[part], (xyz[:, 2] - measured) * depth_weight]
            weighted = (jac / np.hypot(1.0, residual[:, :, None] / 0.65)).transpose(0, 2, 1)
            np.add.at(normal, idx, weighted @ jac)
            np.add.at(gradient, idx, np.einsum("ijk,ik->ij", weighted, residual))
        damping = np.maximum(np.trace(normal, axis1=1, axis2=2) * 1e-8, 1e-12)
        normal += damping[:, None, None] * np.eye(3)
        step = np.linalg.solve(normal, gradient[:, :, None])[:, :, 0]
        # Limit the step on near-parallel rays. A single weak observation
        # must not send a landmark through the camera centre.
        radius = 0.25 * np.linalg.norm(points, axis=1)
        ratio = radius / np.maximum(1e-12, np.linalg.norm(step, axis=1))
        points -= step * np.minimum(1.0, ratio)[:, None]


def _bundle(Ps, cloud, observations, K, baseline):
    """Fit one global block, or overlapping windows tied to earlier solved cameras.

    Dense neighbouring anchors constrain transitions and spaced older anchors
    retain long tracks. All windows update the same cloud, in the same world.
    Validate on *all* observations before committing the refined solution.
    """
    frames, tracks, uv, _ = observations
    cameras, points = Ps.copy(), cloud.copy()
    reports = []
    if len(frames) <= _BUNDLE_LIMIT:
        status = _refine_block(cameras, points, observations, K, 1)
        if status != "applied":
            return "rejected", reports
    else:
        counts = np.bincount(frames, minlength=len(cameras))
        capacity = _BUNDLE_LIMIT // int(counts.max())
        if capacity < 4:
            return "rejected", reports
        overlap = max(2, min(16, capacity // 5))
        width = capacity - overlap
        boundaries = np.r_[0, np.cumsum(counts)]
        for block in np.array_split(np.arange(len(cameras)), (len(cameras) + width - 1) // width):
            first, last = int(block[0]), int(block[-1])
            anchors = np.empty(0, int)
            if first:
                near = min(first, max(1, overlap // 4))
                older = min(first - near, overlap - near)
                anchors = np.r_[
                    np.linspace(0, first - near, older, endpoint=False, dtype=int),
                    np.arange(first - near, first),
                ]
            # A stationary lead-in can precede the first useful monocular
            # baseline. Keep its remote seed view fixed for this initial window.
            if first == 0 and baseline[0] != baseline[1] and baseline[1] > last:
                anchors = np.array([0, baseline[1]])
                block = block[1:]
            ids = np.r_[anchors, block]
            rows = np.concatenate([np.arange(boundaries[i], boundaries[i + 1]) for i in ids])
            # A landmark supported by only one view is unconstrained within this
            # block. Exclude it and points present solely in fixed anchor frames.
            local, index, multiplicity = np.unique(tracks[rows], return_inverse=True, return_counts=True)
            active = np.zeros(len(local), bool)
            fixed = max(1, len(anchors))
            views = np.repeat(np.arange(len(ids)), counts[ids])
            active[index[views >= fixed]] = True
            keep = active[index] & (multiplicity[index] >= 2)
            rows, views = rows[keep], views[keep]
            selected = cameras[ids]
            result = "insufficient_support"
            if (
                np.count_nonzero(views < fixed) >= _MIN
                and np.bincount(views, minlength=len(ids))[fixed:].min() >= _MIN
            ):
                obs = (views, *(values[rows] for values in observations[1:]))
                result = _refine_block(selected, points, obs, K, fixed)
            reports.append(
                dict(
                    first=first,
                    last=last,
                    fixed_indices=ids[:fixed].tolist(),
                    observations=len(rows),
                    status=result,
                )
            )
            if result != "applied":
                return "rejected", reports
            cameras[ids] = selected
        _reconcile_points(cameras, points, observations, K)
        status = "windowed"

        def rmse(P, X):
            total = 0.0
            for offset in range(0, len(frames), _BUNDLE_LIMIT):
                part = slice(offset, offset + _BUNDLE_LIMIT)
                C = P[frames[part]]
                xyz = np.einsum("ijk,ik->ij", C[:, :, :3], X[tracks[part]]) + C[:, :, 3]
                total += np.square(_project(xyz, K) - uv[part]).sum()
            return np.sqrt(total / len(frames))

        refined = rmse(cameras, points)
        if not np.isfinite(refined) or refined > 1.05 * rmse(Ps, cloud) + 0.01:
            return "rejected", reports

    i, j = baseline
    # Without measured Z the gauge remains arbitrary. Restore the original
    # unit baseline once, across the entire shot, never per window.
    if i != j:
        norm = np.linalg.norm(_rigid_inverse(cameras[i])[:3, 3] - _rigid_inverse(cameras[j])[:3, 3])
        if not np.isfinite(norm) or norm < 1e-9:
            return "rejected", reports
        cameras[:, :, 3] /= norm
        points /= norm
    Ps[:], cloud[:] = cameras, points
    return status, reports


def _report(views, residuals, grid, scale, mode, bundle):
    stats = []
    warnings = []
    if mode == "rotation_only":
        warnings.append("Translation is unobservable. Rotation-only solve with no 3D points.")
    if mode == "sfm":
        warnings.append("Monocular baseline has arbitrary scale. Calibrate against a known distance.")
    if bundle == "rejected":
        warnings.append("Discarded unstable bundle refinement. Retained the original camera estimates.")
    total_sq = 0.0
    total_n = 0
    for i, (xy, delta) in enumerate(residuals):
        errors = np.linalg.norm(delta / scale, axis=1)
        if len(errors) < _MIN:
            raise ValueError(f"Insufficient static 3D support at frame {i} ({len(errors)} tracks)")
        hull = cv.convexHull(xy.astype(np.float32))
        coverage = float(cv.contourArea(hull) / (grid[0] * grid[1]))
        if coverage < 0.012:
            raise ValueError(f"Frame {i} has too little background coverage to constrain camera")
        flags = []
        rms = float(np.sqrt(np.mean(errors**2)))
        if coverage < 0.15:
            flags.append("limited_spread")
        if rms > 1.0:
            flags.append("reprojection_over_one_pixel")
        if len(errors) < 30:
            flags.append("few_inliers")
        if len(errors) < len(views[i].ids) * 0.45:
            flags.append("low_support")
        stats.append(
            dict(
                index=i,
                tracks=len(views[i].ids),
                inliers=len(errors),
                coverage=coverage,
                rmse_px=rms,
                p95_px=float(np.percentile(errors, 95)),
                warnings=flags,
            )
        )
        total_n += len(errors)
        total_sq += float(errors @ errors)
    return dict(
        mode=mode,
        scale={"sfm": "relative", "rgbd": "depth", "rotation_only": "unobservable"}[mode],
        bundle=bundle,
        tracking_size=list(grid),
        frames=stats,
        observations=total_n,
        rmse_px=float(np.sqrt(total_sq / total_n)),
        warnings=warnings,
    )


def solve(frames, masks, depths, K, *, refine=True):
    """Fit one calibrated, undistorted shot. True mask values exclude foreground.

    RGB inputs are HxWx3 uint8, registered optional camera Z is HxW with zero
    for no observation, and K uses the pixel centres of the same active grid.
    Return camera-to-world 4x4 matrices, sparse points and JSON-compatible QC.
    For 3D solves, matches pairs observed and reprojected inlier coordinates
    per frame on the native undistorted input grid.
    """
    n = len(frames)
    if n < 2 or len(masks) != n or (depths is not None and len(depths) != n):
        raise ValueError("Need at least two frames and matching masks and optional depth maps")
    shape = np.asarray(frames[0]).shape[:2]
    if len(shape) != 2 or min(shape) < 32:
        raise ValueError("Tracking requires images at least 32 pixels on each side")
    K = np.asarray(K, dtype=float)
    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or min(K[0, 0], K[1, 1]) <= 0
        or not np.allclose(K[2], [0, 0, 1])
        or K[0, 1] != 0
        or K[1, 0] != 0
    ):
        raise ValueError("Expected finite rectified camera intrinsics")
    h, w = shape
    factor = min(1.0, 1920 / max(shape))
    grid = (round(w * factor), round(h * factor))
    if min(grid) < 32:
        raise ValueError("Image too narrow for background tracking")
    scale = np.asarray(grid) / [w, h]
    K = K.copy()
    K[:2] *= scale[:, None]
    K[:2, 2] += (scale - 1) / 2
    views, count = _tracks(frames, masks, depths, shape, grid)
    if depths is None:
        rotation = _rotation_sequence(views, K)
        if rotation is not None:
            poses, errors = rotation
            qc = _report(views, errors, grid, scale, "rotation_only", "not_applicable")
            return dict(poses=poses, points=np.empty((0, 3)), qc=qc)

    mode = "rgbd" if depths is not None else "sfm"
    Ps, cloud, seed = _initialize(views, count, K, mode == "rgbd", refine)
    obs = _observations(views, Ps, cloud, K)
    if np.min(np.bincount(obs[0], minlength=n)) < _MIN:
        raise ValueError("Insufficient shared static landmarks. Check depth and exclusion masks")
    bundle, windows = _bundle(Ps, cloud, obs, K, seed) if refine else ("disabled", [])
    indices, tracks, uv, _ = obs
    xyz = np.einsum("ijk,ik->ij", Ps[indices, :, :3], cloud[tracks]) + Ps[indices, :, 3]
    delta = _project(xyz, K) - uv
    good = (xyz[:, 2] > 0) & (np.linalg.norm(delta, axis=1) <= _GATE)
    good &= np.bincount(tracks[good], minlength=count)[tracks] >= 2
    # Observations are stored in frame order. Group once, even on long cuts.
    boundaries = np.cumsum(np.bincount(indices[good], minlength=n))[:-1]
    residuals = list(zip(np.split(uv[good], boundaries), np.split(delta[good], boundaries)))
    qc = _report(views, residuals, grid, scale, mode, bundle)
    qc["seed_indices"] = list(seed)
    if windows:
        qc["bundle_windows"] = windows
    poses = np.stack([_rigid_inverse(P) for P in Ps])
    matches = [((a + 0.5) / scale - 0.5, (a + err + 0.5) / scale - 0.5) for a, err in residuals]
    return dict(poses=poses, points=cloud[np.unique(tracks[good])], qc=qc, matches=matches)
