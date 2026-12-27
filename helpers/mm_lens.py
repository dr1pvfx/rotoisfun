"""Independent forward lens model in the desqueezed gate. Pixel centers are integers."""

import math
import re

import cv2
import numpy as np
from scipy.optimize import least_squares

from grade_prep import require

FIELDS = {"squeeze", "focal_px", "cx", "cy", "axis_deg", "radial", "x", "y", "tangent"}
LENGTHS = dict(radial=3, x=9, y=9, tangent=2)


def normalize(spec, w, h):
    p = {}
    for name in FIELDS:
        if name in LENGTHS:
            n = LENGTHS[name]
            v = spec.get(name, [])
            require(isinstance(v, list) and len(v) <= n, f"Use up to {n} coefficients for {name}")
            p[name] = list(map(float, v)) + [0.0] * (n - len(v))
        else:
            p[name] = float(spec.get(name, 0))
        require(np.isfinite(p[name]).all(), f"Nonfinite {name}")
    require(0.25 <= p["squeeze"] <= 4 and 0 < p["focal_px"] <= 1e8, "Check squeeze and focal_px")
    require(-w < p["cx"] < 2 * w and -h < p["cy"] < 2 * h, "Invalid lens center")
    return p


class Lens:
    def __init__(self, p, w, h):
        self.p = p
        self.s = p["squeeze"]
        self.d = math.hypot(w * self.s, h) / 2
        self.f = p["focal_px"]
        self.cx, self.cy = p["cx"], p["cy"]
        a = math.radians(p["axis_deg"])
        self.c, self.t = math.cos(a), math.sin(a)
        k, l, m = p["radial"]
        r = np.array([k, k, l, 2 * l, l, m, 3 * m, 3 * m, m])
        self.tx, self.ty = p["tangent"]
        self.a, self.b = (tuple(map(float, r + p[key])) for key in ("x", "y"))
        self.identity = not any((*self.a, *self.b, self.tx, self.ty))

    def local(self, u, v):
        x, y = (u - self.cx) * (self.s / self.d), (v - self.cy) / self.d
        return self.c * x + self.t * y, self.c * y - self.t * x

    def raw(self, x, y):
        return (
            (self.c * x - self.t * y) * (self.d / self.s) + self.cx,
            (self.c * y + self.t * x) * self.d + self.cy,
        )

    def distort(self, x, y, jac=False):
        a, b = x * x, y * y

        def gain(k):
            d, e, f, g, h, i, j, l, m = k
            v = 1 + a * (d + a * (f + i * a) + b * (g + j * a + l * b)) + b * (e + b * (h + m * b))
            if jac:
                return (
                    v,
                    d + a * (2 * f + 3 * i * a) + b * (g + 2 * j * a + l * b),
                    e + b * (2 * h + 3 * m * b) + a * (g + j * a + 2 * l * b),
                )
            return v

        p, q = self.tx, self.ty
        if not jac:
            return x * gain(self.a) + 2 * p * x * y + q * (3 * a + b), y * gain(
                self.b
            ) + 2 * q * x * y + p * (a + 3 * b)
        u, ux, uy = gain(self.a)
        v, vx, vy = gain(self.b)
        cross = 2 * (p * x + q * y)
        return (
            x * u + 2 * p * x * y + q * (3 * a + b),
            y * v + 2 * q * x * y + p * (a + 3 * b),
            u + 2 * a * ux + 2 * p * y + 6 * q * x,
            2 * x * y * uy + cross,
            2 * x * y * vx + cross,
            v + 2 * b * vy + 2 * q * x + 6 * p * y,
        )

    def inverse(self, u, v, strict=True):
        if self.identity:
            return u, v
        s, t = self.local(u, v)
        x, y = s, t
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for _ in range(16):
                a, b, A, B, C, D = self.distort(x, y, True)
                det = A * D - B * C
                if strict:
                    require(np.all(det > 1e-5), "Lens folds within gate. Check coefficients and squeeze")
                a, b = a - s, b - t
                if max(np.max(np.abs(a)), np.max(np.abs(b))) < (1.0e-5 if strict else 1.0e-10) / self.d:
                    break
                x, y = x - (a * D - b * B) / det, y - (b * A - a * C) / det
                if not strict:
                    x, y = np.clip(x, -2, 2), np.clip(y, -2, 2)
            else:
                if strict:
                    raise ValueError("Non-invertible lens. Check coefficients and gate")
        return self.raw(x, y)

    def direct(self, u, v):
        if self.identity:
            return u, v
        return self.raw(*self.distort(*self.local(u, v)))


def _line_error(x, y):
    # Orthogonal distances to the principal direction of each curve.
    x, y = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    a = 0.5 * np.arctan2(2 * (x * y).sum(1), (x * x - y * y).sum(1))[:, None]
    return (np.cos(a) * y - np.sin(a) * x).ravel()


def _samples(lines):
    out = []
    for line in lines:
        pts = np.asarray(line, dtype=float)
        require(
            pts.ndim == 2 and pts.shape[1] == 2 and len(pts) >= 3 and np.isfinite(pts).all(),
            "Expected lines of at least three [x,y] measurements",
        )
        out.append(pts[np.linspace(0, len(pts) - 1, min(len(pts), 32)).round().astype(int)])
    return [np.stack([v for v in out if len(v) == n]) for n in sorted(set(map(len, out)))]


def fit(
    p, w, h, mode, *, pairs=None, lines=None, order=2, auto=False, solve_axis=False, solve_center=False
):
    data = _samples(lines or [])
    exact = np.asarray(pairs or [], dtype=float)
    if len(exact):
        require(
            exact.ndim == 2 and exact.shape[1] == 4 and np.isfinite(exact).all(),
            "Use pairs [ideal_u,ideal_v,observed_u,observed_v]",
        )
    require(order in (1, 2, 3), "Lens fit order must be 1, 2 or 3")
    n = (2, 5, 9)[order - 1]
    fields = [("radial", order)] if mode == "spherical" else [("x", n), ("y", n)]
    if not auto:
        fields.append(("tangent", 2))
    start = [v for k, count in fields for v in p[k][:count]]
    if solve_axis:
        start.append(p["axis_deg"] / 45)

    if solve_center:
        start.extend([0.0, 0.0])

    def params(values):
        result = p.copy()
        for k, count in fields:
            result[k] = values[:count].tolist() + p[k][count:]
            values = values[count:]
        if solve_axis:
            result["axis_deg"] = float(values[0]) * 45
            values = values[1:]
        if solve_center:
            result["cx"] = p["cx"] + float(values[0]) * w
            result["cy"] = p["cy"] + float(values[1]) * h
        return result

    def error(values):
        lens = Lens(params(values), w, h)
        out = []
        if len(exact):
            u, v = lens.direct(*exact[:, :2].T)
            out.extend((u - exact[:, 2], v - exact[:, 3]))
        for curves in data:
            u, v = lens.inverse(curves[:, :, 0], curves[:, :, 1], False)
            out.append(_line_error(u * lens.s, v))
        return np.concatenate(out)

    def rms(r):
        return float(np.mean(r * r) ** 0.5)

    before = error(np.array(start))
    require(len(before) >= 3 * len(start), "Insufficient lens measurements. Add more off-center samples")
    limits = [0.15 if auto else 3.0] * len(start)
    if solve_center:
        limits[-2:] = [0.25, 0.25]
    res = least_squares(
        error, start, loss="soft_l1", f_scale=0.5, bounds=(-np.array(limits), limits), max_nfev=150
    )
    require(
        res.success and np.linalg.matrix_rank(res.jac) == len(start),
        "Lens fit underconstrained. Add different lines across the gate",
    )
    return params(res.x), dict(
        initial_rms_px=rms(before), rms_px=rms(res.fun), samples=len(before), parameters=len(start)
    )


def _detect(rgb):
    h, w = rgb.shape[:2]
    scale = min(1.0, 1600 / max(w, h))
    img = cv2.resize(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
    )
    h2, w2 = img.shape
    contours = cv2.findContours(cv2.Canny(img, 50, 140), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    lines = []
    for raw in sorted(contours, key=len, reverse=True)[:200]:
        pts = raw[:, 0, :]
        if len(pts) < min(h2, w2) * 0.24:
            break
        i = int(np.argmax(np.ptp(pts, axis=0)))
        lo, hi = sorted([pts[:, i].argmin(), pts[:, i].argmax()])
        edge = pts[lo : hi + 1]
        span = np.linalg.norm(edge[-1] - edge[0])
        if span < min(h2, w2) * 0.24 or len(edge) > span * 1.25:
            continue
        samples = edge[np.linspace(0, len(edge) - 1, 28).astype(int)]
        if np.max(np.abs(_line_error(*samples.T[:, None, :]))) > span * 0.03:
            continue
        lines.append(((samples + 0.5) * [w / w2, h / h2] - 0.5).tolist())
    return lines[:60]


def automatic(p, w, h, rgbs, warnings):
    curves = [line for rgb in rgbs for line in _detect(rgb)]
    if len(curves) >= 10:
        hold = curves[::3]
        try:
            candidate, qc = fit(
                p,
                w,
                h,
                "spherical",
                lines=[c for i, c in enumerate(curves) if i % 3],
                auto=True,
                order=1,
            )

            def score(v):
                u, t = Lens(v, w, h).inverse(*np.array(hold).transpose(2, 0, 1))
                return float(
                    np.median(
                        np.mean(_line_error(u * v["squeeze"], t).reshape(len(hold), -1) ** 2, axis=1)
                        ** 0.5
                    )
                )

            a, b = score(p), score(candidate)
            if b < 0.75 * a and a - b > 0.12 and abs(candidate["radial"][0]) < 0.115:
                warnings.append("Automatic radial estimate only. Confirm on a calibration grid.")
                return candidate, dict(qc, method="auto_radial", holdout_before_px=a, holdout_px=b)
        except (ValueError, np.linalg.LinAlgError):
            pass
    warnings.append(
        "No reliable straight-line calibration. Using zero distortion. Supply a lens or grid."
    )
    return p, dict(method="unobserved", lines=len(curves))


def checkerboard(rgb, board):
    m = re.fullmatch(r"(\d{1,2})x(\d{1,2})", board or "")
    require(m and min(map(int, m.groups())) >= 3, "Set board to internal corner count e.g. 12x8")
    a, b = map(int, m.groups())
    ok, corners = cv2.findChessboardCornersSB(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (a, b), flags=cv2.CALIB_CB_ACCURACY
    )
    require(
        ok, "Checkerboard not detected. Verify internal corner dimensions and keep whole grid visible."
    )
    return corners.reshape(b, a, 2).astype(float)


def board_focal(grids, lens):
    # With known center, the first two homography columns are orthogonal
    # rotations of equal length after multiplication by inverse K.
    samples = []
    for grid in grids:
        y, x = np.indices(grid.shape[:2])
        u, v = lens.inverse(*grid.reshape(-1, 2).T)
        H, _ = cv2.findHomography(
            np.c_[x.ravel(), y.ravel()], np.c_[(u - lens.cx) * lens.s, v - lens.cy]
        )
        if H is None:
            continue
        a, b = H[:, :2].T
        den = np.array([a[2] * b[2], a[2] ** 2 - b[2] ** 2])
        num = np.array([-a[:2] @ b[:2], b[:2] @ b[:2] - a[:2] @ a[:2]])
        if np.linalg.norm(den) > 1e-12:
            f2 = num @ den / (den @ den)
            if (0.15 * lens.d) ** 2 < f2 < (12 * lens.d) ** 2 and np.linalg.norm(
                den * f2 - num
            ) < 0.02 * (a[:2] @ a[:2]):
                samples.append(float(np.sqrt(f2)))
    return float(np.median(samples)) if samples else None


def calibrate(doc, req, w, h, aspect, lo, hi, *, grids=(), samples=()):
    require(
        isinstance(doc, dict)
        and set(doc)
        <= FIELDS
        | {"width", "height", "optics", "keys", "pairs", "lines", "order", "solve_axis", "solve_center"},
        "Unknown lens profile fields",
    )
    require(doc.get("width", w) == w and doc.get("height", h) == h, "Lens raster mismatch")
    warnings = []
    spec = dict(cx=(w - 1) / 2, cy=(h - 1) / 2, squeeze=aspect)
    spec.update(doc)
    for k in ("squeeze", "focal_px"):
        if req.get(k) is not None:
            spec[k] = req[k]
    mode = (
        req.get("optics")
        or doc.get("optics")
        or ("anamorphic" if spec["squeeze"] != 1 or any(k in spec for k in ("x", "y")) else "spherical")
    )
    keys = doc.get("keys", [])
    require(
        mode in ("anamorphic", "spherical") and isinstance(keys, list),
        "Use spherical or anamorphic optics and a list of keys",
    )
    require(
        all(
            isinstance(k, dict) and set(k) <= FIELDS | {"frame"} and type(k.get("frame")) is int
            for k in keys
        ),
        "Invalid animated lens keys",
    )
    if mode == "spherical":
        require(
            all(
                not any(np.any(k.get(axis, [])) for axis in ("x", "y")) and k.get("squeeze", 1) == 1
                for k in [spec, *keys]
            ),
            "Choose anamorphic optics for axis terms or squeeze",
        )
    if mode == "anamorphic" and "squeeze" not in doc and not req.get("squeeze") and aspect == 1:
        warnings.append("Anamorphic capture assumed already desqueezed. Confirm squeeze.")
    prior = "focal_px" in spec
    spec.setdefault("focal_px", float(w * spec["squeeze"]))
    p = normalize(spec, w, h)
    qc = dict(method="profile" if doc else "pinhole")
    lines = list(doc.get("lines", []))
    for grid in grids:
        lines.extend(grid.tolist() + grid.transpose(1, 0, 2).tolist())
    require(not doc.get("solve_axis") or mode == "anamorphic", "Choose anamorphic to fit a lens axis")
    if lines or doc.get("pairs"):
        require(not keys, "Calibrate each lens state separately before keyframing")
        p, stats = fit(
            p,
            w,
            h,
            mode,
            pairs=doc.get("pairs"),
            lines=lines,
            order=doc.get("order", 2),
            solve_axis=doc.get("solve_axis", False),
            solve_center=doc.get("solve_center", False),
        )
        qc = dict(stats, method="measurements", boards=len(grids))
        if qc["rms_px"] > 0.75:
            warnings.append("High lens fit residual. Inspect the grid and edge coverage.")
        if grids and not prior:
            f = board_focal(grids, Lens(p, w, h))
            if f:
                p["focal_px"] = f
                prior = True
                qc["grid_focal_px"] = f
    elif not doc and not req.get("no_auto_lens"):
        p, qc = automatic(p, w, h, samples, warnings)
        if mode == "anamorphic":
            warnings.append(
                "A grid or measured profile is needed to solve independent anamorphic terms."
            )
    qc["focal_source"] = "calibration" if prior or keys else "approximate"
    if not prior and not (keys and all("focal_px" in k for k in keys)):
        warnings.append(
            "Focal length approximated as desqueezed width. Supply measured focal_px or tilted grid."
        )
    profile = dict(p, width=w, height=h, optics=mode)
    if keys:
        keys = sorted(keys, key=lambda k: k["frame"])
        frames = [k["frame"] for k in keys]
        require(len(set(frames)) == len(frames), "Duplicate lens frame")
        states = [normalize({**p, **k}, w, h) for k in keys]
        profile["keys"] = keys

        def state(frame):
            j = min(len(keys) - 1, int(np.searchsorted(frames, frame)))
            if j == 0 or frame >= frames[-1]:
                return states[j]
            t = (frame - frames[j - 1]) / (frames[j] - frames[j - 1])
            return {
                k: ((1 - t) * np.asarray(states[j - 1][k]) + t * np.asarray(states[j][k])).tolist()
                for k in FIELDS
            }

        lenses = [Lens(state(f), w, h) for f in range(lo, hi + 1)]
    else:
        lenses = [Lens(p, w, h)]
    return lenses, profile, qc, warnings


def gate(w, h, lenses, ref, extra):
    """Cover every mapped edge of every frame at one fixed pinhole K."""
    require(0 <= extra <= 1, "Use overscan in [0,1] per side")
    base = lenses[ref if len(lenses) > 1 else 0]
    cw = w * base.s
    cx, cy = (base.cx + 0.5) * base.s - 0.5, base.cy
    bounds = np.array([0.0, 0.0, cw, h])
    xs = np.linspace(-0.5, w - 0.5, 2 * w + 1)
    ys = np.linspace(-0.5, h - 0.5, 2 * h + 1)
    u = np.r_[xs, xs, ys * 0 - 0.5, ys * 0 + w - 0.5]
    v = np.r_[xs * 0 - 0.5, xs * 0 + h - 0.5, ys, ys]
    error = 0.0
    for lens in lenses:
        # Validate interior as well as boundary.
        j, i = np.mgrid[0 : h - 1 : 41j, 0 : w - 1 : 61j]
        x, y = lens.inverse(i, j)
        a, b = lens.direct(x, y)
        error = max(error, float(np.hypot(a - i, b - j).max()))
        x, y = lens.inverse(u, v)
        x = (x - lens.cx) * (lens.s * base.f / lens.f) + cx + 0.5
        y = (y - lens.cy) * (base.f / lens.f) + cy + 0.5
        bounds = [
            min(bounds[0], x.min()),
            min(bounds[1], y.min()),
            max(bounds[2], x.max()),
            max(bounds[3], y.max()),
        ]
    require(error < 0.05, "Lens round-trip exceeds 0.05 pixel")
    L, T, R, B = (
        np.ceil(
            np.array([-bounds[0], -bounds[1], bounds[2], bounds[3]])
            + [extra * cw, extra * h] * 2
            - 1.0e-7
        )
        .astype(int)
        .tolist()
    )
    W, H = L + R, T + B
    require(
        max(W, H, w, h) < 32766 and W * H <= 250_000_000 and W * H <= 12 * cw * h,
        "Excessive lens overscan or unsupported remap size",
    )
    K = np.array([[base.f, 0.0, cx + L], [0.0, base.f, cy + T], [0.0, 0.0, 1.0]])
    return W, H, K, dict(width=W, height=H, nominal=[cw, h], origin=[L, T], roundtrip_max_px=error)


def write_exr(path, buffer, tag=None):
    import OpenImageIO as oiio

    h, w, c = buffer.shape
    spec = oiio.ImageSpec(w, h, c, oiio.FLOAT)
    spec.channelnames = list("RGBA"[:c])
    if tag:
        spec.attribute("oiio:ColorSpace", tag)
    spec.attribute("compression", "zip")
    out = oiio.ImageOutput.create(str(path))
    require(out and out.open(str(path), spec), f"Cannot open {path}")
    try:
        require(out.write_image(np.ascontiguousarray(buffer, np.float32)), f"Cannot write {path}")
    finally:
        require(out.close(), f"Cannot finalize {path}")


def maps(lens, w, h, W, H, K, root, suffix):
    """Pull maps. UV is lower-left origin with half-pixel centered samples."""
    f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    for raw in (True, False):
        rows, cols = (h, w) if raw else (H, W)
        sw, sh = (W, H) if raw else (w, h)
        result = np.empty((rows, cols, 2), np.float32)
        for start in range(0, rows, 128):
            y, x = np.mgrid[start : min(rows, start + 128), :cols].astype(np.float64)
            if raw:
                u, v = lens.inverse(x, y)
                a = (u - lens.cx) * (lens.s * f / lens.f) + cx
                b = (v - lens.cy) * (f / lens.f) + cy
                require(
                    a.min() >= -0.5 and b.min() >= -0.5 and a.max() <= W - 0.5 and b.max() <= H - 0.5,
                    "Invalid redistort gate",
                )
            else:
                u = (x - cx) * (lens.f / (lens.s * f)) + lens.cx
                v = (y - cy) * (lens.f / f) + lens.cy
                a, b = lens.direct(u, v)
                if not lens.identity:
                    _, _, A, B, C, D = lens.distort(*lens.local(u, v), True)
                    require(
                        np.all(A * D - B * C > 1e-5),
                        "Noninvertible lens in overscan. Reduce padding or refit.",
                    )
            result[start : start + len(a), :, 0] = a
            result[start : start + len(a), :, 1] = b
        rgba = np.empty((rows, cols, 4), np.float32)
        rgba[:, :, 0] = (result[:, :, 0] + 0.5) / sw
        rgba[:, :, 1] = 1 - (result[:, :, 1] + 0.5) / sh
        rgba[:, :, 2] = 0
        rgba[:, :, 3] = 1
        name = "redistort" if raw else "undistort"
        write_exr(root / f"{name}{suffix}.exr", rgba)
        del rgba
    x, y = result.transpose(2, 0, 1)
    return result, (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1)


def _pair_focal(a, b, K):
    """Focal candidates from rotation or nonplanar epipolar constraints.

    Reject flat objective functions. In particular a lateral dolly can provide
    a very good track with almost no information on the focal length.
    """
    from scipy.optimize import minimize_scalar

    center = K[:2, 2]
    focus = K[0, 0]
    a, b = (a - center) / focus, (b - center) / focus
    H, inliers = cv2.findHomography(a, b, cv2.RANSAC, 1.25 / focus)
    if H is None:
        return
    if inliers.mean() > 0.93:
        # A pure rotation makes K^-1 H K orthogonal up to a common scale.
        def objective(r):
            M = H * np.array([[1.0, 1.0, 1.0 / r], [1.0, 1.0, 1.0 / r], [r, r, 1.0]])
            s = np.linalg.svd(M, compute_uv=False)
            return (s[0] - s[-1]) / s[1]

        tolerance = 0.005
    elif inliers.mean() < 0.80:
        F, ok = cv2.findFundamentalMat(a, b, cv2.USAC_MAGSAC, 0.65 / focus, 0.999, 3000)
        if F is None or ok.mean() < 0.7:
            return

        # The nonzero singular values of K^T F K must agree.
        def objective(r):
            E = F * np.array([[r * r, r * r, r], [r * r, r * r, r], [r, r, 1.0]])
            s = np.linalg.svd(E, compute_uv=False)
            return (s[0] - s[1]) / s[0]

        tolerance = 0.008
    else:
        return
    fit = minimize_scalar(objective, bounds=(0.23, 4.0), method="bounded")
    r = fit.x
    if (
        fit.success
        and 0.26 < r < 3.8
        and fit.fun < tolerance
        and min(objective(r * 0.8), objective(r * 1.2)) > fit.fun + 0.003
    ):
        return float(r * focus)


def motion_focal(frames, masks, K):
    """Consensus across distinct baselines. Only one fixed-state lens is eligible."""
    n = len(frames)
    h, w = frames[0].shape[:2]
    size = min(1.0, 1280 / max(w, h))
    dim = round(w * size), round(h * size)
    k = K.copy()
    k[:2, :2] *= size
    k[:2, 2] = (k[:2, 2] + 0.5) * size - 0.5

    def gray(i):
        return cv2.resize(cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY), dim, interpolation=cv2.INTER_AREA)

    def valid(i):
        raw = cv2.resize(masks[i].astype(np.uint8) * 255, dim, interpolation=cv2.INTER_AREA)
        return cv2.erode((raw == 0).astype(np.uint8), np.ones((9, 9), np.uint8))

    estimates = []
    starts = set()
    for i in np.linspace(0, max(n - 3, 0), min(6, max(1, n - 2))).round().astype(int):
        left = gray(i)
        corners = cv2.goodFeaturesToTrack(left, 650, 0.01, 6, mask=valid(i))
        if corners is None or len(corners) < 48:
            continue
        a = corners[:, 0, :]
        for j in sorted({i + 3, i + 9, i + 21, n - 1}):
            if j >= n or j == i:
                continue
            right = gray(j)
            b, s, _ = cv2.calcOpticalFlowPyrLK(left, right, a, None)
            back, t, _ = cv2.calcOpticalFlowPyrLK(right, left, b, None)
            ix, iy = np.rint(b).astype(int).T
            use = (
                (s * t).ravel().astype(bool)
                & (np.linalg.norm(back - a, axis=1) < 0.6)
                & (ix >= 0)
                & (iy >= 0)
                & (ix < dim[0])
                & (iy < dim[1])
            )
            use[use] = valid(j)[iy[use], ix[use]].astype(bool)
            if use.sum() < 48 or np.median(np.linalg.norm((b - a)[use], axis=1)) < 6:
                continue
            f = _pair_focal(a[use], b[use], k)
            if f:
                starts.add(i)
                estimates.append(f / size)
    if len(estimates) < 3 or len(starts) < 2:
        return
    middle = float(np.median(estimates))
    spread = float(np.percentile(np.abs(np.array(estimates) / middle - 1), 70))
    if spread < 0.075:
        return dict(estimate_px=middle, pairs=len(estimates), relative_spread=spread)
