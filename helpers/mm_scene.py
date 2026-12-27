"""Camera-aligned projection meshes in OpenCV world coordinates.

A vertex is a visible surface sample. Unseen backsides and unsupported pixels
remain missing. Textures use the same display RGB as the matchmove input.
"""

import math
from pathlib import Path
import re

import cv2
import numpy as np


def _good(z):
    # The grade worker uses 1e6 to encode infinity.
    return np.isfinite(z) & (z > 0) & (z < 1_000_000)


def _lift(x, y, z, K, pose):
    image = np.stack((x * z, y * z, z), axis=-1)
    return (image @ (pose[:3, :3] @ np.linalg.inv(K)).T + pose[:3, 3]).astype(np.float32)


def _project(xyz, K, pose):
    uvz = (xyz - pose[:3, 3]) @ (pose[:3, :3] @ K.T)
    z = uvz[:, 2]
    return uvz[:, :2] / np.where(z[:, None] > 0, z[:, None], 1), z


def _coordinates(xy, z, shape):
    h, w = shape
    x, y = xy.T
    valid = _good(z) & (x >= -1e-4) & (x <= w - 1 + 1e-4) & (y >= -1e-4) & (y <= h - 1 + 1e-4)
    return (
        valid,
        np.clip(x, 0, w - 1).round().astype(np.int32),
        np.clip(y, 0, h - 1).round().astype(np.int32),
    )


def _write(root, name, image, alpha=None):
    if alpha is not None:
        image = np.dstack((image[:, :, ::-1], alpha))
        image[alpha == 0, :3] = 0
    rel = f"projections/{name}.png"
    if not cv2.imwrite(str(root / rel), image, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
        raise OSError(f"Cannot write {rel}")
    return rel


def _sparse_surface(shape, points, K, pose):
    """Perspective-correct interpolation only inside supported triangles."""
    from scipy.spatial import Delaunay, QhullError

    result = np.zeros(shape, np.float32)
    xyz = np.asarray(points, np.float64).reshape(-1, 3)
    xy, z = _project(xyz[np.isfinite(xyz).all(axis=1)], K, pose)
    keep, x, y = _coordinates(xy, z, shape)
    if keep.sum() < 3:
        return result
    # Prefer the nearest of several landmarks landing on one pixel.
    order = np.flatnonzero(keep)[np.argsort(z[keep])]
    _, pick = np.unique((y * shape[1] + x)[order], return_index=True)
    ids = order[pick]
    xy, z = xy[ids], z[ids]
    try:
        tri = Delaunay(xy)
    except QhullError:
        return result
    corners = tri.simplices
    distances = z[corners]
    edges = xy[corners] - xy[corners[:, [1, 2, 0]]]
    supported = (distances.max(axis=1) < 1.35 * distances.min(axis=1)) & (
        (edges**2).sum(axis=2).max(axis=1) <= (0.4 * math.hypot(*shape)) ** 2
    )
    h, w = shape
    for top in range(0, h, 96):
        yy, xx = np.mgrid[top : min(h, top + 96), :w]
        query = np.column_stack((xx.ravel(), yy.ravel()))
        indices = tri.find_simplex(query)
        ok = (indices >= 0) & supported[indices]
        t = indices[ok]
        transform = tri.transform[t]
        uv = np.einsum("ijk,ik->ij", transform[:, :2], query[ok] - transform[:, 2])
        weights = np.c_[uv, 1 - uv.sum(axis=1)]
        result[yy.ravel()[ok], xx.ravel()[ok]] = 1 / (weights / distances[t]).sum(axis=1)
    return result


def _splat(target, needs, depth, exclude, K, relative):
    """Z-buffer foreground-free sources into absent reference regions in bands."""
    h, w = target.shape
    A = (K @ relative[:3, :3] @ np.linalg.inv(K)).astype(np.float32)
    b = (K @ relative[:3, 3]).astype(np.float32)
    x = np.arange(w, dtype=np.float32)[None, :]
    for top in range(0, h, 96):
        sl = slice(top, min(h, top + 96))
        y = np.arange(sl.start, sl.stop, dtype=np.float32)[:, None]
        d = depth[sl]
        valid = _good(d) & ~exclude[sl]
        d = np.where(valid, d, 0)
        z = (A[2, 0] * x + A[2, 1] * y + A[2, 2]) * d + b[2]
        valid &= _good(z)
        inv = 1 / np.where(valid, z, 1)
        # Round half pixels consistently. Round-to-even would skip half the
        # destination columns for a pure half-pixel translation.
        u = np.floor(0.5 + ((A[0, 0] * x + A[0, 1] * y + A[0, 2]) * d + b[0]) * inv)
        v = np.floor(0.5 + ((A[1, 0] * x + A[1, 1] * y + A[1, 2]) * d + b[1]) * inv)
        valid &= (u >= 0) & (v >= 0) & (u < w) & (v < h)
        a, c = v[valid].astype(np.int32), u[valid].astype(np.int32)
        use = needs[a, c]
        np.minimum.at(target, (a[use], c[use]), z[valid][use])


def _project_clean(
    image,
    coverage,
    valid,
    zmap,
    K,
    poses,
    reference,
    frames,
    masks,
    depths,
    emit,
    originals,
    linear,
    source_valid,
):
    """Inverse projection with a four-tap visibility test, nearest time first."""
    h, w = zmap.shape
    pending = valid & ~coverage & _good(zmap)
    remaining = int(pending.sum())
    counts = {}
    for i in sorted(range(len(frames)), key=lambda t: abs(t - reference)):
        if not remaining:
            break
        if i == reference:
            continue
        emit(f"Clean projection {i+1}/{len(frames)}")
        rgb, exclude = frames[i], masks[i]
        src = originals[i] if linear is not None else None
        depth = depths[i] if depths is not None else None
        added = 0
        for top in range(0, h, 64):
            y, x = np.nonzero(pending[top : top + 64])
            if not len(y):
                continue
            y += top
            xyz = _lift(x, y, zmap[y, x], K, poses[reference])
            uv, z = _project(xyz, K, poses[i])
            ok = _coordinates(uv, z, (h, w))[0]
            u, v = np.clip(uv, (0, 0), (w - 1, h - 1)).T
            # Suppress floating point noise at integral pixels and image borders.
            u = np.where(abs(u - u.round()) < 1e-4, u.round(), u)
            v = np.where(abs(v - v.round()) < 1e-4, v.round(), v)
            color = np.zeros((len(y), 3), np.float32)
            if linear is not None:
                scene = np.zeros_like(color)
            x0, y0 = u.astype(np.int32), v.astype(np.int32)
            for bx, wx in ((x0, 1 - u + x0), (np.minimum(x0 + 1, w - 1), u - x0)):
                for by, wy in ((y0, 1 - v + y0), (np.minimum(y0 + 1, h - 1), v - y0)):
                    weight = wx * wy
                    observed = source_valid[by, bx] & ~exclude[by, bx]
                    if depth is not None:
                        d = depth[by, bx]
                        observed &= _good(d) & (np.abs(d - z) <= 0.045 * z)
                    ok &= observed | (weight == 0)
                    color += rgb[by, bx] * weight[:, None]
                    if linear is not None:
                        scene += src[by, bx] * weight[:, None]
            if linear is not None:
                linear[y[ok], x[ok]] = scene[ok]
            image[y[ok], x[ok]] = np.rint(color[ok]).astype(np.uint8)
            coverage[y[ok], x[ok]] = True
            pending[y[ok], x[ok]] = False
            added += int(ok.sum())
        if added:
            counts[i] = added
            remaining -= added
    return counts


def _remap(faces, count):
    """Compact a bounded grid in linear time without sorting all face corners."""
    used = np.zeros(count, bool)
    used[faces] = True
    ids = np.flatnonzero(used)
    index = np.empty(count, np.int32)
    index[ids] = np.arange(len(ids), dtype=np.int32)
    return ids, index[faces]


def _refine_edges(samples, cols, rows, selected, stats, budget):
    """Refine mixed grid cells down to measured pixel boundaries.

    Repeatedly split a mixed sample rectangle between pixel centers. Each child
    owns its side of that boundary, even when only one pixel wide. Different
    depth layers can therefore meet in projection without sharing a 3D edge.
    """
    y, x = np.nonzero(selected)
    stats.update(mixed_cells=len(x), skipped_regions=0, edge_quads=0)
    if not len(x):
        return None
    # Keep a hard limit on both geometry and intermediate search work.
    # Oversized requests leave holes, never faces joining unsupported layers.
    limit = budget // 4
    stats["skipped_regions"] += max(0, len(x) - limit)
    x, y = x[:limit], y[:limit]
    left, right, top, bottom = cols[x], cols[x + 1], rows[y], rows[y + 1]
    pending = np.column_stack((left, right, top, bottom, left, right, top, bottom)).astype(np.int32)
    output = []
    while len(pending):
        l, r, t, b, x0, x1, y0, y1 = pending.T
        w, h = (r - l + 1), (b - t + 1)
        size = w * h
        # Bound reductions to a few scanline strips even on large gates.
        total = np.cumsum(size)
        lo = np.empty(len(size), np.float32)
        hi = np.empty_like(lo)
        first = 0
        while first < len(size):
            last = max(
                first + 1, int(np.searchsorted(total, total[first] - size[first] + 262144, side="right"))
            )
            chunk = slice(first, last)
            if size[first] > 262144:
                region = samples[t[first] : b[first] + 1, l[first] : r[first] + 1]
                lo[first], hi[first] = region.min(), region.max()
            else:
                start = total[chunk] - size[chunk] - (total[first] - size[first])
                idx = np.repeat(np.arange(first, last), size[chunk])
                offset = np.arange(len(idx)) - start[idx - first]
                z = samples[t[idx] + offset // w[idx], l[idx] + offset % w[idx]]
                lo[chunk] = np.minimum.reduceat(z, start)
                hi[chunk] = np.maximum.reduceat(z, start)
            first = last
        good = (lo > 0) & (hi <= lo * 1.18)
        if good.any():
            output.append(pending[good])
            limit -= int(good.sum())
        mixed = (hi > 0) & ~good
        if not mixed.any():
            break
        # Pixel coordinates of outer cell boundaries are integers. Child
        # bounds are represented by inclusive first and last sample indices.
        L, R, T, B, x0, x1, y0, y1 = pending[mixed].T
        u, v = (L + R) // 2, (T + B) // 2
        children = []
        for l, r in ((L, u), (u + 1, R)):
            for t, b in ((T, v), (v + 1, B)):
                keep = (l <= r) & (t <= b)
                children.append(np.column_stack((l, r, t, b, x0, x1, y0, y1))[keep])
        pending = np.concatenate(children)
        stats["skipped_regions"] += max(0, len(pending) - limit)
        pending = pending[:limit]
    if not output:
        return None
    l, r, t, b, x0, x1, y0, y1 = np.concatenate(output).T
    stats["edge_quads"] = len(l)
    u = np.maximum(l - 0.5, x0)
    v = np.maximum(t - 0.5, y0)
    s = np.minimum(r + 0.5, x1)
    q = np.minimum(b + 0.5, y1)
    x = np.column_stack((u, s, u, s)).ravel()
    y = np.column_stack((v, v, q, q)).ravel()
    z = np.column_stack((samples[t, l], samples[t, r], samples[b, l], samples[b, r])).ravel()
    faces = (
        4 * np.arange(len(l), dtype=np.int32)[:, None] + np.array([0, 2, 1, 1, 2, 3], np.int32)
    ).reshape(-1, 3)
    return x, y, z, faces


def _grid(zmap, allowed, step, box=None, *, edges=None, edge_budget=1_000_000):
    """Conservative grid without faces over occluders, voids or depth cliffs."""
    h, w = allowed.shape
    l, t, right, bottom = box or (0, 0, w, h)
    if right - l < 2 or bottom - t < 2:
        return None
    cols = np.r_[np.arange(l, right - 1, step), right - 1]
    rows = np.r_[np.arange(t, bottom - 1, step), bottom - 1]
    # Check every pixel in a cell. Looking just at its corners bridges thin gaps.
    region = np.s_[t:bottom, l:right]
    d = zmap[region]
    samples = np.where(allowed[region] & _good(d), d, 0).astype(np.float32, copy=False)
    cell = np.ix_(rows[:-1] - t, cols[:-1] - l)
    footprint = np.ones((min(step + 1, bottom - t), min(step + 1, right - l)), np.uint8)
    lo = cv2.erode(samples, footprint, anchor=(0, 0))[cell]
    hi = cv2.dilate(samples, footprint, anchor=(0, 0))[cell]
    good = (lo > 0) & (hi <= lo * 1.18)
    y, x = np.nonzero(good)
    tl = y * len(cols) + x
    bl = tl + len(cols)
    faces = np.vstack((np.c_[tl, bl, tl + 1], np.c_[tl + 1, bl, bl + 1])).astype(np.int32)
    ids, faces = _remap(faces, len(cols) * len(rows))
    xx, yy = cols[ids % len(cols)], rows[ids // len(cols)]
    zz = zmap[yy, xx]
    if edges is not None:
        refined = _refine_edges(samples, cols - l, rows - t, ~good & (hi > 0), edges, edge_budget)
        if refined is not None:
            u, v, z, tris = refined
            faces = np.vstack((faces, tris + len(xx)))
            xx, yy, zz = np.r_[xx, u + l], np.r_[yy, v + t], np.r_[zz, z]
    return (xx, yy, zz, faces) if len(faces) else None


def _perimeter(x, y, bounds):
    """Project boundary pixels up to their outer edges after sampling depth."""
    l, t, w, h = bounds
    x = x + 0.5 * (x == l + w - 1) - 0.5 * (x == l)
    y = y + 0.5 * (y == t + h - 1) - 0.5 * (y == t)
    return x, y


def _compact(faces, z, *, novel=None):
    corners = z[faces]
    ok = corners.max(axis=1) <= 1.18 * corners.min(axis=1)
    if novel is not None:
        ok &= novel[faces].any(axis=1)
    return _remap(faces[ok], len(z))


def _fused(x, y, z, K, poses, reference, depths, masks, indices):
    """Combine reprojection-consistent camera depths along each reference ray."""
    xyz = _lift(x, y, z, K, poses[reference])
    total = z.astype(np.float64)
    hits = np.ones(len(z), np.int32)
    for i in indices:
        if i == reference:
            continue
        uv, predicted = _project(xyz, K, poses[i])
        depth = depths[i]
        ok, a, b = _coordinates(uv, predicted, depth.shape)
        d = depth[b, a]
        ok &= ~masks[i][b, a] & _good(d) & (abs(d - predicted) < 0.04 * predicted)
        # Z_i = ray_slope * Z_ref + offset, even with camera rotation.
        offset = (poses[reference, :3, 3] - poses[i, :3, 3]) @ poses[i, :3, 2]
        ok &= (predicted - offset) > 1e-6
        total[ok] += z[ok] * (d[ok] - offset) / (predicted[ok] - offset)
        hits[ok] += 1
    return (total / hits).astype(np.float32), int((hits > 1).sum())


def _mesh(name, xyz, faces, x, y, shape, texture, *, bounds=None):
    l, t, w, h = bounds or (0, 0, shape[1], shape[0])
    uv = np.column_stack(((x - l + 0.5) / w, 1 - (y - t + 0.5) / h)).astype(np.float32)
    return dict(name=name, vertices=xyz, faces=faces, uv=uv, texture=texture, samples=None)


def _patches(root, frames, masks, depths, K, poses, step, reference, indices, zmap, valid, emit, stats):
    """Add sheet fragments for surfaces demonstrably unseen in previous cameras."""
    saved, patches = [], []
    h, w = valid.shape
    # Start at the most distant viewpoints. Otherwise the quantized
    # coverage of a narrow sliver can suppress a better, wider reveal.
    budget = 1_000_000
    # A mesh-stride buffer discards thin disocclusions near building edges.
    # Limit occupancy to four million cells per view, independent of stride.
    bucket = math.ceil(math.sqrt(w * h / 4_000_000))
    for i in sorted(indices, key=lambda j: -np.linalg.norm(poses[j, :3, 3] - poses[reference, :3, 3])):
        if i == reference:
            continue
        emit(f"Additional surfaces {i+1}/{len(frames)}")
        d = depths[i]
        allowed = valid & ~masks[i]
        detail = {}
        grid = _grid(d, allowed, step, edges=detail, edge_budget=budget)
        budget -= 4 * detail.get("edge_quads", 0)
        stats["skipped_regions"] = stats.get("skipped_regions", 0) + detail.get("skipped_regions", 0)
        stats["patch_quads"] = stats.get("patch_quads", 0) + detail.get("edge_quads", 0)
        if grid is None:
            continue
        x, y, z, faces = grid
        # For visibility, sample the actual centers supporting each refined
        # quad. Rounding a half-pixel edge can land in the adjacent void.
        count = 4 * detail.get("edge_quads", 0)
        if count:
            u, v = x.copy(), y.copy()
            u[-count:] = np.round(u[-count:] + np.tile([0.1, -0.1, 0.1, -0.1], count // 4))
            v[-count:] = np.round(v[-count:] + np.tile([0.1, 0.1, -0.1, -0.1], count // 4))
        else:
            u, v = x, y
        xyz = _lift(u, v, z, K, poses[i])
        uv, pred = _project(xyz, K, poses[reference])
        ok, a, b = _coordinates(uv, pred, valid.shape)
        # Background newly revealed from behind a nearer occluder is a new layer.
        # Avoid drawing an extra sheet in front of an observed surface on noisy Z.
        novel = ~ok | ~_good(zmap[b, a]) | (pred > 1.12 * zmap[b, a])
        for cam, buffer in saved:
            uv, pred = _project(xyz, K, poses[cam])
            ok, a, b = _coordinates(uv, pred, valid.shape)
            earlier = buffer[
                np.minimum(((b + bucket // 2) // bucket), buffer.shape[0] - 1),
                np.minimum(((a + bucket // 2) // bucket), buffer.shape[1] - 1),
            ]
            novel &= ~(ok & _good(earlier) & (pred <= 1.12 * earlier))
        ids, tris = _compact(faces, z, novel=novel)
        if not len(ids):
            continue
        buffer = np.zeros(((h - 1) // bucket + 2, (w - 1) // bucket + 2), np.float32)
        x, y = x[ids], y[ids]
        buffer[
            ((v[ids] + bucket // 2) // bucket).astype(int),
            ((u[ids] + bucket // 2) // bucket).astype(int),
        ] = z[ids]
        saved.append((i, buffer))
        l, t = max(0, math.floor(x.min()) - 1), max(0, math.floor(y.min()) - 1)
        r, b = min(w, math.ceil(x.max()) + 2), min(h, math.ceil(y.max()) + 2)
        x, y = _perimeter(x, y, (0, 0, w, h))
        surface = _lift(x, y, z[ids], K, poses[i])
        region = np.s_[t:b, l:r]
        name = f"patch_{i:04d}"
        texture = _write(root, name, frames[i][region], 255 * allowed[region].astype(np.uint8))
        patches.append(_mesh(name, surface, tris, x, y, (h, w), texture, bounds=(l, t, r - l, b - t)))
    return patches


def _linear_exr(root, linear, coverage, plate_space):
    """Preserve signed/HDR original RGB, including the unmodified reference pixels."""
    import OpenImageIO as oiio

    h, w = coverage.shape
    rel = "projections/clean.exr"
    path = str(root / rel)
    spec = oiio.ImageSpec(w, h, 4, oiio.FLOAT)
    spec.channelnames = ["R", "G", "B", "A"]
    spec.alpha_channel = 3
    if plate_space:
        spec.attribute("oiio:ColorSpace", plate_space)
    out = oiio.ImageOutput.create(path)
    if not out or not out.open(path, spec):
        raise OSError("Cannot create linear clean plate")
    try:
        for start in range(0, h, 64):
            end = min(start + 64, h)
            rows = slice(start, end)
            pixels = np.dstack((linear[rows], coverage[rows]))
            pixels[~coverage[rows], :3] = 0
            if not np.isfinite(pixels).all() or not out.write_scanlines(start, end, 0, pixels):
                raise ValueError("Invalid or unwritable linear clean plate")
    finally:
        if not out.close():
            raise OSError("Incomplete linear clean plate")
    return rel


def _reference(
    root,
    frames,
    masks,
    depths,
    K,
    poses,
    points,
    valid,
    reference,
    first,
    clean,
    emit,
    originals,
    source_valid,
    plate_space,
):
    coverage = valid & ~masks[reference]
    original = coverage.copy()
    rgb = frames[reference].copy()
    if depths is None:
        zmap = _sparse_surface(valid.shape, points, K, poses[reference])
    else:
        z = depths[reference]
        zmap = np.where(coverage & _good(z), z, 0).astype(np.float32)
    qc = {}
    if clean:
        linear = None if originals is None else np.array(originals[reference], np.float32, copy=True)
        if depths is not None:
            need = valid & ~coverage
            if need.any():
                zmap[need] = np.inf
                into_ref = np.linalg.inv(poses[reference])
                for i in range(len(poses)):
                    if i == reference:
                        continue
                    emit(f"Reconstruct masked surfaces {i+1}/{len(poses)}")
                    _splat(zmap, need, depths[i], ~source_valid | masks[i], K, into_ref @ poses[i])
                zmap[~_good(zmap)] = 0
        # A rotating camera with a fixed center observes the same ray at
        # any distance. Use unit rays for color, never for mesh vertices.
        rotate = depths is None and np.max(np.abs(poses[:, :3, 3] - poses[reference, :3, 3])) < 1e-10
        rays = np.ones_like(zmap) if rotate else zmap
        sources = _project_clean(
            rgb,
            coverage,
            valid,
            rays,
            K,
            poses,
            reference,
            frames,
            masks,
            depths,
            emit,
            originals,
            linear,
            source_valid,
        )
        holes = valid & ~coverage
        revealed = coverage & ~original
        qc = dict(
            covered_pixels=int(coverage.sum()),
            masked_pixels=int((valid & ~original).sum()),
            holes_pixels=int(holes.sum()),
            revealed_pixels=int(revealed.sum()),
            source_pixels={str(first + i): n for i, n in sources.items()},
            coverage=_write(root, "coverage", coverage.astype(np.uint8) * 255),
            holes=_write(root, "holes", holes.astype(np.uint8) * 255),
            revealed=_write(root, "revealed", revealed.astype(np.uint8) * 255),
            occlusion=(
                "depth_checked"
                if depths is not None
                else "rotation_only" if rotate else "sparse_interpolation_mask_only"
            ),
        )
        if linear is not None:
            qc["original_rgb"] = _linear_exr(root, linear, coverage, plate_space)
    zmap[~coverage] = 0
    texture = _write(root, "background", rgb, coverage.astype(np.uint8) * 255)
    return zmap, texture, qc


def _support(actor, depth, valid):
    return valid & (actor >= 0.5) & _good(depth)


def _track_surface(prev, current, previous_xy, initial, allowed):
    """Bidirectional LK over the matte, seeded by the observed change of bounds."""
    params = dict(
        winSize=(17, 17),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 25, 0.03),
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
    )
    forward, status, _ = cv2.calcOpticalFlowPyrLK(prev, current, previous_xy, initial.copy(), **params)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(current, prev, forward, previous_xy.copy(), **params)
    ok = status.ravel().astype(bool) & reverse.ravel().astype(bool)
    ok &= np.linalg.norm(back - previous_xy, axis=1) < 1.0
    h, w = current.shape
    ok &= np.isfinite(forward).all(axis=1)
    x, y = (
        np.clip(np.where(ok[:, None], forward, initial), (0, 0), (w - 1, h - 1))
        .round()
        .astype(np.int32)
        .T
    )
    ok &= allowed[y, x]
    ok &= ((forward >= 0) & (forward <= [w - 1, h - 1])).all(axis=1)
    return np.where(ok[:, None], forward, initial), ok


def _kabsch(a, b):
    """Least squares rigid alignment. Planar data is fine, collinear is not."""
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    u, s, vt = np.linalg.svd((a - ca).T @ (b - cb))
    if s[1] <= 1e-4 * s[0]:
        return None
    if np.linalg.det(vt.T @ u.T) < 0:
        vt[-1] *= -1
    R = vt.T @ u.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = cb - R @ ca
    return T


def _rigid_fit(xyz, xy, tracked, depth, allowed, K, pose):
    """Estimate world-from-anchor motion without a scale or guessed bbox tracks."""
    ids = np.flatnonzero(tracked)
    stats = dict(
        tracks=len(ids), inliers=0, coverage=None, rmse_world=None, rmse_px=None, world_from_anchor=None
    )

    def reject(why):
        stats["status"] = why
        return None, stats

    if len(ids) < max(6, 0.08 * len(xyz)):
        return reject("insufficient_tracks")
    a = xyz[ids].astype(np.float64)
    uv = xy[ids]
    x, y = uv.round().astype(np.int32).T
    z = depth[y, x]
    b = _lift(uv[:, 0], uv[:, 1], z, K, pose).astype(np.float64)
    span = np.linalg.norm(np.ptp(np.percentile(a, [5, 95], axis=0), axis=0))
    tolerance = max(0.025 * span, 1.5 * np.median(z) / min(K[0, 0], K[1, 1]))
    pixels = max(2.0, 0.012 * np.linalg.norm(np.ptp(uv, axis=0)))
    stats["tolerance_world"] = float(tolerance)

    def transform(T, p):
        return p @ T[:3, :3].T + T[:3, 3]

    def errors(T, idx):
        dest = transform(T, a[idx])
        projected, tz = _project(dest, K, pose)
        dist = np.linalg.norm(dest - b[idx], axis=1)
        err = np.linalg.norm(projected - uv[idx], axis=1)
        return (dist <= tolerance) & (err <= pixels) & _good(tz), dist, err

    # Score hypotheses on a fixed, bounded subset, refine on all observations.
    rng = np.random.default_rng(42)
    subset = rng.choice(len(a), min(512, len(a)), replace=False)
    best = None
    score = 0
    for _ in range(96):
        sample = rng.choice(len(a), 3, replace=False)
        T = _kabsch(a[sample], b[sample])
        if T is None:
            continue
        hits = int(errors(T, subset)[0].sum())
        if hits > score:
            best, score = T, hits
            if score >= 0.96 * len(subset):
                break
    if best is None:
        return reject("degenerate_fit")
    for i in range(3):
        keep, dist, err = errors(best, slice(None))
        stats["inliers"] = int(keep.sum())
        if keep.sum() < max(6, 0.35 * len(a), 0.08 * len(xyz)):
            return reject("insufficient_consensus")
        if i != 2:
            best = _kabsch(a[keep], b[keep])
            if best is None:
                return reject("degenerate_fit")
    stats.update(
        rmse_world=float(np.sqrt(np.mean(dist[keep] ** 2))),
        rmse_px=float(np.sqrt(np.mean(err[keep] ** 2))),
    )
    moved = transform(best, xyz)
    uvz, zpred = _project(moved, K, pose)
    ok, xx, yy = _coordinates(uvz, zpred, depth.shape)
    ok &= allowed[yy, xx] & (np.abs(zpred - depth[yy, xx]) <= 2 * tolerance)
    stats["coverage"] = float(ok.mean())
    if stats["coverage"] < 0.55:
        return reject("poor_mask_depth_support")
    stats.update(status="fitted", world_from_anchor=best.tolist())
    return (moved, uvz.astype(np.float32), ok), stats


def _rigid_animation(
    visible,
    tracked,
    anchor,
    anchor_xy,
    xyz,
    frames,
    sequence,
    depths,
    K,
    poses,
    boxes,
    areas,
    valid,
    first,
    name,
    emit,
):
    """Propagate only observed correspondences. Re-acquire from anchor after a gap."""
    n = len(poses)
    anchor_gray = cv2.cvtColor(frames[anchor], cv2.COLOR_RGB2GRAY)
    all_points = np.ones(len(xyz), bool)
    stats = {
        str(first + anchor): dict(
            status="anchor",
            world_from_anchor=np.eye(4).tolist(),
            coverage=1.0,
            rmse_world=0.0,
            rmse_px=0.0,
            tracks=0,
            inliers=0,
        )
    }
    for direction in (1, -1):
        previous, old_xy, support = anchor, anchor_xy, all_points
        gray = anchor_gray
        for i in range(anchor + direction, n if direction > 0 else -1, direction):
            emit(f"Rigid actor {name} {i+1}/{n}")
            key = str(first + i)
            if areas[i] < 6:
                stats[key] = dict(
                    status="absent",
                    world_from_anchor=None,
                    coverage=0.0,
                    rmse_world=None,
                    rmse_px=None,
                    tracks=0,
                    inliers=0,
                )
            else:
                cur = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)
                allowed = _support(sequence[i], depths[i], valid)
                left, top, w, h = boxes[previous]
                l, t, width, height = boxes[i]
                uv = (old_xy[support] - (left, top)) / np.maximum((w - 1, h - 1), 1)
                guess = ((l, t) + uv * (width - 1, height - 1)).astype(np.float32)
                xy = np.zeros_like(anchor_xy)
                good = np.zeros_like(all_points)
                xy[support], good[support] = _track_surface(gray, cur, old_xy[support], guess, allowed)
                tracked[i] = int(good.sum())
                result, stats[key] = _rigid_fit(xyz, xy, good, depths[i], allowed, K, poses[i])
                if result is not None:
                    _, old_xy, support = result
                    visible[i] = True
                    gray, previous = cur, i
                    continue
            previous, old_xy, support = anchor, anchor_xy, all_points
            gray = anchor_gray
    return stats


def _actor(
    root, name, sequence, frames, depths, K, poses, valid, first, reference, step, count, emit, rigid
):
    """Track only the visible side of a moving subject. Never infer a hidden rig."""
    if depths is None:
        return None, dict(status="requires_depth")
    n = len(poses)
    boxes, areas = [], []
    for i in range(n):
        live = _support(sequence[i], depths[i], valid).astype(np.uint8)
        boxes.append(cv2.boundingRect(live))
        areas.append(cv2.countNonZero(live))
    candidates = sorted(range(n), key=lambda i: (-areas[i], abs(i - reference)))
    mesh = None
    for anchor in candidates:
        if areas[anchor] < 4:
            break
        l, t, w, h = boxes[anchor]
        # Bound animated vertex storage for long timelines and multiple actors.
        stride = max(
            min(step, max(1, min(w, h) // 12)), math.ceil(math.sqrt(w * h * n * count / 5_000_000))
        )
        d = depths[anchor]
        alpha = sequence[anchor]
        allowed = _support(alpha, d, valid)
        grid = _grid(d, allowed, stride, (l, t, l + w, t + h))
        if grid is None:
            continue
        x, y, z, faces = grid
        ids, tris = _compact(faces, z)
        if not len(ids):
            continue
        x, y, z = x[ids], y[ids], z[ids]
        xyz = _lift(x, y, z, K, poses[anchor])
        region = np.s_[t : t + h, l : l + w]
        material = _write(
            root,
            name,
            frames[anchor][region],
            np.rint(255 * np.clip(alpha[region], 0, 1) * valid[region]).astype(np.uint8),
        )
        mesh = _mesh(name, xyz, tris, x, y, valid.shape, material, bounds=boxes[anchor])
        break
    if mesh is None:
        return None, dict(status="insufficient_surface_support")
    visible, tracked = [False] * n, [None] * n
    rejected = {}
    visible[anchor] = True
    anchor_xy = np.column_stack((x, y)).astype(np.float32)
    info = dict(
        anchor_frame=first + anchor,
        mesh_step=stride,
        vertices=len(xyz),
        triangles=len(tris),
        tracked_vertices=tracked,
        rejected=rejected,
    )
    if rigid:
        estimates = _rigid_animation(
            visible,
            tracked,
            anchor,
            anchor_xy,
            xyz,
            frames,
            sequence,
            depths,
            K,
            poses,
            boxes,
            areas,
            valid,
            first,
            name,
            emit,
        )
        # Estimate motion on the conservative interior grid. Refine the
        # silhouette only after fitting so thousands of extra edge vertices
        # cannot bias a solve or contribute spurious background tracks.
        extra = min(1_000_000, max(0, 5_000_000 // (n * count) - len(xyz)))
        edges = {}
        info.update(tracking_vertices=len(xyz), edge_refinement=edges)
        x, y, z, tris = _grid(d, allowed, stride, (l, t, l + w, t + h), edges=edges, edge_budget=extra)
        x, y = _perimeter(x, y, boxes[anchor])
        xyz = _lift(x, y, z, K, poses[anchor])
        mesh = _mesh(name, xyz, tris, x, y, valid.shape, material, bounds=boxes[anchor])
        samples = np.empty((n, len(xyz), 3), np.float32)
        samples[:] = xyz.mean(axis=0)
        for i, shown in enumerate(visible):
            if shown:
                T = np.asarray(estimates[str(first + i)]["world_from_anchor"])
                samples[i] = xyz @ T[:3, :3].T + T[:3, 3]
        mesh.update(samples=samples, visible=visible)
        info.update(
            vertices=len(xyz),
            triangles=len(tris),
            status="rigid_surface_proxy",
            rigid_frames=estimates,
            hidden_frames=[first + i for i, v in enumerate(visible) if not v],
        )
        for frame, data in estimates.items():
            if data["world_from_anchor"] is None:
                rejected[frame] = data["status"]
        return mesh, info
    # Invisible samples collapse to one point even in formats without visibility.
    samples = np.empty((n, len(xyz), 3), np.float32)
    samples[:] = xyz.mean(axis=0)
    samples[anchor] = xyz
    mesh.update(samples=samples, visible=visible)
    anchor_uv = (anchor_xy - (l, t)) / np.maximum((w - 1, h - 1), 1)
    anchor_gray = cv2.cvtColor(frames[anchor], cv2.COLOR_RGB2GRAY)
    for direction in (1, -1):
        previous, old_xy = anchor_gray, anchor_xy
        for i in range(anchor + direction, n if direction > 0 else -1, direction):
            emit(f"Actor {name} {i+1}/{n}")
            if areas[i] < 4:
                previous = None
                continue
            left, top, width, height = boxes[i]
            cur = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)
            d = depths[i]
            allowed = _support(sequence[i], d, valid)
            guess = ((left, top) + anchor_uv * (width - 1, height - 1)).astype(np.float32)
            if previous is None:
                xy, hits = guess, 0
            else:
                xy, ok = _track_surface(previous, cur, old_xy, guess, allowed)
                hits = int(ok.sum())
            a, b = xy.round().astype(np.int32).T
            unsupported = ~allowed[b, a]
            if unsupported.any():
                # Snap short contour misses only. A major silhouette change
                # suspends this proxy rather than folding it across the scene.
                cut = allowed[top : top + height, left : left + width]
                dist, labels = cv2.distanceTransformWithLabels(
                    (~cut).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
                )
                ua, ub = a[unsupported] - left, b[unsupported] - top
                if dist[ub, ua].max() > max(2, 0.12 * min(width, height)):
                    rejected[str(first + i)] = "silhouette_change"
                    previous = None
                    continue
                vy, vx = np.nonzero(cut)
                lookup = np.empty((len(vx) + 1, 2), np.int32)
                lookup[labels[vy, vx]] = np.column_stack((vx + left, vy + top))
                xy[unsupported] = lookup[labels[ub, ua]]
                a, b = xy.round().astype(np.int32).T
            # A persistent topology cannot span two newly separated depth
            # layers. Suppress that sample instead of extruding a torn sheet.
            z = d[b, a]
            corners = z[tris]
            if np.any(corners.max(axis=1) > 1.35 * corners.min(axis=1)):
                rejected[str(first + i)] = "depth_discontinuity"
                previous = None
                continue
            edges = xy[tris[:, 1:]] - xy[tris[:, 0, None]]
            winding = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]
            if np.count_nonzero(winding >= 0) > 0.1 * len(tris):
                rejected[str(first + i)] = "folded_surface"
                previous = None
                continue
            samples[i] = _lift(xy[:, 0], xy[:, 1], z, K, poses[i])
            visible[i] = True
            tracked[i] = hits
            previous, old_xy = cur, xy
    info.update(
        status="visible_surface_proxy", hidden_frames=[first + i for i, v in enumerate(visible) if not v]
    )
    return mesh, info


def reconstruct(
    root,
    frames,
    masks,
    depths,
    K,
    poses,
    points,
    *,
    actors,
    first,
    step,
    reference,
    clean,
    emit,
    valid=None,
    originals=None,
    rigid=(),
    animated_gate=False,
    plate_space=None,
):
    """Return static and animated projection surfaces, textures and support diagnostics.

    Inputs are registered to the undistorted overscan grid. Poses map camera to
    world. Masks exclude moving pixels. `reference` is a zero-based sequence index.
    """
    K = np.asarray(K, dtype=np.float64)
    poses = np.asarray(poses, dtype=np.float64)
    n = len(frames)
    rigid = set(rigid)
    if not rigid.issubset(actors):
        raise ValueError("Rigid labels must refer to supplied actor mattes")
    if not n or not 0 <= reference < n or type(step) is not int or step < 1:
        raise ValueError("Invalid projection reference or mesh step")
    h, w = frames[reference].shape[:2]
    if valid is None:
        valid = np.ones((h, w), bool)
    valid = np.asarray(valid, bool)
    if valid.shape != (h, w) or len(masks) != n or poses.shape != (n, 4, 4) or K.shape != (3, 3):
        raise ValueError("Mismatched projection inputs")
    if any(len(s) != n for s in (depths, originals, *actors.values()) if s is not None):
        raise ValueError("Mismatched surface frame count")
    if not np.isfinite(poses).all() or not np.isfinite(K).all():
        raise ValueError("Non-finite camera")
    root = Path(root)
    (root / "projections").mkdir(exist_ok=True)
    # Upper bound on input samples per dense sheet. Record any safety adjustment.
    step = min(max(h, w), max(step, math.ceil(math.sqrt(h * w / 1_000_000))))
    indices = sorted(set(np.linspace(0, n - 1, min(n, 10)).round().astype(int).tolist() + [reference]))
    # In a zoom, only the reference uses this exact gate. Other frames
    # already carry their own invalid borders in masks and actor alpha.
    source_valid = np.ones_like(valid) if animated_gate else valid
    emit("Build reference projection")
    zmap, texture, clean_qc = _reference(
        root,
        frames,
        masks,
        depths,
        K,
        poses,
        points,
        valid,
        reference,
        first,
        clean,
        emit,
        originals,
        source_valid,
        plate_space,
    )
    meshes = []
    qc = dict(
        method="sparse_delaunay" if depths is None else "multiview_depth",
        reference_frame=first + reference,
        mesh_step=step,
        projection=texture,
        clean=clean_qc,
        actors={},
        supported_pixels=int(_good(zmap).sum()),
        fused_vertices=0,
        surface_frames=[first + i for i in indices] if depths is not None else [first + reference],
    )
    qc["edge_refinement"] = {}
    grid = _grid(zmap, valid, step, edges=qc["edge_refinement"])
    if grid is not None:
        x, y, z, faces = grid
        if depths is not None:
            z, qc["fused_vertices"] = _fused(x, y, z, K, poses, reference, depths, masks, indices)
        ids, tris = _compact(faces, z)
        if len(ids):
            # Extend visible perimeter pixels from their centers to the actual
            # raster boundary. Keep fusion above at the measured pixel centers.
            x, y = _perimeter(x[ids], y[ids], (0, 0, w, h))
            xyz = _lift(x, y, z[ids], K, poses[reference])
            meshes.append(_mesh("background", xyz, tris, x, y, valid.shape, texture))
    if depths is not None:
        meshes.extend(
            _patches(
                root,
                frames,
                masks,
                depths,
                K,
                poses,
                step,
                reference,
                indices,
                zmap,
                source_valid,
                emit,
                qc["edge_refinement"],
            )
        )
    qc.update(
        static_vertices=sum(len(m["vertices"]) for m in meshes),
        static_triangles=sum(len(m["faces"]) for m in meshes),
    )
    labels = set()
    for label, seq in actors.items():
        safe = re.sub("[^A-Za-z0-9_]", "_", label)[:44]
        name = f"actor_{safe}"
        index = 1
        while name.lower() in labels:
            name = f"actor_{safe}_{index}"
            index += 1
        labels.add(name.lower())
        mesh, info = _actor(
            root,
            name,
            seq,
            frames,
            depths,
            K,
            poses,
            source_valid,
            first,
            reference,
            step,
            len(actors),
            emit,
            label in rigid,
        )
        qc["actors"][label] = info
        if mesh is not None:
            info["mesh"] = name
            meshes.append(mesh)
    return dict(meshes=meshes, qc=qc)
