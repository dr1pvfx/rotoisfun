"""One-way, optional depth QC for an independent roto. Never update Z or the matte."""

import cv2
import numpy as np


def fields(z, mask, radius=6):
    """Estimate local core layers on each side of a matte edge in log meters."""
    if z.shape != mask.shape or z.ndim != 2 or not (np.isfinite(z).all() and z.min() > 0):
        raise ValueError("Expected registered mask and finite positive metric depth")
    hard = (mask >= 0.5).astype(np.uint8)
    inside, outside = [cv2.distanceTransform(m, cv2.DIST_L2, 5) for m in (hard, 1 - hard)]
    band = (inside + outside) <= radius
    log_z = np.log(z.astype(np.float32))
    k = (6 * radius + 1,) * 2

    def core(dist):
        weight = (dist > radius).astype(np.float32)

        def mean(v):
            return cv2.boxFilter(v, -1, k, borderType=cv2.BORDER_CONSTANT)

        count = mean(weight)
        inv = 1 / np.maximum(count, 1e-6)
        center = mean(weight * log_z) * inv
        variance = np.maximum(0, mean(weight * log_z**2) * inv - center**2)
        return center, variance, count > 0.07

    fg, fg_var, valid_fg = core(inside)
    bg, bg_var, valid_bg = core(outside)
    gap = bg - fg
    trusted = (
        band & valid_fg & valid_bg & (np.abs(gap) > np.log(1.10)) & (gap**2 > 9 * (fg_var + bg_var))
    )
    p = (bg - log_z) / np.where(trusted, gap, 1.0)
    return hard, inside, outside, log_z, fg, bg, band, trusted, p


def candidate(hard, trusted, p):
    """Only flip a pixel if its depth is close to the opposite core."""
    return np.where(trusted & ((p < 0.2) | (p > 0.8)) & (p > -0.2) & (p < 1.2), p > 0.5, hard).astype(
        np.uint8
    )


def review(z, mask, radius=6, sky_m=1_000_000.0):
    """Limit working memory at UHD. Allow a full kernel plus core erosion at each seam."""
    if type(radius) is not int or not 1 <= radius <= 32:
        raise ValueError("Invalid depth hint radius")
    if z.shape != mask.shape or z.ndim != 2 or not mask.size or not np.isfinite(mask).all():
        raise ValueError("Invalid depth hint mask")
    proposal = np.empty_like(z, dtype=np.float32)
    changed = np.empty_like(proposal)
    eligible = supported = 0
    halo = 5 * radius + 1
    for start in range(0, len(z), 256):
        stop = min(start + 256, len(z))
        first = max(0, start - halo)
        span = slice(first, stop + halo)
        keep = slice(start - first, stop - first)
        hard, _, _, _, _, _, band, trusted, p = fields(z[span], mask[span], radius)
        out = candidate(hard[keep], trusted[keep], p[keep])
        proposal[start:stop] = out
        changed[start:stop] = out != hard[keep]
        eligible += int(np.count_nonzero(band[keep]))
        supported += int(np.count_nonzero(trusted[keep]))
    # Measure the original selection, even where no depth edge was found.
    # Exclude the finite stand-in for +infinity written by the grading worker.
    distances = z[(mask >= 0.5) & (z < sky_m)]
    percentiles = np.percentile(distances, [10, 50, 90]).tolist() if distances.size else [None] * 3
    return dict(depth_candidate=proposal, depth_disagree=changed), dict(
        boundary_pixels=eligible,
        supported_pixels=supported,
        changed_pixels=int(np.count_nonzero(changed)),
        samples=int(distances.size),
        p10_m=percentiles[0],
        median_m=percentiles[1],
        p90_m=percentiles[2],
    )
