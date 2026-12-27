"""Streaming registration for a pan around a fixed optical center.

Coordinates are OpenCV pixel centers, with +X right, +Y down and +Z forward.
The first camera defines world axes. Keep a keyframe across small movements to
limit accumulated drift, with the most recent view as a fallback for overlap.
"""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


_MAX_EDGE = 1280
_MIN_MATCHES = 10


@dataclass
class _View:
    frame: int
    rotation: np.ndarray
    xy: np.ndarray
    descriptors: np.ndarray


def _features(image, valid):
    # This exposure-normalized view is only for matching, never for lighting.
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    white = max(float(np.percentile(gray[valid], 99)), 1e-8)
    gray = np.clip(gray / white, 0, 1)
    view = np.rint(np.log1p(5 * gray) * (255 / np.log(6))).astype(np.uint8)
    points, desc = cv.SIFT_create(nfeatures=1800, contrastThreshold=.025).detectAndCompute(
        view, valid.astype(np.uint8)
    )
    if not points:
        return np.empty((0, 2)), np.empty((0, 128), np.float32)

    # Ignore descriptors spanning a holdout, even with an unmasked center.
    if not valid.all():
        distance = cv.distanceTransform(valid.astype(np.uint8), cv.DIST_L2, 3)
        keep = [i for i, p in enumerate(points)
                if distance[round(p.pt[1]), round(p.pt[0])] > max(4, 3 * p.size)]
        points = [points[i] for i in keep]
        desc = desc[keep]
    xy = np.array([p.pt for p in points]).reshape(-1, 2)
    # RootSIFT, so ordinary Euclidean matching compares gradient histograms.
    return xy, np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1))


def _rays(xy, K):
    rays = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(K).T
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def _fit(now, ref, K, area):
    if min(len(now.xy), len(ref.xy)) < _MIN_MATCHES:
        return None
    # Ratio and reverse checks also reject many repeated-pattern matches.
    matcher = cv.BFMatcher()
    pairs = matcher.knnMatch(now.descriptors, ref.descriptors, k=2)
    reverse = matcher.match(ref.descriptors, now.descriptors)
    matches = [(a.queryIdx, a.trainIdx) for a, b in pairs
               if a.distance < .8 * b.distance and reverse[a.trainIdx].trainIdx == a.queryIdx]
    if len(matches) < _MIN_MATCHES:
        return None
    i, j = np.asarray(matches).T
    a, b = now.xy[i], ref.xy[j]
    # Homography RANSAC rejects bad correspondences. A good homography alone
    # does not imply a rotation (e.g. a camera trucking past a flat wall).
    _, mask = cv.findHomography(a, b, cv.RANSAC, 2.5)
    if mask is None:
        return None
    src, dst = _rays(a, K), _rays(b, K)
    minimum = max(_MIN_MATCHES, .55 * len(matches))
    good = mask.ravel() > 0
    for _ in range(2):
        if good.sum() < minimum:
            return None
        # Least-squares rotation mapping current camera rays into ref axes.
        u, _, vt = np.linalg.svd(dst[good].T @ src[good])
        u[:, -1] *= np.linalg.det(u @ vt)
        rotation = u @ vt
        projected = src @ rotation.T @ K.T
        xy = projected[:, :2] / np.maximum(projected[:, 2:], 1e-8)
        error = np.linalg.norm(xy - b, axis=1)
        good = error <= 2.5
    if (good.sum() < minimum
            or np.median(error[good]) > 1.0
            or any(cv.contourArea(cv.convexHull(x[good].astype(np.float32))) < .02 * area
                   for x in (a, b))):
        return None
    return rotation, dict(method="rotation", reference=ref.frame, matches=len(matches),
                          inliers=int(good.sum()), median_error_px=float(np.median(error[good])))


class RotationTracker:
    """Add sequential float RGB views and bool background masks of one uncut shot."""

    def __init__(self, K):
        self.K = np.asarray(K, dtype=float)
        if (self.K.shape != (3, 3) or not np.isfinite(self.K).all()
                or min(self.K[0, 0], self.K[1, 1]) <= 0
                or not np.allclose(self.K[2], [0, 0, 1])):
            raise ValueError("Invalid HDRI camera intrinsics")
        self.shape = self.last_image = self.last = self.key = None

    def add(self, rgb, valid, frame):
        """Return world_from_camera and quality metrics in tracking pixels."""
        h, w = valid.shape
        if rgb.shape != (h, w, 3) or self.shape not in (None, (h, w)):
            raise ValueError(f"HDRI tracking needs the same RGB and mask dimensions at frame {frame}")
        self.shape = h, w
        scale = min(1, _MAX_EDGE / max(w, h))
        tw, th = max(1, round(w * scale)), max(1, round(h * scale))
        if (tw, th) != (w, h):
            rgb = cv.resize(rgb, (tw, th), interpolation=cv.INTER_AREA)
            valid = cv.resize(valid.astype(np.float32), (tw, th), interpolation=cv.INTER_AREA) >= .999
        if not valid.any():
            raise ValueError(f"No visible HDRI background at frame {frame}")
        # Include the half-pixel translation introduced by resize.
        sx, sy = tw / w, th / h
        K = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]]) @ self.K
        image = np.where(valid[..., None], rgb, 0)
        if self.last is not None and np.array_equal(image, self.last_image):
            return self.last.rotation.copy(), dict(method="repeat", reference=self.last.frame)

        current = _View(int(frame), np.eye(3), *_features(image, valid))
        stats = dict(method="origin")
        if self.key is not None:
            reference = self.key
            result = _fit(current, reference, K, tw * th)
            if result is None and self.last is not reference:
                reference = self.last
                result = _fit(current, reference, K, tw * th)
            if result is None:
                raise ValueError(
                    f"No reliable pure rotation into frame {frame}. Check overlap, texture, "
                    "focal length and masks. Split cuts or supply solved cameras for parallax."
                )
            rotation, stats = result
            current.rotation = reference.rotation @ rotation
            angle = np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))
            min_fov = 2 * np.arctan(.5 * min(tw / K[0, 0], th / K[1, 1]))
            if reference is not self.key or angle > min_fov / 4:
                self.key = current
        else:
            self.key = current
        self.last = current
        self.last_image = image
        return current.rotation.copy(), dict(stats, tracking_size=[tw, th])
