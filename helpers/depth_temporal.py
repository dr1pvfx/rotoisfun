"""Reproject metric depth in source pixels. Use one causal filter per shot."""

import numpy as np


def _number(value):
    # Avoid accepting a non-zero threshold that rounds to zero on the
    # float32 processing path, or a JSON number that overflows it.
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    limits = np.finfo(np.float32)
    return value == 0 or float(limits.tiny) <= abs(value) <= float(limits.max)


def _depth(meters):
    if (not isinstance(meters, np.ndarray) or meters.ndim != 2 or not meters.size
            or meters.dtype != np.float32 or not np.isfinite(meters).all() or meters.min() <= 0):
        raise ValueError("Expected finite positive float32 depth in metres")


def masks(meters, near, far, feather):
    """Three linear coverages at two fixed distances, feather in metres on either side."""
    _depth(meters)
    if not (all(_number(v) for v in (near, far, feather)) and 0 < near < far and feather >= 0):
        raise ValueError("Depth ranges require 0 < near < far and feather >= 0 in metres")

    def ramp(z):
        if not feather:
            return (meters >= z).astype(np.float32)
        out = meters - float(z)
        np.clip(out, -float(feather), float(feather), out=out)
        out /= float(feather)
        out *= 0.5
        out += 0.5
        return out

    start, end = ramp(near), ramp(far)
    # Subtracting monotone ramps also gives a partition for overlapping feathers.
    return {"depth_near": 1 - start, "depth_mid": start - end, "depth_far": end}


class Temporal:
    """Confidence-weighted history on a shot, with no rescaling of metric distance."""

    def __init__(self, strength=0.6):
        if not _number(strength) or not 0 <= strength <= 1:
            raise ValueError("Temporal strength must be between zero and one")
        self.strength = float(strength)
        if strength:
            try:
                import cv2
            except ImportError as exc:
                raise ValueError("Install OpenCV for temporal depth or use strength 0") from exc
            self.cv = cv2
        self.reset()

    def reset(self):
        self.rgb = self.gray = self.depth = None

    def _flow(self, gray):
        # Bidirectional consistency in flow-grid pixels avoids trusting a
        # plausible-looking colour match where a point left the image.
        cv = self.cv
        h, w = gray.shape
        if min(gray.shape) < 48:
            # DIS builds a pyramid with patches that can exceed the tiny axis.
            def calc(a, b):
                return cv.calcOpticalFlowFarneback(a, b, None, .5, 3, 13, 3, 5, 1.1, 0)
        else:
            dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)

            def calc(a, b):
                return dis.calc(a, b, None)
        back, fwd = calc(gray, self.gray), calc(self.gray, gray)
        if not (np.isfinite(back).all() and np.isfinite(fwd).all()):
            return None
        xy = back.copy()
        xy[:, :, 0] += np.arange(w, dtype=np.float32)
        xy[:, :, 1] += np.arange(h, dtype=np.float32)[:, None]
        err = back + cv.remap(fwd, xy, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        cycle = cv.magnitude(err[:, :, 0], err[:, :, 1])
        confidence = np.clip((2.0 - cycle) / 1.5, 0, 1)
        return np.dstack((back, confidence))

    def _reproject(self, rgb, meters, motion):
        # Interpolate flow in strips. Keep RGB comparisons and depth rejection
        # at plate resolution, including very fine edges and disocclusions.
        cv = self.cv
        h, w = meters.shape
        sh, sw = motion.shape[:2]
        x = np.arange(w, dtype=np.float32)
        out = np.empty_like(meters, order="C")
        support = weight_sum = 0.0
        for top in range(0, h, 128):
            rows = slice(top, min(top + 128, h))
            y = np.arange(rows.start, rows.stop, dtype=np.float32)[:, None]
            if (h, w) == (sh, sw):
                sample = motion[rows]
            else:
                uv = np.empty((*meters[rows].shape, 2), dtype=np.float32)
                uv[:, :, 0] = (x + .5) * (sw / w) - .5
                uv[:, :, 1] = (y + .5) * (sh / h) - .5
                sample = cv.remap(motion, uv, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
            xy = np.empty((*meters[rows].shape, 2), dtype=np.float32)
            xy[:, :, 0] = x + sample[:, :, 0] * (w / sw)
            xy[:, :, 1] = y + sample[:, :, 1] * (h / sh)
            # Nearest history prevents bilinear interpolation from inventing
            # intermediate distances between foreground and background.
            prior = cv.remap(self.depth, xy, None, cv.INTER_NEAREST)
            colour = cv.remap(self.rgb, xy, None, cv.INTER_NEAREST)
            dr, dg, db = cv.split(cv.absdiff(colour, rgb[rows]))
            diff = cv.max(dr, cv.max(dg, db)).astype(np.float32)
            confidence = sample[:, :, 2] * np.clip((40 - diff) / 30, 0, 1)
            confidence[prior == 0] = 0
            support += float(confidence.sum(dtype=np.float64))
            weight_sum += self._blend(out[rows], meters[rows], prior, confidence)
        return out, support / meters.size, weight_sum / meters.size

    def _blend(self, out, current, prior, confidence):
        # Relative consistency is invariant to scene scale. Give small
        # fluctuations full support, rejecting changes above 8 percent.
        delta = prior - current
        error = np.abs(delta) / np.maximum(current, prior)
        weight = np.clip((.08 - error) / .06, 0, 1)
        weight *= confidence
        # Always admit fresh evidence even at maximum strength.
        weight *= min(.9, self.strength)
        np.multiply(delta, weight, out=out)
        out += current
        return float(weight.sum(dtype=np.float64))

    def process(self, rgb, meters, reset=False):
        """Return a separate filtered plane and per-frame JSON-compatible diagnostics."""
        _depth(meters)
        if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
                or rgb.shape != (*meters.shape, 3)):
            raise ValueError("Expected uint8 RGB aligned with depth")
        if reset:
            self.reset()
        stats = dict(strength=self.strength, reset=True, reason="disabled", cut_candidate=False,
                     flow_support=0., history_weight=0.)
        if not self.strength:
            return meters.copy(), stats
        h, w = meters.shape
        cv = self.cv
        if max(h, w) >= 32767:
            raise ValueError("OpenCV depth reprojection needs each dimension below 32767")
        scale = min(1., 640 / max(h, w))
        small = cv.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))),
                          interpolation=cv.INTER_AREA) if scale < 1 else rgb
        gray = cv.cvtColor(small, cv.COLOR_RGB2GRAY)
        result = None
        if self.rgb is None:
            stats["reason"] = "explicit" if reset else "first"
        elif self.rgb.shape != rgb.shape:
            stats["reason"] = "geometry"
        elif np.array_equal(self.rgb, rgb):
            result = np.empty_like(meters)
            mean = self._blend(result, meters, self.depth, 1.) / meters.size
            stats.update(reset=False, reason="static", flow_support=1., history_weight=mean)
        elif min(gray.shape) < 16:
            stats["reason"] = "too_small"
        elif cv.mean(cv.absdiff(self.gray, gray))[0] > 65:
            stats.update(reason="cut", cut_candidate=True)
        else:
            motion = self._flow(gray)
            if motion is None:
                stats.update(reason="invalid_flow")
            else:
                filtered, support, mean = self._reproject(rgb, meters, motion)
                stats["flow_support"] = support
                if support < .10:
                    stats.update(reason="weak_flow", cut_candidate=True)
                else:
                    result = filtered
                    stats.update(reset=False, reason="motion", history_weight=mean)
        if result is None:
            result = meters.copy()
        # The caller can reuse all buffers immediately (including the result).
        self.rgb, self.gray, self.depth = rgb.copy(), gray, result.copy()
        return result, stats
