"""Linear radiance accumulation. All maps pull from pixel-centered camera images."""

import math

import cv2 as cv
import numpy as np

from grade_prep import require


def _texture(rgb, support, ev, lens, scale):
    # Filter premultiplied samples and their weights identically. Otherwise a
    # foreground silhouette or overscan black contaminates the environment.
    h, w = support.shape
    packed = np.empty((h, w, 4), np.float32)
    packed[:, :, 3] = support
    np.multiply(rgb, support[:, :, None], out=packed[:, :, :3])
    if ev:
        packed[:, :, :3] *= 2.0 ** -ev
    if lens is not None:
        packed = cv.remap(packed, lens, None, cv.INTER_LINEAR)
        h, w = lens.shape[:2]
    # Prefilter in linear light so small light sources survive minification.
    if scale < 1:
        target = max(1, round(w * scale)), max(1, round(h * scale))
        packed = cv.resize(packed, target, interpolation=cv.INTER_AREA)
    return packed


def _wrap_resize(src, w, h):
    """Bilinear upsampling, joining longitudes -pi and +pi."""
    old_h, old_w = src.shape[:2]
    x = (np.arange(w, dtype='f') + .5) * (old_w / w) - .5
    y = (np.arange(h, dtype='f') + .5) * (old_h / h) - .5
    u, v = np.meshgrid(x, np.clip(y, 0, old_h - 1))
    return cv.remap(src, u, v, cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP)


def _lowpass(image):
    padded = cv.copyMakeBorder(image, 0, 0, 2, 2, cv.BORDER_WRAP)
    return cv.GaussianBlur(padded, (5, 5), 1.)[:, 2:-2]


def _fill(image, valid, solid):
    """Normalized multiscale interpolation. Use a soft sky/ground prior far away."""
    h, w = valid.shape
    # Bound the reach of hot pinpoints without ever modifying captured pixels.
    luma = image @ np.array([.2126, .7152, .0722], np.float32)
    limit = max(1e-6, float(np.percentile(luma[valid], 95))) * 2
    weight = valid.astype(np.float32) * solid
    base = image * (weight * (limit / np.maximum(luma, limit)))[:, :, None]
    down = np.sin(np.pi * ((np.arange(h) + .5) / h - .5))
    rows = base.sum(axis=1, dtype=np.float64)
    masses = weight.sum(axis=1, dtype=np.float64)
    colors = []
    for sign in (-1, 1):
        window = np.exp(5 * sign * down)
        colors.append((window @ rows) / (window @ masses))

    levels = []
    data = np.dstack((base, weight))
    while data.shape[0] > 4:
        sh, sw = data.shape[:2]
        data = cv.resize(_lowpass(data), (sw // 2, sh // 2), interpolation=cv.INTER_AREA)
        levels.append(data)
    t = np.linspace(0, 1, len(data), dtype=np.float32)[:, None, None]
    prior = colors[0] * (1 - t) + colors[1] * t
    result = np.repeat(prior.astype('f'), data.shape[1], axis=1)
    for level in reversed(levels):
        sh, sw = level.shape[:2]
        if result.shape[:2] != (sh, sw):
            result = _wrap_resize(result, sw, sh)
        a = level[:, :, 3:]
        blend = np.minimum(a * 4, 1.)
        result = result * (1 - blend) + level[:, :, :3] * (blend / np.maximum(a, 1e-8))
    image[~valid] = _wrap_resize(result, w, h)[~valid]


class Environment:
    def __init__(self, width, projection, yaw, K, bounded, bracket, fixed=False):
        self.w, self.h = width, width // 2
        self.projection = projection
        self.K, self.bounded = K, bounded
        self.merge_ev = bounded and bracket
        self.locked = self.merge_ev and fixed
        self.stack = None
        self.shift = yaw * width / 360
        self.sums = np.zeros((self.h, width, 4), np.float32)
        # +inf is unseen, finite is a clipped fallback, -inf is usable.
        self.best = np.full((self.h, width), np.inf, np.float32)
        lon = ((np.arange(width) + .5 - self.shift) / width - .5) * (2 * np.pi)
        lat = ((np.arange(self.h) + .5) / self.h - .5) * np.pi
        self.solid = np.cos(lat).astype('f')[:, None]
        if projection != "latlong":
            self.rays = np.empty((self.h, width, 3), np.float32)
            self.rays[:, :, 0] = self.solid * np.sin(lon).astype('f')
            self.rays[:, :, 1] = np.sin(lat).astype('f')[:, None]
            self.rays[:, :, 2] = self.solid * np.cos(lon).astype('f')

    def fraction(self, mask):
        area = self.solid[:, 0].astype(float)
        return float(np.clip((area @ mask.sum(axis=1)) / (area.sum() * self.w), 0, 1))

    def _project(self, tex, rotation, gate):
        h, w = tex.shape[:2]
        if self.projection == "latlong":
            if w > self.w:
                tex = cv.resize(tex, (self.w, self.h), interpolation=cv.INTER_AREA)
            elif w < self.w:
                tex = _wrap_resize(tex, self.w, self.h)
            if self.shift:
                tx = np.array([[1., 0., self.shift], [0., 1., 0.]])
                tex = cv.warpAffine(tex, tx, (self.w, self.h), borderMode=cv.BORDER_WRAP)
            yield np.s_[:, :], tex
            return
        if self.projection == "perspective":
            # Row-vector form of K @ R^T @ world_ray.
            project = (rotation @ self.K.T).astype('f')
        for row in range(0, self.h, 96):
            region = np.s_[row:row+96, :]
            rays = self.rays[region]
            if self.projection == "mirror_ball":
                # Orthographic observer toward +Z. The center reflects -Z,
                # the grazing rim approaches +Z. Erode the contaminated rim.
                scale = w * .5 / np.sqrt(np.maximum(2 * (1 - rays[:, :, 2]), 1e-8))
                u, v = scale * rays[:, :, 0], scale * rays[:, :, 1]
                inside = u*u + v*v < (w * .5 - 1.5)**2
                u += (w - 1) / 2
                v += (h - 1) / 2
                feather = inside
            else:
                p = rays @ project
                z = p[:, :, 2]
                if z.max() <= 0:
                    continue
                divisor = np.maximum(z, 1e-6)
                u = (p[:, :, 0] / divisor + .5) / gate[0]
                v = (p[:, :, 1] / divisor + .5) / gate[1]
                distance = np.minimum(np.minimum(u, 1-u), np.minimum(v, 1-v))
                inside = (z > 0) & (distance >= 0)
                if not inside.any():
                    continue
                feather = np.clip(10 * distance, .02, 1) * inside
                u = np.clip(u * w - .5, 0, w - 1)
                v = np.clip(v * h - .5, 0, h - 1)
            samples = cv.remap(tex, u, v, cv.INTER_LINEAR)
            samples *= feather[:, :, None]
            yield region, samples

    @staticmethod
    def _expose(sums, best, samples, ev, peak, clipped):
        """Compare *exposures* of the same direction, never neighboring colors."""
        weight = np.clip(np.minimum(peak, 1 - peak) * 4, .005, 1.)
        rating = np.where(clipped, np.float32(ev), np.float32(-np.inf))
        live = (samples[:, :, 3] > 1e-9) & (rating <= best)
        better = live & (rating < best)
        sums[better] = 0
        best[better] = rating[better]
        samples *= weight[:, :, None]
        np.add(sums, samples, out=sums, where=live[:, :, None])

    def _scale(self, width):
        if self.projection == "mirror_ball":
            # Reflection doubles the surface-normal angle. One output pixel
            # at the center spans roughly pi * source_width / (2 * out_width).
            return min(1., 2 * self.w / (math.pi * width))
        if self.projection == "perspective":
            return min(1., self.w / (math.pi * min(self.K[0, 0], self.K[1, 1])))
        return 1.

    def add(self, rgb, valid, levels, ev, rotation, lens=None):
        h, w = valid.shape if lens is None else lens.shape[:2]
        near = None
        if self.bounded:
            peak = levels.max(axis=2)
            clipped = peak >= .998
            near = float(np.mean(clipped & (valid > 0)))
        if self.locked:
            # Merge a stationary bracket at sensor resolution. Normalize its
            # radiometry *before* filtering subpixel lights into the panorama.
            if self.stack is None:
                self.stack = (np.zeros((h, w, 4), 'f'), np.full((h, w), np.inf, 'f'))
            self._expose(*self.stack, _texture(rgb, valid, ev, None, 1.), ev, peak, clipped)
            return near

        tex = _texture(rgb, valid, ev, lens, self._scale(w))
        views = self._project(tex, rotation, (w, h))
        if self.merge_ev:
            # In moving views estimate reliability on the same angular grid.
            # A clipped source in a filter footprint invalidates that exposure.
            signal = np.dstack((peak, clipped, np.zeros_like(peak)))
            data = _texture(signal, valid, 0, lens, self._scale(w))
            for (region, samples), (_, quality) in zip(
                    views, self._project(data, rotation, (w, h)), strict=True):
                level = quality[:, :, 0] / np.maximum(quality[:, :, 3], 1e-9)
                self._expose(self.sums[region], self.best[region], samples, ev,
                             level, quality[:, :, 1] > 0)
        else:
            for region, samples in views:
                self.sums[region] += samples
        return near

    def _resolve_stack(self):
        sums, best = self.stack
        valid = best < np.inf
        rgb = sums[:, :, :3] / np.where(valid, sums[:, :, 3], 1)[:, :, None]
        h, w = valid.shape
        # Carry clipped fallback support for QC separately from the lighting.
        tex = _texture(rgb, valid, 0, None, self._scale(w))
        for region, samples in self._project(tex, np.eye(3), (w, h)):
            self.sums[region] = samples
        if np.isfinite(best).any():
            tex = _texture(np.isfinite(best)[:, :, None], valid, 0, None, self._scale(w))
            for region, samples in self._project(tex, np.eye(3), (w, h)):
                self.best[region][samples[:, :, 0] > 0] = 0
        self.stack = None

    def finish(self, fill, highlight_stops):
        if self.stack is not None:
            self._resolve_stack()
        valid = self.sums[:, :, 3] > 1e-9
        require(valid.any(), "No observed lighting. Check masks, source alpha and camera gate")
        rgb = self.sums[:, :, :3].copy()
        rgb /= np.where(valid, self.sums[:, :, 3], 1)[:, :, None]
        if highlight_stops:
            # Heuristic reverse tone mapping for a single SDR exposure only.
            # A smooth shoulder conserves hue and leaves mids and shadows alone.
            luma = rgb @ np.array([.2126, .7152, .0722], np.float32)
            t = np.clip((luma - .65) / .35, 0, 1)
            rgb *= np.exp2(highlight_stops * t * t * (3 - 2*t))[:, :, None]
        if fill == "diffuse" and not valid.all():
            _fill(rgb, valid, self.solid)
        require(np.isfinite(rgb).all(), "Nonfinite lighting. Check exposure and source values")
        return rgb, valid, self.fraction(valid), self.fraction(np.isfinite(self.best))
