"""Orthographic material probes under the final scene-linear latlong environment."""

import cv2 as cv
import numpy as np


def _prefilter(rgb):
    """Convolve the sphere with normalized cosine and cosine^64 lobes."""
    h = len(rgb)
    n = min(h, 80)
    # Each latlong texel's solid angle is proportional to cos(latitude).
    # Reduce longitude first to avoid making another full-resolution image.
    area = np.sin(np.pi * (np.arange(h) + .5) / h)[:, None]
    rows = cv.resize(rgb, (2*n, h), interpolation=cv.INTER_AREA)
    weighted = cv.resize(rows * area[:, :, None], (2*n, n), interpolation=cv.INTER_AREA)
    weight = cv.resize(area, (1, n), interpolation=cv.INTER_AREA)
    light = np.fft.rfft(weighted, axis=1)

    # At any fixed pair of latitudes the dot product depends only on
    # longitude difference. Use circular convolution for this last axis.
    lat = np.pi * ((np.arange(n) + .5) / n - .5)
    dl = np.arange(2*n) * (np.pi / n)
    dot = (np.outer(np.sin(lat), np.sin(lat))[:, :, None]
           + np.outer(np.cos(lat), np.cos(lat))[:, :, None] * np.cos(dl))
    cosine = np.maximum(dot, 0)

    def filter_lobe(kernel):
        coeff = np.fft.rfft(kernel, axis=2).real  # even in longitude
        integral = np.einsum("ijk,jkc->ikc", coeff, light)
        norm = coeff[:, :, 0] @ weight
        return (np.fft.irfft(integral, axis=1) / norm[:, :, None]).astype('f')

    return filter_lobe(cosine), filter_lobe(cosine**64)


def _sample(tex, uv):
    h, w = tex.shape[:2]
    u, v = uv
    return cv.remap(tex, u*w - .5, np.clip(v*h - .5, 0, h-1),
                    cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP)


def _uv(x, y, z):
    return .5 + np.arctan2(x, z) / (2*np.pi), .5 + np.arcsin(np.clip(y, -1, 1)) / np.pi


def write_review(stage, rgb, preview_ev):
    """Render 18% gray, rough metal and mirror, all with the panorama's view transform."""
    diffuse, gloss = _prefilter(rgb)
    mirror = cv.resize(rgb, (1024, 512), interpolation=cv.INTER_AREA) if len(rgb) > 512 else rgb
    backdrop = np.array([21, 22, 26], np.float32)
    canvas = np.full((600, 1200, 3), backdrop, np.uint8)
    size = 352
    axis = (np.arange(2*size, dtype='f') + .5) / size - 1
    x, y = np.meshgrid(axis, axis)
    z = np.sqrt(np.maximum(0, 1 - x*x - y*y))
    # The viewer looks along +Z. The center reflects -Z, the rim +Z.
    normal = _uv(x, y, -z)
    reflected = _uv(2*z*x, 2*z*y, 1 - 2*z*z)
    alpha = (z > 0).astype('f')
    coverage = cv.resize(alpha, (size, size), interpolation=cv.INTER_AREA)[:, :, None]

    def draw(center, radiance):
        # 2x2 supersampling in linear light with separate edge coverage.
        view = cv.resize(radiance * alpha[:, :, None], (size, size), interpolation=cv.INTER_AREA)
        view = np.maximum(0, view) * (2.**preview_ev) / np.maximum(coverage, .25)
        view /= 1 + view
        srgb = np.where(view < .0031308, 12.92 * view, 1.055 * view**(1 / 2.4) - .055)
        patch = srgb * 255 * coverage + backdrop * (1 - coverage)
        top, left = 300 - size//2, center - size//2
        canvas[top:top+size, left:left+size] = np.rint(patch).astype('uint8')

    draw(200, .18 * _sample(diffuse, normal))
    fresnel = .5 + .5 * (1 - z)**5  # Schlick approximation, neutral metal
    draw(600, fresnel[:, :, None] * _sample(gloss, reflected))
    draw(1000, _sample(mirror, reflected))
    if not cv.imwrite(str(stage / "lighting.png"), canvas[:, :, ::-1]):
        raise ValueError("Cannot save lighting preview")
