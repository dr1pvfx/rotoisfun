"""Nuke 15 SmartVector layers and pixel-centred STMap encoding."""

import cv2 as cv
import numpy as np

from .flow import depth_weight


def channel_names(distances):
    names = list("RGBA")
    for step in distances:
        layer = f"smartvector_f{step:02}_v01"
        names.extend(f"{layer}.{suffix}" for suffix in ("n_u", "n_v", "p_u", "p_v"))
        names.extend(f"svConfidence_f{step:02}.{c}" for c in "RG")
    return names


def _resampler(frame, labels, z, x, y):
    """Reuse the same joint upsampling weights for every vector and confidence."""
    coords = np.stack(np.broadcast_arrays(x, y), axis=-1).astype(np.float32)
    if frame.z is None and not np.any(frame.labels) and not np.any(labels):
        return lambda field: cv.remap(field, coords, None, cv.INTER_LINEAR,
                                      borderMode=cv.BORDER_REPLICATE)
    h, w = frame.gray.shape
    samples = []
    total = np.zeros(labels.shape, np.float32)
    x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        i, j = np.clip(x0 + dx, 0, w - 1), np.clip(y0 + dy, 0, h - 1)
        weight = ((1 - np.abs(x - (x0 + dx))) * (1 - np.abs(y - (y0 + dy)))).astype(np.float32)
        weight *= labels == frame.labels[j, i]
        if z is not None:
            weight *= depth_weight(z, frame.z[j, i])
        total += weight
        samples.append((i, j, weight[..., None]))
    divisor = np.maximum(total, 1e-8)[..., None]

    def upscale(field):
        result = np.zeros((*labels.shape, 3), np.float32)
        for i, j, weight in samples:
            result += field[j, i] * weight
        # A feature missing from the analysis grid gets zero confidence.
        return result / divisor

    return upscale


def strips(geometry, frame, guides, fields, distances, stmap):
    width, height = geometry.width, geometry.height
    sx, sy = width / frame.gray.shape[1], height / frame.gray.shape[0]
    labels, z, coverage = guides
    x = np.arange(width, dtype=np.float32)[None, :] + 0.5
    for start in range(0, height, 64):
        rows = slice(start, min(height, start + 64))
        y = np.arange(rows.start, rows.stop, dtype=np.float32)[:, None] + 0.5
        if sx == sy == 1:
            def upscale(field):
                return field[rows]
        else:
            upscale = _resampler(frame, labels[rows], None if z is None else z[rows],
                                 x / sx - 0.5, y / sy - 0.5)
        block = np.zeros((len(y), width, 4 + 6 * len(distances)), np.float32)
        uv = upscale(stmap)
        block[..., 0] = (x + uv[..., 0] * sx) / width
        block[..., 1] = 1 - (y + uv[..., 1] * sy) / height
        block[..., 2] = uv[..., 2]
        block[..., 3] = coverage[rows]
        for k, step in enumerate(distances):
            base = 4 + 6 * k
            for index, offset in enumerate((-step, step)):
                if offset in fields:
                    f = upscale(fields[offset])
                    # Nuke gathers from x - vector with Y up. DIS maps x + flow with Y down.
                    block[..., base + 2 * index] = -f[..., 0] * sx
                    block[..., base + 2 * index + 1] = f[..., 1] * sy
                    block[..., base + 4 + index] = f[..., 2]
        yield block


def script(shot, distance):
    g = shot.geometry
    rate = f" fps {float(shot.fps):.12g}\n" if shot.fps else ""
    return f"""version 15.0 v1
Root {{
 inputs 0
 first_frame {shot.first}
 last_frame {shot.last}
{rate} frame {shot.reference}
 format "{g.width} {g.height} 0 0 {g.width} {g.height} {g.aspect} RotoIsFun"
}}
CheckerBoard2 {{
 inputs 0
 boxsize {max(8, g.width // 30)}
 name CheckMotion
 xpos 280
 ypos -110
}}
NoOp {{
 name ReferenceArt
 label "Replace checker with art at {shot.reference}"
 xpos 280
 ypos 0
}}
set art [stack 0]
Read {{
 inputs 0
 file "[file dirname [value root.name]]/vectors.%04d.exr"
 first {shot.first}
 last {shot.last}
 origfirst {shot.first}
 origlast {shot.last}
 raw true
 name RotoIsFunVectors
 label "RG reference map\\nB confidence   A coverage"
 xpos 0
 ypos 0
}}
set vectors [stack 0]
VectorDistort {{
 inputs 2
 referenceFrame {shot.reference}
 reference_frame_set true
 frameDistance "{distance} frame{'s' if distance > 1 else ''}"
 name FollowSmartVectors
 label "Change reference here for another paint frame"
 xpos 0
 ypos 240
}}
push $vectors
push $art
FrameHold {{
 firstFrame {shot.reference}
 name HoldReference
 xpos 280
 ypos 100
}}
STMap {{
 inputs 2
 channels rgba
 uv rgb
 name FollowReferenceMap
 label "Fixed reference {shot.reference}"
 xpos 280
 ypos 240
}}
"""
