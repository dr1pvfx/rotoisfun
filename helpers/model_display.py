"""Display-referred inputs for roto inference, always on a private RGB copy.

No scene rendering transform is applied to an already rendered picture. The
decoder must first expand video levels and convert YCbCr to nonlinear RGB.
"""

import numpy as np
import PyOpenColorIO as ocio


# BuiltinTransform is independent of the current show config and its default view.
_INPUTS = {
    "rec709": ("Rec.1886 Rec.709 - Display", "REC.1886-REC.709"),
    "srgb": ("sRGB - Display", "sRGB"),
    "g22": ("Gamma 2.2 Rec.709 - Display", "G2.2-REC.709"),
    "displayp3": ("Display P3 - Display", "DisplayP3"),
    "pq2020": ("Rec.2100-PQ - Display", "REC.2100-PQ"),
    "hlg2020": ("Rec.2100-HLG - Display", "REC.2100-HLG-1000nit"),
    "sdr2020": ("Rec.1886 Rec.2020 - Display", "REC.1886-REC.2020"),
}
# CIE XYZ D65 to linear Rec.709, before the display encoding clamps negatives.
_XYZ_TO_709 = [
    3.240969942, -1.537383178, -0.498610760, 0,
    -0.969243636, 1.875967502, 0.041555057, 0,
    0.055630080, -0.203976959, 1.056971514, 0,
    0, 0, 0, 1,
]
# HDR reference white from ITU-R BT.2408. OCIO display XYZ uses 1 = 100 nits.
# https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-BT.2408-6-2023-PDF-E.pdf#page=8
# The fixed knee and gamut compression below are choices for model proxies.
_WHITE = 2.03
_KNEE = 0.40


class _WideDisplay:
    """Map wide-gamut display light to the SDR cube at constant mapped Y."""

    def __init__(self, decode, encode, hdr):
        self.decode = decode
        self.encode = encode
        self.hdr = hdr

    def applyRGB(self, rgb):
        if (rgb.dtype != np.float32 or rgb.ndim not in (2, 3) or rgb.shape[-1] != 3
                or not rgb.flags.c_contiguous):
            raise ValueError("Expected contiguous float32 RGB for the model view")
        # Work in strips to cap temporary memory for high-resolution plates.
        flat = rgb.reshape(-1, 3)
        for start in range(0, len(flat), 65536):
            block = flat[start:start + 65536]
            np.clip(block, 0., 1., out=block)
            self.decode.applyRGB(block)
            r, g, b = block.T
            y = .212639006*r + .715168679*g + .072192315*b
            if self.hdr:
                # A continuous fixed shoulder keeps detail above diffuse white.
                # No per-frame peak detection, local adaptation or temporal state.
                x = y / _WHITE
                d = np.maximum(x - _KNEE, 0.)
                target = np.minimum(x, _KNEE) + d * (1.-_KNEE) / (d + (1.-_KNEE))
            else:
                target = np.clip(y, 0., 1.)
            # Scale the chromatic deviation around neutral only as far as
            # every channel fits [0,1]. Preserve the linear hue direction.
            low = np.minimum(np.minimum(r, g), b)
            high = np.maximum(np.maximum(r, g), b)
            gain = target / np.maximum(y - np.minimum(low, 0.), 1e-12)
            np.minimum(gain, (1. - target) / np.maximum(high - y, 1e-12), out=gain)
            offset = target - gain * y
            for c in (r, g, b):
                c *= gain
                c += offset
            self.encode.applyRGB(block)
            np.clip(block, 0., 1., out=block)


def input_name(kind):
    return _INPUTS[kind][0]


def processor(kind):
    """Return a float RGB processor (None for identity) and JSON provenance."""
    if kind not in _INPUTS:
        raise ValueError(f"Unknown input display {kind!r}")
    name, src = _INPUTS[kind]
    hdr = kind in ("pq2020", "hlg2020")
    info = dict(kind=kind, input_space=name, display=_INPUTS["rec709"][0],
                target_peak_nits=100, view="Display conversion", ocio_version=ocio.GetVersion())
    if kind == "rec709":
        return None, dict(info, view="Identity", processor_cache_id="identity")

    raw = ocio.Config.CreateRaw()
    prefix = "DISPLAY - CIE-XYZ-D65_to_"
    group = ocio.GroupTransform()
    group.appendTransform(ocio.BuiltinTransform(style=prefix + src, direction=ocio.TRANSFORM_DIR_INVERSE))
    if kind in ("srgb", "g22"):
        group.appendTransform(ocio.BuiltinTransform(style=prefix + _INPUTS["rec709"][1]))
        group.appendTransform(ocio.RangeTransform(minInValue=0, maxInValue=1, minOutValue=0, maxOutValue=1))
        proc = raw.getProcessor(group)
        return proc.getDefaultCPUProcessor(), dict(info, processor_cache_id=proc.getCacheID())

    group.appendTransform(ocio.MatrixTransform(matrix=_XYZ_TO_709))
    decode = raw.getProcessor(group)
    encode = raw.getProcessor(ocio.ExponentTransform(value=[1./2.4]*3 + [1.]))
    if hdr:
        info.update(view="HDR to SDR", reference_white_nits=203, tone_map="fixed luminance shoulder",
                    knee=_KNEE, source_peak_nits=1000 if kind == "hlg2020" else 10000)
    info.update(gamut_map="compress to neutral at mapped luminance",
                processor_cache_id=f"{decode.getCacheID()}:shoulder-v1-{kind}:{encode.getCacheID()}")
    return _WideDisplay(decode.getDefaultCPUProcessor(), encode.getDefaultCPUProcessor(), hdr), info
