"""One fixed input interpretation and viewing transform per shot.

This module only plans an RGB view. No processor here writes a master or sees
an alpha/mask. Scene inputs use the show rendering transform. Finished display
pictures use display colorimetry and, where needed, a fixed HDR shoulder.
"""

from pathlib import Path
import struct
import math
import re
import PyOpenColorIO as ocio
import model_display

DISPLAY = "Rec.1886 Rec.709 - Display"
SDR_VIEWS = ("ACES 2.0 - SDR 100 nits (Rec.709)", "ACES 1.0 - SDR Video")
KINDS = {
    "rec709": ("rec709", "bt709", "rec1886", "bt1886", "g24_rec709_display", DISPLAY),
    "srgb": ("srgb", "sRGB - Display", "srgb_rec709_display"),
    "displayp3": ("displayp3", "Display P3 - Display", "srgb_p3d65_display"),
    "g22": ("g22", "Gamma 2.2 Rec.709 - Display", "g22_rec709_display"),
    "hlg2020": ("hlg2020", "hlg", "rec2100_hlg_display", "Rec.2100-HLG - Display"),
    "pq2020": ("pq2020", "pq", "rec2100_pq_display", "Rec.2100-PQ - Display"),
    "sdr2020": ("sdr2020", "Rec.1886 Rec.2020 - Display"),
}
PRIMARIES = {
    "ACEScg": (0.713, 0.293, 0.165, 0.830, 0.128, 0.044, 0.32168, 0.33767),
    "ACES2065-1": (0.7347, 0.2653, 0.0, 1.0, 0.0001, -0.077, 0.32168, 0.33767),
    "Linear Rec.709 (sRGB)": (0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.329),
    "Linear Rec.2020": (0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.329),
    "Linear P3-D65": (0.68, 0.32, 0.265, 0.69, 0.15, 0.06, 0.3127, 0.329),
}
INTEROP = {
    "lin_ap0_scene": "ACES2065-1",
    "lin_ap1_scene": "ACEScg",
    "lin_rec709_scene": "Linear Rec.709 (sRGB)",
    "lin_rec2020_scene": "Linear Rec.2020",
    "lin_p3d65_scene": "Linear P3-D65",
}


def rec709_pair(cfg):
    """Never use the first display, a Raw view or an HDR default by accident."""
    displays = list(cfg.getDisplays())
    for name in (DISPLAY, "Rec.709", "Rec709", "Rec.709 - Display"):
        if name in displays:
            views = list(cfg.getViews(name))
            for view in SDR_VIEWS:
                if view in views:
                    return name, view
            # A custom show may publish a clearly designated SDR view.
            candidates = [
                v
                for v in views
                if re.search(r"\bSDR\b", v, re.I)
                and not re.search(r"HDR|PQ|HLG|sim|raw|2020|P3", v, re.I)
            ]
            if len(candidates) == 1:
                return name, candidates[0]
    raise ValueError(
        "No unambiguous Rec.709 SDR display/view. Set both display and view from ocio inspect"
    )


def _png_color(path):
    # Some OIIO versions only report the file format's default color space.
    # cICP takes precedence over fallback gAMA/sRGB chunks.
    result = {}
    with Path(path).open("rb") as f:
        if f.read(8) != b"\x89PNG\r\n\x1a\n":
            return result
        for _ in range(256):
            header = f.read(8)
            if len(header) != 8:
                break
            size, tag = struct.unpack(">I4s", header)
            if tag in (b"IDAT", b"IEND") or size > 64 * 1024 * 1024:
                break
            if tag == b"cICP" and size == 4:
                result["cicp"] = list(f.read(4))
            elif tag == b"sRGB" and size == 1:
                result["srgb"] = True
                f.seek(1, 1)
            elif tag == b"gAMA" and size == 4:
                result["gamma"] = struct.unpack(">I", f.read(4))[0] / 100000
            elif tag == b"cHRM" and size == 32:
                nums = struct.unpack(">8I", f.read(32))
                result["chromaticities"] = [v / 100000 for v in nums[2:] + nums[:2]]
            else:
                f.seek(size, 1)
            f.seek(4, 1)
    return result


def image_tags(spec, path):
    ext = Path(path).suffix.lower()
    tags = dict(format=ext.lstrip("."), samples=str(spec.format))
    # oiio:ColorSpace may be synthesized (e.g. lin_rec709 on any EXR).
    # Read actual authored declarations instead of trusting this hint.
    for key in (
        "ocio:colorspace",
        "colorInteropID",
        "acesImageContainerFlag",
        "chromaticities",
        "Exif:ColorSpace",
        "ICCProfile:profile_description",
        "ICCProfile:ProfileDescription",
        "ICCProfile:description",
        "png:sRGB",
    ):
        value = spec.getattribute(key)
        if value is not None:
            tags[key] = list(value) if isinstance(value, tuple) else value
    if ext == ".png":
        tags.update(_png_color(path))
    tags["icc"] = any(a.name.lower() == "iccprofile" for a in spec.extra_attribs)
    return tags


def movie_tags(meta):
    keys = (
        "primaries",
        "matrix",
        "transfer",
        "range",
        "pix_fmt",
        "bit_depth",
        "chroma_location",
        "decode_range",
        "decode_matrix",
        "decode_assumptions",
    )
    return dict(format="movie", **{k: meta.get(k) for k in keys})


def _norm(name):
    return re.sub("[^a-z0-9]", "", name.lower())


def _canonical(cfg, name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Specify a nonempty input_space")
    space = cfg.getColorSpace(INTEROP.get(name, name))
    if space and space.isData():
        raise ValueError(f"Expected a non-data color space, got {name!r}")
    # Explicit model aliases are display inputs even where a config also
    # supplies a scene-referred alias called sRGB or Rec709.
    for k, names in KINDS.items():
        labels = {_norm(label) for label in names}
        if _norm(name) in labels or (space and _norm(space.getName()) in labels):
            return k
    if space:
        return space.getName()
    raise ValueError(f"Unknown input_space {name!r}. Check the OCIO config and source metadata")


def _video(tags):
    p, t, m = (tags.get(k) for k in ("primaries", "transfer", "matrix"))
    if t in ("smpte2084", "arib-std-b67"):
        if p == "bt2020" and m in ("bt2020nc", "gbr", "rgb", None):
            return ("pq2020" if t == "smpte2084" else "hlg2020"), "HDR video tags"
        raise ValueError("Ambiguous HDR primaries or matrix. Confirm source and set input_space")
    if t == "linear" and p in ("bt709", "bt2020"):
        return ("Linear Rec.709 (sRGB)" if p == "bt709" else "Linear Rec.2020"), "linear video tags"
    if p == "smpte432" and t == "iec61966-2-1":
        return "displayp3", "P3-D65/sRGB video tags"
    if (
        p == "bt2020"
        and t in ("bt709", "bt2020-10", "bt2020-12")
        and m in ("bt2020nc", "gbr", "rgb", None)
    ):
        return "sdr2020", "BT.2020 SDR video tags"
    if p not in (None, "bt709") or m in ("bt2020nc", "bt2020c"):
        raise ValueError("Incomplete or unsupported wide-gamut video tags. Set input_space")
    if t == "iec61966-2-1":
        return "srgb", "sRGB video tags"
    if t == "bt709":
        return "rec709", "BT.709 SDR video tags"
    if t is None and m in (None, "bt709", "gbr", "rgb", "smpte170m", "bt470bg"):
        return "rec709", "assumed SDR for untagged movie"
    raise ValueError("Unsupported or ambiguous movie transfer. Set input_space explicitly")


def _chromas(values):
    if values and len(values) == 8:
        for name, expected in PRIMARIES.items():
            if all(math.isclose(a, b, abs_tol=0.00015) for a, b in zip(values, expected)):
                return name
    return None


def _image(cfg, tags):
    ext = tags["format"]
    chromas = tags.get("chromaticities")
    primary = _chromas(chromas)
    if "acesImageContainerFlag" in tags and (
        tags["acesImageContainerFlag"] != 1 or primary != "ACES2065-1"
    ):
        raise ValueError("Invalid ACES image container metadata. Confirm input_space")
    declarations = {
        k: _canonical(cfg, tags[k]) for k in ("colorInteropID", "ocio:colorspace") if k in tags
    }
    if "acesImageContainerFlag" in tags:
        declarations["acesImageContainerFlag"] = "ACES2065-1"
    if declarations:
        name = next(iter(declarations.values()))
        gamut = {
            "rec709": "Linear Rec.709 (sRGB)",
            "srgb": "Linear Rec.709 (sRGB)",
            "g22": "Linear Rec.709 (sRGB)",
            "pq2020": "Linear Rec.2020",
            "hlg2020": "Linear Rec.2020",
            "sdr2020": "Linear Rec.2020",
            "displayp3": "Linear P3-D65",
        }.get(name, name)
        if len(set(declarations.values())) != 1 or (chromas and gamut in PRIMARIES and primary != gamut):
            raise ValueError("Conflicting color declarations. Confirm input_space")
        return name, " + ".join(declarations)
    if ext == "exr":
        if primary:
            return primary, "assumed scene-linear EXR with matching chromaticities"
        raise ValueError("Ambiguous EXR encoding. Specify input_space from plate provenance")
    if "cicp" in tags:
        p, t, m, r = tags["cicp"]
        if m != 0 or r != 1:
            raise ValueError("Unsupported PNG cICP range/matrix. Normalize the source first")
        pair = {
            (1, 13): "srgb",
            (1, 1): "rec709",
            (9, 16): "pq2020",
            (9, 18): "hlg2020",
            (12, 13): "displayp3",
            (1, 8): "Linear Rec.709 (sRGB)",
        }.get((p, t))
        if pair:
            return pair, "PNG cICP"
        raise ValueError("Unknown cICP profile. Confirm input_space")
    if tags.get("icc"):
        desc = " ".join(str(v) for k, v in tags.items() if k.lower().startswith("iccprofile:")).lower()
        if "display p3" in desc:
            return "displayp3", "Display P3 ICC description"
        if "srgb" in desc:
            return "srgb", "sRGB ICC description"
        raise ValueError("Unrecognized ICC profile. Confirm input_space or convert the source upstream")
    if tags.get("srgb") or tags.get("Exif:ColorSpace") == 1:
        return "srgb", "sRGB image metadata"
    if tags.get("gamma") is not None:
        gamma = tags["gamma"]
        if primary not in (None, "Linear Rec.709 (sRGB)") or (chromas and not primary):
            raise ValueError("Unknown gamma/gamut pair. Set input_space")
        if abs(gamma - 1) < 0.0001:
            return "Linear Rec.709 (sRGB)", "PNG linear gamma"
        if abs(gamma - 0.45455) < 0.001:
            return "g22", "PNG gamma 2.2"
        if abs(gamma - 0.41667) < 0.001:
            return "rec709", "PNG gamma 2.4"
        raise ValueError("Unknown PNG gamma. Confirm input_space")
    if ext == "dpx" or chromas or tags["samples"] in ("half", "float", "double"):
        raise ValueError("Ambiguous image encoding. Specify input_space")
    return "rec709", "assumed SDR for untagged integer image"


def decide(cfg, req, tags):
    name = req.get("input_space")
    ready = req.get("display_ready", False)
    if ready and name:
        raise ValueError("Use input_space or display_ready, never both")
    if name:
        value, basis = _canonical(cfg, name), "explicit input_space"
    elif ready:
        declared = [tags.get(k) for k in ("colorInteropID", "ocio:colorspace") if tags.get(k)]
        if (
            tags.get("transfer") in ("arib-std-b67", "smpte2084")
            or tags.get("cicp", [None, None])[1] in (16, 18)
            or any(_canonical(cfg, label) in ("pq2020", "hlg2020") for label in declared)
        ):
            raise ValueError("HDR is marked display_ready. Set the actual input_space")
        value, basis = "rec709", "explicit display_ready"
    else:
        value, basis = _video(tags) if tags["format"] == "movie" else _image(cfg, tags)
        value = _canonical(cfg, value)
    if value in KINDS:
        space = model_display.input_name(value)
    else:
        space = value
    return dict(
        input_space=space, kind=value if value in KINDS else "scene", resolved_by=basis, source_tags=tags
    )


def master_tag(decision):
    """Only add a label when it is supported by the source or operator."""
    if not decision or decision["resolved_by"].startswith("assumed"):
        return None
    if decision["resolved_by"].startswith("explicit") or decision["kind"] in KINDS:
        return decision["input_space"]
    return None


def plan(cfg, req, tags, processor_for):
    """Never select an input based on pixel statistics or the first available view."""
    resolved = decide(cfg, req, tags)
    opts = dict(req, input_space=resolved["input_space"])
    if req.get("target_space") or req.get("display") or req.get("view"):
        cpu, info = processor_for(cfg, opts)
        return cpu, dict(resolved, **info, policy="explicit override")
    if resolved["kind"] in KINDS:
        if req.get("exposure"):
            raise ValueError("Exposure needs a scene-referred input_space")
        cpu, info = model_display.processor(resolved["kind"])
    else:
        space = cfg.getColorSpace(resolved["input_space"])
        if space.getReferenceSpaceType() == ocio.REFERENCE_SPACE_DISPLAY:
            raise ValueError("Unsupported display input. Set an approved display conversion")
        display, view = rec709_pair(cfg)
        cpu, info = processor_for(cfg, dict(opts, display=display, view=view))
    return cpu, {**resolved, **info, "policy": "Rec.709 SDR", "target_peak_nits": 100}


def view_rgb(pixels, processor, associated):
    """Return a new contiguous float array and pre-quantization clipping counts."""
    import numpy as np

    rgb = np.array(pixels[:, :, :3], dtype=np.float32, order="C", copy=True)
    mask = None
    if associated and pixels.shape[2] == 4:
        alpha = pixels[:, :, 3]
        if not np.isfinite(alpha).all():
            raise ValueError("Non-finite alpha")
        mask = alpha > 0
        with np.errstate(over="raise"):
            np.divide(rgb, alpha[:, :, None], out=rgb, where=mask[:, :, None])
        rgb[~mask] = 0
    if not np.isfinite(rgb).all():
        raise ValueError("Non-finite RGB input")
    stats = dict(input_range=[float(rgb.min()), float(rgb.max())])
    if processor is not None:
        processor.applyRGB(rgb)
    if mask is not None:
        rgb[~mask] = 0
    if not np.isfinite(rgb).all():
        raise ValueError("Non-finite RGB after OCIO")
    stats.update(below_zero=int(np.count_nonzero(rgb < 0)), above_one=int(np.count_nonzero(rgb > 1)))
    np.clip(rgb, 0, 1, out=rgb)
    return rgb, stats
