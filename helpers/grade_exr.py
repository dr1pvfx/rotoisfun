"""Write grading EXRs from numeric masks, optional float beauty and metric depth.

The caller supplies display-window masks in final output order. Only the beauty
RGB enters OCIO. Use an isolated worker per show config and sequence.
"""

from contextlib import closing
from fractions import Fraction
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re

import numpy as np
import OpenImageIO as oiio
import PyOpenColorIO as ocio


_DEPTH_CHANNELS = ("Z", "depth_raw.Z")

# https://docs.acescentral.com/specifications/acescg/
_AP1 = (.713, .293, .165, .830, .128, .044, .32168, .33767)
_AP0 = (.7347, .2653, .0, 1., .0001, -.077, .32168, .33767)
_REC709 = (.64,.33,.30,.60,.15,.06,.3127,.329)
_REC2020 = (.708,.292,.170,.797,.131,.046,.3127,.329)
_P3 = (.68,.32,.265,.69,.15,.06,.3127,.329)
_PRIMARIES = {"Rec.1886 Rec.709 - Display": _REC709, "sRGB - Display": _REC709,
              "Gamma 2.2 Rec.709 - Display": _REC709, "Linear Rec.709 (sRGB)": _REC709,
              "Display P3 - Display": _P3, "Linear P3-D65": _P3,
              "Rec.2100-PQ - Display": _REC2020, "Rec.2100-HLG - Display": _REC2020,
              "Rec.1886 Rec.2020 - Display": _REC2020, "Linear Rec.2020": _REC2020,
              "ACEScg": _AP1, "ACES - ACEScg": _AP1,
              "ACES2065-1": _AP0, "ACES - ACES2065-1": _AP0}


def _local(path, *, new=False, media=False):
    p = Path(path)
    if new and (p.is_symlink() or p.exists()):
        raise ValueError(f"Choose a new EXR file: {p}")
    p = p.resolve(strict=not new)
    root = os.getenv("ROTOISFUN_ROOT")
    if root and not p.is_relative_to(Path(root).resolve(strict=True)):
        extra = json.loads(os.getenv("ROTOISFUN_GRADE_MEDIA", "[]")) if media and not new else []
        if not isinstance(extra, list) or not all(isinstance(d, str) for d in extra):
            raise ValueError("Invalid read-only grade media directories")
        allowed = [Path(d).resolve(strict=True) for d in extra
                   if Path(d).is_absolute() and Path(d).is_dir()]
        if not any(p.is_relative_to(d) for d in allowed):
            raise ValueError(f"Outside the MCP root: {p}")
    if new:
        if p.suffix.lower() != ".exr":
            raise ValueError("Grading output must end in .exr")
    elif not p.is_file():
        raise ValueError(f"Expected a local image: {p}")
    return p


@lru_cache(maxsize=8)
def _processor(config, src, dst):
    if not config.startswith("ocio://"):
        if os.getenv("ROTOISFUN_OCIO_CONFIG") != config:
            config = str(_local(config))
        elif not Path(config).is_absolute() or not Path(config).is_file():
            raise ValueError("Invalid trusted OCIO config")
    cfg = ocio.Config.CreateFromFile(config)
    if config.startswith("ocio://"):
        config = "ocio://" + cfg.getName()

    def color(name):
        space = cfg.getColorSpace(name)
        if not space or space.isData():
            raise ValueError(f"Expected a non-data color space, got {name!r} in {config}")
        return space.getName()

    src, dst = color(src), color(dst)
    proc = cfg.getProcessor(src, dst)
    info = dict(config=config, config_name=cfg.getName(), config_cache_id=cfg.getCacheID(),
                processor_cache_id=proc.getCacheID(), input_space=src, target_space=dst,
                ocio_version=ocio.GetVersion())
    return proc.getDefaultCPUProcessor(), info


def _transform(pixels, cpu, associated):
    if cpu.isNoOp():
        return pixels
    # Operate on a copy. The caller may reuse the original frame for other
    # grades. Alpha and all matte planes must bypass every color processor.
    result = pixels.copy(order="C")
    for y in range(0, len(result), 128):
        rows = result[y:y+128]
        rgb = np.ascontiguousarray(rows[:, :, :3])
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            if associated:
                a = rows[:, :, 3:4]
                # Nonzero colors at zero alpha may be emission. Transform those
                # directly. Keep transparent black black through log conversions.
                empty = (a[:, :, 0] == 0) & ~rgb.any(axis=2)
                np.divide(rgb, a, out=rgb, where=a != 0)
            cpu.applyRGB(rgb)
            if associated:
                np.multiply(rgb, a, out=rgb, where=a != 0)
                rgb[empty] = 0
        if not np.isfinite(rgb).all():
            raise ValueError("Non-finite RGB from OCIO")
        rows[:, :, :3] = rgb
    return result


def _window(x, y, w, h):
    if (any(type(v) is not int for v in (x, y, w, h)) or min(w, h) <= 0
            or max(w, h) > 32768 or w * h > 134_217_728
            or max(abs(x), abs(y), abs(x + w), abs(y + h)) > 1_073_741_822):
        raise ValueError("Invalid frame geometry or window exceeds 128 megapixels")
    return [x, y, w, h]


def _channels(spec, layer, channels):
    if channels is not None and layer:
        raise ValueError("Choose layer or channels, not both")
    if channels is None:
        prefix = f"{layer}." if layer else ""
        channels = [prefix + c for c in "RGB"]
        if prefix + "A" in spec.channelnames:
            channels.append(prefix + "A")
    if (not isinstance(channels, (list, tuple)) or len(channels) not in (3, 4)
            or not all(isinstance(c, str) and c in spec.channelnames for c in channels)
            or len(set(channels)) != len(channels)):
        raise ValueError(f"Expected distinct R,G,B[,A] source channels, got {channels!r}")
    return list(channels)


def read_source(path, *, subimage=0, layer="", channels=None, color_reader=None):
    """Decode a local beauty once and pass the result unchanged to write_frame."""
    options = oiio.ImageSpec()
    options.attribute("oiio:UnassociatedAlpha", 1)
    inp = oiio.ImageInput.open(str(_local(path, media=True)), options)
    if not inp:
        raise ValueError(oiio.geterror() or "Cannot open source")
    with closing(inp):
        if type(subimage) is not int or not 0 <= subimage < 256 or not inp.seek_subimage(subimage, 0):
            raise ValueError("Invalid subimage")
        spec = inp.spec()
        if spec.deep or spec.depth != 1 or spec.full_depth != 1:
            raise ValueError("Flatten deep or volume data to a 2D plate first")
        if spec.get_int_attribute("oiio:Movie") or spec.get_int_attribute("Orientation", 1) != 1:
            raise ValueError("Expected an upright still or image sequence")
        full = _window(spec.full_x, spec.full_y, spec.full_width, spec.full_height)
        data = _window(spec.x, spec.y, spec.width, spec.height)
        _union(full, data)
        names = _channels(spec, layer, channels)
        info = dict(display_window=full, data_window=data, channels=names, subimage=subimage,
                    part=spec.get_string_attribute("oiio:subimagename"),
                    pixel_aspect=spec.get_float_attribute("PixelAspectRatio", 1.0),
                    unassociated=bool(spec.get_int_attribute("oiio:UnassociatedAlpha")))
        if color_reader:
            info["color_tags"] = color_reader(spec,path)
        # Preserve timing, never unrelated AOVs, private comments or stale color tags.
        fields = ("smpte:TimeCode", "framesPerSecond", "chromaticities", "ocio:colorspace", "colorInteropID")
        attrs = {a.name: (a.type, a.value) for a in spec.extra_attribs if a.name in fields}
        indices = [spec.channelnames.index(n) for n in names]

        def read(lo, hi):
            part = inp.read_image(subimage, 0, lo, hi, oiio.FLOAT)
            if part is None:
                raise ValueError(inp.geterror() or "Source decode failed")
            return part

        start = indices[0]
        if indices == list(range(start, start + len(indices))):
            pixels = read(start, start + len(indices))
        else:
            pixels = np.concatenate([read(i, i + 1) for i in indices], axis=2)
        if not np.isfinite(pixels).all():
            raise ValueError("Non-finite source pixels")
        return pixels, info, attrs


def _union(a, b):
    x, y = min(a[0], b[0]), min(a[1], b[1])
    right, bottom = (max(a[i] + a[i+2], b[i] + b[i+2]) for i in (0, 1))
    if (max(a[0], b[0]) >= min(a[0]+a[2], b[0]+b[2])
            or max(a[1], b[1]) >= min(a[1]+a[3], b[1]+b[3])):
        raise ValueError("Source data and display windows do not intersect")
    return _window(x, y, right - x, bottom - y)


def _write(path, fields, display, data, aspect, attrs, precision, compression, verify):
    """Stream strips so extra split channels do not require a second full frame."""
    x, y, w, h = data
    names = list(fields)
    spec = oiio.ImageSpec(w, h, len(fields), oiio.HALF if precision == "half" else oiio.FLOAT)
    spec.x, spec.y = x, y
    spec.full_x, spec.full_y, spec.full_width, spec.full_height = display
    spec.channelnames = names
    spec.alpha_channel = names.index("A") if "A" in names else -1
    has_depth = "Z" in fields
    formats = {name: oiio.FLOAT if name in _DEPTH_CHANNELS else spec.format for name in names}
    if has_depth:
        spec.z_channel = names.index("Z")
        spec.channelformats = list(formats.values())
    spec.attribute("compression", compression)
    spec.attribute("PixelAspectRatio", aspect)
    for name, (kind, value) in attrs.items():
        spec.attribute(name, kind, value)
    lines = max(1, min(128, (16 << 20) // (4 * w * len(fields))))

    def strips(order):
        for row in range(y, y+h, lines):
            end = min(y+h, row+lines)
            block = np.zeros((end-row, w, len(order)), dtype=np.float32)
            for i, name in enumerate(order):
                plane, (left, top, width, height) = fields[name]
                lo, hi = max(row, top), min(end, top+height)
                if lo < hi and plane is not None:
                    view = block[lo-row:hi-row, left-x:left-x+width, i]
                    samples = plane if np.isscalar(plane) else plane[lo-top:hi-top]
                    # Interleaved mixed-format scanlines must stay float32.
                    # Round only the channels that will be stored as half.
                    if has_depth and formats[name] == oiio.HALF:
                        with np.errstate(over="raise"):
                            samples = np.asarray(samples, dtype=np.float16)
                    view[:] = samples
            if not has_depth and precision == "half":
                with np.errstate(over="raise"):
                    block = block.astype(np.float16)
            yield row, end, block

    out = oiio.ImageOutput.create(str(path))
    if not out or not out.open(str(path), spec):
        raise ValueError(out.geterror() if out else oiio.geterror())
    try:
        for lo, hi, block in strips(names):
            if not out.write_scanlines(lo, hi, 0, block):
                raise ValueError(out.geterror() or f"EXR write failed at row {lo}")
    finally:
        if not out.close():
            raise ValueError(out.geterror() or f"EXR close failed for {path}")
    if not verify:
        return names

    inp = oiio.ImageInput.open(str(path))
    if not inp:
        raise ValueError(oiio.geterror() or f"Cannot verify {path}")
    with closing(inp):
        actual = inp.spec()
        order = actual.channelnames
        if (len(order) != len(fields) or set(order) != set(fields) or actual.deep
                or actual.get_int_attribute("oiio:subimages", 1) != 1
                or any(actual.channelformat(i) != formats[name] for i, name in enumerate(order))
                or (has_depth and actual.z_channel != order.index("Z"))
                or [actual.x, actual.y, actual.width, actual.height] != data
                or [actual.full_x, actual.full_y, actual.full_width, actual.full_height] != display
                or actual.get_float_attribute("PixelAspectRatio", 1.) != np.float32(aspect)):
            raise ValueError(f"EXR channels, precision or geometry changed: {path}")
        for name in attrs:
            if actual.getattribute(name) != spec.getattribute(name):
                raise ValueError(f"EXR metadata mismatch for {name}: {path}")
        for lo, hi, expected in strips(order):
            saved = inp.read_scanlines(0, 0, lo, hi, 0, 0, len(order), oiio.FLOAT)
            if saved is None or not np.array_equal(saved, expected):
                raise ValueError(f"EXR verification failed at rows {lo}..{hi-1}: {path}")
        return list(order)


def write_frame(path, planes, *, source=None, precision="half", config="ocio://default",
                input_space=None, target_space=None, alpha="associated", subimage=0,
                layer="", channels=None, origin=(0, 0), pixel_aspect=1.0, packs=None,
                verify=True, compression="zip", fps=None, source_space=None, depth=None):
    """Write a flat multilayer float EXR plus optional RGB mask packs.

    For file input, source display geometry and PAR take precedence. Keep
    overscan, pad missing beauty with transparent black and align masks to
    display coordinates. Empty slots are zero. Pack A is always one.
    Optional Z and depth_raw.Z are float32 meters on the display window.
    Zero denotes missing depth. These planes are exclusive to the master.
    """
    if precision not in ("half", "float"):
        raise ValueError("precision must be half or float")
    if compression not in ("zip", "zips", "piz", "rle", "none"):
        raise ValueError("Choose lossless EXR compression")
    if alpha not in ("associated", "straight", "ignore"):
        raise ValueError("alpha must be associated, straight or ignore")
    max_masks = 1020 if depth is None else 1020 - len(_DEPTH_CHANNELS)
    if not planes or len(planes) > max_masks:
        raise ValueError(f"Expected 1..{max_masks} matte planes")
    masks = {}
    for name, plane in planes.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,239}", name):
            raise ValueError(f"Invalid mask name: {name!r}")
        a = np.asarray(plane)
        if a.ndim != 2 or not a.size or a.dtype.kind not in "fiu":
            raise ValueError("Expected 2D coverage arrays")
        if masks and a.shape != (height, width):
            raise ValueError("All masks need the same dimensions")
        height, width = a.shape
        if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
            raise ValueError(f"Expected finite coverage in [0,1] for {name}")
        masks[name] = a.astype(np.float32, copy=False)
    if depth is not None:
        if not isinstance(depth, dict) or set(depth) != set(_DEPTH_CHANNELS):
            raise ValueError("Depth requires both Z and depth_raw.Z")
        for name, plane in depth.items():
            if (not isinstance(plane, np.ndarray) or plane.dtype != np.float32
                    or plane.shape != (height, width) or not np.isfinite(plane).all()
                    or plane.min() < 0):
                raise ValueError(f"Expected finite nonnegative display-sized float32 depth for {name}")
    display = _window(*origin, width, height)
    data = display
    info = transform = beauty = None
    attrs = {}
    if source is None or isinstance(source, np.ndarray):
        if layer or channels is not None or subimage:
            raise ValueError("Source channel selection requires an image file")
        if source is not None:
            if (source.ndim != 3 or source.shape[:2] != (height, width)
                    or source.shape[2] not in (3, 4) or source.dtype.kind != "f"):
                raise ValueError("Expected float RGB or RGBA matching matte dimensions")
            beauty = source.astype(np.float32, copy=False)
            info = dict(data_window=data, display_window=display, subimage=0, part="",
                        channels=list("RGBA"[:beauty.shape[2]]), unassociated=False,
                        pixel_aspect=pixel_aspect)
    else:
        decoded = source if isinstance(source, tuple) else read_source(
            source, subimage=subimage, layer=layer, channels=channels)
        beauty, source_info, source_attrs = decoded
        info, attrs = dict(source_info), dict(source_attrs)
        display = _window(*info["display_window"])
        source_data = _window(*info["data_window"])
        if display[2:] != [width, height]:
            raise ValueError("Source display window differs from matte dimensions")
        if (not isinstance(beauty, np.ndarray) or beauty.dtype != np.float32
                or beauty.ndim != 3 or beauty.shape[2] not in (3, 4)
                or beauty.shape[:2] != (source_data[3], source_data[2])):
            raise ValueError("Expected the decoded float image and geometry from read_source")
        data = _union(display, source_data)
        pixel_aspect = info["pixel_aspect"]
    aspect = float(pixel_aspect)
    if not math.isfinite(aspect) or not 0 < aspect <= np.finfo(np.float32).max or np.float32(aspect) == 0:
        raise ValueError("Invalid pixel aspect ratio")
    if beauty is not None and not np.isfinite(beauty).all():
        raise ValueError("Non-finite source pixels")
    if input_space is not None or target_space is not None:
        if beauty is None or not input_space or not target_space:
            raise ValueError("Conversion requires a source, input_space and target_space")
        cpu, metadata = _processor(str(config), input_space, target_space)
        associated = (alpha == "associated" and beauty.shape[2] == 4 and not info["unassociated"])
        beauty = _transform(beauty, cpu, associated)
        transform = dict(metadata, associated=associated)
        target = metadata["target_space"]
        attrs.pop("chromaticities", None)
        attrs.pop("colorInteropID", None)
        if target in _PRIMARIES:
            attrs["chromaticities"] = ("float[8]", _PRIMARIES[target])
        attrs["ocio:colorspace"] = ("string", target)
    elif beauty is not None and source_space:
        # Preserve decoded RGB. Storage colorimetry describes the original
        # encoding, never the transient model display or mask data.
        # A supplied source space can override incorrect upstream metadata.
        # Keep a single authoritative encoding when relabelling.
        attrs.pop("colorInteropID", None)
        attrs.pop("chromaticities", None)
        attrs["ocio:colorspace"] = ("string", source_space)
        if source_space in _PRIMARIES:
            attrs["chromaticities"] = ("float[8]", _PRIMARIES[source_space])
    if (beauty is not None and precision == "half"
            and (beauty.min() < -65504 or beauty.max() > 65504)):
        raise ValueError("Beauty exceeds finite half range. Choose float precision")
    if fps is not None:
        rate = Fraction(str(fps)).limit_denominator(100000)
        if not 0 < rate <= 10000:
            raise ValueError("Invalid frame rate")
        attrs["framesPerSecond"] = ("rational", (rate.numerator, rate.denominator))
    timing = {k: v for k, v in attrs.items() if k in ("framesPerSecond", "smpte:TimeCode")}
    raw = dict(timing, **{"ocio:colorspace": ("string", "Raw")})
    rgba = [None] * 4
    if beauty is None:
        rgba = (list(masks) + rgba)[:4]
        fields = {c: (masks.get(k), display) for c, k in zip("RGBA", rgba)}
        attrs = raw
    else:
        fields = {c: (beauty[:, :, i] if i < beauty.shape[2] else 1., info["data_window"])
                  for i, c in enumerate("RGBA")}
    fields.update({f"{name}.A": (plane, display) for name, plane in masks.items()})
    depth_info = {}
    if depth is not None:
        fields.update({name: (depth[name], display) for name in _DEPTH_CHANNELS})
        # A masks-only master and its independent packs share the Raw tags.
        # Keep depth metadata exclusive to the master.
        attrs = {**attrs, "rotoisfun:depth_units": ("string", "meters"),
                 "rotoisfun:depth_invalid": ("float", 0.)}
        depth_info = dict(depth_channels=list(_DEPTH_CHANNELS), depth_precision="float",
                          depth_units="meters")
    outputs = [(_local(path, new=True), fields, attrs)]
    mappings = []
    for destination, group in packs or ():
        if (not isinstance(group, (list, tuple)) or not 1 <= len(group) <= 3
                or any(name not in masks for name in group) or len(set(group)) != len(group)):
            raise ValueError("Each pack needs one to three distinct known matte names")
        rgb = (list(group) + [None] * 3)[:3]
        pack = {c: (masks.get(k), display) for c, k in zip("RGB", rgb)}
        pack["A"] = (1., data)
        dest = _local(destination, new=True)
        outputs.append((dest, pack, raw))
        mappings.append(dict(path=str(dest), rgb=rgb))
    created = []
    try:
        for dest, planes_to_save, tags in outputs:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.touch(exist_ok=False)
            created.append(dest)
            order = _write(dest, planes_to_save, display, data, aspect, tags, precision, compression, verify)
            if planes_to_save is fields:
                channel_order = order
    except BaseException:
        for dest in created:
            dest.unlink(missing_ok=True)
        raise
    return dict(width=width, height=height, origin=display[:2], display_window=display,
                data_window=data, pixel_aspect=aspect, precision=precision,
                compression=compression, channels=channel_order, masks=list(masks),
                rgba=rgba, packs=mappings, verified_files=len(created) if verify else 0,
                source=info, transform=transform, oiio_version=oiio.VERSION_STRING, **depth_info)
