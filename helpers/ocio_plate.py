#!/usr/bin/env python3
"""Turn a trusted OCIO config and local plates into aligned RGB16 viewing proxies."""

from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

try:
    import numpy as np
    import OpenImageIO as oiio
    import PyOpenColorIO as ocio
except ImportError as exc:
    raise SystemExit(f"Install numpy, OpenImageIO and opencolorio in the plate environment: {exc}")

MAX_REQUEST = 16 * 1024 * 1024
MAX_PARTS = 256
MAX_PIXELS = 134_217_728
FIELDS = {
    "action", "config", "files", "first", "output", "input_space", "display", "view",
    "target_space", "exposure", "subimage", "layer", "channels", "alpha",
}


def local(name, *, new=False):
    path = Path(name)
    if not path.is_absolute():
        raise ValueError(f"Expected an absolute local path for {path}")
    if new and (path.is_symlink() or path.exists()):
        raise ValueError(f"Use a new output directory: {path}")
    path = path.resolve(strict=not new)
    root = os.getenv("ROTOISFUN_ROOT")
    if root and not path.is_relative_to(Path(root).resolve(strict=True)):
        raise ValueError(f"Outside the MCP root: {path}")
    if not new and not path.is_file():
        raise ValueError(f"Expected a local file: {path}")
    return path


def config_for(name):
    if not name.startswith("ocio://"):
        # A show config selected at process startup can live outside the shot.
        if os.getenv("ROTOISFUN_OCIO_CONFIG") != name:
            name = str(local(name))
        elif not Path(name).is_absolute() or not Path(name).is_file():
            raise ValueError("ROTOISFUN_OCIO_CONFIG must name a trusted absolute file")
    config = ocio.Config.CreateFromFile(name)
    if name.startswith("ocio://"):
        # Resolve both default and the rolling cg/studio "latest" aliases.
        name = "ocio://" + config.getName()
    info = dict(config=name, config_name=config.getName(), config_cache_id=config.getCacheID(),
                ocio_version=ocio.GetVersion(), oiio_version=oiio.VERSION_STRING)
    return config, info


def processor_for(config, req):
    def color(name):
        space = config.getColorSpace(name) if name else None
        if not space or space.isData():
            raise ValueError(f"Expected a non-data color space, got {name!r}")
        return space.getName()

    source = color(req.get("input_space"))
    ev = req.get("exposure", 0)
    if type(ev) not in (int, float) or not -24 <= ev <= 24:
        raise ValueError("exposure must be between -24 and +24 stops")
    info = dict(input_space=source, exposure=ev)
    transforms = []
    if ev:
        # Apply stops in the config's scene-linear space even for a log plate.
        linear = color("scene_linear")
        transforms.append(ocio.ColorSpaceTransform(src=source, dst=linear))
        transforms.append(ocio.MatrixTransform.Scale([2.0**ev] * 3 + [1.0]))
        source = info["exposure_space"] = linear
    display, view = req.get("display"), req.get("view")
    if req.get("target_space"):
        if display or view:
            raise ValueError("Choose either target_space or display and view")
        target = color(req["target_space"])
        transforms.append(ocio.ColorSpaceTransform(src=source, dst=target))
        info.update(target_space=target)
    else:
        if display not in config.getDisplays() or view not in config.getViews(display):
            raise ValueError("Supply a display and view from inspect, or a target_space")
        transforms.append(ocio.DisplayViewTransform(src=source, display=display, view=view))
        info.update(display=display, view=view)
    processor = config.getProcessor(ocio.GroupTransform(transforms=transforms))
    info["processor_cache_id"] = processor.getCacheID()
    return processor.getDefaultCPUProcessor(), info


def open_image(path):
    options = oiio.ImageSpec()
    # Read a straight PNG/TIFF as stored, avoiding a lossy integer premultiply.
    options.attribute("oiio:UnassociatedAlpha", 1)
    inp = oiio.ImageInput.open(str(path), options)
    if not inp:
        raise ValueError(oiio.geterror() or f"Could not open {path}")
    if inp.spec().get_int_attribute("oiio:Movie"):
        inp.close()
        raise ValueError("Use a still or image sequence, not a movie")
    return closing(inp)


def windows(spec):
    return dict(data_window=[spec.x, spec.y, spec.width, spec.height],
                display_window=[spec.full_x, spec.full_y, spec.full_width, spec.full_height],
                pixel_aspect=spec.get_float_attribute("PixelAspectRatio", 1.0),
                part=spec.get_string_attribute("oiio:subimagename"))


def describe(spec, index):
    # Avoid returning unbounded annotations, ICC blobs or embedded image payloads.
    keep = ("oiio:ColorSpace", "oiio:UnassociatedAlpha", "chromaticities",
            "acesImageContainerFlag", "adoptedNeutral", "whiteLuminance", "compression",
            "framesPerSecond", "timeCode", "smpte:TimeCode", "Orientation")
    metadata = {k: v for k in keep if (v := spec.getattribute(k)) is not None}
    channels = list(spec.channelnames)
    layers = sorted({c.rpartition(".")[0] for c in channels})
    return dict(subimage=index, channels=channels, layers=layers, deep=spec.deep,
                format=str(spec.format), channel_formats=list(map(str, spec.channelformats)),
                alpha_channel=spec.alpha_channel, metadata=metadata, **windows(spec))


def inspect(config, info, files):
    if len(files) > 1:
        raise ValueError("Inspect one representative file at a time")
    default = config.getDefaultDisplay()
    parts = []
    if files:
        with open_image(local(files[0])) as inp:
            while inp.seek_subimage(len(parts), 0):
                if len(parts) == MAX_PARTS:
                    raise ValueError(f"More than {MAX_PARTS} parts")
                parts.append(describe(inp.spec(), len(parts)))
    return dict(**info, color_spaces=list(config.getColorSpaceNames()),
                roles=dict(config.getRoles()), default_display=default,
                default_view=config.getDefaultView(default) if default else "",
                displays={d: list(config.getViews(d)) for d in config.getDisplays()},
                builtins=["ocio://" + item[0] for item in ocio.BuiltinConfigRegistry().getBuiltinConfigs()],
                subimages=parts)


def pick_channels(spec, req):
    names = list(spec.channelnames)
    selected = req.get("channels")
    if selected is None:
        layer = req.get("layer", "")
        prefix = layer + "." if layer else ""
        selected = [prefix + c for c in "RGB"]
        if prefix + "A" in names:
            selected.append(prefix + "A")
    elif req.get("layer"):
        raise ValueError("Choose layer or channels, not both")
    if (not isinstance(selected, list) or len(selected) not in (3, 4)
            or not all(isinstance(n, str) and n in names for n in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError(f"Select distinct R,G,B[,A] channels from inspect, got {selected!r}")
    return selected


def read_selected(inp, index, spec, selected):
    indices = [spec.channelnames.index(n) for n in selected]

    def read(lo, hi):
        data = inp.read_image(index, 0, lo, hi, oiio.FLOAT)
        if data is None:
            raise ValueError(inp.geterror() or "Plate decode failed")
        return data

    # Don't pull every AOV into RAM to extract a single beauty layer.
    lo, hi = min(indices), max(indices) + 1
    if hi - lo == len(indices):
        pixels = read(lo, hi)
        if indices == list(range(lo, hi)):
            return pixels
        return pixels[:, :, [i - lo for i in indices]]
    return np.concatenate([read(i, i + 1) for i in indices], axis=2)


def convert(inp, req, processor):
    index = req.get("subimage", 0)
    if type(index) is not int or not 0 <= index < MAX_PARTS or not inp.seek_subimage(index, 0):
        raise ValueError("Invalid subimage index")
    spec = inp.spec()
    if spec.deep or spec.depth != 1:
        raise ValueError("Flatten deep or volume data to a 2D plate first")
    if spec.get_int_attribute("Orientation", 1) != 1:
        raise ValueError("Normalize plate orientation before preparing the sequence")
    info = windows(spec)
    if not math.isfinite(info["pixel_aspect"]) or info["pixel_aspect"] <= 0:
        raise ValueError("Invalid pixel aspect ratio")
    for _, _, w, h in (info["data_window"], info["display_window"]):
        if min(w, h) < 1 or max(w, h) > 32768 or w * h > MAX_PIXELS:
            raise ValueError("Invalid size or window exceeds 128 megapixels")
    names = pick_channels(spec, req)
    info.update(subimage=index, channels=names)
    x, y, w, h = info["data_window"]
    left, top, width, height = info["display_window"]
    x0, y0 = max(x, left), max(y, top)
    x1, y1 = min(x + w, left + width), min(y + h, top + height)
    if x0 >= x1 or y0 >= y1:
        raise ValueError("Data and display windows do not intersect")
    alpha_mode = req.get("alpha", "associated")
    if alpha_mode not in ("associated", "straight", "ignore"):
        raise ValueError("alpha must be associated, straight or ignore")
    associated = (len(names) == 4 and alpha_mode == "associated"
                  and not spec.get_int_attribute("oiio:UnassociatedAlpha"))
    info["unpremultiplied"] = associated
    data = read_selected(inp, index, spec, names if associated else names[:3])
    sample = data[y0-y:y1-y, x0-x:x1-x]
    rgb = np.ascontiguousarray(sample[:, :, :3])
    if not np.isfinite(rgb).all():
        raise ValueError("Non-finite RGB input")
    if associated:
        alpha = sample[:, :, 3]
        if not np.isfinite(alpha).all():
            raise ValueError("Non-finite alpha")
        covered = alpha > 0
        with np.errstate(over="raise"):
            np.divide(rgb, alpha[:, :, None], out=rgb, where=covered[:, :, None])
        rgb[~covered] = 0
        del alpha
    del data, sample
    info["input_range"] = [float(rgb.min()), float(rgb.max())]
    # Do not constrain scene values before OCIO or pass alpha through the view.
    processor.applyRGB(rgb)
    if associated:
        rgb[~covered] = 0
    if not np.isfinite(rgb).all():
        raise ValueError("Non-finite RGB after OCIO")
    info.update(below_zero=int(np.count_nonzero(rgb < 0)),
                above_one=int(np.count_nonzero(rgb > 1)))
    np.clip(rgb, 0, 1, out=rgb)
    rgb *= 65535
    np.rint(rgb, out=rgb)
    canvas = np.zeros((height, width, 3), dtype=np.uint16)
    canvas[y0-top:y1-top, x0-left:x1-left] = rgb
    return canvas, info


def save_png(path, data):
    spec = oiio.ImageSpec(data.shape[1], data.shape[0], 3, oiio.UINT16)
    out = oiio.ImageOutput.create(str(path))
    if not out or not out.open(str(path), spec):
        raise ValueError(out.geterror() if out else oiio.geterror())
    try:
        if not out.write_image(data):
            raise ValueError(out.geterror())
    finally:
        if not out.close():
            raise ValueError(out.geterror())
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(config, info, req, files):
    first = req.get("first", 1001)
    if (not 1 <= len(files) <= 100_000 or type(first) is not int
            or first < -10_000_000 or first + len(files) - 1 > 10_000_000):
        raise ValueError("Expected 1 to 100000 files and a valid frame range")
    processor, transform = processor_for(config, req)
    output = local(req["output"], new=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    summary = dict(**info, **transform, source=str(output / "plate.####.png"),
                   manifest=str(output / "manifest.json"), frames=len(files),
                   first=first, last=first + len(files) - 1, alpha=req.get("alpha", "associated"),
                   format="RGB16 PNG")
    records = []
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)
        for frame, filename in enumerate(files, first):
            try:
                path = local(filename)
                with open_image(path) as inp:
                    data, detail = convert(inp, req, processor)
                if records and any(detail[key] != records[0][key] for key in
                                   ("display_window", "part", "pixel_aspect", "channels",
                                    "unpremultiplied")):
                    raise ValueError("Display window, pixel aspect, part or channels changed")
                png = stage / f"plate.{frame:04d}.png"
                digest = save_png(png, data)
                records.append(dict(frame=frame, input=str(path), file=png.name,
                                    sha256=digest, **detail))
                del data
            except Exception as exc:
                raise ValueError(f"Frame {frame}: {exc}") from exc
        first_frame = records[0]
        summary.update(width=first_frame["display_window"][2], height=first_frame["display_window"][3],
                       pixel_aspect=first_frame["pixel_aspect"], channels=first_frame["channels"],
                       display_window=first_frame["display_window"], subimage=first_frame["subimage"],
                       below_zero=sum(r["below_zero"] for r in records),
                       above_one=sum(r["above_one"] for r in records))
        manifest = dict(**summary, schema=1, mapping=records)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                                            encoding="utf-8")
        stage.rename(output)
    return summary


def run(request):
    if not isinstance(request, dict) or set(request) - FIELDS:
        raise ValueError("Invalid or unknown plate options")
    req = {key: value for key, value in request.items() if value is not None}
    files = req.get("files", [])
    if not isinstance(files, list):
        raise ValueError("Expected a list of files")
    config, info = config_for(req.get("config", "ocio://default"))
    if req.get("action") == "inspect":
        return inspect(config, info, files)
    if req.get("action") == "prepare":
        return prepare(config, info, req, files)
    raise ValueError("action must be inspect or prepare")


if __name__ == "__main__":
    try:
        oiio.attribute("threads", 2)
        oiio.attribute("try_all_readers", 0)
        payload = sys.stdin.buffer.read(MAX_REQUEST + 1)
        if len(payload) > MAX_REQUEST:
            raise ValueError("Plate request exceeds 16 MiB")
        response = json.dumps(run(json.loads(payload)), separators=(",", ":"), allow_nan=False)
        if len(response) > 2 * 1024 * 1024:
            raise ValueError("Inspection exceeds 2 MiB")
        print(response)
    except Exception as error:
        raise SystemExit(f"OCIO plate: {str(error)[:2000]}") from None
