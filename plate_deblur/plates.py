"""Use the repository's fixed viewing transform. Never invert an SDR view."""

import sys
from pathlib import Path

import cv2
import numpy as np
import OpenImageIO as oiio

# These helpers also run standalone inside the embedded RotoIsFun bundle.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
try:
    import model_color
    import ocio_plate
finally:
    sys.path.pop(0)


def processor(args):
    if args.input_space == "rec709":
        if args.config or args.view or args.display:
            raise ValueError("Supply OCIO settings only with a scene-linear EXR")
        return None, {"input_space": "rec709"}
    if bool(args.display) != bool(args.view):
        raise ValueError("Supply both display and view")
    cfg, info = ocio_plate.config_for(args.config or "ocio://studio-config-latest")
    space = cfg.getColorSpace(args.input_space)
    if not space or space.getEncoding() != "scene-linear":
        raise ValueError("Choose an OCIO space with scene-linear encoding for EXR input")
    display, view = (args.display, args.view) if args.view else model_color.rec709_pair(cfg)
    cpu, transform = ocio_plate.processor_for(
        cfg, {"input_space": args.input_space, "display": display, "view": view}
    )
    return cpu, {**info, **transform}


def resize(data, limit):
    h, w = data.shape[:2]
    if not limit or max(h, w) <= limit:
        return data
    scale = limit / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(data, size, interpolation=cv2.INTER_AREA)


def read(path, cpu, limit, straight):
    is_exr = path.suffix.lower() == ".exr"
    if is_exr != (cpu is not None) or (not is_exr and path.suffix.lower() != ".png"):
        raise ValueError("Use scene-linear EXRs with an explicit input space or Rec.709 RGB PNGs")
    with ocio_plate.open_image(path) as inp:
        spec = oiio.ImageSpec(inp.spec())
        if (
            spec.deep
            or spec.depth != 1
            or spec.get_int_attribute("Orientation", 1) != 1
            or spec.channelnames not in (("R", "G", "B"), ("R", "G", "B", "A"))
            or spec.get_int_attribute("oiio:subimages", 1) != 1
            or inp.seek_subimage(1, 0)
            or inp.seek_subimage(0, 1)
        ):
            raise ValueError("Use one flat, upright RGB(A) part without extra planes")
        if not is_exr and spec.nchannels != 3:
            raise ValueError("Provide RGB PNGs without alpha")
        geo = ocio_plate.windows(spec)
        if (
            not 0 < geo["pixel_aspect"] < 100
            or min(spec.width, spec.height) < 1
            or max(spec.width, spec.height) > 32768
            or spec.width * spec.height > ocio_plate.MAX_PIXELS
        ):
            raise ValueError("Invalid plate dimensions or pixel aspect")
        if geo["data_window"] != geo["display_window"]:
            raise ValueError("Flatten overscan or cropped data windows upstream")
        data = ocio_plate.read_selected(inp, 0, spec, list(spec.channelnames))
    if not np.isfinite(data).all():
        raise ValueError("Non-finite source pixels")
    model = resize(data, limit)
    associated = not straight and not spec.get_int_attribute("oiio:UnassociatedAlpha")
    rgb, _ = model_color.view_rgb(model, cpu, associated)
    return rgb, spec, data


def mask(path, shape, limit):
    if path.suffix.lower() != ".png":
        raise ValueError("Masks must be grayscale coverage PNGs")
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None or a.shape != shape or a.dtype not in (np.uint8, np.uint16):
        raise ValueError("Mask must be a single channel PNG matching the stored plate")
    return resize(a.astype(np.float32) / np.iinfo(a.dtype).max, limit)


def write_view(path, rgb):
    data = np.rint(rgb * 65535).clip(0, 65535).astype(np.uint16)
    if not cv2.imwrite(str(path), data[:, :, ::-1]):
        raise OSError(f"Failed to write {path}")
    check = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if check is None or not np.array_equal(check[:, :, ::-1], data):
        raise OSError(f"RGB16 readback failed for {path}")


def detail_gain(before, after, strength):
    # Approximate a change in display-light exposure. Reject broad changes in
    # grading and constrain the residual to one stop before applying coverage.
    def stops(rgb):
        y = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        return 2.4 * np.log2(y + 0.035)

    delta = stops(after) - stops(before)
    detail = delta - cv2.GaussianBlur(delta, (0, 0), 5.0)
    return np.exp2(np.clip(detail, -1, 1) * strength)


def write_linear(path, spec, data, gain):
    """Transfer local contrast to source RGB only. Do not clip HDR or change alpha."""
    if data.shape[2] == 4:
        gain = np.where(data[:, :, 3] > 0, gain, 1)
    data[:, :, :3] *= gain[:, :, None]
    if not np.isfinite(data).all():
        raise ValueError("Non-finite result")
    dst = oiio.ImageSpec(spec)
    dst.set_format(oiio.FLOAT)
    dst.channelformats = ()
    dst.attribute("compression", "zip")
    out = oiio.ImageOutput.create(str(path))
    if not out or not out.open(str(path), dst):
        raise OSError(f"Cannot create {path}")
    try:
        if not out.write_image(data):
            raise OSError(out.geterror())
    finally:
        if not out.close():
            raise OSError(out.geterror())
    with ocio_plate.open_image(path) as inp:
        saved = inp.spec()
        if (
            ocio_plate.windows(saved) != ocio_plate.windows(spec)
            or saved.channelnames != spec.channelnames
            or saved.format != oiio.FLOAT
            or not np.array_equal(inp.read_image(format=oiio.FLOAT), data)
        ):
            raise OSError(f"EXR readback failed for {path}")
