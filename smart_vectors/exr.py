"""Raw full-frame image I/O for SmartVectors, in top-to-bottom scanline order."""

from contextlib import closing, contextmanager
from dataclasses import dataclass
import hashlib
from fractions import Fraction
import math
from pathlib import Path

import numpy as np
import OpenImageIO as oiio


@dataclass(frozen=True)
class Geometry:
    width: int
    height: int
    x: int = 0
    y: int = 0
    aspect: float = 1.0

    def __post_init__(self):
        if (any(type(value) is not int for value in (self.width, self.height, self.x, self.y))
                or min(self.width, self.height) <= 0
                or not math.isfinite(self.aspect) or self.aspect <= 0):
            raise ValueError("Invalid image geometry")

    def compatible(self, other):
        return (isinstance(other, Geometry)
                and (self.width, self.height, self.x, self.y)
                == (other.width, other.height, other.x, other.y)
                and math.isclose(self.aspect, other.aspect, rel_tol=1e-6))


def _channel_names(names):
    if isinstance(names, str):
        raise ValueError("Use a sequence of channel names")
    try:
        names = tuple(names)
    except TypeError as error:
        raise ValueError("Use a sequence of channel names") from error
    if (not names or not all(isinstance(name, str) and name and "\0" not in name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Expected distinct, nonempty channel names")
    return names


@contextmanager
def _open_image(path):
    config = oiio.ImageSpec()
    config.attribute("oiio:UnassociatedAlpha", 1)
    config.attribute("oiio:RawColor", 1)
    image = oiio.ImageInput.open(str(path), config)
    if image is None:
        raise ValueError(oiio.geterror() or f"Cannot open {path}")
    with closing(image):
        spec = image.spec()
        if spec.get_int_attribute("oiio:subimages", 1) != 1 or image.seek_subimage(1, 0):
            raise ValueError(f"Multipart or multi-image input is unsupported: {path}")
        if spec.deep or spec.depth != 1 or spec.full_depth != 1:
            raise ValueError(f"Expected a flat 2D image: {path}")
        if spec.get_int_attribute("oiio:Movie") or spec.get_int_attribute("Orientation", 1) != 1:
            raise ValueError(f"Expected an upright still image: {path}")
        if ((spec.x, spec.y, spec.width, spec.height)
                != (spec.full_x, spec.full_y, spec.full_width, spec.full_height)):
            raise ValueError(f"Cropped or overscan images are unsupported: {path}")
        geometry = Geometry(spec.width, spec.height, spec.x, spec.y,
                            spec.get_float_attribute("PixelAspectRatio", 1.0))
        yield image, geometry, _channel_names(spec.channelnames)


def inspect_image(path):
    """Return the image geometry and channel names without reading its pixels."""
    with _open_image(path) as (_, geometry, names):
        return geometry, names


def frame_rate(path):
    with _open_image(path) as (image, _, _):
        rate = image.spec().getattribute("framesPerSecond")
        if rate is None:
            return None
        if isinstance(rate, tuple):
            if len(rate) != 2 or rate[1] == 0:
                raise ValueError(f"Bad frame rate in {path}")
            value = Fraction(*rate)
        else:
            value = Fraction(str(rate)).limit_denominator(100000)
        if not 0 < value <= 10000:
            raise ValueError(f"Bad frame rate in {path}")
        return value


def read_planes(path, names, geometry):
    """Decode only requested planes into a float32 H x W x C array."""
    names = _channel_names(names)
    with _open_image(path) as (image, actual, available):
        if not actual.compatible(geometry):
            raise ValueError(f"Image geometry mismatch for {path}: {actual} != {geometry}")
        missing = [name for name in names if name not in available]
        if missing:
            raise ValueError(f"Missing channels in {path}: {missing}")
        indices = [available.index(name) for name in names]

        def read(first, end):
            pixels = image.read_image(0, 0, first, end, oiio.FLOAT)
            if pixels is None:
                raise ValueError(image.geterror() or f"Image decode failed: {path}")
            if (pixels.dtype != np.float32
                    or pixels.shape != (actual.height, actual.width, end - first)
                    or not np.isfinite(pixels).all()):
                raise ValueError(f"Invalid or non-finite pixels in {path}")
            return pixels

        first = indices[0]
        if indices == list(range(first, first + len(indices))):
            return read(first, first + len(indices))
        result = np.empty((actual.height, actual.width, len(names)), dtype=np.float32)
        for i, index in enumerate(indices):
            result[:, :, i] = read(index, index + 1)[:, :, 0]
        return result


def _hash_planes(hashes, names, pixels):
    for i, name in enumerate(names):
        hashes[name].update(np.ascontiguousarray(pixels[:, :, i]))


def write_vectors(path, geometry, names, strips, fps=None):
    """Stream consecutive row strips to a lossless float EXR and verify its pixels.

    Source strips may be reused by the caller after yield. The caller owns the
    staging path and any cleanup after a failed write or verification.
    """
    names = _channel_names(names)
    if Path(path).suffix.lower() != ".exr":
        raise ValueError("SmartVectors output must end in .exr")
    width, height = geometry.width, geometry.height
    spec = oiio.ImageSpec(width, height, len(names), oiio.FLOAT)
    spec.x = spec.full_x = geometry.x
    spec.y = spec.full_y = geometry.y
    spec.channelnames = list(names)
    spec.alpha_channel = names.index("A") if "A" in names else -1
    spec.attribute("PixelAspectRatio", float(geometry.aspect))
    spec.attribute("compression", "zip")
    spec.attribute("oiio:ColorSpace", "Raw")
    if fps is not None:
        spec.attribute("framesPerSecond", "rational", (fps.numerator, fps.denominator))

    output = oiio.ImageOutput.create(str(path))
    if output is None or not output.open(str(path), spec):
        raise ValueError((output.geterror() if output else oiio.geterror()) or f"Cannot write {path}")
    hashes = {name: hashlib.sha256() for name in names}
    row = geometry.y
    end = row + height
    try:
        for block in strips:
            if (not isinstance(block, np.ndarray) or block.dtype != np.float32
                    or block.ndim != 3 or block.shape[1:] != (width, len(names))
                    or not 0 < len(block) <= end - row or not np.isfinite(block).all()):
                raise ValueError(f"Invalid or non-finite float32 strip at row {row}")
            block = np.ascontiguousarray(block)
            _hash_planes(hashes, names, block)
            next_row = row + len(block)
            if not output.write_scanlines(row, next_row, 0, block):
                raise ValueError(output.geterror() or f"EXR write failed at row {row}")
            row = next_row
        if row != end:
            raise ValueError(f"Incomplete EXR strips: stopped at row {row}, expected {end}")
    finally:
        closed = output.close()
    if not closed:
        raise ValueError(output.geterror() or f"EXR close failed: {path}")
    if fps is not None and frame_rate(path) != fps:
        raise ValueError(f"EXR frame rate mismatch: {path}")

    with _open_image(path) as (image, actual, order):
        saved = image.spec()
        if (not actual.compatible(geometry) or set(order) != set(names)
                or saved.get_string_attribute("compression") != "zip"
                or any(saved.channelformat(i) != oiio.FLOAT for i in range(len(order)))):
            raise ValueError(f"EXR metadata mismatch: {path}")
        readback = {name: hashlib.sha256() for name in order}
        lines = max(1, min(128, (16 << 20) // (4 * width * len(names))))
        for row in range(geometry.y, end, lines):
            next_row = min(end, row + lines)
            block = image.read_scanlines(0, 0, row, next_row, 0, 0, len(order), oiio.FLOAT)
            if block is None or block.shape != (next_row - row, width, len(order)):
                raise ValueError(image.geterror() or f"EXR verification failed at row {row}: {path}")
            _hash_planes(readback, order, block)
        if any(hashes[name].digest() != readback[name].digest() for name in names):
            raise ValueError(f"EXR pixel verification failed: {path}")
