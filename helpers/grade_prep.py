"""One private grading worker per job. Decode each shot in source order.

The Rust front end supplies an inventory, isolated script directory, model roots
and an optional workspace. Media paths are checked again at point of use.
"""

import contextlib
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

# Isolated mode omits the script directory. This is the private bundle written
# by the Rust executable, never the media directory.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

MOVIES = {
    ".mts": "mpegts",
    ".mov": "mov",
    ".mp4": "mov",
    ".m4v": "mov",
    ".mxf": "mxf",
    ".avi": "avi",
    ".mkv": "matroska",
    ".webm": "matroska",
    ".mpg": "mpeg",
    ".mpeg": "mpeg",
}
IMAGES = {".exr", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".dpx"}
TOKEN = re.compile(r"#+|%(\d*)d")
MAX = 1_000_001


def require(test, message):
    if not test:
        raise ValueError(message)


def paths():
    root = os.getenv("ROTOISFUN_ROOT")
    if not root:
        return ()
    return tuple(
        Path(r).resolve(strict=True)
        for r in [root, *json.loads(os.getenv("ROTOISFUN_GRADE_MEDIA", "[]"))]
    )


def local(file, *, output=False):
    p = Path(file).resolve(strict=not output)
    allowed = paths()
    if allowed and not any(p.is_relative_to(r) for r in (allowed[:1] if output else allowed)):
        raise ValueError(f"Outside the MCP root or permitted grading media roots: {p}")
    if not output:
        require(p.is_file(), f"Not a local file: {p}")
    return p


def pattern(base, name):
    require(isinstance(name, str) and name and "://" not in name, "Expected local media")
    p = base / name
    require(p.suffix.lower() in MOVIES.keys() | IMAGES, "Unsupported input container")
    tokens = list(TOKEN.finditer(p.name))
    require(len(tokens) <= 1, "Use a single frame token")
    if not tokens:
        return p, None
    t = tokens[0]
    width = len(t[0]) if t[0].startswith("#") else int(t[1] or "0")
    require(width <= 12 and p.suffix.lower() not in MOVIES, "Invalid frame token")
    return p, (t.start(), t.end(), width)


def file_at(seq, frame):
    p, token = seq
    if token:
        i, j, pad = token
        p = p.with_name(p.name[:i] + f"{frame:0{pad}d}" + p.name[j:])
    return local(p)


def fingerprint(seq, first, last):
    frames = range(first, last + 1 if seq[1] else first + 1)
    return file_stamp((f, file_at(seq, f)) for f in frames)


def file_stamp(files):
    digest = hashlib.sha256()
    for f, path in files:
        info = path.stat()
        require(info.st_size, f"Empty file at {f}")
        digest.update(f"{info.st_size} {info.st_mtime_ns}\n".encode())
    return digest.hexdigest()


# Non-constant-luminance Y'CbCr coefficients (Kr, Kb). Keep this conversion
# distinct from transfer decoding, gamut transforms and the SDR viewing path.
_YUV_COEFFICIENTS = {
    "bt709": (0.2126, 0.0722),
    "bt2020nc": (0.2627, 0.0593),
    "smpte170m": (0.299, 0.114),
    "bt470bg": (0.299, 0.114),
    "fcc": (0.30, 0.11),
    "smpte240m": (0.212, 0.087),
}


def probe_movie(path):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-f",
        MOVIES[path.suffix.lower()],
        "-select_streams",
        "v:0",
        "-show_pixel_formats",
        "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames,sample_aspect_ratio,color_space,color_transfer,"
        "color_primaries,color_range,pix_fmt,chroma_location,bits_per_raw_sample,codec_name:"
        "pixel_format=name,nb_components:pixel_format_flags=alpha,rgb,palette:component=bit_depth",
        "-of",
        "json=compact=1",
        "-i",
        str(path),
    ]
    result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    data = json.loads(result.stdout)
    require(data.get("streams"), "No video stream")
    stream = data["streams"][0]

    def tag(key):
        value = stream.get(key)
        return None if value in ("unknown", "unspecified", "N/A") else value

    # Codec precision and decoded pixel storage can differ. The latter is
    # needed to normalize the actual raw samples FFmpeg sends to the worker.
    pix_fmt = tag("pix_fmt")
    fmt = next((f for f in data["pixel_formats"] if f.get("name") == pix_fmt and pix_fmt), None)
    require(fmt, "FFmpeg could not determine the decoded movie pixel format")
    flags = fmt["flags"]
    is_rgb = bool(flags["rgb"] or flags["palette"])
    gray = not is_rgb and fmt["nb_components"] <= 2
    has_alpha = bool(flags["alpha"] or flags["palette"])
    bits = max(c["bit_depth"] for c in fmt["components"])
    matrix, transfer, primaries = tag("color_space"), tag("color_transfer"), tag("color_primaries")
    assumptions = []
    decode_matrix = "gbr" if is_rgb else "gray" if gray else matrix
    if not decode_matrix:
        if primaries == "bt2020" or transfer in ("smpte2084", "arib-std-b67", "bt2020-10", "bt2020-12"):
            decode_matrix = "bt2020nc"
        elif primaries in _YUV_COEFFICIENTS:
            decode_matrix = primaries
        elif transfer == "bt709" or stream["width"] > 1024 or stream["height"] > 576:
            decode_matrix = "bt709"
        else:
            decode_matrix = "smpte170m"
        assumptions.append(f"Untagged YUV matrix assumed {decode_matrix}")
    if not is_rgb and not gray:
        require(
            decode_matrix in _YUV_COEFFICIENTS,
            f"Unsupported YUV matrix {decode_matrix}. Render an RGB plate first",
        )
    decode_range = tag("color_range")
    if not decode_range:
        decode_range = "pc" if is_rgb or gray or pix_fmt.startswith("yuvj") else "tv"
        assumptions.append(f"Untagged range assumed {decode_range}")
    require(decode_range in ("pc", "tv"), "Unsupported source range")
    ratio = stream.get("sample_aspect_ratio", "1:1")
    a, b = (int(t) for t in (ratio if ":" in ratio else "1:1").split(":"))
    n, d = map(int, stream.get("avg_frame_rate", "0/0").split("/"))
    return dict(
        width=stream["width"],
        height=stream["height"],
        display_window=[0, 0, stream["width"], stream["height"]],
        fps=n / d if n and d else None,
        pixel_aspect=a / b if a and b else 1.0,
        count=int(stream.get("nb_frames") or 0),
        matrix=matrix,
        transfer=transfer,
        primaries=primaries,
        range=tag("color_range"),
        chroma_location=tag("chroma_location"),
        bit_depth=bits,
        bits_per_raw_sample=int(tag("bits_per_raw_sample") or 0) or None,
        pix_fmt=pix_fmt,
        codec_name=tag("codec_name"),
        has_alpha=has_alpha,
        unassociated=has_alpha and tag("codec_name") in ("png", "apng", "webp"),
        decode_matrix=decode_matrix,
        decode_range=decode_range,
        decode_assumptions=assumptions,
    )


def movie_frames(path, meta, start, end):
    """Select by decode index, including nonzero container PTS. Stream one FFmpeg process."""
    import numpy as np

    w, h = meta["width"], meta["height"]
    # Direct swscale-to-float may clip legal headroom, round full white
    # down and shift the alpha scale. Keep full-size planes at source
    # precision, using FFmpeg only for unpacking and chroma interpolation.
    matrix, levels = meta["decode_matrix"], meta["decode_range"]
    alpha = meta["has_alpha"]
    bits = max(8, meta["bit_depth"])
    floating = bool(re.search(r"f(16|32)(le|be)$", meta["pix_fmt"]))
    require(bits in ((16, 32) if floating else (8, 9, 10, 12, 14, 16)), "Unsupported sample depth")
    require(not floating or levels == "pc", "Specify full-range RGB for float movies")
    dtype = np.dtype(f"<{'f' if floating else 'u'}{(bits + 7) // 8}")
    suffix = "" if bits == 8 else ("f" if floating else "") + str(bits) + "le"
    if matrix == "gray":
        raw_format = ("ya" + (suffix or "8")) if alpha else ("gray" + suffix)
    else:
        family = "gbr" if matrix == "gbr" else ("yuva444" if alpha else "yuv444")
        raw_format = family + ("ap" if matrix == "gbr" and alpha else "p") + suffix
    planes = (1 if matrix == "gray" else 3) + int(alpha)
    rawsize = w * h * planes * dtype.itemsize
    filters = f"trim=start_frame={start}:end_frame={end+1}"
    if raw_format != meta["pix_fmt"]:
        filters += f",scale=in_range={levels}:out_range={levels},format=pix_fmts={raw_format}"

    def unpack(buffer):
        raw = np.frombuffer(buffer, dtype=dtype)
        samples = (
            raw.reshape(h, w, planes).transpose(2, 0, 1)
            if matrix == "gray"
            else raw.reshape(planes, h, w)
        )
        rgba = np.empty((h, w, 4), dtype=np.float32)
        unit = 1 << (bits - 8)
        maximum = 1 if floating else (1 << bits) - 1
        offset, span = (16 * unit, 219 * unit) if levels == "tv" else (0, maximum)
        if matrix in ("gbr", "gray"):
            for c, src in enumerate((2, 0, 1) if matrix == "gbr" else (0, 0, 0)):
                rgba[:, :, c] = samples[src]
            if not floating:
                rgba[:, :, :3] -= offset
                rgba[:, :, :3] /= span
        else:
            kr, kb = _YUV_COEFFICIENTS[matrix]
            kg = 1.0 - kr - kb
            yuv = samples[:3].astype(np.float32)
            y, cb, cr = yuv
            y -= offset
            y /= span
            yuv[1:] -= 128 * unit
            yuv[1:] /= 224 * unit if levels == "tv" else maximum
            cr *= 2 * (1 - kr)
            cb *= 2 * (1 - kb)
            rgba[:, :, 0] = y + cr
            rgba[:, :, 1] = y - (kr / kg) * cr - (kb / kg) * cb
            rgba[:, :, 2] = y + cb
        if alpha:
            rgba[:, :, 3] = samples[-1]
            rgba[:, :, 3] /= maximum
        else:
            rgba[:, :, 3] = 1.0
        return rgba

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-noautorotate",
        "-threads",
        "3",
        "-protocol_whitelist",
        "file,pipe",
        "-f",
        MOVIES[path.suffix.lower()],
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-filter_threads",
        "2",
        "-vf",
        filters,
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(end - start + 1),
        "-pix_fmt",
        raw_format,
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as p:
        try:
            for n in range(start, end + 1):
                buf = p.stdout.read(rawsize)
                require(len(buf) == rawsize, f"Truncated movie at decode index {n}")
                yield unpack(buf)
            require(not p.stdout.read(1) and not p.wait(), "Movie decoder failed")
        finally:
            if p.poll() is None:
                p.kill()


def check_window(window):
    w, h = window[2:]
    require(0 < w <= 32768 and 0 < h <= 32768 and w * h <= 134_217_728, "Unsupported image dimensions")


def inspect_image(path, part):
    import ocio_plate
    import model_color

    with ocio_plate.open_image(path) as inp:
        require(
            type(part) is int and 0 <= part < 256 and inp.seek_subimage(part, 0),
            f"Invalid part in {path}",
        )
        spec = inp.spec()
        require(
            not spec.deep and spec.depth == 1 and spec.get_int_attribute("Orientation", 1) == 1,
            "Flatten and orient source media before grading prep",
        )
        meta = ocio_plate.windows(spec)
        meta["color_tags"] = model_color.image_tags(spec, path)
        check_window(meta["display_window"])
        check_window(meta["data_window"])
        meta.update(width=spec.full_width, height=spec.full_height, names=list(spec.channelnames))
        rate = spec.getattribute("framesPerSecond")
        if isinstance(rate, tuple) and len(rate) == 2 and rate[1] and rate[0] > 0:
            meta["fps"] = rate[0] / rate[1]
        return meta


def canvas(array, info, fill=0.0):
    """Align the source data window to the plate display window without a resize."""
    import numpy as np

    x, y, w, h = info["data_window"]
    l, t, width, height = info["display_window"]
    if [x, y, w, h] == [l, t, width, height]:
        return array
    out = np.full((height, width, *array.shape[2:]), fill, dtype=array.dtype)
    x0, y0 = max(x, l), max(y, t)
    x1, y1 = min(x + w, l + width), min(y + h, t + height)
    require(x0 < x1 and y0 < y1, "No overlap between display and data window")
    out[y0 - t : y1 - t, x0 - l : x1 - l] = array[y0 - y : y1 - y, x0 - x : x1 - x]
    return out


def mask_plane(seq, frame, opts, meta):
    import numpy as np
    import ocio_plate

    path = file_at(seq, frame)
    part = opts.get("subimage", 0)
    with ocio_plate.open_image(path) as inp:
        require(type(part) is int and 0 <= part < 256 and inp.seek_subimage(part, 0), "Bad mask part")
        spec = inp.spec()
        info = ocio_plate.windows(spec)
        check_window(info["data_window"])
        require(
            not spec.deep and spec.depth == 1 and spec.get_int_attribute("Orientation", 1) == 1,
            "Expected upright, flat mask",
        )
        w, h = meta["width"], meta["height"]
        require(
            [spec.full_width, spec.full_height] == [w, h]
            and (
                info["display_window"][:2] == [0, 0] or info["display_window"] == meta["display_window"]
            ),
            f"Mask and source windows disagree at {frame}",
        )
        names = list(spec.channelnames)
        ch = opts.get("channel")
        if ch is None:
            ch = names[0] if len(names) == 1 else "A"
        require(ch in names, f"Missing mask plane {ch} in {path}")
        index = names.index(ch)
        buf = inp.read_image(part, 0, index, index + 1, ocio_plate.oiio.FLOAT)
        require(buf is not None, f"Cannot decode {path}")
        plane = canvas(buf[:, :, 0], info)
        require(
            np.isfinite(plane).all() and plane.min() >= 0 and plane.max() <= 1,
            f"Mask must be linear coverage in [0,1] at {frame}",
        )
        return np.ascontiguousarray(plane)


def manage(req):
    import ocio_plate

    name = req["config"]
    if name == "show":
        name = os.getenv("ROTOISFUN_OCIO_CONFIG")
        require(name, "Set --ocio-config at startup for config show")
    else:
        require(re.fullmatch(r"ocio://[A-Za-z0-9._-]+", name), "Use a built-in config or show")
    return ocio_plate.config_for(name)


def integer(value, label):
    require(type(value) is int and 0 <= value <= 100_000_000, f"Invalid {label}")
    return value


class Shot:
    def __init__(self, base, shot, fps, req, cfg, index, available, *, tracking=False):
        import grade_exr
        import ocio_plate
        import model_color
        from grade_beauty import Beauty

        self.row = shot.copy()
        require(type(shot.get("display_ready", False)) is bool, "Use a boolean display_ready")
        self.req = req
        self.index = index
        self.id = shot["id"]
        self.seq = pattern(base, shot["source"])
        self.movie = self.seq[0].suffix.lower() in MOVIES
        first = integer(shot.get("first", 0), "first")
        self.part = shot.get("subimage", 0)
        self.layer = shot.get("layer", "")
        self.rgb = shot.get("rgb_channels")
        self.alpha = shot.get("alpha", "associated")
        require(self.alpha in ("associated", "straight", "ignore"), "Invalid source alpha mode")
        path = file_at(self.seq, first)
        if (path.parent / ".rotoisfun-proxy").exists():
            require(
                req["mode"] == "masks", "A model proxy cannot supply master RGB. Use the original plate"
            )
            require(
                not (shot.get("input_space") or req.get("input_space")),
                "Do not apply a second transform to a model proxy",
            )
        if self.movie:
            require(not self.part and not self.layer and not self.rgb, "Use RGB movie frames")
            self.meta = probe_movie(path)
            self.meta["color_tags"] = model_color.movie_tags(self.meta)
            if self.meta["unassociated"] and "alpha" not in shot:
                self.alpha = "straight"
            check_window(self.meta["display_window"])
        else:
            self.meta = inspect_image(path, self.part)
        meta = self.meta
        count = meta.get("count")
        if shot.get("last") is None:
            require(
                not self.seq[1] and (not self.movie or count),
                "Set last for a numbered sequence or movie with unknown frame count",
            )
            last = count - 1 if self.movie else first
        else:
            last = integer(shot["last"], "last")
        self.start = integer(shot.get("source_first", 0 if self.movie else first), "source_first")
        self.end = integer(shot.get("source_last", count - 1 if count else last), "source_last")
        require(
            self.start <= first <= last <= self.end and self.end - self.start < MAX,
            "Invalid visible or media range",
        )
        require(
            not self.movie or (self.start == 0 and (not count or self.end < count)),
            "Movie range outside media",
        )
        require(
            self.movie or self.seq[1] or self.end == self.start,
            "A single still cannot stand for a sequence",
        )
        require(
            not (req["full_media"] and self.movie and not count and "source_last" not in shot),
            "Full-media mode needs the complete source bounds",
        )
        if "record_first" in shot or "record_last" in shot:
            require(
                integer(shot["record_last"], "record_last")
                - integer(shot["record_first"], "record_first")
                == last - first,
                "Retime or ambiguous source mapping. Render an aligned plate first",
            )
        self.lo, self.hi = (self.start, self.end) if req["full_media"] else (first, last)
        self.frames = self.hi - self.lo + 1
        self.fps = next(v for v in (shot.get("fps"), fps, meta.get("fps"), 24.0) if v is not None)
        require(type(self.fps) in (float, int) and 0 < self.fps <= 1000, "Invalid FPS")
        for actual in [fps, meta.get("fps")]:
            if actual:
                require(abs(actual - self.fps) < 0.005, "Mixed frame rates require a rendered plate")
        require(
            all(shot.get(k, meta[k]) == meta[k] for k in ("width", "height")),
            "Conform size differs from source",
        )
        self.row.update(
            first=first,
            last=last,
            source_first=self.start,
            source_last=self.end,
            width=meta["width"],
            height=meta["height"],
            fps=self.fps,
        )
        self.stamp = fingerprint(self.seq, self.lo, self.hi)
        if "source_stamp" in shot:
            actual = (
                self.stamp if (first, last) == (self.lo, self.hi) else fingerprint(self.seq, first, last)
            )
            require(actual == shot["source_stamp"], "Source changed since Resolve inventory")
        import depth_job

        self.preset = "depth" if req["preset"] == "depth" else shot.get("preset", req["preset"])
        require(
            self.preset in ("people", "beauty", "custom", "depth"),
            "Choose people, beauty, depth or custom",
        )
        self.beauty = self.preset in ("people", "beauty")
        depth_opts = depth_job.options(shot, req)
        self.depth = (
            depth_job.Plan(base, self, depth_opts) if depth_opts or self.preset == "depth" else None
        )
        self.auto = tracking or self.beauty or bool(self.depth and (not self.depth.external or self.depth.strength))
        self.ready = (not self.beauty or available[self.preset]) and not (
            self.depth and self.depth.missing
        )
        self.ready = bool(self.ready)
        names = list(Beauty.BEAUTY if self.preset == "beauty" else Beauty.PEOPLE if self.beauty else ())
        if self.depth:
            names.extend(depth_job.SPLITS)
            if self.depth.hint:
                names.extend(("depth_candidate", "depth_disagree"))
        self.masks = {}
        require(isinstance(shot.get("masks", {}), dict), "masks must map names to mask descriptors")
        self.mask_stamps = {}
        for name, options in shot.get("masks", {}).items():
            require(
                re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]{0,62}", name)
                and name.lower() not in [s.lower() for s in names],
                "Use distinct matte names without punctuation",
            )
            if isinstance(options, str):
                options = dict(source=options)
            require(
                isinstance(options, dict) and set(options) <= {"source", "channel", "first", "subimage"},
                f"Invalid mask descriptor for {name}",
            )
            seq = pattern(base, options["source"])
            require(
                seq[0].suffix.lower() in IMAGES and (seq[1] or self.frames == 1),
                "Supply a still mask or matching image sequence",
            )
            start = integer(options.get("first", self.lo), "mask first")
            self.mask_stamps[name] = fingerprint(seq, start, start + self.frames - 1)
            mask_plane(seq, start, options, meta)
            self.masks[name] = (seq, options, start)
            names.append(name)
        if self.depth and self.depth.hint:
            require(
                self.depth.hint in self.masks or
                (self.beauty and self.depth.hint in
                 (Beauty.BEAUTY if self.preset == "beauty" else Beauty.PEOPLE)),
                "depth_hint needs an independent mask from the conform or beauty preset",
            )
        self.names = req["channels"] or names
        require(
            (tracking or self.names) and len(self.names) <= 64
            and len(set(self.names)) == len(self.names)
            and all(k in names for k in self.names),
            "Unknown, repeated or missing mask channels",
        )
        self.aperture = shot.get("aperture", [0, 0, meta["width"], meta["height"]])
        x, y, w, h = self.aperture
        require(
            all(type(v) is int for v in self.aperture)
            and min(x, y) >= 0
            and min(w, h) > 0
            and x + w <= meta["width"]
            and y + h <= meta["height"],
            "Invalid active image aperture",
        )
        self.cuts = shot.get("cuts", [])
        require(
            isinstance(self.cuts, list)
            and all(type(n) is int and self.lo < n <= self.hi for n in self.cuts),
            "Cuts are the first frame of new shots in range",
        )
        # Model display and master encoding have independent processors.
        # A delivery conversion always reads the original decoded float buffer.
        options = {
            k: shot.get(k, req.get(k)) for k in ("input_space", "display_ready", "display", "view")
        }
        options["exposure"] = shot.get("exposure", 0)
        if "input_space" in shot and "display_ready" not in shot:
            options["display_ready"] = False
        if shot.get("display_ready") and "input_space" not in shot:
            options["input_space"] = None
        self.space = None
        self.target = req.get("target_space")
        self.transform = self.processor = self.view_info = None
        self.tag_space = None
        self.model_stats = None
        tags = meta["color_tags"]
        if self.auto:
            self.processor, self.view_info = model_color.plan(
                cfg, options, tags, ocio_plate.processor_for
            )
            decision = self.view_info
        elif req["mode"] == "convert" or options.get("input_space") or options.get("display_ready"):
            decision = model_color.decide(cfg, options, tags)
        elif req["mode"] == "source":
            try:
                decision = model_color.decide(cfg, options, tags)
            except ValueError:
                # Artist-supplied masks and source passthrough need no color
                # conversion. Leave unresolved media unlabelled.
                decision = None
        else:
            decision = None
        if decision:
            self.space = decision["input_space"]
            self.tag_space = model_color.master_tag(decision)
        if req["mode"] == "convert":
            require(self.space and self.target, "Convert needs input_space and target_space")
            require(
                not decision["resolved_by"].startswith("assumed"),
                "Set input_space explicitly before converting an inferred source",
            )
            _, self.transform = grade_exr._processor(req["config"], self.space, self.target)
        if not self.movie and (self.auto or req["mode"] != "masks"):
            require(self.rgb is None or isinstance(self.rgb, list), "rgb_channels must be an array")
            with ocio_plate.open_image(path) as f:
                require(f.seek_subimage(self.part, 0), "Missing source part")
                grade_exr._channels(f.spec(), self.layer, self.rgb)
        self.groups = (
            [self.names[j : j + 3] for j in range(0, len(self.names), 3)] if req["packs"] else []
        )
        self.dir = f"shot_{index:04d}"
        self.patterns = []
        pad = max(4, len(str(self.hi)))
        for k in ["master"] + [f"pack{n+1:02d}" for n in range(len(self.groups))]:
            self.patterns.append(
                dict(
                    name=k,
                    pattern=f"{self.dir}/{k}/{self.dir}_{k}." + "#" * pad + ".exr",
                    first=self.lo,
                    last=self.hi,
                )
            )
        self.raw_bytes = (
            self.frames
            * meta["width"]
            * meta["height"]
            * (4 + len(self.names) + 4 * len(self.groups))
            * (req["bits"] // 8)
        )

        if self.depth:
            self.raw_bytes += self.frames * meta["width"] * meta["height"] * 8

    def decode(self):
        import grade_exr
        import model_color

        # A supplied mask sequence already has coverage. Validate the source
        # geometry without decoding every RGB plane when nothing consumes it.
        if not self.auto and self.req["mode"] == "masks":
            if self.movie and self.meta.get("count"):
                for _ in range(self.frames):
                    yield None
                return
            if not self.movie:
                for n in range(self.lo, self.hi + 1):
                    meta = inspect_image(file_at(self.seq, n), self.part)
                    require(
                        all(meta[k] == self.meta[k] for k in ("display_window", "pixel_aspect")),
                        f"Source geometry changed at frame {n}",
                    )
                    yield None
                return
        if self.movie:
            yield from movie_frames(file_at(self.seq, self.lo), self.meta, self.lo, self.hi)
            return
        prev = None
        for n in range(self.lo, self.hi + 1):
            decoded = grade_exr.read_source(
                file_at(self.seq, n),
                subimage=self.part,
                layer=self.layer,
                channels=self.rgb,
                color_reader=model_color.image_tags,
            )
            _, info, _ = decoded
            require(
                info["color_tags"] == self.meta["color_tags"],
                f"Source color metadata or precision changed at frame {n}. Split the shot",
            )
            key = [
                info[s] for s in ("display_window", "pixel_aspect", "part", "channels", "unassociated")
            ]
            require(
                key[:2] == [self.meta["display_window"], self.meta["pixel_aspect"]]
                and (prev is None or prev == key),
                f"Part, display geometry, alpha association or channels changed at frame {n}",
            )
            prev = key
            yield decoded

    def preview(self, decoded):
        import numpy as np

        import model_color

        pixels, info = (decoded, self.meta) if self.movie else decoded[:2]
        rgb, self.model_stats = model_color.view_rgb(
            pixels, self.processor, self.alpha == "associated" and not info["unassociated"]
        )
        rgb = np.rint(rgb * 255).astype(np.uint8)
        return rgb if self.movie else canvas(rgb, info)

    def process(self, engine, frame, raw, extra=None):
        import numpy as np

        x, y, w, h = self.aperture
        active = np.s_[y : y + h, x : x + w]
        masks = {}
        qc = dict(frame=frame, flags=[])
        depth = None
        if extra is not None:
            rgb, stats, depth, splits, info = extra
        if engine is not None:
            if frame in self.cuts or (extra is not None and info["reset"] == "cut_candidate"):
                engine.reset()
            if extra is None:
                rgb = np.ascontiguousarray(self.preview(raw)[active])
                stats = self.model_stats
            masks = engine.process(rgb, frame)
            qc = dict(engine.qc, model_rgb=stats)
        if extra is not None:
            masks.update(splits)
            qc.update(depth=info, model_rgb=stats)
            if info["reset"] == "cut_candidate" or info["temporal"]["cut_candidate"]:
                qc["flags"].append("depth_cut_candidate")
        for key, (seq, options, start) in self.masks.items():
            if key in self.names or (self.depth and key == self.depth.hint):
                masks[key] = mask_plane(seq, start + frame - self.lo, options, self.meta)[active]
        if self.depth and self.depth.hint:
            from depth_hints import review

            suggestions, counts = review(
                depth["depth_raw.Z"][active], masks[self.depth.hint], self.depth.radius,
                self.depth.info["infinite_sky_m"],
            )
            masks.update(suggestions)
            qc["depth"]["hint"] = dict(mask=self.depth.hint, **counts)
        width, height = self.meta["width"], self.meta["height"]
        planes = {}
        for key in self.names:
            if (w, h) == (width, height):
                planes[key] = masks[key]
            else:
                plane = np.zeros((height, width), np.float32)
                plane[active] = masks[key]
                planes[key] = plane
        qc["coverage"] = {k: float(v.mean()) for k, v in planes.items()}
        return planes, qc, depth

    def write(self, root, frame, raw, planes, depth=None):
        import grade_exr

        def filename(item):
            return root / TOKEN.sub(lambda t: str(frame).zfill(len(t[0])), item["pattern"])

        req = self.req
        packs = [(filename(item), names) for item, names in zip(self.patterns[1:], self.groups)]
        return grade_exr.write_frame(
            filename(self.patterns[0]),
            planes,
            packs=packs,
            depth=depth,
            source=raw if req["mode"] != "masks" else None,
            source_space=self.tag_space if req["mode"] == "source" else None,
            precision="half" if req["bits"] == 16 else "float",
            origin=self.meta["display_window"][:2],
            pixel_aspect=self.meta["pixel_aspect"],
            alpha=self.alpha,
            fps=self.fps,
            config=req["config"],
            input_space=self.space if req["mode"] == "convert" else None,
            target_space=self.target,
        )

    def render(self, root, engine, emit, depth_engines):
        from concurrent.futures import ThreadPoolExecutor

        if engine:
            engine.reset()
        flags = Counter()
        qc_path = root / self.dir / "qc.jsonl"
        qc_path.parent.mkdir()
        report = None
        verified = count = 0

        def record(written, qc):
            nonlocal verified, count, report
            if report is None:
                report = written.copy()
                report["packs"] = [
                    dict(name=item["name"], pattern=item["pattern"], rgb=pack["rgb"])
                    for item, pack in zip(self.patterns[1:], written["packs"])
                ]
            qc["data_window"] = written["data_window"]
            verified += written["verified_files"]
            flags.update(qc["flags"])
            count += 1
            log.write(json.dumps(qc, allow_nan=False) + "\n")

        # Keep at most one writing frame beside inference. At high resolutions
        # run sequentially to bound the number of resident float planes.
        overlap = self.auto and self.raw_bytes // self.frames <= 90_000_000
        with (
            contextlib.closing(self.decode()) as decoded,
            qc_path.open("x") as log,
            ThreadPoolExecutor(max_workers=1) as writer,
        ):
            pending = None
            frames = (
                self.depth.frames(decoded, depth_engines, emit)
                if self.depth
                else ((n, raw, None) for n, raw in enumerate(decoded, self.lo))
            )
            for n, raw, extra in frames:
                emit(dict(stage=f"grading shot {self.index} frame {n-self.lo+1}/{self.frames}"))
                planes, qc, depth = self.process(engine, n, raw, extra)
                if pending:
                    record(pending.result(), previous)
                if overlap:
                    pending = writer.submit(self.write, root, n, raw, planes, depth)
                    previous = qc
                else:
                    record(self.write(root, n, raw, planes, depth), qc)
                del planes, raw, extra, depth
            if pending:
                record(pending.result(), previous)
        require(
            count == self.frames and verified == count * len(self.patterns), "Incomplete grading render"
        )
        require(self.stamp == fingerprint(self.seq, self.lo, self.hi), "Source changed during render")
        for key, (seq, opts, start) in self.masks.items():
            require(
                fingerprint(seq, start, start + self.frames - 1) == self.mask_stamps[key],
                "Matte source changed during render",
            )
        report.update(
            preset=self.preset,
            mode=self.req["mode"],
            view=self.view_info,
            output_space=(
                self.target
                if self.req["mode"] == "convert"
                else "Raw" if self.req["mode"] == "masks" else self.space
            ),
            alpha=self.alpha,
            source_tags=self.meta["color_tags"],
            aperture=self.aperture,
            qc_file=str(qc_path.relative_to(root)),
            qc_flags=dict(flags),
            verified_files=verified,
        )
        if self.depth:
            report["depth"] = self.depth.info
        return dict(self.row, mattes=self.patterns, grading=report)


def run(req, emit):
    import OpenImageIO as oiio
    from grade_beauty import Beauty

    oiio.attribute("threads", min(8, os.cpu_count() or 1))
    oiio.attribute("try_all_readers", 0)
    started = time.monotonic()
    req = req.copy()
    require(req["mode"] in ("masks", "source", "convert"), "Choose masks, source or convert")
    require(
        req["preset"] in ("people", "beauty", "depth", "custom"),
        "Choose people, beauty, depth or custom",
    )
    require(req["bits"] in (16, 32), "Choose 16 or 32 bits")
    require(
        req["mode"] == "convert" or req.get("target_space") is None, "target_space is only for convert"
    )
    cfg, config = manage(req)
    req["config"] = config["config"]
    inventory = req.get("inventory")
    if req.get("source"):
        require(inventory is None, "Choose a single source or a conform")
        inventory = dict(
            version=1,
            fps=req.get("fps"),
            shots=[
                dict(
                    id="single", source=req["source"], first=req.get("first") or 0, last=req.get("last")
                )
            ],
        )
    require(
        isinstance(inventory, dict)
        and inventory.get("version") == 1
        and isinstance(inventory.get("shots"), list),
        "Supply a version 1 conform with shots",
    )
    base = (
        Path(req["conform"]).parent
        if req.get("conform")
        else Path(os.getenv("ROTOISFUN_ROOT", os.getcwd()))
    ).resolve(strict=True)
    ids = [row["id"] for row in inventory["shots"]]
    require(
        all(isinstance(k, str) and k for k in ids) and len(ids) == len(set(ids)),
        "Shot IDs must be unique nonempty strings",
    )
    chosen = set(req["shots"])
    require(
        len(chosen) == len(req["shots"]) and chosen.issubset(ids), "Invalid or duplicate shot selection"
    )
    skipped = inventory.get("unsupported", [])
    require(
        not skipped or chosen or req["skip_unsupported"],
        "Resolve reported unsupported edits. Inspect inventory and select shots or skip_unsupported",
    )
    available = Beauty.available()
    shots = []
    for index, row in enumerate(inventory["shots"], 1):
        if not chosen or row["id"] in chosen:
            emit(dict(stage=f"checking grading shot {index}"))
            try:
                shots.append(Shot(base, row, inventory.get("fps"), req, cfg, index, available))
            except (ValueError, KeyError) as exc:
                raise ValueError(f"Shot {index}: {exc}") from exc
    require(shots, "No shots to render")
    settings = dict(
        mode=req["mode"],
        bits=req["bits"],
        preset=req["preset"],
        packs=req["packs"],
        full_media=req["full_media"],
        config=config,
        available=available,
    )
    summary = dict(
        settings,
        dry_run=req["dry_run"],
        ready=all(s.ready for s in shots),
        shots=len(shots),
        frames=sum(s.frames for s in shots),
        unsupported=len(skipped),
        raw_bytes=sum(s.raw_bytes for s in shots),
        layers=list(dict.fromkeys(k for s in shots for k in s.names)),
        missing_presets=sorted(set(s.preset for s in shots if s.beauty and not available[s.preset])),
        missing_depth=sorted(set(s.depth.missing for s in shots if s.depth and s.depth.missing)),
        depth_models=sorted(set(s.depth.name for s in shots if s.depth)),
    )
    output = local(req["output"], output=True) if req.get("output") else None
    if output:
        require(not output.exists() and not output.is_symlink(), "Choose a new grading output directory")
        parent = next(p for p in output.parents if p.exists())
        require(parent.is_dir(), "Invalid grading output parent")
        summary["free_bytes"] = shutil.disk_usage(parent).free
    if req["dry_run"]:
        summary["preview"] = [
            dict(
                id=s.id,
                first=s.lo,
                last=s.hi,
                preset=s.preset,
                masks=s.names,
                display_window=s.meta["display_window"],
                view=s.view_info,
                depth=s.depth.info if s.depth else None,
                output_space=(
                    s.target
                    if req["mode"] == "convert"
                    else "Raw" if req["mode"] == "masks" else s.space
                ),
                source_tags=s.meta["color_tags"],
                transform=s.transform,
                ready=s.ready,
            )
            for s in shots[:20]
        ]
        return summary
    require(output, "Missing grading output")
    require(
        summary["ready"],
        "Missing models or dependencies. Check grade_prep dry_run. "
        + " ".join(summary["missing_depth"]),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".grade-") as tmp:
        root = Path(tmp)
        rows = []
        flags = Counter()
        with contextlib.ExitStack() as stack:
            import depth_job

            depth_engines = depth_job.Engines()
            engines = {}
            for s in shots:
                if s.beauty and s.preset not in engines:
                    engines[s.preset] = stack.enter_context(Beauty(s.preset))
                row = s.render(root, engines.get(s.preset), emit, depth_engines)
                rows.append(row)
                flags.update(row["grading"]["qc_flags"])
        summary.update(
            verified_files=sum(s["grading"]["verified_files"] for s in rows),
            qc_flags=dict(flags),
            delivery=str(output / "delivery.json"),
            elapsed_seconds=round(time.monotonic() - started, 3),
        )
        doc = dict(inventory, shots=rows, grading=settings)
        (root / "delivery.json").write_text(
            json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        require(not output.exists() and not output.is_symlink(), "Grading destination already exists")
        root.rename(output)
    return summary


if __name__ == "__main__":
    with os.fdopen(os.dup(1), "w") as reply:
        os.dup2(2, 1)

        def emit(data):
            print("RIF:" + json.dumps(data, allow_nan=False), file=reply, flush=True)

        try:
            emit(dict(result=run(json.load(sys.stdin), emit)))
        except (Exception, SystemExit) as exc:
            message = (str(exc) or type(exc).__name__)[:2048]
            print("Grading prep:", message, file=sys.stderr)
            emit(dict(error=message))
            sys.exit(1)
