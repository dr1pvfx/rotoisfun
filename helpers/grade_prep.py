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
    digest = hashlib.sha256()
    for f in range(first, last + 1 if seq[1] else first + 1):
        info = file_at(seq, f).stat()
        require(info.st_size, f"Empty file at {f}")
        digest.update(f"{info.st_size} {info.st_mtime_ns}\n".encode())
    return digest.hexdigest()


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
        "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames,sample_aspect_ratio,color_space,color_transfer",
        "-of",
        "json",
        "-i",
        str(path),
    ]
    result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    stream = json.loads(result.stdout)["streams"][0]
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
        matrix=stream.get("color_space"),
        transfer=stream.get("color_transfer"),
    )


def movie_frames(path, meta, start, end):
    """Select by decode index, including nonzero container PTS. Stream one FFmpeg process."""
    import numpy as np

    w, h = meta["width"], meta["height"]
    matrix = meta.get("matrix")
    scale = "scale=out_range=full"
    matrices = {"bt709": "bt709", "smpte170m": "bt601", "bt470bg": "bt601", "bt2020nc": "bt2020"}
    if matrix in matrices:
        scale += ":in_color_matrix=" + matrices[matrix]
    rawsize = w * h * 16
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
        f"trim=start_frame={start}:end_frame={end+1},{scale}",
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(end - start + 1),
        "-pix_fmt",
        "gbrapf32le",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as p:
        try:
            for n in range(start, end + 1):
                buf = p.stdout.read(rawsize)
                require(len(buf) == rawsize, f"Truncated movie at decode index {n}")
                gb = np.frombuffer(buf, dtype="<f4").reshape((4, h, w))
                yield np.stack((gb[2], gb[0], gb[1], gb[3]), axis=2)
            require(not p.stdout.read(1) and not p.wait(), "Movie decoder failed")
        finally:
            if p.poll() is None:
                p.kill()


def check_window(window):
    w, h = window[2:]
    require(0 < w <= 32768 and 0 < h <= 32768 and w * h <= 134_217_728, "Unsupported image dimensions")


def inspect_image(path, part):
    import ocio_plate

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
    def __init__(self, base, shot, fps, req, cfg, index, available):
        import grade_exr
        import ocio_plate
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
        if self.movie:
            require(not self.part and not self.layer and not self.rgb, "Use RGB movie frames")
            self.meta = probe_movie(path)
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
        self.preset = shot.get("preset", req["preset"])
        require(self.preset in ("people", "beauty", "custom"), "Choose people, beauty or custom")
        self.auto = self.preset != "custom"
        self.ready = not self.auto or available[self.preset]
        names = list(Beauty.BEAUTY if self.preset == "beauty" else Beauty.PEOPLE if self.auto else ())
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
        self.names = req["channels"] or names
        require(
            0 < len(self.names) <= 64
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
        self.space = shot.get("input_space", req.get("input_space"))
        self.target = req.get("target_space")
        self.transform = None
        self.processor = None
        self.view_info = None
        if req["mode"] == "convert":
            require(self.space and self.target, "Convert needs input_space and target_space")
            _, self.transform = grade_exr._processor(req["config"], self.space, self.target)
        if self.auto:
            if self.meta.get("transfer") in ("smpte2084", "arib-std-b67") and not self.space:
                raise ValueError("PQ or HLG inference needs an input_space and viewing transform")
            display = shot.get("display", req.get("display"))
            view = shot.get("view", req.get("view"))
            require(bool(display) == bool(view), "Choose both display and view")
            if self.space:
                display = display or cfg.getDefaultDisplay()
                view = view or cfg.getDefaultView(display)
                self.processor, self.view_info = ocio_plate.processor_for(
                    cfg,
                    dict(
                        input_space=self.space,
                        display=display,
                        view=view,
                        exposure=shot.get("exposure", 0),
                    ),
                )
            else:
                require(not display and not shot.get("exposure"), "Viewing transforms need input_space")
                require(
                    path.suffix.lower() not in (".exr", ".dpx")
                    or shot.get("display_ready", req["display_ready"]),
                    "Specify input_space for EXR or DPX inference, or confirm display_ready",
                )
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

    def decode(self):
        import grade_exr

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
                file_at(self.seq, n), subimage=self.part, layer=self.layer, channels=self.rgb
            )
            _, info, _ = decoded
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

        pixels, info = (decoded, {"unassociated": False}) if self.movie else decoded[:2]
        rgb = np.array(pixels[:, :, :3], dtype=np.float32, order="C", copy=True)
        a = None
        if pixels.shape[2] == 4 and self.alpha == "associated" and not info["unassociated"]:
            a = pixels[:, :, 3]
            np.divide(rgb, a[:, :, None], out=rgb, where=a[:, :, None] > 0)
            rgb[a <= 0] = 0
        require(np.isfinite(pixels).all() and np.isfinite(rgb).all(), "Invalid source samples")
        if self.processor is not None:
            self.processor.applyRGB(rgb)
        require(np.isfinite(rgb).all(), "Invalid viewing transform")
        if a is not None:
            rgb[a <= 0] = 0
        rgb = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        return rgb if self.movie else canvas(rgb, info)

    def process(self, engine, frame, raw):
        import numpy as np

        x, y, w, h = self.aperture
        active = np.s_[y : y + h, x : x + w]
        masks = {}
        qc = dict(frame=frame, flags=[])
        if engine is not None:
            if frame in self.cuts:
                engine.reset()
            rgb = np.ascontiguousarray(self.preview(raw)[active])
            masks = engine.process(rgb, frame)
            qc = dict(engine.qc)
        for key, (seq, options, start) in self.masks.items():
            if key in self.names:
                masks[key] = mask_plane(seq, start + frame - self.lo, options, self.meta)[active]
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
        return planes, qc

    def write(self, root, frame, raw, planes):
        import grade_exr

        def filename(item):
            return root / TOKEN.sub(lambda t: str(frame).zfill(len(t[0])), item["pattern"])

        req = self.req
        packs = [(filename(item), names) for item, names in zip(self.patterns[1:], self.groups)]
        return grade_exr.write_frame(
            filename(self.patterns[0]),
            planes,
            packs=packs,
            source=raw if req["mode"] != "masks" else None,
            precision="half" if req["bits"] == 16 else "float",
            origin=self.meta["display_window"][:2],
            pixel_aspect=self.meta["pixel_aspect"],
            alpha=self.alpha,
            fps=self.fps,
            config=req["config"],
            input_space=self.space if req["mode"] == "convert" else None,
            target_space=self.target,
        )

    def render(self, root, engine, emit):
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
            for n, raw in enumerate(decoded, self.lo):
                emit(dict(stage=f"grading shot {self.index} frame {n-self.lo+1}/{self.frames}"))
                planes, qc = self.process(engine, n, raw)
                if pending:
                    record(pending.result(), previous)
                if overlap:
                    pending = writer.submit(self.write, root, n, raw, planes)
                    previous = qc
                else:
                    record(self.write(root, n, raw, planes), qc)
                del planes, raw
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
            aperture=self.aperture,
            qc_file=str(qc_path.relative_to(root)),
            qc_flags=dict(flags),
            verified_files=verified,
        )
        return dict(self.row, mattes=self.patterns, grading=report)


def run(req, emit):
    import OpenImageIO as oiio
    from grade_beauty import Beauty

    oiio.attribute("threads", min(8, os.cpu_count() or 1))
    oiio.attribute("try_all_readers", 0)
    started = time.monotonic()
    req = req.copy()
    require(req["mode"] in ("masks", "source", "convert"), "Choose masks, source or convert")
    require(req["preset"] in ("people", "beauty", "custom"), "Choose people, beauty or custom")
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
        missing_presets=sorted(set(s.preset for s in shots if not s.ready)),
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
                transform=s.transform,
                ready=s.ready,
            )
            for s in shots[:20]
        ]
        return summary
    require(output, "Missing grading output")
    require(
        summary["ready"], "Missing models or dependencies. Check grade_prep dry_run and guide grading"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".grade-") as tmp:
        root = Path(tmp)
        rows = []
        flags = Counter()
        with contextlib.ExitStack() as stack:
            engines = {}
            for s in shots:
                if s.auto and s.preset not in engines:
                    engines[s.preset] = stack.enter_context(Beauty(s.preset))
                row = s.render(root, engines.get(s.preset), emit)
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
