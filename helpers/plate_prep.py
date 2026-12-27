"""One private job per EXR sequence. No viewer transforms or image rescaling."""

from collections import Counter
from contextlib import closing
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import uuid

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2 as cv
import numpy as np
import OpenImageIO as oiio

import grade_exr as exr
from grade_prep import file_at, local, pattern, require
import plate_filter as pf

RESIDUAL = ["R", "G", "B", "roundoff.R", "roundoff.G", "roundoff.B"]
COLOR = ("chromaticities", "ocio:colorspace", "colorInteropID")
TIMING = ("smpte:TimeCode", "framesPerSecond")


def read(path, role, number):
    inp = oiio.ImageInput.open(str(path))
    require(inp, f"Cannot open {role} frame {number}")
    with closing(inp):
        s = inp.spec()
        require(inp.format_name() == "openexr" and not s.deep and s.depth == s.full_depth == 1
                and s.get_int_attribute("Orientation", 1) == 1
                and not inp.seek_subimage(1, 0) and not inp.seek_subimage(0, 1),
                "Supply an upright, flat single-part EXR without mip levels")
        data = exr._window(s.x, s.y, s.width, s.height)
        full = exr._window(s.full_x, s.full_y, s.full_width, s.full_height)
        exr._union(data, full)
        aspect = s.get_float_attribute("PixelAspectRatio", 1.)
        require(math.isfinite(aspect) and aspect > 0, "Invalid pixel aspect")
        names = list(s.channelnames)
        pair = s.get_string_attribute("rotoisfun:pair")
        if role == "residual":
            require(pair, "Expected residual from denoise with original pair metadata")
        if pair:
            require(s.getattribute("rotoisfun:frame") == number, f"{role} is out of sync at {number}")
        if role == "mask":
            require(len(names) == 1, "Use a one-channel EXR for the regrain mask")
            order = names
        elif role == "residual":
            order = RESIDUAL
        else:
            order = list("RGBA" if "A" in names else "RGB")
        require(sorted(names) == sorted(order), f"Expected {role} channels {order} only")
        kinds = [s.channelformat(names.index(c)) for c in order]
        require(all(t == oiio.FLOAT or (role != "residual" and t == oiio.HALF) for t in kinds),
                "Use HALF or FLOAT EXR input and FLOAT residuals")
        attrs = {a.name: (a.type, a.value) for a in s.extra_attribs if a.name in COLOR + TIMING}
        meta = dict(data_window=data, display_window=full, pixel_aspect=aspect, channels=order,
                    types=list(map(str, kinds)), compression=s.get_string_attribute("compression"),
                    pair=pair,
                    color={k: v[1] for k, v in attrs.items() if k in COLOR})
        pixels = inp.read_image(0, 0, 0, len(names), oiio.FLOAT)
        require(pixels is not None and np.isfinite(pixels).all(),
                f"Missing or non-finite {role} pixels at {number}")
        if names != order:
            pixels = np.ascontiguousarray(pixels[..., [names.index(c) for c in order]])
        if role == "mask":
            require(pixels.min() >= 0 and pixels.max() <= 1, "Mask must be in [0,1]")
        return pixels, meta, attrs


def write(root, name, n, rgb, meta, attrs, alpha=None, pair=None):
    data = meta["data_window"]
    channels = RESIDUAL if name == "residual" else "RGB"
    fields = {c: (rgb[..., i], data) for i, c in enumerate(channels)}
    if alpha is not None:
        fields["A"] = (alpha, data)
    tags = dict(attrs)
    if pair:
        tags["rotoisfun:pair"] = (oiio.TypeDesc("string"), pair)
        tags["rotoisfun:frame"] = (oiio.TypeDesc("int"), n)
    path = root / name / f"{name}.{n:04d}.exr"
    exr._write(path, fields, meta["display_window"], data, meta["pixel_aspect"],
               tags, "float", "zip", True)


def split(original, clean):
    # Error-free TwoDiff on FP32. Keep the low word separately, e.g. for
    # very dark signed samples against a much brighter grain-off reference.
    high = original - clean
    b = original - high
    low = (original - (high + b)) + (b - clean)
    return np.dstack((high, low))


def add(comp, residual, strength=1., mask=None):
    result = np.empty_like(comp)
    # Use small double precision strips so the compensation survives cancellation.
    for y in range(0, len(comp), 128):
        s = slice(y, y + 128)
        gain = strength if mask is None else mask[s].astype(np.float64) * strength
        grain = residual[s].astype(np.float64)
        result[s] = (comp[s] + gain * grain[..., :3]) + gain * grain[..., 3:]
    require(np.isfinite(result).all(), "Non-finite regrain result")
    return result


def options(req):
    lo, hi = req["first"], req["last"]
    require(0 <= hi - lo < 1000000, "Use an ordered range of up to one million frames")
    if req["action"] == "regrain":
        require(0 <= req["strength"] <= 4, "Regrain strength must be in [0,4]")
        return ("source", "residual", "mask") if req.get("mask") else ("source", "residual")
    require(req["action"] == "denoise" and req["domain"] in ("linear", "graded")
            and req["input_space"].strip().lower() not in ("", "auto", "unknown"),
            "Specify linear or graded and the actual source color space")
    method = req["method"]
    require(method in ("temporal", "spatial", "neural", "paired"), "Unsupported denoise method")
    saving = req.get("save_checkpoint", False)
    loading = req.get("checkpoint") is not None
    require(not (saving or loading) or method == "neural", "Checkpoints require method neural")
    require(not loading or (req["checkpoint"] and not saving and req["steps"] == 300),
            "Use checkpoint for inference without save_checkpoint or training steps")
    require(not req.get("clean_source") or method == "paired" or saving,
            "Use clean_source with paired or with neural and save_checkpoint for supervised fitting")
    require(method != "paired" or req.get("clean_source"), "Paired requires clean_source")
    require(0 <= req["strength"] <= 1 and 1 <= req["radius"] <= 5,
            "Denoise strength must be in [0,1] and radius in [1,5]")
    require(1 <= req["steps"] <= 10000 and req["device"] in ("cpu", "cuda"),
            "Neural fit requires 1..10000 steps and device cpu or cuda")
    require(method == "neural" or (req["device"] == "cpu" and req["steps"] == 300),
            "Only neural uses device and steps")
    cuts = req["cuts"]
    require(len(cuts) == len(set(cuts)) and all(lo < n <= hi for n in cuts),
            "Specify unique cuts after first and up to last")
    if req.get("sigma") is not None:
        require(method != "paired" and 0 < req["sigma"] <= 65504 and req.get("patch") is None,
                "Use positive sigma in source units, without patch or paired")
    if req.get("patch") is not None:
        require(method != "paired", "Paired needs no noise patch")
        coords = list(map(int, req["patch"].split(",")))
        require(len(coords) == 4 and min(coords[:2]) >= 0 and min(coords[2:]) >= 16,
                "Use x,y,width,height in data-window pixels, at least 16x16")
        req["patch"] = coords
    return ("source", "clean_source") if req.get("clean_source") else ("source",)


class Sequence:
    def __init__(self, req, roles):
        self.req = req
        self.meta = {}
        self.paths = {}
        self.stamps = {}
        base = Path(os.environ.get("ROTOISFUN_ROOT", "."))
        for role in roles:
            seq = pattern(base, req[role])
            require(seq[0].suffix.lower() == ".exr" and (seq[1] or req["first"] == req["last"]),
                    f"Supply a local {role} EXR with #### for sequences")
            self.paths[role] = seq

    def frame(self, role, n):
        path = file_at(self.paths[role], n)
        stat = path.stat()
        stamp = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns
        require(self.stamps.setdefault((role, n), stamp) == stamp,
                f"{role} changed after preflight at {n}")
        pixels, meta, attrs = read(path, role, n)
        previous = self.meta.setdefault(role, meta)
        require(all(meta[k] == previous[k] for k in meta if k != "compression"),
                f"Changing {role} geometry, channels, pair or color metadata at {n}")
        if role != "source":
            src = self.meta["source"]
            require(all(meta[k] == src[k] for k in ("data_window", "display_window", "pixel_aspect")),
                    f"Misaligned {role} geometry at {n}")
            if role != "mask":
                for k, value in meta["color"].items():
                    require(value == src["color"].get(k, value), f"Mismatched {k} at {n}")
            if role == "residual" and src["pair"]:
                require(meta["pair"] == src["pair"], "Residual and clean pair IDs differ")
        return pixels, attrs

    def inspect(self, emit):
        req = self.req
        first, last = req["first"], req["last"]
        method = req.get("method")
        previous = None
        declared = set(req.get("cuts", []))
        detected = []
        for n in range(first, last+1):
            if (n-first) % 10 == 0:
                emit(dict(stage=f"checking EXR frame {n} of {last}"))
            src, attrs = self.frame("source", n)
            h, w = src.shape[:2]
            if method in ("temporal", "neural", "spatial"):
                require(16 <= min(h, w) and max(h, w) < 32767, "Use a 16..32766 pixel raster")
                if req.get("patch"):
                    x, y, pw, ph = req["patch"]
                    require(x+pw <= w and y+ph <= h, "Noise patch outside data window")
                if method in ("temporal", "neural"):
                    thumb = pf.thumbnail(src, req["domain"])
                    if n not in declared and previous is not None and pf.discontinuity(previous, thumb):
                        detected.append(n)
                    previous = thumb
            for role in self.paths:
                if role == "source":
                    continue
                other, tags = self.frame(role, n)
                for k in TIMING:
                    if k in attrs and k in tags:
                        require(attrs[k][1] == tags[k][1], f"Mismatched {role} {k} at {n}")
                if role == "clean_source":
                    require(np.array_equal(src[..., 3:], other[..., 3:]),
                            f"Paired render alpha mismatch at {n}")
                del other
            del src
        edges = [first, *sorted(declared.union(detected)), last+1]
        segments = []
        for lo, end in zip(edges, edges[1:]):
            if method == "neural" and not req.get("checkpoint"):
                require(end-lo >= 3 and min(h, w) >= 32,
                        f"Neural needs 3+ frames per segment and 32x32 or larger, check cut at {lo}")
            row = dict(first=lo, last=end-1)
            if method in ("temporal", "neural", "spatial"):
                frames = np.unique(np.linspace(lo, end-1, min(5, end-lo), dtype=int))
                row["profile"] = pf.profile((self.frame("source", int(i))[0] for i in frames),
                                            req.get("patch"), req.get("sigma"))
            segments.append(row)
        return detected, segments


def diagnostics(src, clean, grain, stats):
    residual = grain[..., :3]
    rms = np.sqrt(np.mean(np.square(residual), axis=(0, 1), dtype=np.float64))
    # Heuristics for ranking inspections, not an acceptance test. Edges should
    # be weak in the residual, and broad coherent differences warrant review.
    edge = np.max(np.abs(clean - cv.GaussianBlur(clean, (5, 5), 1.1)), axis=2)
    strong = edge > max(1e-10, 4 * rms.max())
    flags = []
    edge_ratio = low_ratio = 0.
    if rms.max() > 0:
        if np.any(strong):
            edge_ratio = float(np.sqrt(np.mean(residual[strong] ** 2)) / np.sqrt(np.mean(rms**2)))
        low = cv.GaussianBlur(residual, (15, 15), 3.)
        low_ratio = float(np.sqrt(np.mean(low**2)) / np.sqrt(np.mean(rms**2)))
        if edge_ratio > 2:
            flags.append("inspect_edge_residual")
        if low_ratio > .40:
            flags.append("inspect_low_frequency_residual")
    else:
        flags.append("no_change")
    if stats.get("weak_support_fraction", 0) > .5:
        flags.append("weak_temporal_support")
    return dict(**stats, flags=flags, residual_rms=rms.tolist(), edge_ratio=edge_ratio,
                low_frequency_ratio=low_ratio, clean_min=float(clean.min()), clean_max=float(clean.max()),
                plain_addback_max_error=float(np.max(np.abs((clean + residual) - src))))


def rgb_range(rgb):
    # Per-channel source-space audit. Never infer the space from these numbers.
    return dict(min=[float(rgb[..., c].min()) for c in range(3)],
                max=[float(rgb[..., c].max()) for c in range(3)],
                below_zero=int(np.count_nonzero(rgb < 0)),
                above_one=int(np.count_nonzero(rgb > 1)))


def render(seq, row, root, pair, emit, log, flags, frozen=None):
    req = seq.req
    method = req.get("method")
    meta = seq.meta["source"]
    lo, hi = row["first"], row["last"]
    strength = req["strength"]
    radius = req.get("radius", 0) if method in ("neural", "temporal") else 0

    @lru_cache(maxsize=2 * radius + 1)
    def frame(n):
        return seq.frame("source", n)

    def load(n):
        return frame(n)[0]

    net = frozen
    if method == "neural" and net is None:
        import plate_ai
        net = plate_ai.Mixer(req["device"])
        reference = None
        if req.get("clean_source"):
            def reference(n):
                return seq.frame("clean_source", n)[0]
        row["training"] = net.fit(load, lo, hi, req, row["profile"], emit, reference)
        frame.cache_clear()
        if req.get("save_checkpoint"):
            name = f"checkpoints/mixer.{lo:04d}-{hi:04d}.safetensors"
            net.save(root / name, req, row["training"])
            row["checkpoint"] = name
    last_sample = None
    for n in range(lo, hi+1):
        emit(dict(stage=f'{req["action"]} frame {n} of {hi}'))
        source, attrs = frame(n)
        rgb = source[..., :3]
        alpha = source[..., 3] if source.shape[2] == 4 else None
        if not method:
            residual, _ = seq.frame("residual", n)
            mask = seq.frame("mask", n)[0] if req.get("mask") else None
            result = add(rgb, residual, strength, mask)
            write(root, "regrain", n, result, meta, attrs, alpha)
            qc = dict(min=float(result.min()), max=float(result.max()), output_rgb=rgb_range(result))
            del residual, result
        else:
            if method == "paired":
                ref = seq.frame("clean_source", n)[0][..., :3]
                clean = ref if strength == 1 else rgb + strength * (ref - rgb)
                stats = {}
            else:
                neighbors = (load(t) for t in range(max(n-radius, lo), min(n+radius, hi)+1) if t != n)
                clean, stats = pf.estimate(source, neighbors, row["profile"], req["domain"], strength, net)
                if method == "spatial":
                    stats = {}
            require(np.isfinite(clean).all(), f"Non-finite estimate at {n}")
            grain = split(rgb, clean)
            require(np.array_equal(add(clean, grain), rgb), f"Add-back failed at {n}")
            write(root, "clean", n, clean, meta, attrs, alpha, pair)
            write(root, "residual", n, grain, meta, attrs, pair=pair)
            qc = diagnostics(rgb, clean, grain, stats)
            qc["output_rgb"] = rgb_range(clean)
            # Sample the original raster without blending adjacent pixels.
            # Strong lag at fixed coordinates suggests a stuck grain layer,
            # unremoved structure or a held frame. Reset across each cut.
            stride = max(1, max(grain.shape[:2]) // 512)
            sample = grain[::stride, ::stride, :3].astype(np.float64)
            sample -= sample.mean(axis=(0, 1))
            if last_sample is not None:
                denom = np.sqrt(np.sum(sample**2) * np.sum(last_sample**2))
                if denom > 0:
                    lag = float(np.sum(sample * last_sample) / denom)
                    qc["residual_lag_one"] = lag
                    if abs(lag) > .5:
                        qc["flags"].append("inspect_repeating_residual")
            last_sample = sample
            flags.update(qc["flags"])
            del clean, grain
        print(json.dumps(dict(frame=n, source_rgb=rgb_range(rgb), **qc), allow_nan=False), file=log)
    frame.cache_clear()


def run(req, emit):
    start = time.monotonic()
    seq = Sequence(req, options(req))
    method = req.get("method")
    output = local(req["output"], output=True) if req.get("output") else None
    summary = dict(req, ready=True, precision="float32", compression="zip", frames=req["last"]-req["first"]+1)
    if output:
        require(not output.exists() and not output.is_symlink(), "Choose a fresh output directory")
        parent = next(p for p in output.parents if p.exists())
        require(parent.is_dir(), "Output parent is not a directory")
        summary.update(output=str(output), free_bytes=shutil.disk_usage(parent).free)
    frozen = None
    if method == "neural":
        try:
            import plate_ai
        except ImportError as exc:
            raise ValueError("Install PyTorch in --grade-python for neural denoise") from exc
        summary["neural"] = plate_ai.configure(req["device"])
        if req.get("checkpoint"):
            base = Path(os.environ.get("ROTOISFUN_ROOT", "."))
            path = local(base / req["checkpoint"])
            frozen = plate_ai.Mixer(req["device"])
            summary["neural"]["loaded"] = frozen.restore(path, req)
            summary["steps"] = 0
        if req.get("save_checkpoint"):
            plate_ai.checkpoint_io()
    detected, segments = seq.inspect(emit)
    meta = seq.meta["source"]
    w, h = meta["data_window"][2:]
    raw = w * h * (len(meta["channels"]) + (6 if method else 0)) * 4 * summary["frames"]
    summary.update(source_info=meta, raw_bytes=raw, automatic_stops=detected, segment_count=len(segments))
    warnings = []
    tag = meta["color"].get("ocio:colorspace")
    if tag and method and tag.casefold() != req["input_space"].casefold():
        warnings.append("Declared input_space differs from the EXR tag. Confirm the encoding before use.")
    if meta["compression"].lower() in ("b44", "b44a", "dwaa", "dwab", "pxr24"):
        warnings.append("Check lossy input compression. Add-back restores decoded samples only.")
    if output and raw > summary["free_bytes"]:
        warnings.append("Raw output budget exceeds available storage. Verify capacity for the whole job.")
    if detected:
        warnings.append("Review automatic temporal stops for cuts, flashes or fast motion.")
    summary["warnings"] = warnings
    if req["dry_run"]:
        return dict(summary, segments=segments[:20])
    require(output, "Specify a fresh output directory")
    output.parent.mkdir(exist_ok=True, parents=True)
    names = ("clean", "residual") if method else ("regrain",)
    pair = str(uuid.uuid4())
    flags = Counter()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".plate-") as tmp:
        root = Path(tmp)
        for name in names:
            (root / name).mkdir()
        if req.get("save_checkpoint"):
            (root / "checkpoints").mkdir()
        with (root / "qc.jsonl").open("w", encoding="utf-8") as log:
            for row in segments:
                render(seq, row, root, pair, emit, log, flags, frozen)
        if req.get("save_checkpoint"):
            summary["checkpoints"] = [str(output / row["checkpoint"]) for row in segments]
        if method == "neural" and req["device"] == "cuda":
            summary["neural"]["peak_allocated_bytes"] = plate_ai.torch.cuda.max_memory_allocated()
        summary.update(verified_files=summary["frames"]*len(names), qc_flags=dict(flags),
                       report=str(output / "report.json"), elapsed_seconds=round(time.monotonic()-start, 3),
                       sequences={name: str(output / name / f"{name}.####.exr") for name in names})
        if method:
            summary.update(pair=pair, exact_addback=True)
        (root / "report.json").write_text(json.dumps(dict(summary, segments=segments),
                                          indent=2, allow_nan=False) + "\n", encoding="utf-8")
        require(not output.exists() and not output.is_symlink(), "Destination already exists")
        root.rename(output)
    return summary


if __name__ == "__main__":
    with os.fdopen(os.dup(1), "w") as reply:
        os.dup2(2, 1)

        def emit(data):
            print("RIF:" + json.dumps(data, allow_nan=False), file=reply, flush=True)

        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                emit(dict(result=run(json.load(sys.stdin), emit)))
        except (Exception, SystemExit) as exc:
            message = (str(exc) or type(exc).__name__)[:2048]
            print("Plate prep:", message, file=sys.stderr)
            emit(dict(error=message))
            sys.exit(1)
