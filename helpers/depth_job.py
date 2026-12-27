"""Local, shot-scoped metric depth for grading. No checkpoint discovery in shot data."""

from collections import deque
from contextlib import ExitStack, closing
from dataclasses import replace
from importlib.util import find_spec
import math
import os
from pathlib import Path

import numpy as np
from depth_temporal import Temporal, masks

SPLITS = ("depth_near", "depth_mid", "depth_far")
DP2 = {f"depth-pro-2-{k}": f"depthpro2-{k}" for k in "sblh"}
V2 = {
    "v2-indoor": "depth_anything_v2_metric_hypersim_vits.pth",
    "v2-outdoor": "depth_anything_v2_metric_vkitti_vits.pth",
}
FILES = {
    **V2,
    "vda-small": "metric_video_depth_anything_vits.pth",
    "metric-anything": "student_depthmap.pt",
    "depth-pro": "depth_pro.pt",
    "depth-pro-hf": "depth-pro-hf",
    "da3-metric": "da3-metric",
}
INFINITE_SKY_M = 1_000_000.0


def require(ok, message):
    if not ok:
        raise ValueError(message)


def options(shot, request):
    keys = (
        "model",
        "source",
        "first",
        "channel",
        "focal_px",
        "device",
        "near",
        "far",
        "feather",
        "strength",
        "window",
        "overlap",
        "hint",
        "hint_radius",
        "size",
        "encoder_batch",
        "precision",
    )
    names = {"depth_" + k for k in keys}
    for key in shot:
        if key.startswith("depth_") and key not in names:
            raise ValueError(f"Unknown depth option {key}")
    return {k: v for k in keys if (v := shot.get("depth_" + k, request.get("depth_" + k))) is not None}


def local_weight(folder, stem):
    # Accept both the official Apple download name and a short local alias.
    candidates = [p for p in (folder / (stem + ".pt"), *folder.glob(stem + "-*.pt")) if p.is_file()]
    require(
        len(candidates) == 1,
        f"Provide exactly one {stem}.pt or {stem}-*.pt in the depth models directory",
    )
    require(candidates[0].stat().st_size, f"Empty {stem} weights")
    return candidates[0].resolve(strict=True)


class AppleVideo:
    """Use Apple's buffered video stream for full clips, including overlap and final flush."""

    def __init__(self, plan):
        import depth_pro_2 as dp
        import torch

        # The stock presets contain remote URLs. Replace both, including the FOV
        # default, before construction. A calibrated camera needs no FOV model.
        safe = plan.path.suffix == ".safetensors"
        config = replace(
            dp.PRESETS[DP2[plan.name]],
            repo_id=None,
            subfolder=None,
            checkpoint_uri=None if safe else str(plan.path),
            fov_checkpoint_uri=str(plan.fov) if plan.fov and not safe else None,
        )
        device = None if plan.device == "auto" else plan.device
        self.model, self.transform = dp.create_model_and_transforms(config, device=device)
        if safe:
            # Load the official split HF snapshots into the matching local
            # preset. No Hub lookup, remote code or model-supplied classes.
            from safetensors.torch import load_model

            load_model(self.model, str(plan.path), strict=True)
            if plan.fov:
                from depth_pro_2.network.fov import FOVEstimator

                fov = FOVEstimator(self.model.precision)
                load_model(fov, str(plan.fov), strict=True)
                self.model.fov = fov.to(next(self.model.parameters()).device).eval()
        self.torch = torch

    def stream(self, plan):
        return self.model.stream(
            window=plan.window, overlap=plan.overlap, f_px=plan.focal, mode="buffered"
        )

    def predictions(self, plan, stream, rgb=None):
        with self.torch.inference_mode():
            batch = stream.flush() if rgb is None else stream.step(self.transform(rgb))
        for p in batch:
            require(
                p.get("depth") is not None and p.get("focallength_px") is not None,
                "No metric depth from Depth Pro 2. Supply depth_focal_px or the FOV model",
            )
            f = float(p["focallength_px"])
            require(0 < f < math.inf, "Invalid Depth Pro 2 focal length")
            yield p["depth"].detach().float().cpu().numpy(), dict(
                model=plan.name,
                device=str(p["depth"].device),
                units="m",
                focal_px=f,
                focal_source="supplied" if plan.focal else "estimated",
            )


class Engines:
    """Keep one active depth network per job and never carry a stream across shots."""

    def __init__(self):
        self.key = self.active = None

    def get(self, plan):
        if plan.name == "exr":
            return None
        key = (
            plan.name,
            plan.path,
            plan.device,
            plan.focal,
            plan.size,
            plan.encoder_batch,
            plan.precision,
        )
        if key != self.key:
            self.active = None
            self.key = None
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            if plan.name == "vda-small":
                from depth_video import MetricVideo

                self.active = MetricVideo(plan)
            elif plan.name in V2:
                import depth_v2

                self.active = depth_v2.create(plan.name, plan.path, plan.device, plan.size)
            elif plan.name == "metric-anything":
                import depth_ma

                self.active = depth_ma.create(plan.path, plan.device, plan.focal)
            elif plan.video:
                self.active = AppleVideo(plan)
            else:
                from depth_models import create

                self.active = create(plan.name, plan.path, plan.device, plan.focal, size=plan.size)
            self.key = key
        return self.active


class Plan:
    def __init__(self, base, shot, opts):
        import grade_prep as media

        self.shot = shot
        self.name = opts.get("model", "exr" if "source" in opts else None)
        require(
            self.name in (*DP2, *FILES, "exr"), "Set depth_model from guide depth or supply depth_source"
        )
        vda = self.name == "vda-small"
        self.video = self.name in DP2 or vda
        self.external = self.name == "exr"
        self.device = opts.get("device", "auto")
        require(self.device in ("auto", "cpu", "cuda", "mps"), "Unknown depth_device")

        def number(key, default):
            v = opts.get(key, default)
            require(type(v) in (float, int) and math.isfinite(v), f"Invalid depth_{key}")
            return float(v)

        self.focal = number("focal_px", 0) if "focal_px" in opts else None
        require(self.focal is None or 0 < self.focal <= 1e8, "Supply depth_focal_px in input pixels")
        require(self.name != "da3-metric" or self.focal, "DA3 Metric requires calibrated depth_focal_px")
        require(
            self.name != "metric-anything" or self.focal,
            "MetricAnything requires calibrated depth_focal_px",
        )
        sizes = {"vda-small": 322, "da3-metric": 504, "v2-indoor": 518, "v2-outdoor": 518}
        require("size" not in opts or self.name in sizes, "depth_size requires VDA, DA3 Metric or V2")
        self.size = opts.get("size", sizes.get(self.name))
        if self.size is not None:
            limit = 1008 if vda else 2016
            require(
                type(self.size) is int and 224 <= self.size <= limit and self.size % 14 == 0,
                f"Use a multiple of 14 from 224 to {limit} for depth_size",
            )
        require(
            vda or not {"encoder_batch", "precision"}.intersection(opts),
            "depth_encoder_batch and depth_precision require vda-small",
        )
        self.encoder_batch = opts.get("encoder_batch", 32)
        require(
            type(self.encoder_batch) is int and 1 <= self.encoder_batch <= 32,
            "Use depth_encoder_batch from 1 to 32",
        )
        self.precision = opts.get("precision", "fp32")
        require(
            self.precision == "fp32" or (self.precision in ("fp16", "bf16") and self.device == "cuda"),
            "Use depth_precision fp32, or explicitly select CUDA for fp16 or bf16",
        )
        require(
            not (self.focal and (vda or self.name in V2)), f"{self.name} does not accept depth_focal_px"
        )
        self.hint = opts.get("hint")
        if self.hint is not None:
            require(isinstance(self.hint, str) and self.hint, "Specify a mask name for depth_hint")
        self.radius = opts.get("hint_radius", 6)
        require("hint_radius" not in opts or self.hint, "depth_hint_radius requires depth_hint")
        require(
            type(self.radius) is int and 1 <= self.radius <= 32, "Use depth_hint_radius from 1 to 32"
        )
        self.near, self.far = number("near", 2), number("far", 8)
        self.feather = number("feather", 0.25)
        require(
            0 < self.near < self.far < INFINITE_SKY_M and 0 <= self.feather < INFINITE_SKY_M,
            "Require 0 < depth_near < depth_far < 1000000 and nonnegative depth_feather in meters",
        )
        self.strength = number("strength", 0 if self.video or self.external else 0.6)
        require(0 <= self.strength <= 1, "depth_strength must be in [0,1]")
        require(
            self.video or not {"window", "overlap"}.intersection(opts),
            "depth_window and depth_overlap require a video model",
        )
        self.window = opts.get("window", 32 if vda else 16 if self.video else 1)
        require(type(self.window) is int and 1 <= self.window <= 64, "Use depth_window from 1 to 64")
        self.overlap = opts.get("overlap", 10 if vda else min(4, self.window // 4))
        require(type(self.overlap) is int and 0 <= self.overlap < self.window, "Invalid depth_overlap")
        require(
            not vda or (self.window, self.overlap) == (32, 10),
            "vda-small uses depth_window=32 and depth_overlap=10",
        )
        self.path = self.fov = self.missing = None
        if self.external:
            require(
                "source" in opts and not {"focal_px", "device"}.intersection(opts),
                "EXR depth needs depth_source and no inference or lens options",
            )
            self.seq = media.pattern(base, opts["source"])
            self.channel = opts.get("channel", "Z")
            require(
                isinstance(self.channel, str)
                and self.channel
                and self.seq[0].suffix.lower() == ".exr"
                and (self.seq[1] or shot.frames == 1),
                "Use a Z EXR or a numbered EXR sequence",
            )
            self.first = media.integer(opts.get("first", shot.lo), "depth_first")
            self.last = self.first + shot.frames - 1
            self.stamp = media.fingerprint(self.seq, self.first, self.last)
            self.read_z(shot.lo, header_only=True)
        else:
            require(
                not {"source", "first", "channel"}.intersection(opts),
                "Use depth_source, depth_first and depth_channel only with EXR depth",
            )
            require(
                abs(shot.meta["pixel_aspect"] - 1.0) <= 1e-5,
                "Metric models need square pixels. Supply a desqueezed plate or aligned depth_source",
            )
        try:
            if self.strength or self.hint:
                require(find_spec("cv2"), "Install OpenCV for depth filtering or mask hints")
            if not self.external:
                self.validate_model()
        except (ValueError, ImportError, OSError) as exc:
            self.missing = str(exc)
        self.info = dict(
            model=self.name,
            units="meters",
            near=self.near,
            far=self.far,
            feather=self.feather,
            strength=self.strength,
            missing=self.missing,
            focal_px=self.focal,
            invalid=0,
            infinite_sky_m=INFINITE_SKY_M,
            channels=["Z", "depth_raw.Z"],
        )
        if self.hint:
            self.info.update(hint=self.hint, hint_radius=self.radius, hint_source="depth_raw.Z")
        if self.size:
            self.info.update(input_size=self.size)
        if vda:
            self.info.update(
                window=self.window,
                overlap=self.overlap,
                encoder_batch=self.encoder_batch,
                precision=self.precision,
            )
        if self.name in DP2:
            self.info.update(
                window=self.window,
                overlap=self.overlap,
                license_notice="Apple Depth Pro 2 weights are restricted to non-commercial research. See guide depth.",
            )
        if self.external:
            self.info.update(first=self.first, source_channel=self.channel)
        else:
            self.info.update(device=self.device)

    def validate_model(self):
        folder = os.getenv("ROTOISFUN_DEPTH_MODELS") or os.getenv("ROTOISFUN_GRADE_MODELS")
        require(folder, "Set --depth-models or ROTOISFUN_DEPTH_MODELS at startup. See guide depth")
        root = Path(folder).resolve(strict=True)
        require(root.is_dir(), "Use a local depth models directory")
        if self.name == "vda-small":
            from depth_video import validate

            self.path = root / FILES[self.name]
            validate(self.path)
        elif self.name in V2:
            import depth_v2

            self.path = root / FILES[self.name]
            depth_v2.validate(self.name, self.path)
        elif self.name == "metric-anything":
            import depth_ma

            self.path = root / FILES[self.name]
            depth_ma.validate(self.path)
        elif self.video:
            stem = DP2[self.name]
            snapshot = root / stem / "model.safetensors"
            if snapshot.is_file():
                require(find_spec("safetensors"), "Install safetensors for local HF snapshots")
                require(snapshot.stat().st_size, "Empty Depth Pro 2 snapshot")
                self.path = snapshot
                if not self.focal:
                    self.fov = root / "depthpro2-fov" / "model.safetensors"
                    require(
                        self.fov.is_file() and self.fov.stat().st_size,
                        "Supply depth_focal_px or depthpro2-fov/model.safetensors",
                    )
            else:
                self.path = local_weight(root, stem)
                if not self.focal:
                    self.fov = local_weight(root, "depthpro2-fov")
            require(
                find_spec("torch") and find_spec("depth_pro_2"),
                "Install Apple's depth_pro_2 and PyTorch",
            )
        else:
            from depth_models import validate

            self.path = root / FILES[self.name]
            validate(self.name, self.path, self.device, self.focal)

    def read_z(self, n, header_only=False):
        import grade_prep as media
        import ocio_plate
        import OpenImageIO as oiio

        file = media.file_at(self.seq, self.first + n - self.shot.lo)
        with ocio_plate.open_image(file) as inp:
            spec = inp.spec()
            meta = ocio_plate.windows(spec)
            require(
                not spec.deep
                and spec.depth == 1
                and self.channel in spec.channelnames
                and spec.get_int_attribute("Orientation", 1) == 1
                and meta["display_window"] == self.shot.meta["display_window"]
                and abs(meta["pixel_aspect"] - self.shot.meta["pixel_aspect"]) < 1e-5,
                f"Misaligned or missing {self.channel} in depth frame {n}",
            )
            media.check_window(meta["data_window"])
            i = list(spec.channelnames).index(self.channel)
            require(
                spec.channelformat(i).basetype in (oiio.HALF, oiio.FLOAT),
                "Use half or float metric depth, not a normalized integer image",
            )
            if header_only:
                return
            raw = inp.read_image(0, 0, i, i + 1, oiio.FLOAT)
            require(raw is not None, f"Cannot decode depth frame {n}")
            x, y, w, h = self.shot.aperture
            return media.canvas(raw[:, :, 0], meta)[y : y + h, x : x + w]

    def frames(self, decoded, engines, emit):
        """Associate delayed predictions with exact inputs, including partial windows at cuts."""
        import grade_prep as media

        shot = self.shot
        x, y, w, h = shot.aperture
        active = np.s_[y : y + h, x : x + w]
        engine = engines.get(self)
        temporal = Temporal(self.strength)
        queue = deque()
        stream = prev = None
        # A buffered video may otherwise retain many full float pictures. Re-decode
        # masters sequentially when their queue would exceed the working budget.
        picture = shot.req["mode"] != "masks"
        replay = (
            picture
            and self.video
            and min(self.window, shot.frames) * shot.meta["width"] * shot.meta["height"] * 16
            > 192 * 1024**2
        )
        with ExitStack() as stack:
            originals = stack.enter_context(closing(shot.decode())) if replay else None

            def deliver(batch):
                for meters, meta in batch:
                    require(queue, "Extra depth prediction")
                    frame, original, rgb, stats, reason = queue.popleft()
                    if replay:
                        original = next(originals)
                    z = np.asarray(meters, dtype=np.float32)
                    require(
                        z.shape == (h, w) and np.all(z > 0),
                        f"Expected positive metric Z at frame {frame}",
                    )
                    sky = int(np.isposinf(z).sum())
                    if sky:
                        z = np.where(np.isposinf(z), np.float32(INFINITE_SKY_M), z)
                    if rgb is None:
                        filtered, motion = z, dict(strength=0, reason="disabled", cut_candidate=False)
                    else:
                        filtered, motion = temporal.process(rgb, z, reset=bool(reason))
                    layers = masks(filtered, self.near, self.far, self.feather)

                    def expand(plane):
                        if plane.shape == (shot.meta["height"], shot.meta["width"]):
                            return plane
                        out = np.zeros((shot.meta["height"], shot.meta["width"]), np.float32)
                        out[active] = plane
                        return out

                    planes = {"Z": expand(filtered), "depth_raw.Z": expand(z)}
                    info = dict(
                        meta,
                        temporal=motion,
                        reset=reason,
                        infinite_sky_pixels=sky,
                        min_m=float(z.min()),
                        max_m=float(z.max()),
                        mean_correction_m=float(np.abs(filtered - z).mean(dtype=np.float64)),
                    )
                    yield frame, original, (rgb, stats, planes, layers, info)

            for n, raw in enumerate(decoded, shot.lo):
                emit(dict(stage=f"depth shot {shot.index} input {n-shot.lo+1}/{shot.frames}"))
                rgb = None
                reason = "first" if n == shot.lo else "cut" if n in shot.cuts else None
                if shot.auto:
                    rgb = np.ascontiguousarray(shot.preview(raw)[active])
                    tiny = rgb[:: max(1, h // 48), :: max(1, w // 64)].astype(np.int16)
                    if not reason and np.abs(tiny - prev).mean() > 65:
                        reason = "cut_candidate"
                    prev = tiny
                if self.video and reason:
                    if stream is not None:
                        yield from deliver(engine.predictions(self, stream))
                        require(not queue, "Video depth missed frames at a cut")
                    stream = engine.stream(self)
                queue.append((n, raw if picture and not replay else None, rgb, shot.model_stats, reason))
                if self.video:
                    yield from deliver(engine.predictions(self, stream, rgb))
                    require(len(queue) < self.window, "Depth stream exceeded its window")
                elif self.external:
                    yield from deliver([(self.read_z(n), dict(model="exr", units="m"))])
                else:
                    yield from deliver([engine.predict(rgb)])
            if stream is not None:
                yield from deliver(engine.predictions(self, stream))
            require(not queue, "Incomplete depth predictions")
            if replay:
                require(next(originals, None) is None, "Original frame count changed")
        if self.external:
            require(
                self.stamp == media.fingerprint(self.seq, self.first, self.last),
                "Depth changed during render",
            )
