"""Private per-shot camera solve. The Rust host supplies runtime and path policy."""

import contextlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def coverage(req, base, shot):
    from grade_prep import pattern, fingerprint, mask_plane, require, IMAGES

    roto = req.get("roto")
    if roto:
        require(
            all(shot.meta[k] == roto[k] for k in ("width", "height")),
            "Project and plate dimensions differ",
        )
    start = req.get("mask_first", shot.lo)

    def channel(name, ch):
        if name.startswith("@"):
            require(roto and name[1:] in roto["channels"], "Use @channel with a matching project")
            index = roto["channels"].index(name[1:])

            def project(i):
                data = cv2.imread(
                    str(Path(__file__).parent / f"mask-{index}-{i}.png"), cv2.IMREAD_UNCHANGED
                )
                require(data is not None and data.ndim == 2, "Cannot decode project coverage")
                return data.astype(np.float32) / np.iinfo(data.dtype).max

            return project
        seq = pattern(base, name)
        require(seq[0].suffix.lower() in IMAGES, "Use a coverage image or sequence")
        fingerprint(seq, start, start + shot.frames - 1 if seq[1] else start)

        def read(i):
            return mask_plane(seq, start + i, dict(channel=ch), shot.meta)

        read(0)
        return read

    hold = []
    if roto:
        hold.append(channel("@" + req.get("project_channel", "alpha"), None))
    if "exclude" in req:
        hold.append(channel(req["exclude"], req.get("exclude_channel")))
    require("exclude_channel" not in req or "exclude" in req, "Set exclude for exclude_channel")
    actors = {}
    for spec in req.get("actors", []):
        name, sep, file = spec.partition("=")
        require(
            sep
            and re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]{0,43}", name)
            and name.lower() not in {k.lower() for k in actors},
            "Use unique actor NAME=file.####.png or NAME=@roto_channel",
        )
        if "::" in file and not file.startswith("@"):
            file, plane = file.rsplit("::", 1)
            require(plane, "Specify an actor coverage channel after ::")
            actors[name] = channel(file, plane)
        else:
            actors[name] = channel(file, None)
    return hold, actors


def calibrate(req, base, shot, ref):
    import grade_prep as media
    from grade_prep import require

    w, h = shot.meta["width"], shot.meta["height"]
    doc = {}
    if "lens" in req:
        path = media.local(base / req["lens"])
        require(path.stat().st_size <= 16 * 1024**2, "Lens profile exceeds 16 MiB")
        doc = json.loads(path.read_text(encoding="utf-8"))
    grids = []
    if "grid" in req:
        first = req.get("grid_first", 0)
        last = req.get("grid_last", first)
        seq = media.pattern(base, req["grid"])
        require(
            seq[0].suffix.lower() in media.IMAGES
            and first <= last < first + 100
            and (first == last or seq[1]),
            "Use a still grid or up to 100 grid frames",
        )
        import ocio_plate

        for n in range(first, last + 1):
            with ocio_plate.open_image(media.file_at(seq, n)) as image:
                spec = image.spec()
                info = ocio_plate.windows(spec)
                media.check_window(info["data_window"])
                require(
                    not spec.deep
                    and spec.depth == 1
                    and spec.get_int_attribute("Orientation", 1) == 1
                    and (spec.full_width, spec.full_height) == (w, h),
                    "Grid must match the upright source raster",
                )
                count = 3 if spec.nchannels >= 3 else 1
                raw = image.read_image(0, 0, 0, count, ocio_plate.oiio.FLOAT)
                require(raw is not None, "Cannot read lens grid")
                rgb = media.canvas(raw, info)
                if count == 1:
                    rgb = np.repeat(rgb, 3, axis=2)
            require(rgb.shape[:2] == (h, w), "Grid must match the source raster")
            lo, hi = np.percentile(rgb[::4, ::4], [1, 99])
            grids.append(
                mm_lens.checkerboard(
                    np.clip((rgb - lo) * 255 / max(1e-8, hi - lo), 0, 255).astype(np.uint8),
                    req.get("board"),
                )
            )
    else:
        require(not set(req) & {"board", "grid_first", "grid_last"}, "Set grid to use board options")

    def samples():
        with contextlib.closing(shot.decode()) as decoded:
            for i, raw in enumerate(decoded):
                if i in (0, 4, 9):
                    yield shot.preview(raw)
                if i >= 9:
                    break

    lenses, profile, qc, warnings = mm_lens.calibrate(
        doc, req, w, h, shot.meta["pixel_aspect"], shot.lo, shot.hi, grids=grids, samples=samples()
    )
    W, H, K, gate = mm_lens.gate(w, h, lenses, ref, req.get("overscan", 0.0))
    return lenses, profile, qc, warnings, W, H, K, gate


def depth_plan(req, base, shot, W, H, K):
    import depth_job
    from grade_prep import require

    opts = {k[6:]: v for k, v in req.items() if k.startswith("depth_")}
    if not opts:
        return
    if "source" in opts:
        require(
            set(opts) <= {"source", "first", "channel"},
            "External Z cannot be combined with inference options",
        )
        return depth_job.Plan(base, shot, opts)
    require(opts.get("model") and opts["model"] != "exr", "Set depth_model or use depth_source")
    if opts["model"] not in (*depth_job.V2, "vda-small"):
        opts["focal_px"] = float(K[0, 0])
    proxy = SimpleNamespace(
        meta=dict(pixel_aspect=1, width=W, height=H),
        lo=shot.lo,
        hi=shot.hi,
        frames=shot.frames,
        aperture=(0, 0, W, H),
        req=dict(mode="masks"),
        auto=True,
        preview=lambda x: x,
        cuts=[],
        index=1,
        model_stats=None,
    )
    return depth_job.Plan(base, proxy, opts)


def prepare(ctx, root, scratch, report, emit):
    from grade_prep import canvas, require
    import depth_job

    shot, req, plan = ctx.shot, ctx.req, ctx.plan
    n, W, H = shot.frames, ctx.W, ctx.H

    def cache(name, dtype=np.float32, *channels):
        return np.memmap(scratch / name, mode="w+", dtype=dtype, shape=(n, H, W, *channels))

    frames = depths = masks = originals = valid = None
    actors = {}
    if not req.get("lens_only"):
        frames = cache("rgb", np.uint8, 3)
        masks = cache("mask", bool)
        if plan:
            depths = cache("z")
        if req.get("clean") and req.get("plates"):
            originals = cache("original", np.float32, 3)
        if not req.get("camera_only") and plan:
            actors = {name: cache("actor-" + name) for name in ctx.actors}
    if req.get("plates"):
        (root / "plates").mkdir()
    animated = len(ctx.lenses) > 1

    def store_z(i, plane):
        depths[i] = np.where(
            np.isfinite(plane) & (plane > 0) & (plane < depth_job.INFINITE_SKY_M), plane, 0.0
        )

    decode = req.get("plates") or frames is not None
    for i, raw in enumerate(shot.decode() if decode else [None] * (n if animated else 1)):
        f = shot.lo + i
        emit(f"Rectifying gate {i+1}/{n}")
        if i == 0 or animated:
            lens = ctx.lenses[i if animated else 0]
            xy, inside = mm_lens.maps(
                lens,
                shot.meta["width"],
                shot.meta["height"],
                W,
                H,
                ctx.K,
                root,
                f".{f:04d}" if animated else "",
            )

        def pull(image, filter=cv2.INTER_LINEAR):
            return cv2.remap(image, xy, None, filter, borderMode=cv2.BORDER_CONSTANT)

        if req.get("plates"):
            rgb = raw if shot.movie else canvas(raw[0], raw[1])
            plate = pull(rgb)
            mm_lens.write_exr(root / "plates" / f"plate.{f:04d}.exr", plate, shot.tag_space)
            if originals is not None:
                originals[i] = plate[:, :, :3]
        if frames is None:
            continue
        if i == ctx.ref:
            valid = inside.copy()
        frames[i] = pull(shot.preview(raw))
        excluded = np.zeros((H, W), np.uint8)
        for read in ctx.hold:
            excluded[pull(read(i)) > 0.01] = 1
        for name, read in ctx.actors.items():
            data = pull(read(i)) * inside
            if name in actors:
                actors[name][i] = data
            excluded[data > 0.01] = 1
        masks[i] = ~inside | (cv2.dilate(excluded, np.ones((3, 3), np.uint8)) != 0)
        if plan and plan.external:
            store_z(i, pull(plan.read_z(f), cv2.INTER_NEAREST))
    if (
        frames is not None
        and not req.get("no_auto_lens")
        and report["lens"]["focal_source"] == "approximate"
    ):
        emit("Testing focal length against static scene motion")
        estimated = mm_lens.motion_focal(frames, masks, ctx.K)
        if estimated:
            f = estimated["estimate_px"]
            # With a static lens the map depends only on the ratio f_ref/f.
            ctx.K[0, 0] = ctx.K[1, 1] = f
            report["K"] = ctx.K.tolist()
            report["lens"].update(focal_source="motion", motion=estimated)
            report["warnings"] = [
                w for w in report["warnings"] if not w.startswith("Focal length approximated")
            ]
            report["warnings"].append(
                "Motion-estimated focal length. Verify against lens metadata or a tilted grid."
            )
            profile = json.loads((root / "lens.json").read_text())
            profile["focal_px"] = f
            save(root / "lens.json", profile)
            if plan and plan.focal is not None:
                plan.info["focal_px"] = plan.focal = f
    if plan and not plan.external:
        count = 0
        for f, _, (_, _, planes, _, info) in plan.frames(
            iter(frames), depth_job.Engines(), lambda d: emit(d["stage"])
        ):
            require(
                info.get("reset") != "cut_candidate", f"Possible cut at {f}. Split into continuous shots"
            )
            store_z(f - shot.lo, planes["Z"])
            count += 1
        require(count == n, "Depth prediction count mismatch")
    return frames, masks, depths, actors, valid, originals


def review(root, frames, masks, fit, first):
    """Static-track residual check at both ends and the weakest interior frame."""
    from grade_prep import require

    qc = fit["qc"]
    matches = fit.get("matches")
    stats = qc["frames"]
    h, w = frames[0].shape[:2]
    selected = [0]
    if len(frames) > 2:
        selected.append(max(range(1, len(frames) - 1), key=lambda i: stats[i]["p95_px"]))
    selected.append(len(frames) - 1)
    panels = []
    W, H = 560, max(1, round(h * 560 / w))
    for i in selected:
        card = np.full((H + 78, W, 3), (29, 25, 22), np.uint8)
        frame = cv2.resize(frames[i][:, :, ::-1], (W, H), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(masks[i].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        frame[mask] = frame[mask] * 0.45 + [39, 12, 63]
        if matches is not None:
            measured, projected = matches[i]
            # A bounded grid of the largest error in each cell keeps short
            # residuals legible even with many overlapping features.
            error = projected - measured
            starts = (measured + 0.5) * [W / w, H / h] - 0.5
            cells = np.floor(starts / 24).astype(int)
            order = np.argsort(np.linalg.norm(error, axis=1))[::-1]
            pick = order[np.unique(cells[order], axis=0, return_index=True)[1]]
            for j in pick:
                u, v = starts[j], starts[j] + 8 * error[j]
                a, b = tuple(np.rint(u).astype(int)), tuple(np.rint(v).astype(int))
                cv2.line(frame, a, b, (6, 6, 6), 3, cv2.LINE_AA)
                cv2.line(frame, a, b, (30, 187, 255), 1, cv2.LINE_AA)
                cv2.circle(frame, a, 2, (230, 238, 60), -1, cv2.LINE_AA)
        card[40 : H + 40] = frame
        s = stats[i]
        cv2.putText(
            card,
            f"FRAME {i+first}    /    {s['inliers']} INLIERS",
            (14, 27),
            0,
            0.57,
            (234, 238, 235),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            card,
            f"RMS {s['rmse_px']:.3f} px     P95 {s['p95_px']:.3f} px     SPREAD {s['coverage']:.0%}",
            (14, H + 64),
            0,
            0.51,
            (215, 219, 218),
            1,
            cv2.LINE_AA,
        )
        panels.append(card)
    result = np.hstack(panels)
    footer = np.full((38, result.shape[1], 3), (19, 16, 14), np.uint8)
    legend = "Purple = excluded"
    if matches is not None:
        legend += "     /     Cyan = observation     /     Amber = residual (8 display px per native px)"
    cv2.putText(footer, legend, (14, 24), 0, 0.49, (220, 229, 226), 1, cv2.LINE_AA)
    require(
        cv2.imwrite(str(root / "review.png"), np.vstack([result, footer])), "Cannot write camera review"
    )
    return dict(image="review.png", frames=[first + i for i in selected])


def solve(ctx, root, scratch, report, emit):
    import mm_camera, mm_scene, mm_export
    from grade_prep import require

    frames, masks, depths, actors, valid, originals = prepare(ctx, root, scratch, report, emit)
    if frames is None:
        return
    req, shot = ctx.req, ctx.shot
    emit("Tracking static landmarks and refining poses")
    fit = mm_camera.solve(frames, masks, depths, ctx.K, refine=not req.get("no_refine"))
    poses, points, qc = fit["poses"], fit["points"], fit["qc"]
    warnings = report["warnings"]
    if "baseline_m" in req:
        qc["warnings"] = [w for w in qc["warnings"] if not w.startswith("Monocular baseline")]
    warnings.extend(qc["warnings"])
    scale = qc["scale"]
    if "baseline_m" in req:
        dist = float(np.linalg.norm(poses[-1, :3, 3] - poses[0, :3, 3]))
        require(dist > 1.0e-6, "No observable endpoint baseline for scale")
        ratio = req["baseline_m"] / dist
        points *= ratio
        poses[:, :3, 3] *= ratio
        if depths is not None:
            depths *= ratio
        qc.update(scale_factor=ratio, baseline_m=req["baseline_m"])
        scale = "measured_baseline"
    elif ctx.plan:
        scale = "input_z_m" if ctx.plan.external else "predicted_m"
        if not ctx.plan.external:
            warnings.append(
                "Predicted metric scale is approximate. Verify against survey or set baseline_m."
            )
    elif scale == "relative":
        warnings.append("Arbitrary units. Supply baseline_m or registered metric Z for scale.")
    else:
        warnings.append("No parallax. Translation and scene depth unobservable.")
    for row in qc["frames"]:
        row["frame"] = shot.lo + row["index"]
    flagged = [row["frame"] for row in qc["frames"] if row["warnings"]]
    if flagged:
        warnings.append(
            f"Review {len(flagged)} flagged camera frames in report.json. First {flagged[0]}."
        )
    report.update(camera=qc, scale=scale, review=review(root, frames, masks, fit, shot.lo))
    save(
        root / "solution.json",
        dict(
            poses=poses.tolist(),
            K=ctx.K.tolist(),
            width=ctx.W,
            height=ctx.H,
            first=shot.lo,
            last=shot.hi,
            fps=shot.fps,
            scale=scale,
            coordinates="OpenCV world-from-camera. X right, Y down, Z forward. Integer pixel centers.",
        ),
    )
    np.savetxt(root / "landmarks.xyz", points, fmt="%.9g")
    meshes = []
    if not req.get("camera_only"):
        emit("Reconstructing static and moving surfaces")
        scene = mm_scene.reconstruct(
            root,
            frames,
            masks,
            depths,
            ctx.K,
            poses,
            points,
            actors=actors,
            first=shot.lo,
            step=ctx.step,
            reference=ctx.ref,
            clean=req.get("clean", False),
            emit=emit,
            valid=valid,
            originals=originals,
            rigid=req.get("rigid", []),
            animated_gate=len(ctx.lenses) > 1,
            plate_space=shot.tag_space,
        )
        meshes = scene["meshes"]
        report["scene"] = scene["qc"]
        for name, data in scene["qc"]["actors"].items():
            if "mesh" not in data or data.get("hidden_frames"):
                warnings.append(f"Inspect incomplete actor {name} in report.json")
        if scene["qc"]["edge_refinement"].get("skipped_regions", 0):
            warnings.append("Static edge budget exceeded. Inspect depth discontinuities for gaps.")
        if scene["qc"]["clean"].get("holes_pixels", 0):
            warnings.append("Clean plate has unresolved pixels. Inspect projections/holes.png.")
        if not meshes:
            warnings.append("Insufficient surface support. Only camera and projections available.")
    formats = list(ctx.formats)
    if not meshes and "obj" in formats and not req.get("formats"):
        formats.remove("obj")
    report["exports"] = mm_export.export(
        root,
        poses,
        ctx.K,
        ctx.W,
        ctx.H,
        shot.lo,
        shot.fps,
        meshes,
        formats=formats,
        blender=ctx.blender,
        sensor_width=ctx.sensor,
        emit=emit,
    )

    if "nk" in formats:
        mm_export.append_lens_nodes(
            root, shot.lo, shot.hi, len(ctx.lenses) > 1, req.get("plates", False)
        )


def run(req, emit):
    import grade_prep as media
    from grade_prep import require
    import OpenImageIO as oiio

    oiio.attribute("threads", min(8, os.cpu_count() or 1))
    oiio.attribute("try_all_readers", 0)
    cv2.setNumThreads(min(8, os.cpu_count() or 1))
    started = time.monotonic()
    req = {k: v for k, v in req.items() if v is not None}
    if req.get("research"):
        import mm_research

        return mm_research.run(req, emit)
    base = Path(os.getenv("ROTOISFUN_ROOT") or ".")
    cfg, config = media.manage(dict(config=req.get("config", "ocio://studio-config-latest")))
    opts = dict(
        config=config["config"],
        preset="custom",
        mode="masks",
        full_media=False,
        channels=[],
        packs=False,
        bits=32,
        input_space=req.get("input_space"),
        display_ready=req.get("display_ready", False),
    )
    spec = dict(id="camera", source=req["source"], first=req.get("first", 0), last=req.get("last"))
    shot = media.Shot(base, spec, req.get("fps"), opts, cfg, 1, {}, tracking=True)
    ref = req.get("reference", shot.lo + shot.frames // 2) - shot.lo
    require(0 <= ref < shot.frames, "Reference frame outside shot")
    lens_only = req.get("lens_only")
    require(lens_only or shot.frames >= 2, "Use lens_only for a single image")
    require(
        not (req.get("camera_only") and (req.get("clean") or lens_only)),
        "camera_only conflicts with clean or lens_only",
    )
    require(
        not lens_only
        or not (
            req.get("clean")
            or req.get("formats")
            or req.get("project")
            or req.get("actors")
            or req.get("exclude")
            or any(k.startswith("depth_") for k in req)
        ),
        "lens_only writes maps, optional plates and calibration only",
    )
    for k in ("mesh_step", "sensor_width", "baseline_m"):
        require(req.get(k, 1) > 0, f"Expected positive {k}")
    formats = req.get("formats") or (
        []
        if lens_only
        else ["usd", "nk", "houdini", "blender"] + ([] if req.get("camera_only") else ["obj"])
    )
    require(
        set(formats) <= {"usd", "materialx", "obj", "nk", "houdini", "blender", "abc", "blend"},
        "Unknown export format",
    )
    require(not (req.get("camera_only") and "obj" in formats), "OBJ export requires geometry")
    require(not (req.get("camera_only") and "materialx" in formats), "MaterialX needs textured geometry")
    blender = os.getenv("ROTOISFUN_BLENDER")
    if set(formats) & {"blend", "abc"}:
        require(
            blender and os.access(blender, os.X_OK), "Set trusted --blender executable for native export"
        )
    hold, actors = coverage(req, base, shot)
    require(set(req.get("rigid", [])) <= actors.keys(), "Each rigid label must name a supplied actor")
    emit("Calibrating lens and measuring overscan")
    lenses, profile, qc, warnings, W, H, K, gate = calibrate(req, base, shot, ref)
    plan = depth_plan(req, base, shot, W, H, K)
    require(
        not req.get("rigid") or (plan and not req.get("camera_only")),
        "Rigid motion needs depth and scene reconstruction",
    )
    if actors and not plan and not req.get("camera_only"):
        warnings.append("Actor meshes require Z. Using actor masks only as holdouts.")
    sensor = req.get("sensor_width", 36) * W / gate["nominal"][0]
    step = req.get("mesh_step", max(2, round(max(W, H) / 300)))
    scratch_bytes = (
        0
        if lens_only
        else W
        * H
        * shot.frames
        * (
            4
            + 4 * int(bool(plan))
            + 4 * len(actors) * int(bool(plan) and not req.get("camera_only"))
            + 12 * int(bool(req.get("plates") and req.get("clean")))
        )
    )
    report = dict(
        ready=not (plan and plan.missing),
        first=shot.lo,
        last=shot.hi,
        fps=shot.fps,
        frames=shot.frames,
        gate=gate,
        K=K.tolist(),
        lens=qc,
        animated_lens=len(lenses) > 1,
        formats=formats,
        source_stamp=shot.stamp,
        model_view=shot.view_info,
        input_space=shot.space,
        depth=plan.info if plan else None,
        roto=req.get("roto"),
        actors=list(actors),
        rigid=req.get("rigid", []),
        scratch_bytes=scratch_bytes,
        warnings=warnings,
    )
    if req.get("dry_run"):
        return report
    require(report["ready"], plan.missing if plan else "Missing model")
    output = media.local(base / req["output"], output=True)
    require(not output.exists() and not output.is_symlink(), "Choose a new output directory")
    output.parent.mkdir(exist_ok=True, parents=True)
    require(
        shutil.disk_usage(output.parent).free > scratch_bytes,
        "Insufficient working disk for rectified frames",
    )
    if req.get("camera_only") or not plan:
        hold.extend(actors.values())
        actors = {}
    ctx = SimpleNamespace(
        shot=shot,
        req=req,
        plan=plan,
        ref=ref,
        W=W,
        H=H,
        K=K,
        actors=actors,
        hold=hold,
        formats=formats,
        blender=blender,
        sensor=sensor,
        lenses=lenses,
        step=step,
    )
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".matchmove-") as tmp:
        root = Path(tmp) / "scene"
        root.mkdir()
        save(root / "lens.json", profile)
        solve(ctx, root, Path(tmp), report, emit)
        require(
            media.fingerprint(shot.seq, shot.lo, shot.hi) == shot.stamp, "Plate changed during solve"
        )
        if plan and plan.external:
            require(
                media.fingerprint(plan.seq, plan.first, plan.last) == plan.stamp,
                "Depth changed during solve",
            )
        report.update(elapsed_seconds=round(time.monotonic() - started, 3))
        save(root / "report.json", report)
        require(not output.exists() and not output.is_symlink(), "Matchmove destination already exists")
        root.rename(output)
    result = {k: report[k] for k in ("ready", "gate", "lens", "frames", "warnings", "elapsed_seconds")}
    if not lens_only:
        result.update(
            review=str(output / "review.png"),
            scale=report["scale"],
            rmse_px=report["camera"]["rmse_px"],
            mode=report["camera"]["mode"],
            exports=report["exports"],
        )
    return dict(result, output=str(output), report=str(output / "report.json"))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    with os.fdopen(os.dup(1), "w") as reply:
        os.dup2(2, 1)

        def emit(data):
            print("RIF:" + json.dumps(data, allow_nan=False), file=reply, flush=True)

        try:
            import cv2
            import numpy as np
            import mm_lens

            emit(dict(result=run(json.load(sys.stdin), lambda s: emit(dict(stage=s)))))
        except (Exception, SystemExit) as exc:
            message = (str(exc) or type(exc).__name__)[:2048]
            print("Matchmove", message, file=sys.stderr)
            emit(dict(error=message))
            sys.exit(1)
