"""Generate one environment for one uncut shot. Rust owns staging and publication."""

import json
import math
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import cv2 as cv
    import numpy as np
    import OpenImageIO as oiio

    import grade_prep as media
    from grade_prep import require
    import hdri_diffhdr
    from hdri_review import write_review
    from hdri_camera import Camera, Matchmove, write_lighting
    from hdri_projection import Environment
    from hdri_source import LINEAR, Source
    from hdri_track import RotationTracker
    from model_color import PRIMARIES
    from ocio_plate import open_image
except ImportError as exc:
    if __name__ != "__main__":
        raise
    print("RIF:" + json.dumps(dict(
        error=f"Missing lighting dependency {exc.name}. Check --grade-python and guide hdri.")))
    sys.exit(1)


def _matchmove(req, src, stamp, emit, warnings):
    # A matchmove job publishes the entire directory atomically. Do not start
    # a second solve or consume a partially generated set of maps.
    folder = Path(os.getenv("ROTOISFUN_ROOT", os.getcwd())) / req["matchmove"]
    roots = media.paths()
    require(not roots or any(folder.resolve().is_relative_to(root) for root in roots),
            "Matchmove outside the MCP root or permitted grading media roots")
    timeout = req.get("wait_for_matchmove")
    if timeout and not req.get("dry_run") and not folder.exists():
        emit("waiting for matchmove publication")
        deadline = time.monotonic() + timeout
        while not folder.exists():
            require(time.monotonic() < deadline, "Timed out waiting for matchmove publication")
            time.sleep(.25)
    camera = Matchmove(folder, src, req.get("camera_first"))
    report = folder / "report.json"
    if report.exists():
        report = media.local(report)
        require(report.stat().st_size <= 32 * 1024**2, "Oversize matchmove report")
        data = json.loads(report.read_bytes())
        complete = (data.get("first"), data.get("last")) == (
            camera.info["camera_first"], camera.info["camera_last"])
        if data.get("source_stamp") and (complete or src.movie):
            require(stamp == data["source_stamp"], "Original media differs from the matchmove source")
            camera.info["source_stamp_checked"] = True
    if not camera.info.get("source_stamp_checked"):
        warnings.append("Source stamp unavailable for this range. Confirm the solve and frame offset.")
    return camera


def _camera(req, src, projection, frames, warnings, stamp, emit):
    w, h = src.width, src.height
    require(max(w, h) < 32767, "Raster too large for OpenCV projection")
    alignment = req.get("alignment", "auto")
    require(alignment in ("fixed", "auto"), "Choose fixed or auto alignment")
    require("camera_first" not in req or "camera" in req or "matchmove" in req,
            "camera_first requires camera or matchmove")
    options = set(req) & {"fov", "focal_px", "camera", "matchmove"}
    require(len(options) <= 1, "Choose only one of fov, focal_px, camera or matchmove")
    if projection != "perspective":
        require(not options, "Camera settings require perspective projection")
        require(abs(src.pixel_aspect - 1) < 1e-5, "Use a square-pixel panorama or ball")
        if projection == "latlong":
            require(w == 2 * h, "Latlong requires a 2:1 full-sphere image")
        else:
            require(w == h and w >= 16, "Mirror ball requires a tight square crop at least 16px wide")
            warnings.append("Orthographic chrome ball. Check the photographer reflection and grazing rim.")
        return None, "fixed", None
    if options & {"camera", "matchmove"}:
        require(alignment != "fixed", "Remove fixed alignment to use a camera solve")
        model = (_matchmove(req, src, stamp, emit, warnings) if "matchmove" in req
                 else Camera(req["camera"], src, req.get("camera_first")))
        warnings.extend(model.warnings)
        return model.K, "matchmove", model
    if "focal_px" in req:
        focal = req["focal_px"]
        require(math.isfinite(focal) and 0 < focal <= 1e7, "Expected a positive focal_px up to 1e7")
    else:
        fov = req.get("fov", 65)
        require(5 <= fov <= 170, "Horizontal fov must be 5 to 170 degrees")
        if "fov" not in req:
            warnings.append("Assumed a 65° horizontal field of view. Check against the lens.")
        focal = w / (2 * math.tan(math.radians(fov / 2)))
    K = np.array([[focal, 0, (w - 1) / 2], [0, focal * src.pixel_aspect, (h - 1) / 2], [0, 0, 1]])
    if frames > 1 and alignment == "auto":
        warnings.append("Rotation-only registration. Check for parallax, drift and moving subjects.")
        return K, "auto", RotationTracker(K)
    return K, "fixed", None


def _exclusion(req, src):
    if "exclude" not in req:
        return None
    seq = media.pattern(Path(os.getenv("ROTOISFUN_ROOT", os.getcwd())), req["exclude"])
    require(seq[0].suffix.lower() in media.IMAGES, "Use a still or image sequence for exclude")
    media.fingerprint(seq, src.first, src.last)

    def read(frame):
        return media.mask_plane(seq, frame, dict(channel=req.get("exclude_channel")), src.meta)

    read(src.first)
    return read


def _write(stage, rgb, observed):
    path = str(stage / "environment.exr")
    h, w = observed.shape
    spec = oiio.ImageSpec(w, h, 3, oiio.FLOAT)
    spec.channelnames = list("RGB")
    spec.attribute("compression", "zip")
    spec.attribute("chromaticities", "float[8]", PRIMARIES[LINEAR])
    spec.attribute("ocio:colorspace", LINEAR)
    spec.attribute("colorInteropID", "lin_rec709_scene")
    spec.attribute("textureformat", "LatLong Environment")
    # Environment textures otherwise default to a multi-level file that
    # some OIIO versions leave open for more levels on close().
    spec.attribute("openexr:levelmode", 0)
    out = oiio.ImageOutput.create(path)
    require(out and out.open(path, spec), "Cannot create environment EXR")
    try:
        require(out.write_image(rgb), "Could not write environment EXR")
    finally:
        require(out.close(), "Cannot finalize environment EXR")
    with open_image(path) as inp:
        actual = inp.spec()
        require(tuple(actual.channelnames) == tuple("RGB") and actual.format == oiio.FLOAT
                and (actual.width, actual.height) == (w, h), "Invalid environment EXR format")
        require(np.array_equal(inp.read_image(oiio.FLOAT), rgb), "Environment EXR readback mismatch")

    require(cv.imwrite(str(stage / "coverage.png"), observed.astype("uint8") * 255),
            "Cannot save coverage")
    small = cv.resize(rgb, (1024, 512), interpolation=cv.INTER_AREA) if w > 1024 else rgb
    # Fit one preview exposure to the measured area. No view transform touches the EXR.
    key = float(np.percentile(rgb[observed] @ np.array([.2126, .7152, .0722], 'f'), 65))
    scale = .25 / max(key, .001)
    view = np.maximum(0, small) * scale
    view = view / (1 + view)
    srgb = np.where(view < .0031308, 12.92 * view, 1.055 * view**(1 / 2.4) - .055)
    require(cv.imwrite(str(stage / "preview.png"), np.rint(srgb[:, :, ::-1] * 255).astype('uint8')),
            "Cannot save preview")
    return math.log2(scale)


def run(req, emit):
    start = time.monotonic()
    req = {k: v for k, v in req.items() if v is not None}
    width, stride = req.get("width", 2048), req.get("stride", 1)
    projection, fill = req.get("projection", "perspective"), req.get("fill", "diffuse")
    yaw = req.get("yaw", 0.)
    require(128 <= width <= 4096 and width % 2 == 0, "Choose an even width between 128 and 4096")
    require(stride > 0, "Use a positive stride")
    require(projection in ("perspective", "latlong", "mirror_ball"), "Unknown projection")
    require(fill in ("black", "diffuse"), "Choose black or diffuse fill")
    require(math.isfinite(yaw), "Invalid yaw")
    require(0 <= req.get("highlight_stops", 0) <= 8, "Use 0 to 8 highlight stops")
    emit("checking original media and lighting settings")
    if "wait_for_matchmove" in req:
        require("matchmove" in req and 1 <= req["wait_for_matchmove"] <= 3600,
                "Use wait_for_matchmove 1 to 3600 seconds with a matchmove directory")
    src = Source(req)
    stamp = src.fingerprint()
    fps = req.get("fps", src.meta.get("fps") or 24.)
    require(0 < fps <= 1000, "Invalid fps")
    frames = range(src.first, src.last + 1, stride)
    evs = req.get("exposures", [])
    require(not evs or (stride == 1 and len(evs) == len(frames) and
                        all(-24 <= ev <= 24 for ev in evs)),
            "Set one exposure in stops (-24 to 24) per input frame, stride 1")
    bracket = len(set(evs)) > 1
    warnings = []
    if "assumed" in src.info["resolved_by"]:
        warnings.append("Assumed source encoding. Confirm input_space before using the lighting.")
    if src.movie:
        warnings.extend(src.meta["decode_assumptions"])
    mode = hdri_diffhdr.preflight(req, src.sdr, width)
    lift = req.get("highlight_stops", 0.) if src.sdr and not evs else 0
    kind = src.info["signal"]
    if bracket:
        kind = "exposure_merge"
        warnings.append("Relative bracket merge. Verify matching views, true exposure offsets and response.")
    elif mode == "diffhdr":
        kind = "diffhdr"
    elif src.sdr:
        kind = "sdr_estimate"
        warnings.append("SDR cannot recover clipped lights. " +
                        (f"Near-white highlights are boosted by up to {lift:g} stops." if lift
                         else "No highlight boost applied."))
    elif kind == "hdr_display":
        warnings.append("Display-referred HDR. Linear values are relative to 100 nits.")
    K, alignment, camera = _camera(req, src, projection, len(frames), warnings, stamp, emit)
    exclusion = _exclusion(req, src)
    report = dict(ready=True, dry_run=req.get("dry_run", False), kind=kind, source=src.info,
                  first=src.first, last=src.last, stride=stride, frames=len(frames),
                  fps=fps, source_stamp=stamp,
                  projection=projection, alignment=alignment, width=width, height=width // 2,
                  yaw=yaw, fill=fill, highlight_stops=lift, color_space=LINEAR,
                  sdr_expansion=mode,
                  exposure_range=[min(evs), max(evs)] if evs else None,
                  assess=req.get("assess", False), holdout=req.get("holdout"),
                  exclude=req.get("exclude"), warnings=warnings)
    if "roto" in req:
        report["revision"] = req["roto"]["revision"]
    if K is not None:
        report["K"] = K.tolist()
    if alignment == "matchmove":
        report["camera"] = camera.info
    if report["dry_run"]:
        return report

    stage = media.local(req["stage"], output=True)
    env = Environment(width, projection, yaw % 360, K, src.bounded, bracket, alignment == "fixed")
    count = 0
    clipped = 0.
    with (stage / "frames.jsonl").open("x", encoding="utf-8") as log:
        for i, (frame, rgb, support, levels) in enumerate(src.frames(stride)):
            require(i < len(frames) and frame == frames[i], "Unexpected frame mapping")
            emit(f"projecting lighting {i+1}/{len(frames)} from frame {frame}")
            if "holdout" in req:
                path = Path(__file__).parent / f"holdout-{frame}.png"
                matte = cv.imread(str(path), cv.IMREAD_UNCHANGED)
                require(matte is not None and matte.shape == support.shape, "Missing roto holdout")
                support[matte > .01 * np.iinfo(matte.dtype).max] = 0
            if exclusion:
                support[exclusion(frame) > .01] = 0
            lens = None
            if alignment == "auto":
                rotation, qc = camera.add(rgb, support > .5, frame)
            else:
                rotation = camera.rotation(frame) if camera else np.eye(3)
                qc = dict(method=alignment)
                if isinstance(camera, Matchmove):
                    lens = camera.map(frame)
            ev = evs[i] if evs else 0.
            near_clip = env.add(rgb, support, levels, ev, rotation, lens)
            clipped = max(clipped, near_clip or 0.)
            row = dict(frame=frame, ev=ev, world_from_camera=rotation.tolist(), tracking=qc,
                       source_support=float(np.mean(support > 0)), near_clip=near_clip)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            count += 1
            del rgb, support, levels, lens
    require(count == len(frames), "Incomplete lighting decode")
    require(stamp == src.fingerprint(), "Plate changed during lighting render")
    emit("resolving overlaps and checking sphere coverage")
    rgb, observed, coverage, fallback = env.finish(fill, lift)
    if not observed.all():
        message = "Unseen directions " + ("use estimated diffuse light." if fill == "diffuse" else "are black.")
        warnings.append(message + " Check coverage.png before lighting.")
    if fallback:
        warnings.append("Some directions have only clipped samples. Check the shortest exposure.")
    if mode != "off":
        hdri_diffhdr.expand(req, report, stage, rgb, observed, env, emit)
    emit("verifying linear environment EXR")
    preview_ev = _write(stage, rgb, observed)
    write_review(stage, rgb, preview_ev)
    report["lighting"] = "lighting.png"
    report["usd"] = write_lighting(stage, src, K, alignment, fps)
    report.update(coverage=coverage, clipped_fallback_coverage=fallback,
                  maximum_near_clip_fraction=clipped if src.bounded else None,
                  rgb_min=float(rgb.min()), rgb_max=float(rgb.max()), preview_ev=preview_ev,
                  verified=True, environment="environment.exr", preview="preview.png",
                  coverage_mask="coverage.png", frame_log="frames.jsonl",
                  elapsed_seconds=round(time.monotonic() - start, 3))
    return report


if __name__ == "__main__":
    with os.fdopen(os.dup(1), "w") as reply:
        os.dup2(2, 1)

        def emit(data):
            print("RIF:" + json.dumps(data, allow_nan=False), file=reply, flush=True)

        try:
            oiio.attribute("threads", 4)
            cv.setNumThreads(4)
            emit(dict(result=run(json.load(sys.stdin), lambda s: emit(dict(stage=s)))))
        except (Exception, SystemExit) as exc:
            message = (str(exc) or type(exc).__name__)[:2048]
            print("HDRI", message, file=sys.stderr)
            emit(dict(error=message))
            sys.exit(1)
