"""Offline video-scene handoff. No external model or cache paths enter MCP."""

import json
import tempfile
import time
from pathlib import Path

import cv2
import mm_export
import mm_lens
import mm_scene
import numpy as np
from grade_prep import require
from scipy.spatial.transform import Rotation


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def cameras(pre, baseline):
    with np.load(pre / "cameras.npz", allow_pickle=False) as data:
        raw = data["cam_c2w"].astype(float)
        intr = data["intrinsics"].astype(float)
        size = data["image_size"]
    n = len(raw)
    require(2 <= n <= 64 and intr.shape == (n, 3, 3), "Expected aligned short-clip cameras")
    require(
        size.shape == (2,) and size.dtype.kind in "iu" and np.all((size > 0) & (size <= 4096)),
        "Invalid research camera raster",
    )
    w, h = map(int, size)
    require(n * w * h <= 64_000_000, "Use a shorter or smaller research cache")
    # The existing exporter checks rigid poses including determinant and last row.
    mm_export._camera(raw, intr[0], w, h, 0, 1, 36)
    poses = np.linalg.inv(raw[0]) @ raw
    factor = 1.0
    if baseline is not None:
        dist = float(np.linalg.norm(poses[-1, :3, 3]))
        require(
            np.isfinite(baseline) and baseline > 0 and dist > 1e-6,
            "Positive measured baseline and observable translation required",
        )
        factor = baseline / dist
        poses[:, :3, 3] *= factor
    lenses = []
    for k in intr:
        mm_export._camera(poses[:1], k, w, h, 0, 1, 36)
        p = {"focal_px": k[1, 1], "squeeze": k[1, 1] / k[0, 0], "cx": k[0, 2], "cy": k[1, 2]}
        lenses.append(mm_lens.Lens(mm_lens.normalize(p, w, h), w, h))
    return w, h, poses, lenses, intr, factor


def gaussian_frame(filename, layout, pose, factor):
    """Match the authors' object-space activation and layout_matrix convention."""
    with np.load(filename, allow_pickle=False) as data:
        params = json.loads(str(data["init_params"]))
        aabb = np.asarray(params["aabb"], float)
        xyz = data["_xyz"].astype(float) * aabb[3:] + aabb[:3]
        scale = data["_scaling"].astype(float) + np.log(np.expm1(params["scaling_bias"]))
        if params["scaling_activation"] == "softplus":
            scale = np.logaddexp(0, scale)
        else:
            require(params["scaling_activation"] == "exp", "Unsupported Gaussian scale")
            scale = np.exp(scale)
        scale = np.hypot(scale, params["mininum_kernel_size"])
        quat = data["_rotation"].astype(float) + [1, 0, 0, 0]
        dc = data["_features_dc"][:, 0, :3]
        prior = params["opacity_bias"]
        logits = data["_opacity"][:, 0].astype(float) + np.log(prior / (1 - prior))
        opacity = np.exp(-np.logaddexp(0, -logits))
    n = len(xyz)
    require(
        n
        and xyz.shape == scale.shape == dc.shape == (n, 3)
        and quat.shape == (n, 4)
        and opacity.shape == (n,),
        "Mismatched Gaussian channels",
    )
    # PyTorch3D left/up/forward -> OpenCV -> first camera -> USD right/up/back.
    axes = np.diag([1.0, -1.0, -1.0])
    world = axes @ pose[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
    q = np.asarray(layout["rotation_wxyz"], float)
    t = np.asarray(layout["translation"], float)
    sizes = np.asarray(layout["scale"], float)
    require(q.shape == (4,) and t.shape == (3,), "Invalid Gaussian layout")
    require(
        sizes.shape in ((1,), (3,))
        and np.isfinite(sizes).all()
        and (sizes > 0).all()
        and np.allclose(sizes, sizes[0], atol=0),
        "Expected a positive uniform Gaussian layout scale",
    )
    orient = world @ Rotation.from_quat(q, scalar_first=True).as_matrix().T
    s = sizes[0]
    offset = world @ t * factor + axes @ pose[:3, 3]
    positions = xyz @ orient.T * (s * factor) + offset
    rotations = Rotation.from_matrix(orient) * Rotation.from_quat(quat, scalar_first=True)
    # Vt.QuatfArray.FromNumpy reads imaginary XYZ followed by real W.
    arrays = [positions, scale * (s * factor), rotations.as_quat(), opacity, dc]
    result = [np.ascontiguousarray(a, dtype=np.float32) for a in arrays]
    require(all(np.isfinite(a).all() for a in result), "Nonfinite Gaussian attributes")
    return result


def splats(recon, root, poses, factor, fps, proxy):
    from pxr import Usd, UsdGeom, UsdVol, Vt

    layout = json.loads((recon / "layout.json").read_text())
    names = [f"{i:04d}.png" for i in range(len(poses))]
    require(
        layout["frames"] == names and len(layout["layout"]) == len(poses),
        "4D object frames do not match the scene",
    )
    stage = Usd.Stage.CreateNew(str(root / "subject.usdc"))
    subject = UsdVol.ParticleField3DGaussianSplat.Define(stage, "/Subject")
    stage.SetDefaultPrim(subject.GetPrim())
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(poses) - 1)
    stage.SetFramesPerSecond(fps)
    stage.SetTimeCodesPerSecond(fps)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    subject.CreateRadianceSphericalHarmonicsDegreeAttr(0)
    count = None
    for i, pose in enumerate(poses):
        arrays = gaussian_frame(recon / "object" / f"{i:04d}.npz", layout["layout"][i], pose, factor)
        xyz, scales, rotations, opacity, dc = arrays
        require(count in (None, len(xyz)), "Changing splat count breaks temporal correspondence")
        count = len(xyz)
        subject.CreatePositionsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz), i)
        subject.CreateScalesAttr().Set(Vt.Vec3fArray.FromNumpy(scales), i)
        subject.CreateOrientationsAttr().Set(Vt.QuatfArray.FromNumpy(rotations), i)
        subject.CreateOpacitiesAttr().Set(Vt.FloatArray.FromNumpy(opacity), i)
        subject.CreateRadianceSphericalHarmonicsCoefficientsAttr().Set(Vt.Vec3fArray.FromNumpy(dc), i)
        radius = 3 * scales.max(axis=1, keepdims=True)
        bounds = np.stack([(xyz - radius).min(axis=0), (xyz + radius).max(axis=0)])
        subject.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(bounds), i)
    stage.GetRootLayer().Save()

    # Compose above the projected scene. Never render both subjects together.
    (root / "scene.usda").rename(root / "projection.usda")
    stage = Usd.Stage.CreateNew(str(root / "scene.usda"))
    stage.GetRootLayer().subLayerPaths = ["./projection.usda"]
    parent = stage.GetPrimAtPath("/Matchmove")
    stage.SetDefaultPrim(parent)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(poses) - 1)
    stage.SetFramesPerSecond(fps)
    stage.SetTimeCodesPerSecond(fps)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    variants = parent.GetVariantSets().AddVariantSet("subject")
    variants.AddVariant("splats")
    variants.SetVariantSelection("splats")
    with variants.GetVariantEditContext():
        stage.OverridePrim("/Matchmove/Subject").GetReferences().AddReference("./subject.usdc")
        for name in proxy:
            stage.OverridePrim(f"/Matchmove/Geometry/{name}").SetActive(False)
    if proxy:
        variants.AddVariant("surface")
        variants.SetVariantSelection("surface")
    stage.GetRootLayer().Save()
    return {"count": count, "degree": 0, "default": variants.GetVariantSelection()}


def subject_proxies(scene, root, actor, frames, depths, K, poses, emit):
    """Keep the tracked surface where valid. Never bridge a rejected depth edge."""
    info = scene["qc"]["actors"]["subject"]
    if "mesh" not in info:
        return []
    proxies = [info["mesh"]]
    # USD interpolates points but holds visibility. Collapsed hidden samples
    # would shrink the visible mesh during the shutter before a rejection.
    tracked = next(m for m in scene["meshes"] if m["name"] == info["mesh"])
    last = tracked["visible"].index(True)
    for i, visible in enumerate(tracked["visible"]):
        if visible:
            last = i
        else:
            tracked["samples"][i] = tracked["samples"][last]
    info["single_frame_meshes"] = {}
    info["uncovered_frames"] = []
    # The rectified matte and Z already include each frame's own validity.
    valid = np.ones_like(actor[0], dtype=bool)
    for i in info["hidden_frames"]:
        name = f"actor_subject_frame_{i:04d}"
        mesh, _ = mm_scene._actor(
            root,
            name,
            [actor[i]],
            [frames[i]],
            [depths[i]],
            K,
            poses[i : i + 1],
            valid,
            i,
            0,
            info["mesh_step"],
            len(frames),
            emit,
            False,
        )
        if mesh is None:
            info["uncovered_frames"].append(i)
            continue
        # The new topology is valid for this frame alone. Author stepped
        # visibility and static points, with no interpolation across cuts.
        mesh.pop("samples")
        mesh["visible"] = [t == i for t in range(len(frames))]
        scene["meshes"].append(mesh)
        info["single_frame_meshes"][str(i)] = name
        proxies.append(name)
    return proxies


def write_depth(path, z, scale):
    import OpenImageIO as oiio

    spec = oiio.ImageSpec(z.shape[1], z.shape[0], 1, oiio.FLOAT)
    spec.channelnames = ["Z"]
    spec.attribute("rotoisfun:scale", scale)
    writer = oiio.ImageOutput.create(str(path))
    require(writer and writer.open(str(path), spec), "Cannot create depth EXR")
    try:
        require(writer.write_image(z[:, :, None]), "Cannot write depth EXR")
    finally:
        require(writer.close(), "Cannot close depth EXR")


def reconstruct(cache, root, req, emit):
    pre = cache / "precompute"
    meta = cache / "video_scene.json"
    stats = json.loads(meta.read_text()) if meta.is_file() else {}
    fps = stats.get("fps", req.get("fps"))
    require(isinstance(fps, (int, float)) and 0 < fps <= 1000, "Set --fps for upstream caches")
    require(abs(req.get("fps", fps) - fps) < 0.005, "Cache rate mismatch")
    w, h, poses, lenses, intr, factor = cameras(pre, req.get("baseline_m"))
    n = len(poses)
    require(
        stats.get("frames", n) == n and stats.get("size", [w, h]) == [w, h],
        "Cache manifest and cameras disagree",
    )
    full = (cache / "recon").is_dir()
    if stats:
        require(
            stats.get("backend") in ("vggt", "vggt-omega", "4danything")
            and full == (stats["backend"] == "4danything"),
            "Inconsistent research cache",
        )
    if full:
        with np.load(pre / "pointmaps.npz", allow_pickle=False) as f:
            points = f["pointmaps"]
            require(points.shape == (n, 3, h, w), "Expected camera-space pointmaps")
            depth = points[:, 2].copy()
            del points
        require((pre / "scene.npz").is_file(), "4DAnything export requires VGGT-Omega world cameras")
        with np.load(pre / "scene.npz", allow_pickle=False) as scene, np.load(
            pre / "cameras.npz", allow_pickle=False
        ) as camera:
            world = scene["cam_c2w"]
            require(
                world.shape == poses.shape and np.allclose(world, camera["cam_c2w"]),
                "4DAnything scene and camera poses disagree",
            )
    else:
        with np.load(pre / "depth.npz", allow_pickle=False) as f:
            depth = f["depth"]
    native = [h, w] if full or not stats else stats.get("depth_hw")
    require(
        depth.ndim == 3
        and len(depth) == n
        and list(depth.shape[1:]) == native
        and min(depth.shape[1:]) >= 2
        and max(depth.shape[1:]) <= 4096,
        "Mismatched depth raster or frame count",
    )
    ref = n // 2
    W, H, K, gate = mm_lens.gate(w, h, lenses, ref, 0)
    require(W * H * n <= 96_000_000, "Overscan exceeds the short-clip budget")
    scale = "measured_baseline" if "baseline_m" in req else "relative"
    (root / "depth").mkdir()
    frames, depths, masks, actor = [], [], [], []
    expected = [f"{i:04d}.png" for i in range(n)]
    for directory in ["frames", "masks"] if full else ["frames"]:
        require(
            sorted(p.name for p in (pre / directory).glob("*.png")) == expected,
            f"Missing or misnumbered {directory}",
        )
    for i, name in enumerate(expected):
        emit(f"Registering camera, depth and coverage {i + 1}/{n}")
        bgr = cv2.imread(str(pre / "frames" / name))
        require(bgr is not None and bgr.shape[:2] == (h, w), "Bad cached frame")
        xy, valid = mm_lens.maps(lenses[i], w, h, W, H, K, root, f".{i:04d}")
        frames.append(cv2.remap(bgr[:, :, ::-1], xy, None, cv2.INTER_LINEAR))
        z = cv2.resize(depth[i].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
        z = cv2.remap(z, xy, None, cv2.INTER_NEAREST) * factor
        z[~valid | ~np.isfinite(z) | (z <= 0) | (z >= 1e6)] = 0
        write_depth(root / "depth" / f"depth.{i:04d}.exr", z, scale)
        depths.append(z)
        excluded = ~valid
        if full:
            mask = cv2.imread(str(pre / "masks" / name), cv2.IMREAD_GRAYSCALE)
            require(mask is not None and mask.shape == (h, w), "Bad object mask")
            a = (cv2.remap(mask, xy, None, cv2.INTER_NEAREST) > 127) & valid
            actor.append(a.astype(np.float32))
            excluded |= cv2.dilate(a.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        masks.append(excluded)
        if i == ref:
            support = valid
    scene = mm_scene.reconstruct(
        root,
        frames,
        masks,
        depths,
        K,
        poses,
        np.empty((0, 3)),
        actors={"subject": actor} if full else {},
        first=0,
        step=req.get("mesh_step", 4),
        reference=ref,
        clean=full,
        emit=emit,
        valid=support,
        animated_gate=True,
    )
    if full:
        proxy = subject_proxies(scene, root, actor, frames, depths, K, poses, emit)
    exports = mm_export.export(
        root,
        poses,
        K,
        W,
        H,
        0,
        fps,
        scene["meshes"],
        formats=["materialx", "houdini"],
        blender=None,
        sensor_width=36 * W / gate["nominal"][0],
        emit=emit,
    )
    exports["files"]["depth"] = "depth/depth.####.exr"
    if full:
        emit("Writing animated Gaussian subject")
        scene["qc"]["splats"] = splats(cache / "recon", root, poses, factor, fps, proxy)
        exports["files"].update(splats="subject.usdc", projection="projection.usda")
    solution = {
        "poses": poses.tolist(),
        "K": K.tolist(),
        "width": W,
        "height": H,
        "first": 0,
        "last": n - 1,
        "fps": fps,
        "scale": scale,
        "coordinates": "OpenCV world-from-camera. X right, Y down, Z forward. Integer pixel centers.",
    }
    save(root / "solution.json", solution)
    save(
        root / "lens.json",
        {
            "width": w,
            "height": h,
            "optics": "anamorphic",
            "keys": [dict(frame=i, **l.p) for i, l in enumerate(lenses)],
        },
    )
    return {
        "research_only": True,
        "frames": n,
        "fps": fps,
        "scale": scale,
        "scale_factor": factor,
        "gate": gate,
        "K": K.tolist(),
        "source_K": intr.tolist(),
        "animated_lens": True,
        "inference": stats,
        "scene": scene["qc"],
        "exports": exports,
    }


def run(req, emit):
    from mm_infer import build

    start = time.monotonic()
    out = Path(req["output"]).absolute()
    require(not out.exists() and not out.is_symlink(), "Choose a new scene destination")
    require(req.get("mesh_step", 4) > 0, "Set a positive mesh step")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".video-scene-") as work:
        root = Path(work) / "delivery"
        root.mkdir()
        if req["backend"] == "cache":
            require(
                not set(req) & {"model", "frames", "prompt", "masks"},
                "Cache already contains a solved shot",
            )
            cache = Path(req["source"]).resolve(strict=True)
        else:
            require("fps" not in req, "Movie timing comes from the source")
            cache = root / "cache"
            cache.mkdir()
            build(
                req["source"],
                cache,
                req["backend"],
                req.get("model"),
                req.get("frames"),
                req.get("prompt"),
                req.get("masks"),
            )
        report = reconstruct(cache, root, req, emit)
        report["elapsed_seconds"] = round(time.monotonic() - start, 3)
        save(root / "report.json", report)
        require(not out.exists() and not out.is_symlink(), "Scene destination already exists")
        root.rename(out)
    return dict(
        output=str(out),
        report=str(out / "report.json"),
        **{k: report[k] for k in ("research_only", "frames", "scale", "exports", "elapsed_seconds")},
    )
