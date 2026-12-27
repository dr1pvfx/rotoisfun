"""Short SDR clips only. Standalone GPU cache builder and operator-only CLI backend."""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np


def decode(source, dest, limit):
    source = Path(source).resolve(strict=True)
    if not source.is_file() or source.suffix.lower() not in {
        ".mov",
        ".mp4",
        ".mkv",
        ".m4v",
        ".avi",
        ".webm",
    }:
        raise ValueError("Provide a local movie file")
    cap = cv2.VideoCapture(str(source))
    dest.mkdir()
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not math.isfinite(fps) or not 0 < fps <= 1000:
            raise ValueError("Provide a constant-rate SDR movie with valid timing")
        if limit is not None and not 2 <= limit <= 64:
            raise ValueError("Select 2 to 64 frames")
        count = 0
        while count < (limit or 65):
            ok, frame = cap.read()
            if not ok:
                break
            if count == 64:
                raise ValueError("Split longer shots or explicitly set --frames for a short pilot")
            if count == 0:
                h, w = frame.shape[:2]
                if not 0.5 <= h / w <= 2:
                    raise ValueError("Use a gate with aspect between 1:2 and 2:1")
                scale = min(1, 854 / max(h, w))
                size = tuple(round(v * scale / 2) * 2 for v in (w, h))
            if frame.shape[:2] != (h, w):
                raise ValueError("Movie dimensions changed")
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(dest / f"{count:04d}.png"), frame):
                raise OSError("Could not save frame")
            count += 1
        if count < 2 or (limit and count != limit) or (not limit and expected > 0 and count != expected):
            raise ValueError(f"Incomplete clip, decoded {count} frames")
        return count, fps, size
    finally:
        cap.release()


def vggt(root, weights, count, size):
    import torch
    from safetensors.torch import load_file
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    if not torch.cuda.is_available():
        raise ValueError("VGGT requires a CUDA worker")
    w, h = size
    # Keep the whole gate. Reverse this resize on K and Z before export.
    W, H = 518, max(14, 14 * round(h * 518 / w / 14))
    inputs = []
    for i in range(count):
        bgr = cv2.imread(str(root / "frames" / f"{i:04d}.png"))
        inputs.append(cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1])
    images = torch.from_numpy(np.stack(inputs)).permute(0, 3, 1, 2).cuda().float() / 255
    model = VGGT()
    model.load_state_dict(load_file(str(weights)), strict=True)
    model.point_head = model.track_head = None
    model.eval().cuda()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        values = model(images)
        extr, intr = pose_encoding_to_extri_intri(values["pose_enc"], (H, W))
    E = np.tile(np.eye(4), (count, 1, 1))
    E[:, :3] = extr[0].float().cpu().numpy()
    K = intr[0].float().cpu().numpy().astype(float)
    scale = np.array([w / W, h / H])
    K[:, :2, :] *= scale[None, :, None]
    K[:, :2, 2] += (scale - 1) / 2
    np.savez(root / "cameras.npz", cam_c2w=np.linalg.inv(E), intrinsics=K, image_size=size)
    depth = values["depth"][0, ..., 0].float().cpu().numpy()
    conf = values["depth_conf"][0].float().cpu().numpy()
    np.savez_compressed(root / "depth.npz", depth=depth, confidence=conf)
    return {
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "precision": str(dtype),
        "depth_hw": [H, W],
    }


def build(source, root, backend, model, frames=None, prompt=None, masks=None):
    """Run in the operator’s prepared research environment."""
    if backend not in ("vggt", "vggt-omega", "4danything") or not model:
        raise ValueError("Select a local VGGT safetensors file or a trusted 4DAnything checkout")
    if (prompt or masks) and backend != "4danything":
        raise ValueError("Only 4danything takes --prompt or --masks")
    if prompt and masks:
        raise ValueError("Choose either --prompt or --masks")
    model = Path(model).resolve(strict=True)
    if backend != "vggt":
        import importlib.util

        spec = importlib.util.find_spec("anything4d")
        if not spec or Path(spec.origin).resolve().parent != model / "anything4d":
            raise ValueError("Install the selected 4DAnything checkout in editable mode")
    if backend == "vggt" and not model.is_file():
        raise ValueError("Expected a VGGT-1B safetensors file")
    start = time.monotonic()
    pre = root / "precompute"
    pre.mkdir()
    movie = pre / "frames" if backend != "4danything" else root / "input"
    n, fps, size = decode(source, movie, frames)
    if backend == "vggt-omega":
        # Run the same scene estimator as the paper, without selecting a hero.
        # This isolates the camera stage for the motion-capture comparison.
        os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from anything4d.preprocessing.pointmaps import vggt_omega_pointmaps
        from PIL import Image

        images = [Image.open(movie / f"{i:04d}.png").convert("RGB") for i in range(n)]
        _, _, scene = vggt_omega_pointmaps(images)
        K = scene["intrinsics"].astype(float)
        K[:, :2, :] *= np.asarray(size)[None, :, None]
        np.savez(pre / "cameras.npz", cam_c2w=scene["cam_c2w"], intrinsics=K, image_size=size)
        np.savez_compressed(pre / "depth.npz", depth=scene["depth"], confidence=scene["conf"])
        stats = {
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
            "depth_hw": list(scene["depth"].shape[1:]),
        }
    elif backend == "vggt":
        stats = vggt(pre, model, n, size)
    else:
        if not (model / "checkpoints/sam3d_objscale/pipeline.yaml").is_file():
            raise ValueError("Missing gated SAM 3D Objects workspace. See guide matchmove")
        args = ["--input", str(movie), "--long-side", "0"]
        if masks:
            directory = Path(masks).resolve(strict=True)
            selected = sorted(
                p
                for p in directory.iterdir()
                if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp")
            )
            if len(selected) != n:
                raise ValueError("Use one ordered mask per selected frame")
            args.extend(["--masks", str(directory)])
        elif prompt:
            args.extend(["--prompt", prompt])
        env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        decoder = str(Path(__file__).resolve().with_name("mm_decode_4d.py"))
        for command, extra in [("inference/precompute.py", args), (decoder, ["--seed", "42"])]:
            subprocess.run(
                [sys.executable, "-I", "-B", command, "--out", str(root), *extra],
                cwd=model,
                env=env,
                check=True,
                stdout=sys.stderr,
            )
        stats = {"seed": 42, "embedding_batch": 1, "offload_completed_stages": True}
    stats.update(
        backend=backend, frames=n, fps=fps, size=size, seconds=round(time.monotonic() - start, 3)
    )
    (root / "video_scene.json").write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=["4danything", "vggt", "vggt-omega"], required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--prompt")
    parser.add_argument("--masks", type=Path)
    opt = parser.parse_args()
    output = opt.output.absolute()
    if output.exists() or output.is_symlink():
        parser.error("Use a fresh destination")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "cache"
        folder.mkdir()
        result = build(opt.source, folder, opt.backend, opt.model, opt.frames, opt.prompt, opt.masks)
        if output.exists() or output.is_symlink():
            parser.error("Output already exists")
        folder.rename(output)
        print(json.dumps(result))
