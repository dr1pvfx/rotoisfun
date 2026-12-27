"""Local Depth Anything V2 Small, using the upstream metric_depth Python package."""

from contextlib import redirect_stdout
import hashlib
from importlib.util import find_spec
from inspect import signature
from pathlib import Path
import sys

# Relative, indoor and outdoor weights share layer shapes. Strict state-dict
# loading alone cannot distinguish them. These are the official HF file hashes.
_PRESETS = {
    "v2-indoor": ("hypersim", 20, "b782898d8a3e8be1f639de33837ed85e9b4b73e40f8f5e5cd99067588d722545"),
    "v2-outdoor": ("vkitti", 80, "9203e538d35255c90dda4b7fedb47ff33fe725497bcca3b1e53b3a65ee63f0cb"),
}


def validate(name, path):
    """Preflight the local file and installed API without loading any weights."""
    if name not in _PRESETS:
        raise ValueError(f"Unknown V2 metric depth model {name!r}")
    path = Path(path).expanduser() if path else None
    dataset = _PRESETS[name][0]
    if path is None or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"{name} requires local depth_anything_v2_metric_{dataset}_vits.pth")
    modules = ("torch", "torchvision", "cv2", "numpy", "depth_anything_v2")
    missing = [mod for mod in modules if find_spec(mod) is None]
    if missing:
        raise ValueError(
            f"Missing {name} Python modules: {', '.join(missing)}. "
            "Add Depth-Anything-V2/metric_depth to the Python path"
        )
    with redirect_stdout(sys.stderr):
        from depth_anything_v2.dpt import DepthAnythingV2

    if "max_depth" not in signature(DepthAnythingV2).parameters:
        raise ValueError(
            "Found relative Depth Anything V2. Put Depth-Anything-V2/metric_depth "
            "before the repository root on the Python path"
        )


def _weights(torch, name, path):
    dataset, _, expected = _PRESETS[name]
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(
                f"{name} expects the official metric {dataset} Small checkpoint (SHA256 mismatch)"
            )
        file.seek(0)
        return torch.load(file, map_location="cpu", weights_only=True)


class _Predictor:
    def __init__(self, name, path, device, size):
        import cv2
        import torch
        from torchvision.transforms import Compose
        from depth_anything_v2.dpt import DepthAnythingV2
        from depth_anything_v2.util.transform import NormalizeImage, PrepareForNet, Resize
        from depth_models import _choose_device

        self.model = name
        self.device = _choose_device(torch, device)
        weights = _weights(torch, name, path)
        self.net = DepthAnythingV2(
            encoder="vits",
            features=64,
            out_channels=[48, 96, 192, 384],
            max_depth=_PRESETS[name][1],
        )
        self.net.load_state_dict(weights, strict=True)
        self.net.to(self.device).eval()
        # Upstream infer_image silently moves the tensor to the first available
        # accelerator. Keep its RGB transform and explicitly place both tensors.
        self.transform = Compose(
            [
                Resize(
                    width=size,
                    height=size,
                    resize_target=False,
                    keep_aspect_ratio=True,
                    ensure_multiple_of=14,
                    resize_method="lower_bound",
                    image_interpolation_method=cv2.INTER_CUBIC,
                ),
                NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                PrepareForNet(),
            ]
        )

    def predict(self, rgb):
        import numpy as np
        import torch

        if (
            not isinstance(rgb, np.ndarray)
            or rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or not rgb.size
        ):
            raise ValueError("Expected a nonempty uint8 HxWx3 RGB image")
        with torch.inference_mode(), redirect_stdout(sys.stderr):
            image = self.transform({"image": rgb / 255.0})["image"]
            batch = torch.from_numpy(image).unsqueeze(0).to(self.device)
            depth = self.net(batch)
            if depth.shape != (1, *batch.shape[-2:]):
                raise ValueError("Unexpected V2 metric depth prediction geometry")
            z = (
                torch.nn.functional.interpolate(
                    depth[:, None], size=rgb.shape[:2], mode="bilinear", align_corners=True
                )[0, 0]
                .float()
                .cpu()
                .contiguous()
                .numpy()
            )
        if not np.isfinite(z).all() or z.min() <= 0:
            raise ValueError("Depth must be positive finite metres at the source resolution")
        return z, dict(
            model=self.model, device=self.device, units="m", prediction_size=list(batch.shape[-2:][::-1])
        )


def create(name, path, device="auto", size=518):
    """Load one local V2 Small network for reuse across the job."""
    if device not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError("Depth device must be auto, cpu, cuda or mps")
    validate(name, path)
    with redirect_stdout(sys.stderr):
        return _Predictor(name, Path(path).expanduser(), device, size)
