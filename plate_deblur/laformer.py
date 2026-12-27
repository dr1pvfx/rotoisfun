"""Inference for the official LAformer GoPro and DPDD single-image models."""

import hashlib
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

from .assets import ARCH, SOURCES


def load(architecture: Path, weights: Path, device: str) -> Callable[[np.ndarray], np.ndarray]:
    """Load a verified upstream architecture and a single-image checkpoint."""
    source = architecture.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCES[ARCH][1]:
        raise ValueError(f"LAformer architecture SHA-256 mismatch: {architecture}")

    # The official GoPro and DPDD configs use LAformerv2, whose forward path
    # doesn't use AvgPool2d from the optional BasicSR local model variants.
    # Load the verified file without that dependency or importing BasicSR.
    source = source.replace(b"from basicsr.models.archs.local_arch import AvgPool2d\n", b"\n")
    module = ModuleType("_plate_deblur_laformer")
    exec(compile(source, str(architecture), "exec"), module.__dict__)  # noqa: S102 - verified pin above
    model = module.LAformerv2(
        inp_channels=3,
        out_channels=3,
        dim=48,
        num_blocks=[3, 4, 5, 6],
        num_refinement_blocks=4,
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=5.0,
        bias=False,
        LayerNorm_type="WithBias",
        dual_pixel_task=False,
    )
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["params"], strict=True)
    model.to(device).eval()

    @torch.inference_mode()
    def restore(image: np.ndarray) -> np.ndarray:
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
            raise ValueError("LAformer expects a nonempty HWC RGB image")
        if image.dtype != np.float32 or not np.isfinite(image).all():
            raise ValueError("LAformer expects finite float32 pixels")
        if image.min() < 0 or image.max() > 1:
            raise ValueError("LAformer expects RGB pixels in [0, 1]")

        height, width = image.shape[:2]
        # NumPy reflection also handles images too small for PyTorch's pad.
        padded = np.pad(image, ((0, -height % 8), (0, -width % 8), (0, 0)), mode="reflect")
        tensor = torch.from_numpy(padded).permute(2, 0, 1).unsqueeze(0).to(device)
        restored = model(tensor)[0, :, :height, :width].permute(1, 2, 0).cpu().numpy()
        if not np.isfinite(restored).all():
            raise RuntimeError("LAformer returned non-finite pixels")
        return np.ascontiguousarray(np.clip(restored, 0, 1))

    return restore
