"""One local, reusable monocular depth predictor per worker.

Model paths are supplied by the operator at startup. No Hub names, AutoModel
classes, remote implementation code or downloads. RGB is already display ready.
"""

from contextlib import redirect_stdout
from dataclasses import replace
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import sys

_PACKAGES = {
    "depth-pro": ("torch", "torchvision", "depth_pro"),
    "depth-pro-hf": ("torch", "torchvision", "transformers", "safetensors", "PIL"),
    "da3-metric": ("torch", "depth_anything_3", "safetensors"),
}


def _positive(value, field):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a positive finite number")
    return float(value)


def validate(model, path, device="auto", focal_px=None):
    """Check the local checkpoint layout and dependencies without loading weights."""
    if model not in _PACKAGES:
        raise ValueError(f"Unknown depth model {model!r}")
    if device not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError("Depth device must be auto, cpu, cuda or mps")
    if focal_px is not None:
        _positive(focal_px, "focal_px")
    elif model == "da3-metric":
        raise ValueError("da3-metric requires focal_px at source resolution to produce metres")
    if not path:
        raise ValueError(f"Configure a local {model} checkpoint")
    path = Path(path).expanduser()
    if model == "depth-pro":
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError("depth-pro requires the local Apple depth_pro.pt file")
    else:
        files = ["config.json", "model.safetensors"]
        if model == "depth-pro-hf":
            files.append("preprocessor_config.json")
        for file in files:
            if not (path / file).is_file() or not (path / file).stat().st_size:
                raise ValueError(f"{model} requires a local snapshot directory containing {file}")
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("Invalid depth model config.json")
        if model == "depth-pro-hf":
            if config.get("model_type") != "depth_pro":
                raise ValueError("Expected apple/DepthPro-hf config.json")
            if focal_px is None and not config.get("use_fov_model"):
                raise ValueError("This Depth Pro model lacks a field of view head. Supply focal_px")
        elif config.get("model_name") != "da3metric-large":
            raise ValueError("Expected DA3METRIC-LARGE. Other DA3 models use different units")
    missing = [pkg for pkg in _PACKAGES[model] if find_spec(pkg) is None]
    if missing:
        raise ValueError(f"Missing {model} Python modules: {', '.join(missing)}")


def _choose_device(torch, requested):
    if requested == "cpu":
        return "cpu"
    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}
    if requested == "auto":
        return next((d for d, ok in available.items() if ok), "cpu")
    if not available[requested]:
        raise ValueError(f"Depth device {requested} unavailable in this PyTorch installation")
    return requested


def _apple(path, device):
    import torch
    from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT, create_model_and_transforms

    # Bypass Apple's default relative checkpoint path and deserialize a state
    # dict only, including with torch versions predating weights_only by default.
    config = replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=None)
    model, transform = create_model_and_transforms(config=config, device=torch.device(device))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.eval()

    def predict(rgb, focal):
        # The reference code calls squeeze() on the supplied focal length.
        f_px = None if focal is None else torch.tensor(float(focal), device=device)
        output = model.infer(transform(rgb), f_px=f_px)
        z = output["depth"].detach().float().cpu().numpy()
        if 1 in rgb.shape[:2]:
            z = z.reshape(rgb.shape[:2])
        return z, float(output["focallength_px"].item()), {}

    return predict


def _transformers(path, device):
    import torch
    from PIL import Image
    from transformers import DepthProForDepthEstimation, DepthProImageProcessor

    processor = DepthProImageProcessor.from_pretrained(str(path), local_files_only=True)
    model = (
        DepthProForDepthEstimation.from_pretrained(
            str(path), local_files_only=True, use_safetensors=True
        )
        .to(device)
        .eval()
    )

    def predict(rgb, focal):
        h, w = rgb.shape[:2]
        inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
        output = model(pixel_values=inputs["pixel_values"].to(device), return_dict=True)
        if focal is None:
            fov = output.field_of_view
            if fov is None or not 0 < (degrees := float(fov.item())) < 180:
                raise ValueError("Invalid estimated field of view. Supply focal_px")
            focal = w / (2 * math.tan(math.radians(degrees) / 2))
        # Transformers returns canonical inverse depth. As in Apple's infer(),
        # apply intrinsics and resize in inverse space *before* reciprocation.
        inverse = output.predicted_depth.float() * (w / focal)
        inverse = torch.nn.functional.interpolate(
            inverse[:, None], size=(h, w), mode="bilinear", align_corners=False
        )
        meters = inverse[0, 0].clamp_(1e-4, 1e4).reciprocal_()
        return meters.detach().cpu().numpy(), focal, {}

    return predict


def _da3(path, device):
    import numpy as np
    import torch
    from depth_anything_3.api import DepthAnything3
    from safetensors.torch import load_model

    # Instantiate the installed metric preset. Do not interpret object paths in
    # a snapshot config or use the Hub mixin's remote checkpoint fallback.
    model = DepthAnything3(model_name="da3metric-large")
    load_model(model, str(path / "model.safetensors"), strict=True)
    model.to(device).eval()

    def predict(rgb, focal):
        h, w = rgb.shape[:2]
        result = model.inference(image=[rgb], process_res=504, process_res_method="upper_bound_resize")
        depth = np.asarray(result.depth, dtype=np.float32)
        if depth.ndim != 3 or depth.shape[0] != 1 or min(depth.shape) < 1:
            raise ValueError("Expected one DA3 depth prediction")
        if not np.isfinite(depth).all() or depth.min() <= 0:
            raise ValueError("Invalid DA3 metric depth")
        if getattr(result, "is_metric", 0):
            raise ValueError(
                "DA3 prediction is already scaled. Expected DA3METRIC-LARGE canonical depth"
            )
        # DA3 rounds both dimensions to the encoder patch grid. Its documented
        # focal * depth / 300 uses the mean of fx and fy in that resized grid.
        _, ph, pw = depth.shape
        scaled_focal = focal * (pw / w + ph / h) * 0.5
        z = torch.nn.functional.interpolate(
            torch.from_numpy(depth[:, None]), size=(h, w), mode="bilinear", align_corners=False
        )[0, 0]
        return (
            z.numpy() * (scaled_focal / 300.0),
            focal,
            {"prediction_size": [pw, ph], "prediction_focal_px": scaled_focal},
        )

    return predict


class _Predictor:
    def __init__(self, model, path, device, focal_px):
        import torch

        self.model = model
        self.device = _choose_device(torch, device)
        self.focal_px = float(focal_px) if focal_px is not None else None
        factory = {"depth-pro": _apple, "depth-pro-hf": _transformers, "da3-metric": _da3}
        self._predict = factory[model](path, self.device)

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
            z, focal, extra = self._predict(np.ascontiguousarray(rgb), self.focal_px)
        z = np.ascontiguousarray(z, dtype=np.float32)
        if z.shape != rgb.shape[:2] or not np.isfinite(z).all() or z.min() <= 0:
            raise ValueError("Depth must be positive finite metres at the source resolution")
        return z, dict(
            model=self.model,
            units="m",
            device=self.device,
            focal_px=_positive(focal, "predicted focal_px"),
            focal_source="estimated" if self.focal_px is None else "supplied",
            **extra,
        )


def create(model, path, device="auto", focal_px=None):
    """Load once in an isolated depth worker. Keep the JSON protocol on stdout."""
    validate(model, path, device, focal_px)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TRANSFORMERS_OFFLINE="1",
    )
    with redirect_stdout(sys.stderr):
        return _Predictor(model, Path(path).expanduser().resolve(strict=True), device, focal_px)
