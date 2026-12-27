"""Local MetricAnything Student DepthMap at 616a5e6762f5fc40d1a4ef990fee04c800532f59."""

from contextlib import redirect_stdout
import hashlib
from importlib.util import find_spec
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

_SHA256 = "4553a58de46664c26616829183cfb38db09e986d706c4c43e06f6a37e2bebddc"


def validate(path):
    """Check trusted local installation without constructing the network."""
    path = Path(path).expanduser() if path else None
    if path is None or not path.is_file() or path.stat().st_size != 1_756_159_065:
        raise ValueError("metric-anything requires the official local student_depthmap.pt")
    missing = [k for k in ("torch", "torchvision", "numpy") if find_spec(k) is None]
    if missing:
        raise ValueError(f"Missing metric-anything Python modules: {', '.join(missing)}")
    module = find_spec("depth_model")
    if module and module.origin:
        network = Path(module.origin).resolve().parent / "network"
        vit = find_spec("network.vit_factory") if find_spec("network") else None
        dino = find_spec("dinov3")
        if (
            vit
            and vit.origin
            and Path(vit.origin).resolve() == network / "vit_factory.py"
            and dino
            and dino.origin
            and Path(dino.origin).resolve() == network / "dinov3/__init__.py"
            and (network / "dinov3/hub/backbones.py").is_file()
        ):
            return
    raise ValueError("Add models/student_depthmap and its network directory to the Python path")


def _local_backbone(repo, name, *, source, pretrained, weights, map_location):
    if (repo, name, source, pretrained, weights) != (
        "network",
        "dinov3_vith16plus",
        "local",
        False,
        None,
    ):
        raise ValueError("Unsupported MetricAnything backbone")
    from dinov3.hub.backbones import dinov3_vith16plus

    return dinov3_vith16plus(pretrained=False, weights=None)


def _load(torch, path):
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != _SHA256:
            raise ValueError("MetricAnything student_depthmap.pt SHA256 mismatch")
    from depth_model import create_model
    from network import vit_factory

    # Resolve only the expected local backbone. Upstream's relative Hub path
    # would otherwise execute network/hubconf.py from the job working directory.
    local = SimpleNamespace(hub=SimpleNamespace(load=_local_backbone), device=torch.device)
    with patch.object(vit_factory, "torch", local), torch.device("meta"):
        model = create_model(device="meta")
    weights = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(weights.get("state_dict", weights), strict=True, assign=True)
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("Uninitialized MetricAnything parameters or buffers")
    return model.eval()


def _batch_patches(torch, encoder):
    """Bound attention memory and reassemble all four intermediate feature hooks."""
    net = encoder.patch_encoder
    original = net.forward
    hooks = [f"backbone_highres_hook{i}" for i in range(4)]

    def forward(x):
        outputs = []
        features = {key: [] for key in hooks}
        for batch in x.split(5):
            outputs.append(original(batch))
            for key, values in features.items():
                value = getattr(encoder, key)
                values.append(value[0] if isinstance(value, list) else value)
        for key, values in features.items():
            setattr(encoder, key, torch.cat(values))
        return torch.cat(outputs)

    net.forward = forward


class _Predictor:
    def __init__(self, path, device, focal):
        import torch
        from torchvision.transforms import v2
        from depth_models import _choose_device

        self.device = _choose_device(torch, device)
        self.focal = focal
        bf16 = self.device == "mps" or (self.device == "cuda" and torch.cuda.is_bf16_supported())
        self.dtype = torch.bfloat16 if bf16 else torch.float32
        self.net = _load(torch, path).to(device=self.device, dtype=self.dtype)
        _batch_patches(torch, self.net.encoder)
        self.transform = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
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
            image = self.transform(np.ascontiguousarray(rgb)).unsqueeze(0)
            depth = self.net.infer(image.to(self.device, self.dtype), f_px=self.focal)["depth"]
            z = depth.float().cpu().contiguous().numpy()
        if 1 in rgb.shape[:2]:
            z = z.reshape(rgb.shape[:2])
        if z.shape != rgb.shape[:2] or not np.isfinite(z).all() or z.min() <= 0:
            raise ValueError("Depth must be positive finite metres at the source resolution")
        return z, dict(
            model="metric-anything",
            device=self.device,
            units="m",
            focal_px=self.focal,
            focal_source="supplied",
        )


def create(path, device, focal_px):
    from depth_models import _positive

    if device not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError("Depth device must be auto, cpu, cuda or mps")
    focal = _positive(focal_px, "focal_px")
    validate(path)
    with redirect_stdout(sys.stderr):
        return _Predictor(Path(path).expanduser(), device, focal)
