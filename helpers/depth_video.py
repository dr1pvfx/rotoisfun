"""Bounded local inference for the official Metric Video Depth Anything Small model.

The optional upstream package supplies the network, transforms and video constants.
Reference schedule: https://github.com/DepthAnything/Video-Depth-Anything
"""

from contextlib import nullcontext, redirect_stdout
from dataclasses import dataclass, field
import hashlib
from importlib.util import find_spec
from pathlib import Path
import sys

import numpy as np


def validate(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"vda-small requires local {path.name}")
    required = ("torch", "torchvision", "cv2", "video_depth_anything", "einops", "easydict", "tqdm")
    missing = [key for key in required if find_spec(key) is None]
    if missing:
        raise ValueError(f"Missing vda-small modules: {', '.join(missing)}. See guide depth")


@dataclass
class _Shot:
    size: int
    encoder_batch: int = 32
    precision: str = "fp32"
    shape: tuple | None = None
    transform: object = None
    inputs: list = field(default_factory=list)
    held: object = None
    received: int = 0
    delivered: int = 0
    windows: int = 0
    closed: bool = False


class MetricVideo:
    """One reusable set of local weights. Each cut starts a separate small buffer."""

    def __init__(self, plan):
        import torch
        from depth_models import _choose_device

        with redirect_stdout(sys.stderr):
            from video_depth_anything import video_depth as vda

        if (vda.INFER_LEN, vda.OVERLAP, vda.INTERP_LEN) != (32, 10, 8):
            raise ValueError("Unsupported Video Depth Anything window schedule")
        self.vda = vda
        self.torch = torch
        self.device = _choose_device(torch, plan.device)
        self.model = vda.VideoDepthAnything(
            encoder="vits", features=64, out_channels=[48, 96, 192, 384], metric=True
        )
        # A relative checkpoint can have identical layer shapes.
        with Path(plan.path).open("rb") as file:
            digest = hashlib.sha256()
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
            if digest.hexdigest() != "3c28432b4e1f0d7bb31cad5151b6313b49457db5aa58d82e85bfb0f8b1311b33":
                raise ValueError("Expected the official Metric Video Depth Anything Small checkpoint")
            file.seek(0)
            weights = torch.load(file, map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights, strict=True)
        self.model.to(self.device).eval()

    def stream(self, plan):
        if (plan.window, plan.overlap) != (32, 10):
            raise ValueError("Metric Video Depth Anything requires window=32 and overlap=10")
        size = getattr(plan, "size", 322)
        if type(size) is not int or size < 14:
            raise ValueError("Invalid input size for Metric Video Depth Anything")
        batch = getattr(plan, "encoder_batch", 32)
        precision = getattr(plan, "precision", "fp32")
        if precision != "fp32":
            if self.device != "cuda" or precision not in ("fp16", "bf16"):
                raise ValueError("VDA mixed precision requires CUDA")
            if precision == "bf16" and not self.torch.cuda.is_bf16_supported():
                raise ValueError("This device does not support bfloat16")
        return _Shot(size, batch, precision)

    @staticmethod
    def _transform(size, shape):
        import cv2
        from torchvision.transforms import Compose
        from video_depth_anything.util.transform import NormalizeImage, PrepareForNet, Resize

        aspect = max(shape) / min(shape)
        if aspect > 1.78:
            size = max(14, 14 * round(int(size * 1.777 / aspect) / 14))
        return Compose(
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

    def _forward(self, batch, count):
        """Split only independent DINO images. Preserve the full temporal head."""
        if count == self.vda.INFER_LEN:
            return self.model(batch)
        model, torch = self.model, self.torch
        layers = model.intermediate_layer_idx[model.encoder]
        pieces = [
            model.pretrained.get_intermediate_layers(images, layers, return_class_token=True)
            for images in batch[0].split(count)
        ]
        features = [
            tuple(torch.cat(tensors, dim=0) for tensors in zip(*layer)) for layer in zip(*pieces)
        ]
        del pieces
        h, w = batch.shape[-2:]
        z = model.head(features, h // 14, w // 14, self.vda.INFER_LEN)[0]
        z = torch.nn.functional.interpolate(z, size=(h, w), mode="bilinear", align_corners=True)
        return z.relu().squeeze(1).unsqueeze(0)

    def _window(self, state):
        """One network pass. Keep ten transformed keyframes and eight low-resolution depths."""
        net = self.vda
        torch = self.torch
        frames = state.inputs
        frames.extend([frames[-1]] * (net.INFER_LEN - len(frames)))
        state.inputs = [frames[i] for i in net.KEYFRAMES]
        with torch.inference_mode():
            batch = torch.stack(frames, dim=0).unsqueeze(0).to(self.device)
            amp = nullcontext()
            if state.precision != "fp32":
                dtype = torch.bfloat16 if state.precision == "bf16" else torch.float16
                amp = torch.autocast(device_type="cuda", dtype=dtype)
            with amp:
                output = self._forward(batch, state.encoder_batch)
            if output.shape != (1, net.INFER_LEN, *batch.shape[-2:]):
                raise ValueError("Unexpected video depth prediction geometry")
            # Move only the network grid to host memory. Resize one map at a time
            # so UHD delivery never materializes 32 full-resolution Z planes.
            grid = output[0].float().cpu()
        del batch, output, frames
        state.windows += 1
        previous = state.held
        state.held = grid[-net.INTERP_LEN :].clone()

        def restore(z):
            return torch.nn.functional.interpolate(
                z[None, None], size=state.shape, mode="bilinear", align_corners=True
            )[0, 0].numpy()

        # The two leading anchors after the first window only provide context.
        # The eight actual overlap frames cross-fade in *metric* space, including
        # both endpoints. No per-window scale or offset fit is applied.
        anchors = net.OVERLAP - net.INTERP_LEN
        start = 0 if previous is None else anchors
        for index in range(start, net.INFER_LEN - net.INTERP_LEN):
            if state.delivered == state.received:
                break
            z = restore(grid[index])
            if previous is not None and index < net.OVERLAP:
                slot = index - anchors
                alpha = slot / (net.INTERP_LEN - 1)
                z = restore(previous[slot]) * (1 - alpha) + z * alpha
            if not np.isfinite(z).all() or z.min() <= 0:
                raise ValueError("Invalid metric video depth")
            state.delivered += 1
            yield z

    def predictions(self, plan, stream, rgb=None):
        """Emit final frames only. Flush with None to finish a partial or overlapping tail."""
        if stream.closed:
            raise ValueError("Depth stream closed. Create a new stream for the next shot")
        if rgb is not None:
            if (
                not isinstance(rgb, np.ndarray)
                or rgb.dtype != np.uint8
                or rgb.ndim != 3
                or rgb.shape[2] != 3
                or not rgb.size
            ):
                raise ValueError("Expected uint8 RGB input")
            if stream.shape is None:
                stream.shape = rgb.shape[:2]
                stream.transform = self._transform(stream.size, stream.shape)
            if stream.shape != rgb.shape[:2]:
                raise ValueError("Frame dimensions changed during depth inference")
            pixels = stream.transform({"image": rgb.astype(np.float32) / 255})["image"]
            stream.inputs.append(self.torch.from_numpy(pixels))
            stream.received += 1
            if len(stream.inputs) < plan.window:
                return
        else:
            stream.closed = True

        # Upstream starts a window at every stride strictly before end-of-shot,
        # even if that window consists entirely of overlap and repeated padding.
        stride = plan.window - plan.overlap
        while stream.windows * stride < stream.received:
            for z in self._window(stream):
                h, w = stream.held.shape[-2:]
                yield z, dict(model=plan.name, units="m", device=self.device, prediction_size=[w, h])
            if rgb is not None:
                return
        if stream.delivered != stream.received:
            raise ValueError("Incomplete Metric Video Depth Anything stream")
        stream.inputs.clear()
        stream.held = None
