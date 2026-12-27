"""One-step RealVDeblur with explicit spatial padding and frame-stable noise."""

import importlib
import sys
import tempfile
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

from .assets import MODES, VIDEO, verify


def _modules(root):
    # Load only the pinned sources. Keep the weights directory, including any
    # __init__.py, bytecode and unrelated Python modules, off the import path.
    with tempfile.TemporaryDirectory() as tmp:
        package = ModuleType("_roto_realvdeblur")
        package.__path__ = [tmp]
        for name in MODES["video"]:
            if name.endswith(".py"):
                source = Path(tmp) / name
                source.write_bytes((root / name).read_bytes())
                verify(source, name)
        prefix = package.__name__
        sys.modules[prefix] = package
        try:
            pipeline = importlib.import_module(prefix + ".realvdeblur_pipeline")
            return pipeline, package.wan_video_dit
        finally:
            for name in list(sys.modules):
                if name == prefix or name.startswith(prefix + "."):
                    del sys.modules[name]


def _metal_rope(x, freqs, num_heads):
    # MPS lacks float64. Rotate pairs in complex64, accumulating in float32.
    pairs = x.float().reshape(*x.shape[:2], num_heads, -1, 2)
    result = torch.view_as_complex(pairs) * freqs
    return torch.view_as_real(result).flatten(2).to(x.dtype)


def load(root, device, seed):
    pipeline, dit = _modules(root)
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    pipe = pipeline.RealVDeblurPipeline(root, device=device, torch_dtype=dtype).eval()
    if device == "mps":
        dit.rope_apply = _metal_rope
        pipeline.sinusoidal_embedding_1d = lambda d, t: dit.sinusoidal_embedding_1d(d, t.cpu()).to(t.device)
        pipe.dit.freqs = tuple(f.to(torch.complex64) for f in pipe.dit.freqs)
    if not all(pipe.load_checkpoint(root / VIDEO).values()):
        raise RuntimeError("Incomplete RealVDeblur checkpoint")

    # Preserve the decoded float image before the upstream PIL/uint8 conversion.
    pipe.vae_output_to_video = lambda v: (v[0].permute(1, 2, 3, 0).float().cpu().numpy() + 1) * 0.5
    noise = pipe.generate_noise

    def predict(images, first):
        count, h, w, _ = images.shape
        data = np.pad(images, ((0, 0), (0, -h % 16), (0, -w % 16), (0, 0)), mode="reflect")

        # Assign the same latent to each frame in overlapping temporal windows.
        def frame_noise(shape, **kwargs):
            one = (*shape[:2], 1, *shape[3:])
            return torch.cat([noise(one, seed=seed + first + i) for i in range(count)], dim=2)

        pipe.generate_noise = frame_noise
        out = pipe(
            blur_video=data * 255,
            height=data.shape[1],
            width=data.shape[2],
            num_frames=count,
            num_inference_steps=1,
            progress_bar_cmd=iter,
        )
        return out[:, :h, :w]

    return predict
