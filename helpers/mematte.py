#!/usr/bin/env python3
"""Local MEMatte inference for a registered three-level trimap."""

import json
import os
from pathlib import Path
import sys

from vitmatte import run as refine_frames


def configured_path(name):
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Set {name} to a trusted local path. See docs/mematte.md")
    return Path(value).expanduser().resolve(strict=True)


def load_weights(torch, model, path):
    # Load tensors on CPU and drop the training-only teacher. Strict loading
    # prevents quietly using a partly random model with a mismatched backbone.
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file
        checkpoint = load_file(str(path), device="cpu")
    else:
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a MEMatte state dictionary")
    state = checkpoint.get("model", checkpoint)
    if not isinstance(state, dict) or not state:
        raise ValueError("Expected a nonempty MEMatte model state")
    if all(key.startswith("module.") for key in state):
        state = {key[7:]: value for key, value in state.items()}
    student = {key: value for key, value in state.items() if not key.startswith("teacher_backbone.")}
    model.load_state_dict(student, strict=True)


def predictor():
    home = configured_path("ROTOISFUN_MEMATTE_HOME")
    path = configured_path("ROTOISFUN_MEMATTE_MODEL")
    variant = os.getenv("ROTOISFUN_MEMATTE_VARIANT", "S")
    if variant not in ("S", "B"):
        raise ValueError("ROTOISFUN_MEMATTE_VARIANT must be S or B")
    config = home / "configs" / f"MEMatte_{variant}_topk0.25_win_global_long.py"
    if not config.is_file() or not (home / "modeling").is_dir():
        raise ValueError("ROTOISFUN_MEMATTE_HOME must point to a complete MEMatte checkout")
    if not path.is_file():
        raise ValueError("ROTOISFUN_MEMATTE_MODEL must point to a checkpoint file")
    tokens = int(os.getenv("ROTOISFUN_MEMATTE_MAX_TOKENS", "18000"))
    if tokens < 1:
        raise ValueError("ROTOISFUN_MEMATTE_MAX_TOKENS must be positive")

    # Upstream config files are executable Python and import sibling modules.
    # Their paths and the checkpoint come only from the operator environment.
    sys.path.insert(0, str(home))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch
    from detectron2.config import LazyConfig, instantiate
    from torchvision.transforms.functional import to_tensor

    device = os.getenv("ROTOISFUN_MEMATTE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    if device not in ("cpu", "cuda"):
        raise ValueError("ROTOISFUN_MEMATTE_DEVICE must be cpu or cuda")
    cfg = LazyConfig.load(str(config))
    cfg.model.teacher_backbone = None
    cfg.model.backbone.max_number_token = tokens
    model = instantiate(cfg.model)
    load_weights(torch, model, path)
    model.to(device).eval()

    def predict(rgb, labels):
        # The model handles normalization, padding and slicing back to H x W.
        # Both uint8 inputs use the same 1/255 scale as upstream inference.
        with torch.inference_mode():
            batch = {"image": to_tensor(rgb.copy())[None], "trimap": to_tensor(labels.copy())[None]}
            prediction, _, _ = model(batch, patch_decoder=True)
            alpha = prediction["phas"]
            if tuple(alpha.shape) != (1, 1, *labels.shape):
                raise ValueError("Unexpected MEMatte alpha dimensions")
            return alpha[0, 0].detach().float().cpu().numpy()

    return predict


def run(request):
    return refine_frames(request, predictor_factory=predictor, model_name="MEMatte")


if __name__ == "__main__":
    with os.fdopen(os.dup(1), "w") as reply:
        os.dup2(2, 1)
        print(json.dumps(run(json.load(sys.stdin))), file=reply)
