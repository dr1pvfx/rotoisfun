"""Fit or load a small convolutional network that predicts filter weights only."""

import time

import numpy as np
import torch
from torch import nn

import plate_filter as pf

SEED = 127
TILE = 512
HALO = 4  # Three 3x3 convolutions and a pointwise head. No global statistics.


def configure(device):
    info = dict(device=device, torch=str(torch.__version__), precision="float32",
                seed=SEED, tile=TILE, halo=HALO, cuda_build=torch.version.cuda)
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable in this --grade-python. Use a CUDA build or specify cpu")
        # No autocast. Both torch API generations require independent switches
        # for cuBLAS and cuDNN. Never mix old and new precision switches.
        if hasattr(torch.backends, "fp32_precision"):
            torch.backends.fp32_precision = "ieee"
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            torch.backends.cudnn.conv.fp32_precision = "ieee"
        else:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        props = torch.cuda.get_device_properties(0)
        info.update(gpu=props.name, vram_bytes=props.total_memory)
        torch.cuda.reset_peak_memory_stats()
    else:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    return info


def _features(corrections, support, sigma):
    scale = np.maximum(sigma, 1e-12)
    planes = [np.clip(d / scale, -6, 6) for d in corrections]
    return np.dstack([*planes, support / (1 + support)])


def _tensor(array, device):
    return torch.from_numpy(array).permute(0, 3, 1, 2).contiguous().to(device)


def _examples(load, lo, hi, radius, profile, domain, emit, rng, reference=None):
    """Matched clean supervision, or a held-out aligned neighbor as a noisy target."""
    crops = []
    first, last = (lo, hi) if reference else (lo+1, hi-1)
    frames = np.linspace(first, last, min(8, last-first+1), dtype=int)
    for i, index in enumerate(frames):
        n = int(index)
        emit(dict(stage=f"sampling aligned training patches at frame {n}"))
        center = load(n)
        times = range(max(n-radius, lo), min(n+radius, hi)+1)
        if reference:
            # Only the loss sees the matched grain-off plate. All input
            # features come from the noisy sequence, just as at inference.
            neighbors = (load(t) for t in times if t != n)
            deltas, support, sigma, _ = pf.candidates(center, neighbors, profile, domain)
            diff = reference(n)[..., :3] - center[..., :3]
            weight = np.ones(center.shape[:2], np.float32)
        else:
            target = n + (1 if i % 2 else -1)
            other = load(target)
            if np.array_equal(center, other):
                continue
            # Keep the noisy target out of all candidate filters, including holds.
            neighbors = (load(t) for t in times if t not in (n, target)
                         and not np.array_equal(load(t), other))
            deltas, support, sigma, _ = pf.candidates(center, neighbors, profile, domain)
            diff, weight = pf.warp(center, other, pf.guide(center, domain),
                                   pf.guide(other, domain), sigma,
                                   pf.flat_confidence(center[..., :3], sigma))
        weight[pf.protected(center)] = 0
        h, w = weight.shape
        side = min(48, h, w)
        for _ in range(32):
            x, y = rng.integers(0, [w - side + 1, h - side + 1])
            s = np.s_[y:y+side, x:x+side]
            if weight[s].mean() < .30:
                continue
            scale = sigma if sigma.shape[0] == 1 else sigma[s]
            features = _features([d[s] for d in deltas], support[s], scale)
            goal = np.clip(diff[s] / np.maximum(scale, 1e-12), -6, 6)
            crops.append(np.dstack((features, goal, weight[s])))
        del deltas, support, sigma, weight, diff
    if len(crops) < 4:
        raise ValueError("Insufficient independent aligned patches for neural training. "
                         "Check motion, profile, cuts, holds and alpha or use spatial")
    return np.stack(crops)


def checkpoint_io():
    try:
        from safetensors.torch import safe_open, save_file
    except ImportError as exc:
        raise ValueError("Install safetensors in --grade-python for checkpoint I/O") from exc
    return safe_open, save_file


def _contract(req):
    # Version includes feature layout and preprocessing, not just tensor shapes.
    return dict(model="rotoisfun.plate-mixer.v1", domain=req["domain"],
                input_space=req["input_space"].strip().casefold(), radius=str(req["radius"]))


class Mixer:
    """Four nonnegative weights per pixel, shared by RGB and summing to one."""

    def __init__(self, device):
        self.device = device
        torch.manual_seed(SEED)
        self.model = nn.Sequential(
            nn.Conv2d(10, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 4, 1), nn.Softmax(dim=1),
        ).to(device=device, dtype=torch.float32)

    def save(self, path, req, training):
        _, save_file = checkpoint_io()
        tensors = {k: v.detach().cpu().contiguous() for k, v in self.model.state_dict().items()}
        meta = dict(_contract(req), supervision=training["supervision"], steps=str(training["steps"]))
        save_file(tensors, str(path), metadata=meta)
        # Reopen actual saved tensors before publishing them with the plate.
        verified = Mixer("cpu")
        verified.restore(path, req)
        if any(not torch.equal(v, verified.model.state_dict()[k]) for k, v in tensors.items()):
            raise ValueError("Saved checkpoint verification failed")

    def restore(self, path, req):
        safe_open, _ = checkpoint_io()
        if path.suffix != ".safetensors" or path.stat().st_size > 1_048_576:
            raise ValueError("Expected a small rotoisfun .safetensors mixer checkpoint")
        expected = self.model.state_dict()
        with safe_open(str(path), framework="pt", device="cpu") as data:
            meta = data.metadata() or {}
            for key, value in _contract(req).items():
                if meta.get(key) != value:
                    raise ValueError(f"Checkpoint {key} mismatch")
            if set(data.keys()) != set(expected):
                raise ValueError("Unexpected checkpoint tensors")
            weights = {}
            for key, original in expected.items():
                tensor = data.get_tensor(key)
                if (tensor.dtype != torch.float32 or tensor.shape != original.shape
                        or not torch.isfinite(tensor).all().item()):
                    raise ValueError(f"Invalid FP32 tensor in checkpoint: {key}")
                weights[key] = tensor
        self.model.load_state_dict(weights, strict=True)
        self.model.eval()
        return dict(_contract(req), supervision=meta.get("supervision"), steps=meta.get("steps"))

    def fit(self, load, lo, hi, req, profile, emit, reference=None):
        start = time.monotonic()
        rng = np.random.default_rng(SEED)
        examples = _examples(load, lo, hi, req["radius"], profile, req["domain"], emit, rng, reference)
        data = _tensor(examples, self.device)
        steps = req["steps"]
        optimizer = torch.optim.Adam(self.model.parameters(), lr=.002)
        for i in range(steps):
            batch = data[rng.integers(0, len(data), 8).tolist()]
            batch = torch.rot90(batch, i % 4, (2, 3))
            if i % 8 >= 4:
                batch = batch.flip(-1)
            inputs = batch[:, :10]
            weights = self.model(inputs)
            # Weight 0 selects the unmodified frame (zero correction).
            choices = inputs[:, :9].reshape(len(batch), 3, 3, *batch.shape[-2:])
            pred = (weights[:, 1:, None] * choices).sum(1)
            valid = batch[:, 13:]
            err = (pred - batch[:, 10:13]).square()
            loss = (err * valid).sum() / (3 * valid.sum()).clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if i % 25 == 0 or i == steps - 1:
                if not torch.isfinite(loss).item():
                    raise ValueError("Non-finite neural loss")
                emit(dict(stage=f"fitting neural mix {i+1}/{steps}"))
        self.model.eval()
        return dict(supervision="paired" if reference else "neighbor",
                    steps=steps, patches=len(examples), last_batch_loss=loss.item(),
                    fit_seconds=round(time.monotonic()-start, 3))

    @torch.inference_mode()
    def predict(self, corrections, support, noise, tile=TILE):
        h, w = support.shape
        result = np.zeros_like(corrections[0])
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                top, left = max(0, y - HALO), max(0, x - HALO)
                s = np.s_[top:y+tile+HALO, left:x+tile+HALO]
                scale = noise if noise.shape[0] == 1 else noise[s]
                inputs = _features([d[s] for d in corrections], support[s], scale)
                weights = self.model(_tensor(inputs[None], self.device))[0].cpu().numpy()
                dest = np.s_[y:y+tile, x:x+tile]
                inner = np.s_[y-top:y-top+tile, x-left:x-left+tile]
                for d, gate in zip(corrections, weights[1:]):
                    result[dest] += d[dest] * gate[inner][..., None]
        return result
