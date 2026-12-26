#!/usr/bin/env python3
"""Local Hugging Face ViTMatte adapter for a registered 0/128/255 trimap."""

from contextlib import closing
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace


def trimap_source(project, options):
    if (not isinstance(options, dict) or set(options) != {"trimap"}
            or not isinstance(options["trimap"], str)):
        raise ValueError("Supply only trimap, an existing raster ID")
    guide = next((r for r in project["rasters"] if r["id"] == options["trimap"]), None)
    if guide is None or guide["component"] != "luma":
        raise ValueError("Expected an existing grayscale trimap raster ID")
    first, last = project["first"], project["last"]
    if guide["first"] > first or guide["last"] < last:
        raise ValueError("The trimap must cover the project range")
    source = Path(guide["source"])
    token = re.search(r"#+|%(\d*)d", source.name)
    if first != last and token is None:
        raise ValueError("Multi-frame trimaps must use a numbered sequence")
    pad = 0
    if token:
        pad = len(token[0]) if token[0][0] == "#" else int(token[1] or "0")
    if pad > 12:
        raise ValueError("Invalid trimap padding")

    def read(n):
        import numpy as np
        from PIL import Image
        from _roto_sam import checked

        path = source
        if token:
            path = source.with_name(
                source.name[:token.start()] + f"{n:0{pad}d}" + source.name[token.end():]
            )
        path = checked(path)
        if not path.is_file():
            raise ValueError(f"Missing trimap at frame {n}")
        with Image.open(path, formats=["PNG"]) as image:
            if image.mode != "L" or image.size != (project["width"], project["height"]):
                raise ValueError(f"Expected a source-sized grayscale PNG8 trimap at frame {n}")
            labels = np.asarray(image)
        if not ((labels == 0) | (labels == 128) | (labels == 255)).all():
            raise ValueError(f"Expected only 0, 128 and 255 in the trimap at frame {n}")
        return labels

    return read


def predictor():
    location = os.getenv("ROTOISFUN_VITMATTE_MODEL")
    if not location or not Path(location).expanduser().is_dir():
        raise ValueError("Set ROTOISFUN_VITMATTE_MODEL to a local model directory")
    folder = str(Path(location).expanduser().resolve(strict=True))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch
    from PIL import Image
    from transformers import VitMatteForImageMatting, VitMatteImageProcessor

    device = os.getenv("ROTOISFUN_VITMATTE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    if device not in ("cpu", "cuda", "mps"):
        raise ValueError("ROTOISFUN_VITMATTE_DEVICE must be cpu, cuda or mps")
    chunk = int(os.getenv("ROTOISFUN_VITMATTE_HEADS_PER_CHUNK", "0"))
    fraction = os.getenv("ROTOISFUN_VITMATTE_MPS_MEMORY_FRACTION")
    if not 0 <= chunk <= 32:
        raise ValueError("ROTOISFUN_VITMATTE_HEADS_PER_CHUNK must be between 0 and 32")
    if (chunk or fraction is not None) and device != "mps":
        raise ValueError("ViTMatte MPS options require ROTOISFUN_VITMATTE_DEVICE=mps")
    if fraction is not None:
        if not 0 < float(fraction) <= 1:
            raise ValueError("ROTOISFUN_VITMATTE_MPS_MEMORY_FRACTION must be in (0, 1]")
        torch.mps.set_per_process_memory_fraction(float(fraction))
    processor = VitMatteImageProcessor.from_pretrained(folder, local_files_only=True)
    model = VitMatteForImageMatting.from_pretrained(
        folder, local_files_only=True, use_safetensors=True
    ).to(device).eval()
    if chunk:
        from _vitmatte_mps import enable
        enable(model, chunk)

    def predict(rgb, labels):
        h, w = labels.shape
        inputs = processor(images=Image.fromarray(rgb), trimaps=Image.fromarray(labels),
                           return_tensors="pt")
        values = inputs["pixel_values"]
        # The standard image processor concatenates RGB and trimap and only
        # pads the bottom/right to a multiple of 32. Never resample a matte.
        if tuple(values.shape) != (1, 4, (h + 31) // 32 * 32, (w + 31) // 32 * 32):
            raise ValueError("Unexpected ViTMatte processor dimensions")
        with torch.inference_mode():
            result = model(pixel_values=values.to(device), return_dict=True).alphas
            if tuple(result.shape) != (1, 1, *values.shape[-2:]):
                raise ValueError("Unexpected ViTMatte alpha dimensions")
            return result[0, 0, :h, :w].detach().float().cpu().numpy()

    return predict


def run(request, predictor_factory=None, model_name="ViTMatte"):
    """Stream source-sized frames through a lazily loaded trimap refiner."""
    from _roto_sam import checked, MOVIES
    from face_mesh import movie, sequence
    import numpy as np
    from PIL import Image

    p = request["project"]
    first, last = p["first"], p["last"]
    if not p.get("source") or not 1 <= last - first + 1 <= 1_000_001:
        raise ValueError("Expected a linked plate and valid frame range")
    output = checked(Path(request["output"]))
    if not output.is_dir() or any(output.iterdir()):
        raise ValueError("Expected an empty helper output directory")
    trimap = trimap_source(p, request["options"])
    src = Path(p["source"])
    if src.suffix.lower() in MOVIES:
        frames = movie(SimpleNamespace(input=src, first=first, last=last, fps=p["fps"]))
    else:
        frames = sequence(src, first, last)
    infer = None
    with closing(frames), tempfile.TemporaryDirectory(dir=output) as temp:
        for n in range(first, last + 1):
            labels = trimap(n)
            rgb = next(frames, None)
            if rgb is None or rgb.shape != (*labels.shape, 3):
                raise ValueError(f"Missing or mismatched plate at frame {n}")
            unknown = labels == 128
            plane = np.where(labels == 255, np.uint16(65535), np.uint16(0))
            if unknown.any():
                if infer is None:
                    infer = (predictor_factory or predictor)()
                alpha = infer(rgb, labels)
                if alpha.shape != labels.shape or not np.isfinite(alpha).all():
                    raise ValueError(f"Invalid {model_name} result at frame {n}")
                plane[unknown] = np.rint(alpha[unknown].clip(0, 1) * 65535).astype(np.uint16)
            Image.fromarray(plane).save(Path(temp) / f"alpha.{n:04}.png")
        if next(frames, None) is not None:
            raise ValueError("Plate produced extra frames")
        for n in range(first, last + 1):
            path = Path(temp) / f"alpha.{n:04}.png"
            path.rename(output / path.name)
    return {"source": str(output / "alpha.####.png"), "component": "luma"}


if __name__ == "__main__":
    # Keep framework diagnostics and native library progress off the JSON pipe.
    with os.fdopen(os.dup(1), "w") as reply:
        os.dup2(2, 1)
        print(json.dumps(run(json.load(sys.stdin))), file=reply)
