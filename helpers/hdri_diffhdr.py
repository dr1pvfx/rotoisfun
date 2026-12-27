"""Opt-in local Eyeline DiffHDR_Pano execution and offline EXR exchange."""

import os
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np
import OpenImageIO as oiio

from grade_prep import local, require
from ocio_plate import open_image


def _configuration():
    root = Path(os.getenv("ROTOISFUN_DIFFHDR", ""))
    python = Path(os.getenv("ROTOISFUN_DIFFHDR_PYTHON", ""))
    require(root.is_absolute() and (root / "infer_hdri.py").is_file() and
            python.is_absolute() and python.is_file(),
            "Set ROTOISFUN_DIFFHDR and ROTOISFUN_DIFFHDR_PYTHON on the CUDA host "
            "or select Prepare for DiffHDR")
    models = root / "models"
    lora = models / "DiffHDR_Pano.safetensors"
    wan = models / "Wan-AI" / "Wan2.1-VACE-14B"
    require(lora.is_file() and (wan / "google" / "umt5-xxl").is_dir() and
            (wan / "Wan2.1_VAE.pth").is_file() and
            (wan / "models_t5_umt5-xxl-enc-bf16.pth").is_file() and
            len(list(wan.glob("diffusion_pytorch_model*.safetensors"))) == 7,
            "Install the local DiffHDR_Pano LoRA and Wan2.1-VACE-14B under models/")
    return root, python, lora


def _result_files(folder):
    folder = Path(os.getenv("ROTOISFUN_ROOT", os.getcwd())) / folder
    return [local(folder / name) for name in ("input_ldr.png", "mask.png", "predicted.exr")]


def preflight(req, sdr, width):
    imported = req.get("diffhdr_result")
    mode = req.get("sdr_expansion", "diffhdr" if imported is not None else "off")
    require(mode in ("off", "prepare", "diffhdr"), "Choose off, prepare or diffhdr")
    require(imported is None or (mode == "diffhdr" and imported),
            "Use diffhdr_result with DiffHDR only")
    if mode != "off":
        require(sdr and not req.get("exposures") and not req.get("highlight_stops"),
                "DiffHDR requires unbracketed SDR without manual highlight gain")
        require(width == 2048, "DiffHDR requires width 2048")
        if imported is not None:
            _result_files(imported)
        elif mode == "diffhdr":
            _configuration()
    return mode


def _infer(source, folder):
    # Only the operator can select executables. Never use a project path as
    # the current directory or a shell to launch third-party code.
    root, python, lora = _configuration()
    cmd = [str(python), "infer_hdri.py", "--input_path", str(source),
           "--output_dir", str(folder), "--lora_path", str(lora),
           "--seed", "42", "--num_inference_steps", "50"]
    env = dict(os.environ, MODEL_BASE=str(root / "models"), HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    env.pop("PYTHONPATH", None)
    status = subprocess.run(cmd, cwd=root, env=env, stdin=subprocess.DEVNULL)
    require(status.returncode == 0, "DiffHDR failed. Check CUDA, local weights and server diagnostics")


def _read(path, exr=False):
    with open_image(path) as inp:
        spec = inp.spec()
        require((spec.width, spec.height, spec.x, spec.y) == (2048, 1024, 0, 0)
                and spec.depth == 1 and not spec.deep and tuple(spec.channelnames) == tuple("RGB")
                and ((spec.format == oiio.HALF or spec.format == oiio.FLOAT) if exr else spec.format == oiio.UINT8),
                f"Expected a 2048x1024 RGB {'float EXR' if exr else '8-bit PNG'} for {path.name}")
        data = inp.read_image(oiio.FLOAT if exr else oiio.UINT8)
        require(data is not None and np.isfinite(data).all(), f"Invalid DiffHDR data in {path.name}")
        return data


def _merge(rgb, predicted, mask, observed, solid):
    # The model can also change the midtones and the rear of the sphere.
    # Anchor one relative EV to unmasked, well-exposed observed luminance.
    luma = np.array([.2126, .7152, .0722], 'f')
    before, after = rgb @ luma, predicted @ luma
    valid = observed & ~mask & (before >= .02) & (before < .8) & (after > 1e-6)
    if not (observed & mask).any():
        return np.zeros_like(mask), None
    require(valid.sum() >= 64, "Too few observed midtones to match DiffHDR exposure")
    ratios = before[valid] / after[valid]
    order = np.argsort(ratios)
    weights = np.broadcast_to(solid, valid.shape)[valid][order].cumsum(dtype=np.float64)
    gain = float(ratios[order[np.searchsorted(weights, weights[-1] * .5)]])
    require(np.isfinite(gain) and gain > 0, "Invalid DiffHDR exposure match")
    changed = observed & mask & (after * gain > before)
    rgb[changed] = predicted[changed] * gain
    require(np.isfinite(rgb).all(), "Nonfinite DiffHDR lighting")
    return changed, gain


def expand(req, report, stage, rgb, observed, env, emit):
    # This file must be a display-encoded SDR panorama at the source exposure.
    # The normal review PNG has an adaptive tone map and is unsuitable here.
    linear = np.clip(rgb, 0., 1.)
    srgb = np.where(linear < .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)
    image = np.rint(srgb * 255).astype('uint8')
    path = stage / "diffhdr.png"
    require(cv.imwrite(str(path), image[:, :, ::-1]), "Cannot save DiffHDR input")
    report["diffhdr_input"] = path.name
    warnings = report["warnings"]
    if not observed.all():
        warnings.append("DiffHDR expects a full panorama. Partial context can bias predicted lights. "
                        "Unseen directions remain as configured.")
    if report["sdr_expansion"] == "prepare":
        warnings.append("Prepared diffhdr.png for a separate CUDA run. This EXR has no AI gain.")
        return
    folder = req.get("diffhdr_result")
    if folder is None:
        emit("running DiffHDR_Pano on CUDA")
        folder = stage / "diffhdr"
        _infer(path, folder)
    emit("checking DiffHDR panorama and matching exposure")
    original, mask_path, result = _result_files(folder)
    require(np.array_equal(_read(original), image),
            "DiffHDR result belongs to a different panorama. Check the shot, settings and revision")
    marked = _read(mask_path)
    require(np.array_equal(marked, np.broadcast_to(marked[:, :, :1], marked.shape)) and
            ((marked == 0) | (marked == 255)).all(), "Invalid DiffHDR highlight mask")
    mask = marked[:, :, 0] > 0
    require(not (mask & (image.max(axis=2) < 235)).any(), "DiffHDR mask includes non-highlights")
    predicted = _read(result, exr=True)
    require(predicted.min() >= 0, "Expected nonnegative DiffHDR output")
    changed, gain = _merge(rgb, predicted, mask, observed, env.solid)
    require(cv.imwrite(str(stage / "expansion.png"), changed.astype('uint8') * 255),
            "Cannot save DiffHDR support mask")
    report.update(expansion_mask="expansion.png", expansion_coverage=env.fraction(changed),
                  diffhdr_gain=gain, diffhdr_result=req.get("diffhdr_result", "diffhdr"))
    warnings.append("DiffHDR predicted highlight energy. Review expansion.png and lighting.png "
                    "against a set reference." if changed.any() else
                    "DiffHDR did not increase any observed highlights.")
