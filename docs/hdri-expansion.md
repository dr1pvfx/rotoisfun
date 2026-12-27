# Choosing an HDRI method for lighting

For a lighting plate, the most valuable information is the direction, solid angle, color and integrated energy of each source. A small sun or filament can dominate the lighting while occupying almost none of the pixels. A good-looking preview can hide a large lighting error. Test the map at several exposures and on objects. See the [app workflow](hdri.md).

## Which tool fits which source?

**With original camera data**, use scene-linear EXRs, a documented log transform or a true multi-exposure capture. [Debevec and Malik](https://www.pauldebevec.com/Research/HDR/) explain radiometric reconstruction. [Hugin](https://hugin.sourceforge.io/docs/manual/Hugin.html) is useful for offline panorama alignment and [hdrmerge](https://hugin.sourceforge.io/docs/manual/Hugin_hdrmerge.html) for a linear HDR merge. Use dedicated stitching software for large tripod panoramas with many loops, fisheye distortion or alignment problems. Choose an HDR merge when lighting matters. Exposure fusion for display can change the relative strength of the lights. The app can read the resulting linear EXR directly.

**For a clipped SDR panorama**, the first GPU candidate is [Eyeline Labs DiffHDR_Pano](https://eyeline-labs.github.io/HDRI/). Its training compares illumination using diffuse spherical harmonics and glossy GGX reflections. The authors provide a [panorama-specific checkpoint](https://huggingface.co/Eyeline-Labs/DiffHDR/tree/main) and [inference code](https://github.com/Eyeline-Labs/DiffHDR/blob/900be617b510c554eac331b4efcc16e33757940a/infer_hdri.py). The regular DiffHDR checkpoint is for conventional images and video. The app explicitly selects the panorama weights. Our masked, exposure-matched composite is an additional step whose accuracy needs to be evaluated against the raw prediction.

| Other candidates | Where they fit | Practical limit |
| --- | --- | --- |
| [ComfyUI-DiffHDR](https://github.com/claussteinmassl/ComfyUI-DiffHDR) | An alternative interface for the panorama model, with EXR support and a node graph | May fetch weights. The app uses the authors' direct inference and three-file return format. |
| [RUDRA](https://github.com/FXTD-Studios/RUDRA) and [its user guide](https://github.com/FXTD-Studios/RUDRA/blob/main/docs/USER_GUIDE.md) | Local SDR plate reconstruction before projection, including controls for clipped regions and calibration | Input transform must match. Current AGPL terms need attention for embedding. Keep as an external EXR workflow. |
| [Topaz Hyperion](https://docs.topazlabs.com/topaz-video/filters/sdr-to-hdr/hyperion-2) and [Beeble SwitchHDR](https://docs.beeble.ai/beeble/sdr-to-hdr) | Existing video reconstruction products with EXR delivery | Paid or hosted workflows. Require a separate spherical solve. No media is sent to these services by this implementation. |
| [HDR Light Studio](https://www.lightmap.co.uk/learning/blender-tutorial-03/) and [HDRI Knight](https://hdriknight.com/docs) | Artist-placed or tagged emitters for correcting a known practical, window or sun | Prefer reference-based intensity adjustments. HDRI Knight uses [server processing](https://hdriknight.com/privacy). |
| [panoLANet](https://github.com/LWT3437/LANet) and [ExpandNet](https://github.com/dmarnerides/hdr-expandnet) | Older panorama or inverse-tone-mapping baselines | Legacy TensorFlow dependencies for LANet. Check the [per-output normalization](https://github.com/dmarnerides/hdr-expandnet/blob/master/expand.py) before comparing energy with ExpandNet. |
| [FFmpeg libplacebo inverse tone mapping](https://ffmpeg.org/ffmpeg-filters.html#libplacebo) | HDR display remapping | Does not estimate scene illumination from the clipped image. |

**For a narrow view**, panorama expansion cannot determine which lights are behind the camera. The [DiffusionLight-Turbo implementation](https://github.com/DiffusionLight/DiffusionLight-Turbo) and [weights](https://huggingface.co/DiffusionLight/TurboLoRA) are candidates for a synthetic chrome probe. [Eyeline LiMo](https://github.com/Eyeline-Labs/LiMo) uses depth and probe placement for image or video lighting estimates. It is the more interesting comparison for moving illumination or an insertion point that moves relative to nearby lights. [LuxDiT](https://github.com/nv-tlabs/LuxDiT) accepts camera poses but carries a [noncommercial model license](https://huggingface.co/nvidia/LuxDiT/blob/main/LICENSE.md). These are separate research options. The shipped workflow maintains one static map per continuous lighting setup and identifies missing directions via coverage.

For photometry, capture bracketed probes and a gray reference at the insertion point. Record exposures, white balance and an incident-light reading when absolute units matter. [Beyond the Pixel](https://arxiv.org/abs/2304.12372) illustrates the difference between relative HDR and photometric calibration. Preserve an unaltered reference. Record any dome exposure offset separately.

## Blackwell pilot

The [RTX PRO 6000 Blackwell Workstation Edition](https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000/) has 96 GB of VRAM and [compute capability 12.0](https://developer.nvidia.com/cuda/gpus). [Upstream](https://github.com/Eyeline-Labs/DiffHDR) reports experiments on A100 80 GB. Neither Blackwell inference nor memory usage was tested during development on the Mac. Use a single job first and record peak memory and runtime before sharing the GPU with roto workers. The app coordinates the CPU assessment and camera handoff independently.

**Use a separate model environment.** The upstream CUDA 11.8 example predates [PyTorch's Blackwell support](https://pytorch.org/blog/pytorch-2-7/). The following is a proposed pilot using an [official CUDA 12.8 wheel combination](https://pytorch.org/get-started/previous-versions/). Use a compatible driver. Avoid installing optional FlashAttention packages until the standard PyTorch attention path works. The normal grading interpreter still needs the [HDRI dependencies](hdri.md#setup).

The [model worker requirements](../helpers/requirements-diffhdr.txt) omit the upstream evaluation suite, including a source-only metric package. The wheel resolver found compatible package sets for CPython 3.10 on x86-64 Windows and Linux with CUDA 12.8. Dependency resolution does not test imports or CUDA execution.

Run in a dedicated directory outside the shot root. In the install command, substitute the actual path to this worktree for `/path/to/rotoisfun-hdri`. These commands illustrate a Python 3.10 virtual environment on Linux. On Windows create it with `py -3.10 -m venv .venv`, use `.venv\Scripts\Activate.ps1` and use the PowerShell variables below. Keep the checkout and executable paths writable only by trusted operators.

```sh
git clone https://github.com/Eyeline-Labs/DiffHDR.git
cd DiffHDR
git checkout --detach 900be617b510c554eac331b4efcc16e33757940a
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
python -m pip install -r /path/to/rotoisfun-hdri/helpers/requirements-diffhdr.txt
python -m pip check
python infer_hdri.py --help
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
python -c "import torch as t; print(t.__version__, t.version.cuda, t.cuda.get_device_name(), t.cuda.get_device_capability()); x=t.ones((32,32),device='cuda',dtype=t.bfloat16); print((x@x).mean().item())"
```

Check for the intended card, capability `(12, 0)` and a result of `32.0`. The app never provisions weights automatically. Allow roughly 75 GB for the base model plus the environments and caches. Review the [code](https://github.com/Eyeline-Labs/DiffHDR/blob/main/LICENSE), [LoRA](https://huggingface.co/Eyeline-Labs/DiffHDR/blob/main/LICENSE) and [Wan](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B/blob/main/LICENSE.txt) licenses, all published under Apache 2.0 at review time. The pinned [base](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B/commit/539c162b1387eac9dc4c20bd3f74671309e76a4c) and [LoRA](https://huggingface.co/Eyeline-Labs/DiffHDR/commit/9106e692b5a584a4c444a260994f01574c69d8bc) repository inventories were checked.

```sh
hf download Wan-AI/Wan2.1-VACE-14B --revision 539c162b1387eac9dc4c20bd3f74671309e76a4c --local-dir models/Wan-AI/Wan2.1-VACE-14B
hf download Eyeline-Labs/DiffHDR DiffHDR_Pano.safetensors --revision 9106e692b5a584a4c444a260994f01574c69d8bc --local-dir models
export ROTOISFUN_DIFFHDR="$PWD"
export ROTOISFUN_DIFFHDR_PYTHON="$PWD/.venv/bin/python"
deactivate
```

For PowerShell set these from the checkout instead of the two exports, then deactivate the model environment.

```powershell
$env:ROTOISFUN_DIFFHDR = (Get-Location).Path
$env:ROTOISFUN_DIFFHDR_PYTHON = (Resolve-Path .venv\Scripts\python.exe).Path
```

Start the app from this shell with its usual grading interpreter. For direct execution choose **DiffHDR on CUDA server** in the editor or pass `--sdr-expansion diffhdr`. A dry run checks installation paths. It does not load the weights.

**For two machines**, use **Prepare for DiffHDR** on the Mac. Transfer only the prepared panorama to the trusted GPU host. From the DiffHDR checkout, with the model environment active, run the following using a fresh output directory. Ensure `MODEL_BASE` is unset or points at this checkout's `models` directory.

```sh
python infer_hdri.py --input_path /path/to/diffhdr.png --lora_path models/DiffHDR_Pano.safetensors --output_dir /path/to/result --seed 42 --num_inference_steps 50
```

Return the result folder. Repeat the original app command using `--diffhdr-result /path/to/result` in place of `--sdr-expansion prepare`, with a new output directory. Keep the same source, range, holdout, revision and projection settings. The app checks the returned input image, mask and linear EXR. Inspect [the composite and review files](hdri.md#review-and-hand-off) together.

## Lighting measurements

The [local comparison script](../skills/rotoisfun-dev/scripts/benchmark_hdri.py) accepts complete, linear Rec.709 EXRs. It simulates an 8-bit clipped sRGB capture, a manual +2 EV highlight adjustment and seven separate sensor exposures (−18, −14, −10, −6, −2, 0, +2 EV) made **from the HDR original** before clipping. It runs each through the actual CLI. The reference goes through the same linear projection at the same resolution. To evaluate the model, use the grading interpreter on the configured CUDA machine.

```sh
python skills/rotoisfun-dev/scripts/benchmark_hdri.py --bin target/release/rotoisfun --diffhdr --keep pilot-01 indoor.exr daylight.exr
```

Omit `--diffhdr` to run CPU baselines. Omit `--keep` to discard the generated media. The model run also scores the raw prediction at the matched EV when a scale is available. Record the GPU, driver, runtime, exact model versions and output folders with the scores. Compare per shot. Check mixed colors, emitter size, horizon, unwanted new sources, bright white clothing and the panorama seam. An accurate diffuse result can coexist with an incorrect reflection.

### CPU baseline on eight environments

On macOS with Blender 5.3.1's eight bundled 1024 × 512 world EXRs, the median absolute error over the eight maps was as follows. All figures are stops. Lower is better.

| Test | Whole sphere | Within 5° of reference peak | Largest error across six diffuse normals |
| --- | ---: | ---: | ---: |
| SDR with original levels | 1.422 | 6.360 | 1.984 |
| SDR with manual +2 EV | 0.636 | 4.519 | 1.006 |
| Simulated brackets | 0.004 | 0.002 | 0.007 |

The comparison integrates linear Rec.709 luminance with solid-angle weights. The diffuse metric tests cosine-weighted irradiance along each signed cardinal axis. The script prints signed whole-sphere and peak-region log ratios for each map and the largest absolute diffuse error. The reference set was city, courtyard, forest, interior, night, studio, sunrise and sunset. In the studio map, manual lift still lost 5.10 stops near the brightest light. In the city map it raised total energy by 0.44 stops while missing 4.87 stops in the peak region.

The simulated brackets use exact known exposures with no camera noise, flare, motion, response error or white balance drift. Treat this as a check of the merge and lighting arithmetic. Real captures require a separate validation. DiffHDR quality is unmeasured here. A local fixture exercised the command and return files without a model.

For an independent orientation check, Blender 5.3.1 imported the generated USD dome and relative EXR directly. A CPU Cycles render of a synthetic 6° radius source on uniform ambient light placed the mirror reflection within 0.18° of the specified light direction. Mean red radiance over the central portion of an 18% diffuse sphere was within 0.2% of the analytic estimate. This tests a known linear environment and the dome transform.
