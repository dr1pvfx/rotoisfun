# Local SAM video helpers

Choose [SAM 2.1](../helpers/sam2.py) to follow one first-frame box. Choose [SAM 3](../helpers/sam3.py) to match a short noun phrase and combine all matching instances into one channel. Run separate passes with distinct IDs and channels for subjects that must stay separate. Check the first frame for unambiguous placement before using a box.

Both adapters create **binary** grayscale PNGs. SAM 2.1 thresholds mask logits at zero. SAM 3 uses the predictor's binary masks. Neither output estimates foreground opacity for hair, defocus or semitransparency. Keep suitable soft mattes for those edges and use the SAM result as a selection or core.

## Environment

Run these examples from the rotoisfun checkout in a POSIX shell. Set up only the helper you want, using its own Python environment. Each helper uses the first `python3` on the process PATH. Keep model checkouts and weights outside the project. Set checkpoint and configuration variables on the CLI or MCP process. Only register executable scripts you trust.

### SAM 2.1

The [upstream installation instructions](https://github.com/facebookresearch/sam2#installation) cover Python 3.10+, PyTorch 2.5.1+ and torchvision 0.20.1+. Install a matching [PyTorch build](https://pytorch.org/get-started/locally/) for your hardware. An example with Meta's Large checkpoint follows.

```sh
python3.12 -m venv "$HOME/.venvs/roto-sam2"
. "$HOME/.venvs/roto-sam2/bin/activate"
python -m pip install torch torchvision
python -m pip install 'git+https://github.com/facebookresearch/sam2.git'
mkdir -p "$HOME/models"
export ROTOISFUN_SAM2_CHECKPOINT="$HOME/models/sam2.1_hiera_large.pt"
curl --fail --location --output "$ROTOISFUN_SAM2_CHECKPOINT" \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
```

The default device is CUDA where available and CPU otherwise. Override with `ROTOISFUN_SAM2_DEVICE=cpu` for CPU inference. When building without CUDA, set `SAM2_BUILD_CUDA=0` before installing SAM 2. This skips its optional CUDA extension.

Match the [checkpoint to the packaged configuration](https://github.com/facebookresearch/sam2/blob/main/sam2/build_sam.py). The Large configuration is the default.

| Meta checkpoint | `ROTOISFUN_SAM2_CONFIG` |
| --- | --- |
| [Tiny](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt) | `configs/sam2.1/sam2.1_hiera_t.yaml` |
| [Small](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt) | `configs/sam2.1/sam2.1_hiera_s.yaml` |
| [Base Plus](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt) | `configs/sam2.1/sam2.1_hiera_b+.yaml` |
| [Large](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt) | `configs/sam2.1/sam2.1_hiera_l.yaml` |

### SAM 3

Use Meta's [SAM 3 installation guide](https://github.com/facebookresearch/sam3#installation) on a CUDA workstation. The [video predictor](https://github.com/facebookresearch/sam3/blob/main/sam3/model/sam3_video_predictor.py) needs an NVIDIA GPU. This adapter uses the first visible GPU. Set `CUDA_VISIBLE_DEVICES` per process for independent workers.

Request access to [Meta's gated SAM 3 checkpoint](https://huggingface.co/facebook/sam3) and review the model terms. Download [sam3.pt](https://huggingface.co/facebook/sam3/tree/main) after approval. Use the original SAM 3 checkpoint for this adapter. The example assumes a compatible CUDA 12.8 system and a local copy of that file.

```sh
python3.12 -m venv "$HOME/.venvs/roto-sam3"
. "$HOME/.venvs/roto-sam3/bin/activate"
python -m pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'git+https://github.com/facebookresearch/sam3.git' \
  pillow einops opencv-python-headless pycocotools decord psutil
export ROTOISFUN_SAM3_CHECKPOINT="$HOME/models/sam3.pt"
```

## Run one pass

These are alternative first passes on a fresh project. For an existing project, substitute the revision reported by `rotoisfun inspect shot.roto`.

```sh
rotoisfun init shot.roto --source '/plates/bicycle.####.png' --first 1001 --fps 24
```

For SAM 2.1, supply left, top, right and bottom in full-resolution pixels from the top left of the first frame. Scale coordinates back to plate space if working from a thumbnail.

```sh
rotoisfun --register "sam2=$PWD/helpers/sam2.py" assist shot.roto \
  --revision 0 --helper sam2 --id subject --channel hero \
  --options '{"box":[240,180,960,730]}'
```

For SAM 3, name the subject. Check crossings for swaps or new instances.

```sh
rotoisfun --register "sam3=$PWD/helpers/sam3.py" assist shot.roto \
  --revision 0 --helper sam3 --id subject --channel hero \
  --options '{"text":"red bicycle"}'
```

For MCP, put the same `--register` argument before `mcp --root /path/to/shot`. Keep the project and every plate file under that root. Check `models` for the registered helper and call `assist` with `options` as a JSON object.

## Review and handoff

The helpers stage consecutive JPEG proxies in a private temporary directory and write grayscale masks using the original frame numbers. Movies start at decoded frame zero. Install FFmpeg for movies, DPX or EXR. Make a display-ready plate first for log or scene-linear footage if an explicit viewing transform is needed. Budget disk and GPU memory for the shot. Each invocation loads its own model. Preserve the project's hidden `.rotoisfun/` directory along with the project.

```sh
rotoisfun preview shot.roto --frame 1001 --channel hero --view overlay --output review.png
```

Check occlusions, the fastest motion and any empty frames. For editable splines, `trace` follows the largest exterior. Split disjoint components before tracing and handle holes separately. Review point motion and correct it before adding shutter blur.

```sh
rotoisfun trace shot.roto --revision 1 --raster subject --id contour --points 40 --mute-raster
```

## Verification

Run `python3 tests/test_sam.py` with NumPy and Pillow. FFmpeg enables the movie test. The tests exercise the JSON exchange, mask dimensions and numbering, instance union, isolated output and path checks using **mock predictors**. Real checkpoints and GPU inference were not tested. Before production, run a short representative clip in the actual model environment and inspect the resulting mattes.
