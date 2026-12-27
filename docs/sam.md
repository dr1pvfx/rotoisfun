# Local SAM video helpers

Choose [SAM 2.1](../helpers/sam2.py) to follow one subject from boxes, foreground and background clicks or a seed matte on chosen frames. When tracking drifts, try [independent frame solves](#solve-sam-21-frames-independently) with animated boxes and clicks. Choose [SAM 3](../helpers/sam3.py) to match a short noun phrase and follow all matches or specific instances. Run separate passes with distinct IDs and channels for subjects that must stay separate. Check the selected frame for an unambiguous view of the subject before placing a prompt.

Both adapters create **binary** grayscale PNGs. SAM 2.1 thresholds mask logits at zero. SAM 3 uses the predictor's binary masks. Neither output estimates foreground opacity for hair, defocus or semitransparency. Keep suitable soft mattes for those edges and use the SAM result as a selection or core.

## Environment

Run these examples from the rotoisfun checkout in a POSIX shell. Set up only the helper you want, using its own Python environment. Each helper uses the first `python3` on the process PATH. Keep model checkouts and weights outside the project. Set checkpoint and configuration variables on the CLI or MCP process. Only register executable scripts you trust.

### SAM 2.1

The [upstream installation instructions](https://github.com/facebookresearch/sam2#installation) cover Python 3.10+, PyTorch 2.5.1+ and torchvision 0.20.1+. Install a matching [PyTorch build](https://pytorch.org/get-started/locally/) for your hardware. Check the [SAM 2.1 Large model card and terms](https://huggingface.co/facebook/sam2.1-hiera-large) before running this example.

```sh
python3.12 -m venv "$HOME/.venvs/roto-sam2"
. "$HOME/.venvs/roto-sam2/bin/activate"
python -m pip install torch torchvision
python -m pip install 'git+https://github.com/facebookresearch/sam2.git'
mkdir -p "$HOME/models"
export ROTOISFUN_SAM2_CHECKPOINT="$HOME/models/sam2.1_hiera_large.pt"
curl --fail --location --output "$ROTOISFUN_SAM2_CHECKPOINT" \
  https://huggingface.co/facebook/sam2.1-hiera-large/resolve/main/sam2.1_hiera_large.pt
```

The default device is CUDA where available and CPU otherwise. Override with `ROTOISFUN_SAM2_DEVICE=cpu` for CPU inference. When building without CUDA, set `SAM2_BUILD_CUDA=0` before installing SAM 2. This skips its optional CUDA extension.

Match the [checkpoint to the packaged configuration](https://github.com/facebookresearch/sam2/blob/main/sam2/build_sam.py). The Large configuration is the default.

| Meta checkpoint | `ROTOISFUN_SAM2_CONFIG` |
| --- | --- |
| [Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny/resolve/main/sam2.1_hiera_tiny.pt) | `configs/sam2.1/sam2.1_hiera_t.yaml` |
| [Small](https://huggingface.co/facebook/sam2.1-hiera-small/resolve/main/sam2.1_hiera_small.pt) | `configs/sam2.1/sam2.1_hiera_s.yaml` |
| [Base Plus](https://huggingface.co/facebook/sam2.1-hiera-base-plus/resolve/main/sam2.1_hiera_base_plus.pt) | `configs/sam2.1/sam2.1_hiera_b+.yaml` |
| [Large](https://huggingface.co/facebook/sam2.1-hiera-large/resolve/main/sam2.1_hiera_large.pt) | `configs/sam2.1/sam2.1_hiera_l.yaml` |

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

For a first-frame SAM 2.1 box, supply left, top, right and bottom in full-resolution pixels from the top left. Scale coordinates back to plate space if working from a thumbnail.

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

## Pick SAM 3 instances on a reference frame

For example, to follow the first and third cyclists from the left at frame 1012, use the following as MCP `assist.options`, CLI `--options` or the `options` of a `sam3` selector.

```json
{"text":"cyclist","frame":1012,"indices":[0,2],"score_threshold":0.65}
```

- Only `text` is required. Without `indices`, the result combines all matches, including later entrants.
- `frame` is an absolute integer project frame. It defaults to the first frame. The adapter uses [Meta's propagation API](https://github.com/facebookresearch/sam3/blob/main/sam3/model/sam3_base_predictor.py) in both directions from a middle frame, forward from the first or backward from the last. The text applies throughout the shot. Use a single continuous segment with an explicit reference frame. Across cuts, omit `frame` to start each segment at its first frame, or run the segments separately.
- `indices` are distinct zero-based positions among [the reference detections](https://github.com/facebookresearch/sam3/blob/main/sam3/model/sam3_video_inference.py), sorted by horizontal box center with object ID as the tie-breaker. The adapter selects IDs once, before score filtering. A missing reference index is an error. When a selected ID disappears, the adapter leaves its pixels empty. Review crossings, occlusions and returns because the model can switch IDs.
- `score_threshold` keeps instances whose reported `out_probs` score meets or exceeds the specified value in [0, 1]. Omit it to keep all scores returned by SAM 3. This is an object score and may stay constant through multiple frames. An aggressive threshold can cause holes or dropouts. Inspect the mask before refining its edges. A pass with no foreground anywhere fails.

## Start SAM 2.1 in the middle and correct another frame

Use one prompt or a `keyframes` array for the same object. The adapter supplies the prompts in chronological order to [Meta's video predictor](https://github.com/facebookresearch/sam2/blob/main/sam2/sam2_video_predictor.py). It propagates forward from the earliest conditioning frame, then backward from there to the start. Only one result is kept at the starting frame. This covers the full range without doing a two-way average.

- `frame` is an absolute integer project frame. A single prompt defaults to the first frame. Each entry in `keyframes` needs a unique frame.
- Supply `box`, or nonempty `points` with corresponding `labels`, or both. Points are `[x,y]` pixel pairs. Mark foreground with 1 and background with 0. Check the actual coverage near each click.
- Alternatively use `mask` with an existing luma raster ID on that frame. Use a matching grayscale PNG8 or PNG16, either a still or a sequence. Values at least 128 or 32768 respectively become foreground. Each mask is a prompt. Keep the original alpha for compositing and use a later artist correction to enforce exact coverage if needed. A mask and clicks cannot share one conditioning frame.
- `assist` operates on the entire project. Separate cuts before propagation. In the [staged pipeline](refinement.md), each continuous visible segment receives only its own entries from `keyframes`. Include at least one key per segment. Place points and boxes relative to the actual padded crop origin when cropping inference.

For example, identify the cyclist with a box and clicks at 1012 and re-establish identity with points at 1032. This example assumes both frames are within the shot.

```json
{
  "keyframes": [
    {"frame":1012,"box":[240,180,960,730],"points":[[481,294],[311,214]],"labels":[1,0]},
    {"frame":1032,"points":[[701,316],[744,260]],"labels":[1,0]}
  ]
}
```

Use the object as MCP `assist.options` or pass it as JSON to CLI `--options`. To start from an existing raster named `guide`, the single-prompt form is `{"frame":1012,"mask":"guide"}`.

To condition from an editable channel instead, the following `refine` recipe stages the channel `rough` as a private seed raster. Choose an unused base channel for the generated selector. For multiple conditioning frames within the same recipe, use `"mask":"seed"` in each mask entry of `options.keyframes`.

```json
{
  "selector": {"helper":"sam2", "seed":"rough", "options":{"frame":1012}},
  "passes": [{"mode":"guided"}]
}
```

## Solve SAM 2.1 frames independently

The default video tracker carries information across frames. If it keeps grabbing a nearby object, try `"manual":true` in MCP `assist.options`, CLI `--options` or `refine` → `selector.options`. This uses [Meta's image predictor](https://github.com/facebookresearch/sam2/blob/main/sam2/sam2_image_predictor.py) to solve each frame from its own prompts. A bad mask on one frame cannot propagate into the next.

```json
{
  "manual": true,
  "batch_size": 2,
  "keyframes": [
    {"frame":1012,"box":[240,180,960,730],"points":[[481,294],[311,214]],"labels":[1,0]},
    {"frame":1032,"box":[460,202,1180,752],"points":[[701,316],[531,236]],"labels":[1,0]}
  ]
}
```

- Animate a box, clicks or both. Use the same controls on every key, keeping the clicks in corresponding order with identical labels. Leave out `mask` and `selector.seed`.
- Coordinates interpolate linearly. At 1022 the first click above lands at `[591,305]`. The nearest key holds before 1012 and after 1032. A single key holds for the whole interval. In `refine`, supply a key for each continuous visible segment.
- `batch_size` controls how many images the model encodes together. It accepts integers from 1 to 8, defaults to 2 and applies only in manual mode. Use 1 for lower peak memory.
- Check the interpolated prompts at changes of direction. Add a key where a click would leave the subject or cross a distractor. Independent solves can flicker. Review the [temporal checks and edge stabilization](refinement.md) before approving the matte.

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

Run `python3 tests/test_sam.py` with NumPy and Pillow. FFmpeg enables the movie test. The tests exercise the JSON exchange, mask dimensions and numbering, prompt interpolation and holds, batching, reverse propagation, ID selection through crossings, score filtering, isolated output and path checks using **mock predictors**.

Separate CPU checks used [Meta's SAM 2.1 code at revision `2b90b9f`](https://github.com/facebookresearch/sam2/tree/2b90b9f).

- With the trained Hiera-Tiny checkpoint, both the video tracker and manual mode processed three 960 × 540 frames of [Ivan S's daylight portrait](https://www.pexels.com/video/a-woman-with-curly-hair-looking-at-the-camera-8488865/) through `rotoisfun refine`. Boxes and clicks on frames 1001 and 1003 selected the subject. Manual mode encoded two frames together and the third separately. Both runs passed face, clothing and background spot checks through guided refinement and stabilization. Some fine curls fell outside the manual selection. For a hair deliverable, widen the trimap around those strands and inspect the output of a dedicated matting pass.
- With random initialization, a 157 × 89 synthetic sequence exercised a PNG16 seed at 1002, a box and clicks at 1003 and reverse propagation to 1001. A separate manual run used combined box and point keys. Both returned three full-sized binary masks.

These runs skipped Meta's optional CUDA hole filling. GPU inference and trained SAM 3 remain unverified. Run a short representative clip in the actual research environment.
