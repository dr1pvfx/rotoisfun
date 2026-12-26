# Metric depth and grading masks

Ask the agent to read this guide and run a **dry run** before inference. Use `depth` for just the depth controls or add `depth_model` to `grade_prep` alongside people, beauty or supplied selections. Both accept the movie, image, numbered sequence and Resolve conform inputs from [grading prep](grading.md). No spline project is required.

> Prepare depth and beauty controls for this cut. Use our approved local model with the calibrated camera data on each shot. Preserve source RGBA. Show the raw and filtered depth alongside the near, mid and far masks before linking anything.

## Choose a source

Use existing registered Z when available. Model depth is an estimate of camera-axis distance in meters. It can fail on glass, hair, mirrors, projected images, thin foreground geometry, atmospheric effects and unfamiliar optics. Test scale against known distances. A distance mask alone cannot represent fractional hair coverage.

| Setting | Recommended use | Required local input |
| --- | --- | --- |
| `depth_source` | Existing rendered, captured or third-party metric Z | Aligned half or float EXR, positive meters in the active aperture |
| `depth_model:"da3-metric"` | Calibrated monocular input | [DA3METRIC-LARGE](https://huggingface.co/depth-anything/DA3METRIC-LARGE) and `depth_focal_px`. The model card lists Apache 2.0. |
| `depth-pro-2-s`, `depth-pro-2-b`, `depth-pro-2-l`, `depth-pro-2-h` | Joint video inference with overlapping windows. Start with S for a low-memory trial. H selects H+. | Matching [Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) checkpoint and either focal pixels or the separate focal estimator |
| `depth-pro` | Original Apple single-image estimator | Apple's [depth_pro.pt](https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt) |
| `depth-pro-hf` | Transformers version of the original single-image model | Local [apple/DepthPro-hf](https://huggingface.co/apple/DepthPro-hf) snapshot |

**Rights and deployment.** Apple's [Depth Pro 2 model license](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL) restricts the weights to noncommercial scientific research and academic development. It excludes product development and commercial exploitation. Do not select those weights for client work under that license. Check separate terms for [original Depth Pro](https://github.com/apple-aiml-research/ml-depth-pro#license), its [Transformers port](https://huggingface.co/apple/DepthPro-hf) and every dependency. Use a model approved for the intended work. This repository provides integration code. It includes no checkpoints, third-party model implementation or automatic weight downloads.

## Local setup

Choose an isolated Python environment per compatible set of models. Start with Python 3.11 and install NumPy, OpenImageIO and OpenColorIO. Install OpenCV for motion filtering. Install one OpenCV distribution per environment. Install [beauty dependencies](grade-beauty.md) in the same interpreter for combined passes. FFmpeg and ffprobe are needed for movies.

```sh
python3.11 -m venv "$HOME/roto-depth"
export ROTOISFUN_GRADE_PYTHON="$HOME/roto-depth/bin/python"
export ROTOISFUN_DEPTH_MODELS="$HOME/roto-depth/models"
"$ROTOISFUN_GRADE_PYTHON" -m pip install numpy OpenImageIO opencolorio opencv-python-headless
mkdir -p "$ROTOISFUN_DEPTH_MODELS"
```

Choose the appropriate upstream package and PyTorch build for the device. The directory below is relative to `ROTOISFUN_DEPTH_MODELS`. Alternatively start the CLI or MCP server with `--depth-models /trusted/models`. Without a dedicated depth directory, the grading model directory is used. Keep weights outside the workspace. A tool request cannot specify a model path, repository or executable.

- **Depth Anything 3.** Install [the upstream package](https://github.com/ByteDance-Seed/Depth-Anything-3#installation) with its dependencies and safetensors. Put the metric snapshot's `config.json` and `model.safetensors` in `da3-metric/`. The adapter uses the installed metric preset at processing resolution 504. It rescales the input focal length to the prediction grid, applies the [published metric calibration](https://github.com/ByteDance-Seed/Depth-Anything-3#-faq), then returns full plate dimensions. Relative or nested models need different scale handling.
- **Depth Pro 2.** Install Apple's [Python package](https://github.com/apple-aiml-research/ml-depth-pro-2) in this environment. The tested upstream API is at [aa389cb](https://github.com/apple-aiml-research/ml-depth-pro-2/tree/aa389cbb0b74341664ed663a0966c859905cd6c0). Use the official files below with the original download names, or the shorter names. Keep a single file per size.
- **Original Apple.** Install [ml-depth-pro](https://github.com/apple-aiml-research/ml-depth-pro) and place `depth_pro.pt` at the model root.
- **Transformers.** Install torch, torchvision, Pillow, safetensors and a [Transformers release supporting DepthPro](https://huggingface.co/docs/transformers/model_doc/depth_pro). Put `config.json`, `preprocessor_config.json` and `model.safetensors` under `depth-pro-hf/`.

| Depth Pro 2 files | Apple .pt download | Alternative snapshot |
| --- | --- | --- |
| S | [depthpro2-s.pt](https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-s-bgcc6f8bg3.pt) | [DepthPro2-S](https://huggingface.co/apple/DepthPro2-S) |
| B | [depthpro2-b.pt](https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-b-xb7m9egktw.pt) | [DepthPro2-B](https://huggingface.co/apple/DepthPro2-B) |
| L | [depthpro2-l.pt](https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-l-tegstu7fim.pt) | [DepthPro2-L](https://huggingface.co/apple/DepthPro2-L) |
| H+ | [depthpro2-h.pt](https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-h-eivtm5w7m5.pt) | [DepthPro2-H](https://huggingface.co/apple/DepthPro2-H) |
| Optional focal estimator | [depthpro2-fov.pt](https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-fov-ew55zg4kq7.pt) | [DepthPro2-focal](https://huggingface.co/apple/DepthPro2-focal) |

For a local safetensors installation, put `model.safetensors` in `depthpro2-s/`, `depthpro2-b/`, `depthpro2-l/` or `depthpro2-h/`. For estimated focal length, also supply `depthpro2-fov/model.safetensors`. Safetensors take priority when both formats exist. The adapter only uses local presets and files. Only load trusted checkpoints. Use `depth_device` set to `auto`, `cuda`, `mps` or `cpu`. Device and package support varies. Test a short range to verify the actual load. A dry run checks layout and package availability without allocating the network.

## CLI and MCP

An existing EXR sequence needs no inference model. Use `depth_channel` for another Z plane and `depth_first` when its numbering starts at a different frame. The first Z frame maps to the first delivered plate frame. Display windows and pixel aspect must match. Use original plates in all commands. See [color management](color.md) for log and HDR input.

```sh
rotoisfun depth --source 'plates/shot.####.exr' --first 1001 --last 1048 \
  --depth-source 'cg/z.####.exr' --depth-first 1 --depth-channel Z \
  --depth-near 2 --depth-far 8 --depth-feather 0.25 --output depth-v1

rotoisfun depth --source shot.mov --first 0 --last 15 \
  --depth-model da3-metric --depth-focal-px 1810 --dry-run

rotoisfun grade-prep --conform edit.json --preset beauty --mode masks \
  --depth-model da3-metric --output grade-v1
```

The last example expects calibrated `depth_focal_px` on each shot in `edit.json`. Replace the example distances and focal length with actual shot values. Use `models` to inspect `depth_models`. For MCP call `depth` with the following fields to preflight a research clip.

```json
{"source":"shot.mov","first":0,"last":31,"depth_model":"depth-pro-2-s","depth_window":16,"depth_overlap":4,"dry_run":true}
```

Check `ready`, `missing_depth`, `preview[].depth`, `preview[].view` and disk estimates. Once reviewed, omit `dry_run` and set a new `output`. For background jobs use `submit_grade_prep` with `preset:"depth"` and poll `solve_status`. Per-shot depth options override global settings in a conform. Use separate shots for changes in focal length, geometry or source encoding. Add `cuts` with the first source frame of each new segment inside a long shot. Include handles in the review. Use `mode:"masks"` for external Resolve mattes without original picture. The default `mode:"source"` retains decoded RGBA at the requested precision. Select `bits:32` for float source fidelity.

## Review and calibrate

- **Metric Z.** `Z` is processed camera-axis distance. `depth_raw.Z` retains the model or input Z before optional post-filtering. Both are always FLOAT even alongside HALF RGBA. Zero denotes missing depth outside the aperture or display. Positive infinity from sky becomes 1,000,000 meters and is counted in QC. Reject zero, negative and NaN inputs in the active aperture. Never apply OCIO to depth or coverage.
- **Distance controls.** `depth_near.A`, `depth_mid.A` and `depth_far.A` form a linear partition over the active picture. Transitions default to 2 m and 8 m with a 0.25 m half-width on either side. Use zero feather for sharp bands. These controls can be selected in [Resolve](resolve.md) or sent as RGB packs. The meter channels stay in the master.
- **Lens.** For square-pixel, undistorted plates supply `depth_focal_px` at the input resolution after any resize. There is no automatic conversion from lens millimeters. Depth Pro 2 uses one focal estimate for a stream when given its FOV model. Original Depth Pro can estimate each frame independently. Prefer a calibrated value to avoid scale changes on fixed lenses. For anamorphic footage prepare aligned square-pixel plates or supply registered Z.
- **Stability.** Depth Pro 2 uses buffered inference by default with 16 frames and 4 overlapping. Shorten `depth_window` and `depth_overlap` together for memory pressure. A fresh stream starts at every shot, explicit cut or detected hard change. Automatic cuts are heuristic. Single-frame adapters default to `depth_strength:0.6` for motion-compensated filtering. Video and supplied EXRs default to 0. Filtering uses bidirectional flow with color and depth checks. Inspect for lag and disocclusions. Reduce strength if true movement is damped.
- **Inspection.** Read `qc.jsonl` for focal source, min and max meters, temporal support, resets and corrections. Compare `Z` and `depth_raw.Z` across cuts and moving silhouettes. Use `grade_preview` with `channels:["Z","depth_raw.Z","depth_near","depth_mid","depth_far"]`. Fix `depth_range:[0.5,50]` across the review. The log preview maps the first distance to white and the second to black. Default distances are 0.25 and 100 meters. Reported Z statistics remain in meters.

```sh
rotoisfun grade-preview --exr depth-v1/shot_0001/master/shot_0001_master.1001.exr \
  --channel Z --channel depth_raw.Z --channel depth_near --channel depth_mid \
  --channel depth_far --depth-range 0.5 50 --output depth-review.png
```
