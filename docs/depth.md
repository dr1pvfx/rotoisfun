# Metric depth and grading masks

[Model tests](depth-benchmark.md) · [Windows setup](depth-windows.md) · [RTX PRO 6000 Blackwell tuning](blackwell.md) · [High-resolution roto](blackwell-roto.md)

**Windows and CUDA are untested.** Mac measurements are in the comparison. The following settings are available through the CLI, MCP and individual conform shots.

Ask the agent to read this guide and run a **dry run** before inference. Use `depth` for just the depth controls or add `depth_model` to `grade_prep` alongside people, beauty or supplied selections. Both accept the movie, image, numbered sequence and Resolve conform inputs from [grading prep](grading.md). No spline project is required.

> Prepare depth and beauty controls for this cut. Use our approved local model with the calibrated camera data on each shot. Preserve source RGBA. Show the raw and filtered depth alongside the near, mid and far masks before linking anything.

## Choose a source

Use existing registered Z when available. Model depth is an estimate of camera-axis distance in meters. It can fail on glass, hair, mirrors, projected images, thin foreground geometry, atmospheric effects and unfamiliar optics. Test scale against known distances. A distance mask alone cannot represent fractional hair coverage.

| Setting | Recommended use | Required local input |
| --- | --- | --- |
| `depth_source` | Existing rendered, captured or third-party metric Z | Aligned half or float EXR, positive meters in the active aperture |
| `vda-small` | Moving plates and grading silhouettes | [Metric Video Depth Anything Small](https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Small) |
| `v2-indoor`, `v2-outdoor` | Small single-frame baselines, indoor or driving scenes | [Hypersim Small, 20 m](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small) or [VKITTI Small, 80 m](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small) |
| `metric-anything` | High-detail monocular test on a calibrated hero frame | [MetricAnything Student DepthMap](https://huggingface.co/yjh001/metricanything_student_depthmap) and `depth_focal_px` |
| `depth_model:"da3-metric"` | Calibrated monocular input | [DA3METRIC-LARGE](https://huggingface.co/depth-anything/DA3METRIC-LARGE) and `depth_focal_px`. The model card lists Apache 2.0. |
| `depth-pro-2-s`, `depth-pro-2-b`, `depth-pro-2-l`, `depth-pro-2-h` | Joint video inference with overlapping windows. Start with S for a low-memory trial. H selects H+. | Matching [Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) checkpoint and either focal pixels or the separate focal estimator |
| `depth-pro` | Original Apple single-image estimator | Apple's [depth_pro.pt](https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt) |
| `depth-pro-hf` | Transformers version of the original single-image model | Local [apple/DepthPro-hf](https://huggingface.co/apple/DepthPro-hf) snapshot |

**Rights and deployment.** Apple's [Depth Pro 2 model license](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL) restricts the weights to noncommercial scientific research and academic development. It excludes product development and commercial exploitation. Do not select those weights for client work under that license. Check separate terms for [original Depth Pro](https://github.com/apple-aiml-research/ml-depth-pro#license), its [Transformers port](https://huggingface.co/apple/DepthPro-hf) and every dependency. Use a model approved for the intended work. This repository provides integration code. It includes no checkpoints, third-party model implementation or automatic weight downloads.

## Resolution and memory

- `depth_size` is the network target in pixels. Use multiples of 14. VDA accepts 224–1008 with a 322 default. V2 accepts 224–2016 with a 518 default. Both target the short side. VDA reduces its target for aspect ratios wider or taller than 1.78. DA3 accepts 224–2016 on the long side and defaults to 504. The upper bounds are input checks, not guarantees of memory or better output. Keep the plate focal value at the original active width. The worker records the actual network grid in `prediction_size`.
- `vda-small` accepts `depth_encoder_batch` from 1 to 32. The default 32 sends all images to the encoder at once. Try 4 when increasing size. This splits the independent image encoder and leaves the 32-frame temporal head intact. `depth_precision` defaults to `fp32`. The untested `bf16` and `fp16` modes require explicit `depth_device:"cuda"` and apply only to VDA inference. Both Z outputs always stay float32.
- Original Apple Depth Pro and MetricAnything use fixed 1536-square pyramids. Apple Depth Pro 2 uses its own presets. Network grid and EXR dimensions are separate. A 7680×4320 EXR can carry interpolated model predictions. Inspect them at the actual delivery scale.
- On a large machine try a short VDA A/B with `depth_size:518`, `depth_encoder_batch:4` and FP32. Test another precision only after checking FP32. Always inspect the Z scale and moving edges again after changing size.

## Roto and depth together

Start with `vda-small` on moving plates when smooth relative separation is more useful than exact scale. For calibrated shots compare with `da3-metric` on a few moving frames and a known distance. Check [the measured tradeoffs](depth-benchmark.md) before choosing. A moving-camera test and a stationary first frame answer different questions.

**Use roto to measure the subject.** Set `depth_hint` to an independent matte name from the conform or the active people/beauty preset. Each frame's `qc.jsonl` entry under `depth.hint` reports `p10_m`, `median_m`, `p90_m` and `samples` inside the original mask at coverage ≥ 0.5. Empty selections return null percentiles. Infinite sky is excluded. Read these statistics over the shot, check physical scale, then choose fixed grading bands for the cut. Recomputing grade thresholds every frame can cause pumping.

**Use depth to check the silhouette.** This opt-in pass adds two review layers. `depth_candidate.A` is a binary contour proposal. `depth_disagree.A` marks its changes against the original thresholded silhouette. Both use unfiltered `depth_raw.Z` and leave the artist's mask, the picture and both Z planes intact. When selecting a channel subset, include the desired layers explicitly. Use `depth_hint_radius` in active image pixels (default 6, range 1–32). It requires OpenCV. Use a smaller radius around narrow structures.

For each boundary pixel, compare nearby interior and exterior cores beyond the radius. The test abstains unless each has enough samples, the two log-depth means differ by more than log(1.1) and the difference exceeds three times their combined standard deviation. Only a pixel close to the opposite layer can flip. QC reports boundary, supported and changed pixel counts. Zero changes with little support means inconclusive evidence. The proposal is frame-local. Review it in motion, especially near partial occlusion, glass and reflections. Use accepted changes as trimap or tracking prompts. Preserve fractional alpha on curls, defocus and motion blur. Never feed an edge-snapped depth pass back as evidence for the same matte.

Here is a minimal local conform for a display-ready plate. Set the actual input encoding for camera sources.

```json
{"version":1,"fps":24,"shots":[
  {"id":"airplane","source":"plane.####.png","first":1001,"last":1016,
   "masks":{"aircraft":"coarse.####.png"}}
]}
```

Call MCP `depth` with the following fields. Check `ready`, missing dependencies and layers, then set `dry_run` to false with a fresh output. For a background job pass the same settings to `submit_grade_prep` with `preset:"depth"`.

```json
{"conform":"edit.json","display_ready":true,"depth_model":"vda-small",
 "depth_hint":"aircraft","depth_hint_radius":6,"dry_run":true,"output":"check-v1"}
```

```sh
rotoisfun depth --conform edit.json --display-ready --depth-model vda-small \
  --depth-hint aircraft --depth-hint-radius 6 --dry-run
```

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

- **Video Depth Anything.** Use the [tested upstream checkout](https://github.com/DepthAnything/Video-Depth-Anything/tree/4f5ae23172ba60fd7bc11ef671cca678842c7072). Install torch, torchvision, OpenCV, einops, easydict and tqdm. Make the checkout root importable by the worker. Put [metric_video_depth_anything_vits.pth](https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Small/resolve/main/metric_video_depth_anything_vits.pth) at the model root. By default the adapter runs the metric network at a nominal short side of 322 px to reduce memory, buffers 32 frames, reuses ten keyframes and blends eight overlapping predictions. The window and overlap are fixed. Short clips still pay for a full window. Verify full-resolution edges and multi-window seams for the delivery.
- **Depth Anything V2.** Use torch, torchvision, OpenCV and the [metric_depth subdirectory](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth). The repository root exposes a same-named relative model. Put [depth_anything_v2_metric_hypersim_vits.pth](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small/resolve/main/depth_anything_v2_metric_hypersim_vits.pth) or [depth_anything_v2_metric_vkitti_vits.pth](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small/resolve/main/depth_anything_v2_metric_vkitti_vits.pth) at the model root. Both V2 presets and VDA verify official file hashes before loading because relative weights can have identical shapes. None of these three presets accepts focal length.
- **MetricAnything.** Use the [tested student code](https://github.com/metric-anything/metric-anything/tree/616a5e6762f5fc40d1a4ef990fee04c800532f59/models/student_depthmap) with torch, torchvision and NumPy. Put the official [student_depthmap.pt](https://huggingface.co/yjh001/metricanything_student_depthmap/resolve/main/student_depthmap.pt) at the model root. Register the two trusted paths shown below in a dedicated venv. The adapter verifies the checkpoint, loads the local architecture and uses BF16 on MPS or compatible CUDA, otherwise FP32. It requires calibrated focal pixels. Check the upstream dependencies and DINOv3 terms. The upstream demo requirements pin an older torch version. Keep those separate from a Blackwell environment.
- **Depth Anything 3.** Install [the upstream package](https://github.com/ByteDance-Seed/Depth-Anything-3#installation) with its dependencies and safetensors. Put the metric snapshot's `config.json` and `model.safetensors` in `da3-metric/`. The adapter uses the installed metric preset at default processing resolution 504. It rescales the input focal length to the prediction grid, applies the [published metric calibration](https://github.com/ByteDance-Seed/Depth-Anything-3#-faq), then returns full plate dimensions. The worker loads the installed metric network directly to avoid unrelated 3D exporters and their native libraries. For large sky fills it uses the full non-sky 99th percentile to remove random sampling variation. Relative or nested models need different scale handling.
- **Depth Pro 2.** Install Apple's [Python package](https://github.com/apple-aiml-research/ml-depth-pro-2) in this environment. The tested upstream API is at [aa389cb](https://github.com/apple-aiml-research/ml-depth-pro-2/tree/aa389cbb0b74341664ed663a0966c859905cd6c0). Use the official files below with the original download names, or the shorter names. Keep a single file per size.
- **Original Apple.** Install [ml-depth-pro](https://github.com/apple-aiml-research/ml-depth-pro) and place `depth_pro.pt` at the model root. For MPS the worker uses FP16 and processes the 35 independent pyramid patches in groups of five, preserving intermediate activations and their order. The tested implementation is [9e65e4d](https://github.com/apple-aiml-research/ml-depth-pro/tree/9e65e4dbe9568d23c546fcec53302b10445e109e).
- **Transformers.** Install torch, torchvision, Pillow, safetensors and a [Transformers release supporting DepthPro](https://huggingface.co/docs/transformers/model_doc/depth_pro). Put `config.json`, `preprocessor_config.json` and `model.safetensors` under `depth-pro-hf/`.

For VDA, V2 or MetricAnything, add the relevant trusted path to the isolated environment. The worker starts Python in isolated mode, which ignores `PYTHONPATH`. Replace the paths below with the actual checkouts. Run only the line for each installed model.

```sh
SITE=$("$ROTOISFUN_GRADE_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' /trusted/Video-Depth-Anything > "$SITE/rotoisfun-vda.pth"
printf '%s\n' /trusted/Depth-Anything-V2/metric_depth > "$SITE/rotoisfun-v2.pth"
STUDENT=/trusted/metric-anything/models/student_depthmap
printf '%s\n' "$STUDENT" "$STUDENT/network" > "$SITE/rotoisfun-ma.pth"
```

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
