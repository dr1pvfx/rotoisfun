# Camera tracking, lens calibration and scene reconstruction

> **Research only.** All RotoIsFun workflows are restricted to noncommercial research. This includes the default solver. Review the [project license](../LICENSE.md) before use.

> Track the background of this uncut plate. Keep the hero car and driver out of the camera solve. Use their mattes to build separate moving surfaces. Give me the undistort and redistort maps, a clean road, the camera, and a projected scene. Show me the weakest frame and tell me what fixed the scale.

Start with `matchmove` and `dry_run: true`. For a long shot, use `submit_matchmove` and poll `solve_status` on the same live MCP connection. Each job has an isolated worker and a new output directory. Multiple jobs share the machine's RAM, VRAM and disk. Plan from the reported `scratch_bytes` plus room for maps, plates, geometry and models. For CLI field names run `rotoisfun matchmove --help`. For the MCP schema run `rotoisfun schema matchmove`.

## Setup

Build the Rust CLI with `cargo build --release --locked`. The matchmove worker uses NumPy, OpenCV, SciPy, OpenImageIO and OpenColorIO. Use an isolated environment with Python 3.11 or newer. Movie sources also need FFmpeg and ffprobe. No trained weights are needed for measured Z or monocular tracking.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy scipy opencv-python-headless OpenImageIO opencolorio
target/release/rotoisfun --grade-python "$PWD/.venv/bin/python" \
  --blender /absolute/path/to/blender mcp --root /show/shots
```

Omit `--blender` unless writing native Blender or Alembic files. On Windows use the environment's `Scripts/python.exe`. Configure additional read-only plate directories with `--grade-media`, the local model bank with `--depth-models`, and the show color config with `--ocio-config`. Executables are trusted startup settings. The MCP client can request file formats and registered models. It cannot provide a program or script to execute.

## Movie to USD and MaterialX

For one continuous, constant-rate SDR shot with a moving camera and static detail, run

```sh
rotoisfun --grade-python "$PY" video-scene --source take.mov --output set-v001
```

Open `set-v001/scene.usda` and keep the directory together. The default uses the ordinary matchmove solver with no neural weights. Give it a measured `--baseline-m` if you have one. Use `--frames 12` to pilot the first twelve frames. For lens calibration, EXRs, roto channels, measured depth or managed color, use the full `matchmove` command with `--format materialx` or MCP `formats: ["materialx"]`. This format includes USD. Combine it with other formats as needed. Plain `usd` keeps the original behavior. A camera without supported textured geometry cannot produce a MaterialX export.

Every textured surface has an embedded MaterialX Standard Surface and a USD Preview Surface fallback. The separate `looks.mtlx` document has matching material assignments and relative texture paths. The graph samples the mesh's `st` coordinates, reads color as sRGB and extracts opacity from alpha. The projection includes the original lighting. Emission starts at 1, base and specular at 0. For a relighting test reduce emission and raise base. Review highlights and shadows before using that color as albedo. A single plate does not determine physical roughness, metallic, transmission or an independent light rig.

### Learned scenes and moving subjects

Before running [4DAnything](https://4danything.github.io/), review the [installation instructions](https://github.com/nathalie000/4DAnything) and the model terms below. Request gated access on Hugging Face and wait for approval before downloading. Keep weights outside the repository. Only the local CLI accepts model and cache paths.

| Hugging Face model | Required files | Terms |
| --- | --- | --- |
| [ncc2/4DAnything](https://huggingface.co/ncc2/4DAnything) | `ss.pt`, `slat.pt`, `decoder.pt` | [Checkpoint license](https://huggingface.co/ncc2/4DAnything/blob/main/LICENSE) |
| [facebook/sam-3d-objects](https://huggingface.co/facebook/sam-3d-objects) | The `checkpoints/` directory | [SAM License](https://huggingface.co/facebook/sam-3d-objects/blob/main/LICENSE) |
| [facebook/VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) | `vggt_omega_1b_512.pt` | [FAIR Noncommercial Research License](https://huggingface.co/facebook/VGGT-Omega/blob/main/LICENSE.txt) |

**The VGGT-Omega restriction covers its outputs and results too.** Keep those results out of commercial work. Check the terms for each additional dependency. Never select an untrusted executable, model checkout or cache.

Use the authors' Linux CUDA environment, including their editable package and submodule, with the grading packages above. The tested upstream revision is `991f843e801118d13b226ad2b7a6b761d79027e9`. Prepare the official checkpoints, object-scale workspace, DINOv2 ViT-L/14 with registers and the cached VGGT-Omega 1B 512 checkpoint. Install `usd-core==26.11` in the exporting interpreter for native Gaussian splats. On Rocky 9 the prebuilt PyTorch3D wheel required newer glibc. A local build of v0.7.9 provided the required transforms. If PyTorch3D lacks CUDA support for nearest neighbors, the decoder falls back to an exact, chunked distance search in PyTorch on the GPU. Use a short clip first. The authors specify 24 GB of GPU memory for 32 frames. Other GPU users and scene complexity affect the actual limit.

```sh
rotoisfun --grade-python "$GPU_PY" video-scene --source take.mp4 --frames 10 \
  --backend 4danything --model "$A4D" --masks car-masks --output car-v001
```

Use one subject per run. Supply exactly one binary mask per selected frame in filename order. For automatic segmentation prepare SAM 2.1 Hiera Large and BiRefNet in advance, or use `--prompt dog` with SAM 2.1 and Grounding DINO Base. The Hugging Face loader runs offline. Other upstream loaders may fetch uncached dependencies. Start with supplied masks for repeatability. Feature extraction processes one image at a time to reduce memory use. Completed encoders and shape networks move to CPU before appearance inference. Cross-frame inference still sees the entire sequence.

- `4danything` uses VGGT-Omega to recover the scene cameras and depth. The [paper's object model](https://arxiv.org/html/2612.02443v1) predicts canonical appearance, deformation and placement in camera space. The exporter composes these transforms into the first camera's world, retaining all Gaussian centers, orientations, scales, opacity and degree-zero appearance in `subject.usdc`. Choose the `subject` variant on `/Matchmove`. The textured `surface` proxy is the default when supported. Select `splats` in a compatible renderer for the learned object. If the tracked proxy fails, a separate mesh uses that frame’s own mask, depth and color where supported. Check `single_frame_meshes` and any remaining `uncovered_frames` in `report.json`. These individual surfaces have no cross-frame correspondence. Inspect the clean plate, coverage and unresolved holes.
- `vggt-omega` runs only the camera and depth stage from that installation. `vggt` uses a separate editable [VGGT](https://github.com/facebookresearch/vggt) installation and `--model /path/to/model.safetensors` from [VGGT-1B](https://huggingface.co/facebook/VGGT-1B). Without a holdout, moving pixels can contaminate the static projection.
- Learned inputs use OpenCV SDR decoding, square-pixel frames up to 854 pixels on the long edge and aspect ratios between 1:2 and 2:1. Select 2–64 frames without cuts. Timing starts at zero. Use the ordinary solver for log footage, anamorphic distortion and calibrated lenses. Estimated intrinsics are resampled into a fixed square-pixel gate. The animated EXR pull maps encode that change of gate. The saved lens profile uses squeeze for the ratio of estimated focal lengths. It makes no claim about the physical lens.
- `depth/depth.####.exr` stores rectified camera-axis float Z, zero for unsupported samples. `solution.json` records scale. Without an endpoint measurement all positions and depths use relative units. Supplying `--baseline-m` scales translations, meshes, splats and Z together. Even with that constraint predicted depth is approximate.
- For separate inference and export, run `"$GPU_PY" helpers/mm_infer.py` with the same source, model and backend options and a fresh cache output. Transfer the cache intact. Run `rotoisfun --grade-python "$PY" video-scene --backend cache --source cache-dir --output scene-v001`. For an original unstrided 4DAnything clip directory supply `--fps` explicitly. A combined learned run retains the model output under `cache/`. It contains input frames, masks when applicable, and large intermediate files. Keep those private.

### Research camera comparison

The [comparison script](../skills/rotoisfun-dev/scripts/benchmark_video_scene.py) takes every third frame of the pinned 70-pair TUM office sample. The 24 selected 640 × 480 frames span the same 35.097 cm endpoint displacement. It checks every learned cache against the decoded RGB pixels before scoring. The truth is the optical camera interpolated from motion capture. Each trajectory is anchored at the first pose. All monocular methods get the same endpoint distance. Sensor Z sets its own scale. The full trajectory is never fitted to truth.

| Method | Center RMS, mm | Rotation RMS, degrees | Maximum center error, mm |
| --- | ---: | ---: | ---: |
| Matchmove, automatic lens | 7.46 | 0.657 | 14.43 |
| Matchmove, calibrated | 7.58 | 0.212 | 16.52 |
| Matchmove, calibrated + sensor Z | 5.82 | 0.145 | 9.16 |
| VGGT-1B | 6.06 | 0.224 | 10.16 |
| 4DAnything camera stage, VGGT-Omega 1B 512 | 4.11 | 0.093 | 8.59 |

This is a local integration check on one short indoor sequence. It measures camera motion only. It cannot rank object deformation, material accuracy or unseen surfaces. The 512 checkpoint is the authors' inference choice. Use the separate reproduction checkpoint for formal model comparisons. On an RTX 3090 the VGGT and Omega inference runs took 19.1 and 34.8 seconds including load, decode and cache writing. The ordinary Mac workers took about 0.8–1.4 seconds including export. The hardware and timing boundaries differ.

The result reversed on the synthetic moving-car dolly from the matchmove smoke test. Both solvers received the same ten 512 × 320 RGB frames from the 4DAnything precompute directory, with a measured 45 cm baseline. The true motion is 5 cm along X per frame without rotation. Automatic matchmove measured 0.26 mm and 0.007 degrees RMS. The 4DAnything camera stage measured 92.61 mm and 0.411 degrees. The foreground mask was used for object reconstruction only. Keep the classical solver as the default.

```sh
BENCH=skills/rotoisfun-dev/scripts/benchmark_video_scene.py
"$PY" "$BENCH" prepare office.bag pilot
"$GPU_PY" helpers/mm_infer.py --source pilot/office.mkv --output omega --backend vggt-omega --model "$A4D"
"$GPU_PY" helpers/mm_infer.py --source pilot/office.mkv --output vggt --backend vggt --model "$VGGT"
"$PY" "$BENCH" score pilot --bin "$BIN" --cache omega --cache vggt
```

Read `pilot/comparison/scores.json` beside all five scene directories.

## Pick the inputs

1. **Split at cuts, speed changes or optical discontinuities.** Use original frames with constant timing, no post stabilization, burns or animated crops. Confirm left/right eye, squeeze, filmback, focal length, lens grid, filter stack, focus and timecode. Inspect the first, middle and last frames. Track a fixed Rec.709 SDR view, with `input_space` for log or scene-linear media, or `display_ready` for finished SDR. Use `guide color` when tags are ambiguous.
2. **Identify the static set.** Track well-distributed corners at multiple depths. Roto foreground people, vehicles, changing screens, water, shadows and moving reflections. Use a little margin around blurred edges. If background is scarce, extend the visible interval or add independently measured depth. A matte attached to a moving actor always excludes it from camera tracking.
3. **Choose the scale evidence.** Prefer registered camera-axis Z in **meters** and matching display windows, pixel aspect and frame numbering. Zero, NaNs, infinity and values at or above 1,000,000 mean no measurement. Convert radial range, disparity or inverse depth first. For no Z use parallax from static features and, if known, `baseline_m`, the straight-line separation of the first and last camera centers. This rescales every pose, point and depth together. A return to the same camera position cannot determine scale.
4. **Calibrate before solving.** Prefer lens measurements or a checkerboard at the capture setting. When unknown, review both distortion and focal assumptions below. Pilot a difficult range with `camera_only: true`. Compare the first, last and high-error frames. Extend only after checking inliers and geometry.
5. **Select the projection frame.** Prefer sharp texture, minimal obstruction and a camera close to the desired view. Supply its absolute `reference` frame. Default is the middle frame. Set `clean: true` to replace masked areas from the shot, and `plates: true` to keep the floating-point plate encoding. Strip the camera-only option for reconstruction.

### Example MCP arguments

```json
{
  "source": "sh010/plate.####.exr",
  "first": 1001, "last": 1080, "fps": 24,
  "input_space": "ACEScg",
  "project": "sh010/holdouts.roto",
  "actors": ["car=@car", "driver=@driver"],
  "rigid": ["car"],
  "depth_source": "sh010/z.####.exr",
  "depth_channel": "Z",
  "lens": "sh010/lens.json",
  "overscan": 0.03,
  "reference": 1043, "mesh_step": 4,
  "plates": true, "clean": true,
  "formats": ["usd", "obj", "nk", "houdini", "blender", "blend", "abc"],
  "output": "sh010/solve-v001",
  "dry_run": true
}
```

Review `ready`, missing weights, `model_view`, `gate`, `K`, `lens` and warnings. Preflight checks inputs and calibration. It cannot guarantee that features survive the whole shot. Remove `dry_run` before submitting. Read the compact result and open the saved report for frame-level evidence. Never overwrite an earlier solve.

Here is a CLI example with separate PNGs and a known pinhole lens on an already corrected plate.

```sh
rotoisfun --grade-python /path/to/python matchmove \
  --source 'city/plate.####.png' --first 1001 --last 1010 --fps 24 --display-ready \
  --focal-px 480 --no-auto-lens --actor 'car=city/car.####.png' --rigid car \
  --depth-source 'city/z.####.exr' --mesh-step 4 --clean --plates \
  --format usd,obj,nk,houdini,blender --output city/solve-v001
```

- A movie starts at frame zero. Sequences accept `####` or `%04d`. Use `last` for sequences and projects. A project's default first frame maps to the first requested source frame. Override with `project_first`. Project alpha is a combined holdout unless `project_channel` selects a subset. Project actors use `name=@channel`. Keep separate subjects in separate channels. A clean plate needs masks for **all** unwanted objects.
- Use `exclude` and optional `exclude_channel` for another external holdout. Actor files take the single coverage channel or A. Select a grading EXR plane with `driver=masks.####.exr::driver.A`. White excludes. Set `mask_first` and `depth_first` when files start at different numbers. All of these images live on the original distorted gate.
- Instead of supplying depth files, choose one locally installed `depth_model` from `guide depth`. The worker runs it on the undistorted square-pixel model view and supplies focal length for lens-aware models. Start with `vda-small` for temporal consistency or compare `da3-metric` on calibrated frames. Check the estimated scale against a known distance. Install model-specific dependencies and confirm model terms separately. Depth inference is optional. The measured benchmark below uses sensor Z.

## Lens and overscan

Use `lens_only` to test a still, plate or sequence and write a reusable `lens.json` plus both float32 STMaps. A squeeze of 2 means the stored width doubles on display. The source pixel aspect supplies the default. Override with 1 on an already desqueezed plate. Specify focal length **in square pixels after desqueeze**, with `focal_px = lens_mm * (raw_width * squeeze) / nominal_horizontal_filmback_mm`. Use the horizontal-equivalent focal and filmback for that gate. Use the actual crop if the recorded frame is a sensor window. Confirm the field of view with a chart. `sensor_width` controls the exported aperture in mm, default 36.

### Checkerboard, measured coordinates or straight lines

```sh
rotoisfun matchmove --source 'take.1001.exr' --input-space ACEScg \
  --grid 'chart.####.png' --grid-first 1 --grid-last 5 --board 12x8 \
  --optics anamorphic --squeeze 2 --focal-px 3900 \
  --overscan 0.04 --lens-only --output calibration-v001
```

Use the **internal corner** count. Keep the full board visible at the same raster, focus and zoom. Cover the center and corners at several tilts. The fit minimizes distances to straight rows and columns. Orthogonal, equal-length grid axes constrain focal length on tilted boards when a measured focal was omitted. Check a withheld grid for bending and stretch. Front-on views alone give weak focal evidence. Reuse the saved profile via `--lens calibration-v001/lens.json` on the shot.

A local profile is a JSON object. This example illustrates the units and interpolation. The numbers are synthetic.

```json
{
  "width": 2048, "height": 1556,
  "optics": "anamorphic", "squeeze": 2.0, "focal_px": 3900,
  "cx": 1022.7, "cy": 777.0, "axis_deg": 1.4,
  "x": [-0.030, 0.011, 0.002, 0.001, -0.003],
  "y": [-0.016, -0.018, 0.003, -0.002, 0.002],
  "tangent": [0.0004, -0.0002],
  "keys": [
    {"frame": 1001, "focal_px": 3900, "squeeze": 2.0},
    {"frame": 1061, "focal_px": 4010, "squeeze": 1.985}
  ]
}
```

- Pixel coordinates start at the upper-left pixel center (0,0). The default principal point is ((width−1)/2, (height−1)/2). Use `pairs` for measured samples of the form `[ideal_x, ideal_y, distorted_x, distorted_y]` on the stored raster, or `lines` for arrays of at least three observed points along each straight feature. Cover the whole image. `order` is 1, 2 (default) or 3. With enough measurements, `solve_center: true` fits offsets and `solve_axis: true` fits rotation on an anamorphic lens. Fit each focus setting separately before building keys.
- The forward model subtracts the center, multiplies horizontal displacement by squeeze, divides both axes by the desqueezed half-diagonal and rotates into the lens axes. `radial` supplies common coefficients in r², r⁴ and r⁶. Independent `x` and `y` add axis gains in the order x², y², x⁴, x²y², y⁴, x⁶, x⁴y², x²y⁴, y⁶. Missing coefficients are zero. `tangent` is standard p1,p2 in lens axes. The inverse uses a two-dimensional Newton solve with a Jacobian check. Reject folded or non-convergent fits. These coefficients belong to this model.
- Each key inherits omitted values from the base. Complete states interpolate linearly between absolute source frames and hold at the ends. For zoom, focus breathing or changing squeeze, one common rectified camera gate covers the union over all frames. The exported focal is fixed at the reference setting. Per-frame STMaps carry changes in optical state.
- Without a profile or grid, the worker tests a low-order radial fit on long candidate lines and checks improvement on withheld curves. If evidence is weak, it leaves distortion at zero and warns. Missing focal defaults to the desqueezed width. Static lenses can then receive an estimate from multiple agreeing motion pairs on the actual solve. Inspect `lens.focal_source`. Pure translation, a flat wall, a short zoom or moving reflections can defeat self-calibration. `no_auto_lens` disables the image estimates. Independent anamorphic calibration needs measurements. This workflow does not infer a changing squeeze from arbitrary footage.

### Pull maps and compositing

`undistort.exr` is sized to the **overscan** gate and samples the original plate. `redistort.exr` is sized to the **raw** plate and samples the overscan render. Animated names include the frame, e.g. `undistort.1001.exr`. Read as raw data, RG only. Red is (x+0.5)/source_width and green is 1−(y+0.5)/source_height. Blue is zero and alpha one. UVs outside the plate are intentional. Never clamp UVs or color-manage the maps.

Automatic overscan retains the nominal gate and expands to include the inverse-mapped perimeter. `overscan: 0.05` adds a further 5% of each nominal dimension **per side**. Check `gate.origin`, `gate.width`, `gate.height`, `K` and `gate.roundtrip_max_px`. Do the projection and render on this gate, keep the full format through comp, then redistort the inserted elements once onto the original source. Avoid resampling the original twice. `plates/plate.####.exr` stores spatially resampled original-encoding float channels when requested. Preserve the source color assignment, alpha convention and frame rate on read.

## Solve, reconstruct and check

Static features are spatially distributed and checked with forward/backward optical flow. Tracking uses a working image up to 1920 pixels on the long edge. Occlusion masks and intrinsics follow the same pixel-center scaling. RGB-D uses registered Z and robust pose fitting. The monocular path tests for rotation, otherwise seeds geometry with parallax, triangulates and refines poses and points. Large bundles use overlapping windows. `no_refine` is a quick diagnostic. The first camera defines the world origin. Floor, north and survey orientation require alignment in the host.

| Evidence | What the delivery means |
| --- | --- |
| `input_z_m` | Units follow the supplied camera-axis Z. Verify registration and units. |
| `measured_baseline` | Global scale anchored to endpoint separation. Check at least one other distance. |
| `predicted_m` | Model-estimated meters. Inspect drift, scale changes and foreground edges. |
| `relative` | Arbitrary reconstruction units. DCC meter metadata is a convention until calibrated. |
| `unobservable` | Rotation only. No baseline or measured parallax. No invented point cloud. |

- Inspect `review.png` for the endpoints and worst interior p95 frame. Purple marks exclusions. Cyan observations and magnified amber residuals help locate slipping regions. `report.json` lists inlier coverage, counts, RMS, p95, warnings, bundle status, lens and scale evidence. Values are in rectified full-resolution pixels. Flag frames over 1 px RMS, below 15% hull coverage, below 30 inliers or with weak support. Reprojection error uses inliers. Test independent features and a rendered contact point. A small residual alone cannot certify camera motion.
- Use `solution.json` for absolute frame range, rate, K and row-major 4×4 world-from-camera matrices acting on column vectors. Camera coordinates are right, down, forward. `landmarks.xyz` has the sparse world points. For a held camera or near-planar move without convincing parallax, use measured depth or accept a rotation-only result. A failed cut or loss of static support calls for a shorter range or better masks.
- Reconstruction fuses compatible depth observations from the reference and spaced keyframes, splits depth cliffs, and adds projected surfaces visible outside the reference view. Without dense Z it interpolates sparse supported triangles, a rough proxy. `mesh_step` is in rectified pixels. Smaller steps increase the vertex and export cost. Check `scene.edge_refinement`, particularly skipped regions. This is observable surface geometry. It cannot recover an unseen backside, a watertight building or physically correct glass from one view.
- `projections/background.png` and patch textures use the display view. The optional clean pass searches across the shot and checks depth when available. `coverage.png`, `revealed.png` and `holes.png` distinguish observed pixels, recovered pixels and unknowns. Unresolved regions stay transparent. Inspect source counts and occlusion status. `clean` plus `plates` adds `projections/clean.exr` with original-encoding RGB and reconstructed coverage. Use the float result for finishing.
- An actor with Z becomes a fixed-topology, animated visible-surface proxy. Use separate masks for the body, hair, vehicle or props. Default deformation follows bidirectional image tracks and measured depth. For a vehicle body, `rigid` estimates a robust 3D rotation and translation, stored per frame in `scene.actors.NAME.rigid_frames`. Split articulated parts. Inspect hidden frames, rejected fits, support and rotation consistency. Significant topology changes or complete occlusions may require separate tracks. Human skeletal animation, facial rigs and complete car models still need a dedicated rig or asset fit.

## Host handoff

| Format | Files and use |
| --- | --- |
| `usd` | `scene.usda` with animated camera, render settings, geometry, material references and sampled motion. Y up, camera looks along −Z. |
| `houdini` | Run `import runpy` then `runpy.run_path("/absolute/path/scene_houdini.py")` in Houdini. Creates a Solaris sublayer with `/Matchmove/Camera` and its geometry. Set the scene timebase. |
| `nk` | `scene.nk` with classic Camera2 curves, film offsets, two STMap branches and optional plate Read. Connect source inputs and check the output formats. ReadGeo2 references Alembic when requested, otherwise static OBJ. |
| `obj` | `scene.obj`, `scene.mtl` and projection textures. One static shape per mesh at its anchor. OBJ carries no camera or animation. |
| `blender` | Run `runpy.run_path("/absolute/path/scene_blender.py")` with `runpy` imported in Blender. Builds a new scene, Z up. Preserve `blender_data` and textures beside it. |
| `blend`, `abc` | Use a trusted local Blender build with Alembic enabled. Writes `scene.blend` with packed textures and/or `scene.abc` with camera and mesh animation. Confirm import rate, frame range, gate and projection textures in the receiving DCC. |

The default requests text/script formats and geometry where available. Keep each output folder intact. Blender, Alembic and USDA were checked by reimport in Blender 5.3.1. Nuke and Houdini have structural tests and still need in-host validation.

## Evidence and tools to build on

On a ten-frame synthetic dolly with a moving car, the MCP test measured 0.168 px RMS and 4.35 mm maximum camera-center error over 45 cm. It recovered all 5,262 excluded pixels in the reference from other frames. This intentionally simple fixture has complete background coverage.

The [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) provides an independent real-world check. The local benchmark reads the first 48 MiB of the Freiburg 3 long office household ROS bag, pairs 70 RGB/depth frames and evaluates against the time-interpolated motion-capture camera in [TUM coordinates](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats). The poses are anchored only to frame one. The solver receives the calibrated gate. The monocular run also receives the measured 35.1 cm endpoint distance.

| MCP run | Center RMS | Rotation RMS | Inlier reprojection RMS |
| --- | ---: | ---: | ---: |
| Sensor Z | 6.66 mm | 0.168° | 0.531 px |
| Monocular + endpoint scale | 8.86 mm | 0.212° | 0.543 px |

This short calibrated indoor sample does not establish accuracy on anamorphic production plates, rapid motion, rolling shutter or inferred depth. Reproduce with `skills/rotoisfun-dev/scripts/benchmark_matchmove.py` and a local bag. The repository contains neither benchmark footage nor model weights.

### RGB-only field test

On [Karl Solano’s city walk](https://www.pexels.com/video/camera-following-woman-walking-in-city-11014545/) the camera follows a pedestrian for 186 frames. We tested the shot at 960 × 540 with neither sensor depth nor a measured baseline. RVM supplied the foreground holdout. Treating predicted Video Depth Anything values as measured Z lost camera support at frame 1062. An RGB-only solve recovered all poses but flagged 115 frames.

A separate experimental MCP tool jointly refined the focal length, poses and long background tracks. Inlier reprojection RMS fell from 0.75 to 0.66 px. A second set of tracks tested image alignment by triangulating each track from its endpoints and measuring the intermediate frames. Median error over 36-frame intervals fell from 1.09 to 0.17 px. On tracks spanning nearly the entire shot, the refined camera still had a 7.18 px 95th-percentile error. These are consistency checks on the same footage. Physical scale remains unknown.

For similar shots, compare a `camera_only` run without depth against the depth-assisted run. Inspect static detail at several distances and check long tracks for drift. A good camera fit can still produce stretched geometry. Review a side view, especially where a foreground object meets the ground. This pilot used extra shot-specific tools for global refinement, pavement projection, street furniture constraints and a per-frame walker surface. The stock `matchmove` command does not perform those extra steps.

### Research decisions

- [3DEqualizer LDPK](https://3dequalizer.com/?id=110216_01&site=tech_docs) publishes source and mathematical documentation. The root `license` in the [2.15.0 archive](https://3dequalizer.com/user_daten/sections/tech_docs/archives/ldpk-2.15.0.tgz) calls the kit free software and invites requests for more explicit terms. It does not spell out a standard open-source redistribution grant. Confirm redistribution and modification terms with Science-D-Visions before vendoring. This implementation uses its own coefficients and solver. No SDK code, binaries or 3DE project parser are bundled. Exchange STMaps with licensed systems or fit measured coordinate samples.
- [OpenCV calibration and pose estimation](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html), [optical flow](https://docs.opencv.org/4.x/dc/d6b/group__video__track.html) and SciPy sparse least squares underpin this worker. [Self-calibration research](https://arxiv.org/abs/2311.16304) motivates treating focal evidence and degenerate motion separately. [OpenUSD camera conventions](https://openusd.org/release/api/class_usd_geom_camera.html) guide aperture and unit conversion.
- [SynthEyes SyMCP](https://borisfx.com/news/syntheyes-2027-connect-your-matchmove-to-downstream-vfx-pipelines/) demonstrates agent-driven commercial matchmove. A structured local solve, preflight and QC result keep this agent interface usable without arbitrary host scripting. [COLMAP](https://github.com/colmap/colmap) is a useful independent baseline for unordered multi-view reconstruction and wider baselines.
- [ViPE](https://github.com/nv-tlabs/vipe) and [MegaSaM](https://github.com/mega-sam/mega-sam) are candidates for a future joint learned pose/depth comparison on moving subjects. [GVHMR](https://github.com/zju3dv/GVHMR) is relevant when a world-space human rig is required. These are research leads. The application runs independently of them. Check code, weights, body assets, hardware and usage terms independently before adding a backend.
