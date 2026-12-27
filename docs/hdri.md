# HDRI lighting from a shot

Use **HDRI** in the [spline workspace](workspace.md), `rotoisfun hdri`, or MCP `hdri` and `submit_hdri`. Each run delivers one static 2:1 lighting environment, a USD dome, a coverage mask and a review image. The job reads the original plate behind a managed project. It never uses the SDR model proxy as the lighting source.

**For lighting measurements, capture brackets or use a scene-linear source.** Ordinary SDR footage provides a lighting estimate. A still with a 65° horizontal field of view at 16:9 sees about 6% of the sphere. The rest can provide a soft ambient approximation. It cannot reveal fixtures behind the camera, replace a mirror-quality panorama or measure a clipped sun.

## Setup

Use the grading Python environment with NumPy, OpenImageIO, OpenColorIO and OpenCV (including SIFT). For movies put FFmpeg and ffprobe on PATH. The default worker runs locally on CPU. Only the optional DiffHDR path needs a separate CUDA environment with model weights. See the [tool comparison and Blackwell setup](hdri-expansion.md). For a fresh environment on macOS or Linux run

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy OpenImageIO opencolorio opencv-python-headless
export ROTOISFUN_GRADE_PYTHON="$PWD/.venv/bin/python"
cargo build --release --locked
export PATH="$PWD/target/release:$PATH"
rotoisfun guide hdri
```

Alternatively select a trusted interpreter at startup with `--grade-python`. A show config is selected with `--ocio-config /path/to/config.ocio` and `--config show`. For MCP, project and output paths must stay under the server root. Use startup `--grade-media` for additional read-only source roots. Treat previews, camera data, paths and source reports as private shot material.

## Choose a capture

| Available media | Method | Main checks |
| --- | --- | --- |
| Scene-linear EXR, camera log, PQ or HLG | Decode original values once. Supply the actual encoding when tags are ambiguous. | Confirm gamut, highlights and relative scale. PQ and HLG describe display light. |
| Real exposure brackets | Set `exposures` in capture order. Use `fixed` for locked stacks. | Lock white balance, aperture and gain. Vary shutter time. Check movement, flare and clipping. |
| Overlapping pan or ordered perspective stills | Use `auto` with the actual field of view or focal length in pixels. | Rotate around the optical center. Keep lens settings fixed. Include substantial textured overlap. |
| Moving VFX camera | Use a solved `matchmove` directory with the original plate, or `camera` with a matching undistorted raster. | Check frame offsets and gate. Exclude actors and nearby objects with parallax. |
| Full equirectangular image | Select `latlong`. Inputs must be square-pixel 2:1, aligned across exposures. | Check horizon, seam, zenith, nadir and orientation. |
| Physical chrome ball | Select `mirror_ball`. Crop a distant sphere tightly to a square with the ball centered. | Orthographic approximation. Mask the operator and rig. The grazing rim is discarded. |
| One ordinary still | Use perspective and the correct horizontal FOV. | Inspect coverage and flag the result as estimated light. |

Split cuts and changes in lighting into separate runs. Use calibrated, undistorted pinhole images for automatic rotation. For featureless, stationary frames choose `fixed`. If registration fails, check lens, overlap, motion and masks. Do not force a moving camera into fixed mode to suppress a failure.

## Run during roto prep

Start with a linked, saved project. The following example assumes a 74° pan, with a saved foreground channel called `actor`.

```sh
rotoisfun hdri --project shot.roto --assess --holdout actor --fov 74 --dry-run
rotoisfun hdri --project shot.roto --assess --holdout actor --fov 74 --output prep/v01
rotoisfun assess-page prep/v01/assessment --page 1
```

Omit `--holdout` for a new project with no masks. `--holdout alpha` excludes the combined matte. `--exclude 'masks/actor.####.png'` adds an aligned white exclusion from a single image or a sequence with matching frame numbers. Use `--exclude-channel` for a named plane. Coverage above 1% in either holdout blocks sampling, including in the rotation tracker. Plate alpha weights the available background independently. For a soft edge, pad the mask to remove residual fringe.

`--assess` runs the full project scan concurrently, even when lighting uses a subrange or stride. Both jobs use the same saved revision. `--revision` rejects a stale request. They publish into one fresh directory only after both succeed. Read every numbered assessment page and confirm the cuts before using a multi-frame lighting result. An optional crop or a separate assessment destination still uses the regular `assess` tool.

In the editor, save, open **HDRI**, set the shot range and camera, and select **Include a roto assessment**. You can close the dialog and keep editing. Use **Preview** and **Coverage** to review the last result and **Copy EXR path** for the compositor.

For MCP, preflight with `hdri` and `dry_run:true`. Send the render once to `submit_hdri` and poll `solve_status` on that server. While it runs, other jobs can use the same project. An example render request is

```json
{
  "project": "shot.roto", "revision": 3, "first": 1001, "last": 1049,
  "assess": true, "holdout": "actor", "fov": 74,
  "width": 2048, "fill": "diffuse", "output": "prep/v01"
}
```

## Use a matchmove solve

An automatic perspective run on multiple frames fits rotations and writes a matching orientation-only camera in `lighting.usda`. For a full matchmove, the separate matchmove build supplies a directory containing `solution.json`, `lens.json` and `undistort.exr` or animated `undistort.####.exr` maps. The HDRI worker uses the original gate for color and masks, then applies the solved lens map and camera rotation. Only distant light is modeled. Translation is ignored and flagged. Use the original plate for this mode, even when the solve includes optional undistorted plates.

To start both jobs together, launch the camera solve on the same take, then submit HDRI with `--wait-for-matchmove`. The HDRI job can scan the project and prepare holdouts while the solve runs. It waits up to the specified number of seconds for the solve to publish before projection. The example uses separate executable paths for the two worktrees and assumes the movie starts at decode index zero.

```sh
# MATCHMOVE_BIN points to a build with the matchmove command.
"$MATCHMOVE_BIN" matchmove --source take.mov --first 0 --last 48 \
  --display-ready --focal-px 1550 --output tracking/v01 &
camera_job=$!
rotoisfun hdri --project shot.roto --first 1001 --last 1049 --assess \
  --matchmove tracking/v01 --camera-first 0 --wait-for-matchmove 600 --output prep/v02
wait "$camera_job"
```

The wait is optional and bounded to 1–3600 seconds. A dry run always needs a completed solve. A missing or mismatched solve fails the lighting job. When available, the original size/mtime stamp in the matchmove report is compared for full sequences and movies. Check identity and offsets manually for subsets. The example assumes a finished Rec.709 source. For log capture set the correct input space in both workflows.

For an existing solve use one of the following forms

```sh
rotoisfun serve shot.roto --matchmove tracking/v01 --camera-first 0
rotoisfun hdri --source take.mov --matchmove tracking/v01 --first 0 --last 48 --output light/v01
rotoisfun hdri --source 'tracking/v01/plates/plate.####.exr' --first 0 --last 48 \
  --camera tracking/v01/solution.json --input-space rec709 --output light/v02
```

For `hdri`, `camera_first` corresponds to the first requested input frame. For `serve` it corresponds to the first project frame and the editor accounts for trims. The default uses matching numbers. An explicit `camera` accepts a matchmove `solution.json` or its Blender `scene.json`. A standalone solution needs integer `width`, `height`, `first`, one 3×3 intrinsic matrix `K`, and `poses` containing contiguous rigid 4×4 world-from-camera matrices in OpenCV axes, X right, Y down, Z forward, integer pixel centers. Use an exclusion or source alpha for invalid overscan on an already undistorted image.

## Work without a project

```sh
# One actual sRGB still. Explicitly leave gaps black and skip SDR expansion.
rotoisfun hdri --source reference.jpg --input-space srgb --fov 70 \
  --fill black --highlight-stops 0 --output light/still
# Three registered, sRGB-encoded exposures taken at the same aperture and ISO.
rotoisfun hdri --still short.png --still normal.png --still long.png \
  --projection latlong --input-space srgb --exposures=-3,0,3 --output light/bracket
# An overlapping camera pan. Sample every fourth frame.
rotoisfun hdri --source pan.mov --first 0 --last 96 --focal-px 1400 --stride 4 \
  --input-space "ARRI LogC4" --output light/pan
# Bracketed chrome-ball plates.
rotoisfun hdri --source 'ball.####.exr' --first 1 --last 3 --projection mirror_ball \
  --input-space ACEScg --exposures=-2,0,2 --output light/ball
```

A movie uses zero-based decode indices. A sequence uses inclusive file numbers and requires `last`. Repeated `--still` paths become the MCP array `stills` with frame numbers from zero. Use one encoding and aperture throughout. The default width is 2048, with even widths from 128 to 4096 supported. Positive `yaw` moves image features right by that many degrees. With zero yaw, the image center looks forward, right is camera right, and the top points up. With a solved camera these are world directions. The USD dome rotates the default [OpenUSD latlong orientation](https://openusd.org/release/user_guides/schemas/usdLux/DomeLight.html) by 180° about Y to match the camera looking down negative Z.

Each exposure offset is log₂ of exposure relative to the reference. Twice the shutter duration is **+1**, half is **−1**. Supply one value from −24 to +24 per input with stride 1. A single clip at constant exposure needs no list. For varying exposure use actual capture metadata. Do not simulate bracketing by multiplying one image.

## Expand a clipped SDR panorama

Start with the unmodified output and inspect **Coverage**. For a substantially complete SDR panorama, [Eyeline DiffHDR_Pano](https://eyeline-labs.github.io/HDRI/) estimates clipped lighting. It was trained with diffuse and glossy lighting losses. Use the panorama model after projection so the same light in several source frames gets one estimate. Short pans and single rectilinear views give the model less context. It cannot infer the rest of the set reliably.

* **Keep original levels** is the default. For real brackets, camera log or scene-linear inputs keep expansion off.
* **DiffHDR on CUDA server** uses the machine running the viewer, CLI or MCP. Configure absolute paths in `ROTOISFUN_DIFFHDR` (the upstream checkout with models) and `ROTOISFUN_DIFFHDR_PYTHON` (its interpreter) before starting the process. The worker runs the local `infer_hdri.py` with `models/DiffHDR_Pano.safetensors`, 50 steps and seed 42. A failed model job fails the render.
* **Prepare for DiffHDR** writes an sRGB `diffhdr.png` at source exposure and an unexpanded EXR. Take this PNG to the CUDA host. Keep the saved shot and projection settings unchanged for the return. Select a fresh output each time.

Both modes require 2048 × 1024 and unbracketed SDR. The [Blackwell guide](hdri-expansion.md) includes model revisions and the command for the separate host. The equivalent CLI examples use a saved project with a finished SDR panorama.

```sh
rotoisfun hdri --project shot.roto --projection latlong --assess --sdr-expansion diffhdr --output prep/ai
# Or prepare locally, run the upstream model on the GPU, then import its output.
rotoisfun hdri --project shot.roto --projection latlong --sdr-expansion prepare --output prep/base
rotoisfun hdri --project shot.roto --projection latlong --diffhdr-result gpu/result --output prep/returned
```

The importer requires `input_ldr.png` pixel-identical to the prepared input, `mask.png` and linear `predicted.exr`. Keep the three files together. It matches relative exposure using a solid-angle-weighted median luminance ratio in observed, unmasked midtones. Only brighter predictions inside the model's highlight mask and the observed area are used. This is a conservative compositing choice. It preserves the original midtones and gaps but may leave a visible boundary or miss a light that the model displaces. Compare the raw prediction with the composite. Reported `diffhdr_gain` is a relative scale, never a photometric calibration.

## Review and hand off

| File | Meaning |
| --- | --- |
| `environment.exr` | Lossless ZIP, RGB float32, linear Rec.709/sRGB primaries. Reopened and checked against the working image. Load as a linear environment texture. |
| `lighting.usda` | Y-up dome with relative EXR path. Automatic pan solves also include `/Lighting/Camera` at the sampled frames. Keep the two files together. |
| `coverage.png` | White for directions with source support, black for gaps. Includes clipped observations. `coverage` in the report is weighted by spherical area. |
| `preview.png` | Tone-mapped review only. Check direction, clipping, ghosting and seams. |
| `lighting.png` | Same preview exposure on an 18% gray diffuse sphere, an approximate glossy metal and a mirror, left to right. |
| `diffhdr.png` | Optional SDR input for DiffHDR. Use this file in place of the tone-mapped review image. |
| `expansion.png` | DiffHDR only. White marks observed pixels replaced by predicted lighting. Raw local predictions are in `diffhdr/`. |
| `frames.jsonl` | Per-sample rotations, exposure offsets, support and tracking diagnostics. |
| `report.json` | Input interpretation, camera mapping, coverage, brightness range, warnings and assessment location. |

Inspect sun and window position against the plate, check the rear seam and poles, and compare the light on a gray and a chrome sphere in the destination renderer. Confirm the working space and exposure with a reference. A successful EXR readback verifies storage. Lighting accuracy still depends on calibration, source quality and coverage.

## Method and research

* [Debevec and Malik](https://www.pauldebevec.com/Research/HDR/) relate observed values and exposure to relative radiance. Here OCIO or a known display transfer supplies the response. The worker divides linear samples by 2 raised to the exposure offset, downweights noisy bounded extremes and prefers unclipped samples. For saturated brackets it retains the shortest available exposure as a lower bound. Locked brackets merge before resampling. Moving brackets compare samples on the sphere. A baked grade, auto white balance or unknown response can bias the estimate.
* [Brown and Lowe](https://courses.cs.washington.edu/courses/csep576/21au/resources/brown_lowe_panorama_ijcv2007.pdf) motivate feature registration with geometric verification. The local tracker uses SIFT, robust matching and a calibrated rotation fit against keyframes. This streaming implementation has no global bundle adjustment or loop closure. It blends overlaps with feathered weights. Inspect long sweeps for drift and exposure seams.
* [Debevec’s light-probe work](https://www.pauldebevec.com/Research/IBL/abstract.html) motivates the measured mirror-ball route. A physical probe at the intended insertion point is preferable to treating nearby plate detail as distant illumination.
* [Reverse tone mapping](https://vccimaging.org/Publications/Rempel2007L2H/Rempel2007L2H.pdf) can expand displayed highlights. For manual gain only, `highlight_stops` from 0 to 8 adds a smooth, hue-preserving boost above linear luminance 0.65. This heuristic defaults to off and can brighten white surfaces. Log, linear and HDR inputs bypass it. Missing directions either stay black or receive multiscale diffuse interpolation with a soft sky/ground estimate. The coverage mask never counts these estimates.
* [DiffusionLight](https://openaccess.thecvf.com/content/CVPR2024/papers/Phongthawee_DiffusionLight_Light_Probes_for_Free_by_Painting_a_Chrome_Ball_CVPR_2024_paper.pdf), [LuxDiT](https://github.com/nv-tlabs/LuxDiT) and [Lighting in Motion](https://openaccess.thecvf.com/content/CVPR2026/papers/Bolduc_Lighting_in_Motion_Spatiotemporal_HDR_Lighting_Estimation_CVPR_2026_paper.pdf) predict hidden light from learned priors. They are useful research directions for narrow views and moving illumination. Synthesized sources can differ from the actual set. The worker uses no generative completion for unseen directions.
