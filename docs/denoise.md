# Technical EXR denoise and regrain

**Keep the smallest correction that lets you do the comp.** For a Filmbox grade, request the same shot with grain switched off. When only a baked plate exists, start with a temporal test. Keep Neat Video as a profiled control. Compare in motion at similar remaining grain, with sharpening off. Read the [artist skill](../skills/rotoisfun-denoise/SKILL.md) and [research and acceptance protocol](denoise-research.md).

## Start with the source

Use flat, upright, single-part HALF or FLOAT RGB or RGBA EXRs. Extract the intended beauty from multilayer/deep plates first. Preserve original media and AOVs separately. For a movie or log source, obtain a high-precision render with the approved decode, levels and colorspace. No SDR proxy enters this path. An EXR alone says nothing about whether an image has a baked grade.

Supply the actual encoding in `input_space`. This is a declaration recorded in the report. It never converts the picture or retags a master. Supply `domain: linear` for scene-linear ACEScg or linear camera-native wide gamut. For a finished grade use `graded` with its actual space. The domain selects a fixed motion guide and change detector. Check the original under a fixed show view. Confirm source tags, primaries, signed shadows, superwhites, alpha convention, aspect and delivery windows. For a finish in a different encoding, return the comp to the residual's exact space before adding it.

Install NumPy, OpenImageIO, OpenColorIO Python bindings (`opencolorio`) and OpenCV in the same interpreter. Neural also needs PyTorch. Pass the absolute interpreter via `--grade-python` or `ROTOISFUN_GRADE_PYTHON`. No model download, cloud service or project is required. The MCP root is writable. Additional `--grade-media` roots are input only.

## Pick the method

| Method | Use | Main risk |
| --- | --- | --- |
| `paired` | Matched grain-on and grain-off renders or an approved external clean. **Use strength 1** for the exact clean. | Any other change becomes part of the residual. Check registration, time offset, randomness, halation, gate weave, dust, grade and resizing. |
| `temporal` | Default. Bidirectional optical flow to original neighbors, cycle and RGB rejection, flat-region stationary matches and two spatial scales. | Fast or nonrigid motion, disocclusion, flashes and fine lines. Try radius 1 or spatial. |
| `spatial` | A still or unreliable motion. Test against the same profile. | Textures can disappear or shimmer independently from frame to frame. |
| `neural` | Experimental local fit per continuous shot with at least 3 frames of 32×32 or larger. | Warp error, compression, frozen noise, repeated frames and changing light bias the training signal. Compare against temporal and Neat before adopting. |

**Filmbox pair.** Render both versions without changing the grade or timing. Any remaining camera noise in the grain-off render is a separate choice.

```sh
rotoisfun denoise --method paired --strength 1 --domain graded --input-space "Rec.709 Gamma 2.4" \
  --source 'on/p.####.exr' --clean-source 'off/p.####.exr' --first 1001 --last 1048 --output prep-pair
```

**Baked test.** Check a patch on all sampled frames before using the example. Replace the coordinates with a texture-free, opaque region measured from the top left of the **data window**, including overscan. Prefer at least 64×64. Avoid movement, seams, bars, clipped areas, fine weave and light gradients. Use either a patch (minimum 16×16, constant RGB profile) or a known positive `--sigma` in original sample units (same for RGB). With neither, the worker samples up to five frames per segment and estimates noise by brightness and channel from 16×16 blocks. It rejects directional structure and spectral peaks. Auto can confuse detail and grain, especially when brightness bands contain only texture. Check shadows and highlights independently.

```sh
rotoisfun denoise --source 'plate/p.####.exr' --domain linear --input-space ACEScg \
  --first 1001 --last 1048 --patch 240,160,96,96 --radius 2 --strength 0.65 --dry-run
```

Review warnings, `segments`, profile, automatic stops, sample types, source tags, raw output budget and free space. Dry run reads pixels without fitting or writing. It lists up to 20 segments. Supply `--cut 1025` for each first frame after a cut. The additional thumbnail check catches gross changes and may split on a flash. Never rely on it for editorial boundaries. Separate dissolves, retimes, repeated frames and changing grades. Rerun without `--dry-run` and add a fresh `--output prep-v1`. Every method defaults to strength 0.75 (range 0–1). Temporal radius is 1–5 each side, default 2. The processed raster must be 16 to 32766 pixels on each axis for filtering.

For MCP use `guide` with `section: "denoise"`, inspect `models.denoise_methods`, call `denoise` with the following shape, then change `dry_run` to false for `submit_denoise`. Use `submit_regrain` for long add-backs. Poll `solve_status` with the returned job on the same live server. CLI schemas are available through `schema denoise` and `schema regrain`.

```json
{"source":"plate/p.####.exr","first":1001,"last":1048,"domain":"linear","input_space":"ACEScg",
 "method":"temporal","patch":"240,160,96,96","strength":0.65,"radius":2,"cuts":[1025],
 "dry_run":true,"output":"prep-v1"}
```

## Train or reuse an FP32 checkpoint

Install `safetensors` alongside PyTorch in the selected grading interpreter for checkpoint I/O. Use a matched grain-on/off training range with identical timing, grade, color encoding, alpha, effects, crop and grain settings. Inspect the signed difference first. The training reference supplies the target correction. Only noisy originals produce input features. The neural clean is an estimate. Use `paired --strength 1` for direct use of a grain-off plate.

```sh
rotoisfun denoise --method neural --domain graded --input-space rec709 --radius 2 \
  --source 'on/p.####.exr' --clean-source 'off/p.####.exr' --first 1001 --last 1048 \
  --save-checkpoint --steps 300 --output fit
rotoisfun denoise --method neural --domain graded --input-space rec709 --radius 2 \
  --source 'held-out/p.####.exr' --first 1101 --last 1148 \
  --checkpoint 'fit/checkpoints/mixer.1001-1048.safetensors' --output holdout
```

For CUDA add `--device cuda` to each job. For a self-supervised checkpoint omit `--clean-source` on the training job. Use `save_checkpoint: true` or `checkpoint` for MCP. One verified file is saved per segment. Read `checkpoints` in the result. A loaded model is frozen, skips fitting and re-estimates the noise profile from the new input unless you supply sigma. Use the same profile settings for a repeat render. Preflight checks the exact mixer layout, finite FP32 weights, domain, declared space and radius. Other model families and pickle files are incompatible. Keep checkpoints private and inside the permitted roots. Review a separate shot before reusing a fit across similar stock, grain size, exposure and resolution. A model trained on camera noise and a model trained on added grain need separate tests.

## Inspect clean and residual

`clean/clean.####.exr` is the plate to work on. `residual/residual.####.exr` carries signed **original minus clean** RGB plus the low-order `roundoff.R/G/B` correction. Treat all six as raw data. Floating-point addition can otherwise lose small signed values when subtracting a much brighter clean. Regrain uses both terms with double precision accumulation. Do not clamp, premultiply, transform or compress this difference lossily.

The worker processes native float32 RGB. Only the optical-flow guide uses 8-bit codes, after a fixed signed curve with soft tails. Flow remaps original float samples. Numeric limits on normalized noise features, confidence and correction magnitude do not confine RGB to 0–1. It preserves alpha samples, windows, aspect, chromaticities, OCIO and colorInteropID tags when present, frame rate and timecode. Unrelated metadata is omitted. Filtering protects non-opaque pixels and a four-pixel margin. Supply opaque plates for filtering. Paired requires identical alpha. Results use ZIP FLOAT and are read back and checked before publishing a fresh directory. `exact_addback` requires numerical equality to the decoded input at full strength on the unedited clean. A clean plus its matching residual can pass even after a bad denoise.

Review `report.json` for settings, flags, training, paths and verified file count. Inspect `qc.jsonl` for every frame. Compare `source_rgb` and `output_rgb` channel minima, maxima and counts of samples below zero and above one. Check retained texture inside highlights, even if add-back passes. Edge and low-frequency energy ratios, weak temporal support and high absolute correlation of consecutive residuals at fixed coordinates are inspection prompts. `plain_addback_max_error` measures what a simple float plus without the correction would lose. These heuristics cannot certify quality.

- Toggle original and clean at 1:1, then inspect magnified crops. Examine the signed difference with a fixed gain around midgray. Recognizable contours, text, pores, hair or fabric call for a better patch, less strength or a protected area.
- Loop the difficult passage and step both ways. Watch blur width, double contours, motion trails, ghosting, pumping, crawling textures, stationary grain, tile seams, chroma fringes, highlights, waxy skin and sharpening halos. Inspect difficult frames and both sides of each cut. Compare spatial before attempting a larger radius.
- Disable sharpening and beauty processing throughout. Keep restoration, reconstruction and deliberate look changes in a separate version only on a rescue brief.

## Regrain

```sh
rotoisfun regrain --source 'prep-v1/clean/clean.####.exr' \
  --residual 'prep-v1/residual/residual.####.exr' --first 1001 --last 1048 --output check-v1
rotoisfun regrain --source 'comp/c.####.exr' --residual 'prep-v1/residual/residual.####.exr' \
  --mask 'keep/a.####.exr' --first 1001 --last 1048 --output final-v1
```

Use the original residual files with their pair and frame metadata. Check **frame, raster, windows, space, exposure and alignment** even when tags are missing on the comp. `regrain/regrain.####.exr` contains comp RGB plus strength × mask × residual, with comp alpha unchanged. Strength defaults to unity (0–4). Omit the mask for full coverage. A single-channel EXR mask in [0,1] adds the grain on white. Use a soft holdout over replacements. An old residual can restore removed detail or the wrong grain level on a new surface. This command does no grain synthesis. For changed content, rerun the original grain stage at its original place in the grade where possible, or match moving grain separately to density, scale, color correlation and spectrum over replacements. Check the seam at show speed and avoid adding grain twice.

## RTX 6000 pilot

Use `--method neural --device cuda --steps 300` on a short continuous range, then compare the same range on CPU if needed. Confirm the exact board, driver, supported CUDA PyTorch build, free VRAM and host memory. See [Blackwell notes](blackwell.md) for that generation only. CUDA is unverified. A requested unavailable device fails. No silent fallback.

This is a small self-supervised convolutional network. One aligned neighbor is held out of each training example as a noisy target. It learns shared RGB weights over identity, a gated temporal estimate and two spatial scales. Filters at coherent edges instead match local patches. Periodic texture and change limits apply after the mix. It never predicts arbitrary picture RGB. Unless loading a checkpoint, each segment uses a fresh fit with fixed seed, 1–10000 steps, FP32 and TF32 disabled on CUDA. More steps can overfit. Tiled neural prediction uses 512-pixel cores with a four-pixel halo. Flow, spatial filtering and EXR I/O remain on the CPU. Host RAM includes the source window and full-resolution working arrays. Measure peak usage on the actual raster and start with one job. Do not independently refit adjacent chunks of the same shot.

Run the developer smoke and comparison scripts in [the development skill](../skills/rotoisfun-dev/SKILL.md). The [comparison notes](denoise-research.md) explain how to score a Neat control and why synthetic scores alone are insufficient.
