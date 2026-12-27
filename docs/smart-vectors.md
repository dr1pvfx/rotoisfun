# Keep paint attached in NukeX

Run the offline Python companion from the RotoIsFun checkout. It writes one float32 EXR per frame, a portable `smart_vectors.nk` and `report.json`. It never edits the project or installs a Nuke plugin. Choose one continuous shot and a new output directory.

## Start with the area you want to paint

Use Python 3.11 with NumPy, OpenImageIO and OpenCV (one distribution, such as opencv-python-headless). For a linked [project](format.md), also use the [grading environment](grading.md) with OpenColorIO and a recent `rotoisfun` on PATH or pass `--rotoisfun /path/to/rotoisfun`. The native verified source render supplies RGB and named coverage. It can read a managed plate or movie. The solver runs locally on CPU without weights.

```sh
python -m smart_vectors shot.roto --reference 1012 --mask hand --mask sign \
  --surface sign --depth 'depth.####.exr' --output delivery/sign-v1
```

Choose the clearest paint frame. Include the occluding hand first so that it owns the overlaps. Use a separate pass for each surface you need to move independently. `--surface sign` gives VectorDistort extra motion beyond the sign's edges for its inverse lookup. **Use this pass for the sign only.** Padding can replace nearby background vectors. Composite through the current matte and restore the hand in front. Omit `--surface` for a general motion field.

A [grading master](depth.md) with RGB, named coverage and Z can supply everything in one read sequence.

```sh
python -m smart_vectors 'master.####.exr' --first 1001 --last 1024 \
  --mask face --surface face --reference 1010 --max-distance 4 --output delivery/face-v1
```

For separate sources, give the RGB sequence as the first argument. Add `--mattes 'matte.####.exr'` for split mattes or a grayscale sequence. That replaces embedded masks and disables spline priors. Number sequences with `####`, `%04d` or `%d`. The first and last frames are inclusive. Split at cuts before extracting. There is no cut detector.

- Repeat `--mask` in front-to-back order. A name such as `face` selects `face.A`. Automatic selection uses named `*.A` splits in file order, with the requested surface first. It skips `alpha.A`, depth near/mid/far splits and depth candidate/disagreement planes. Select those explicitly if needed. Plain RGBA plates need `--mask A` to select alpha. Use genuine RGB, since a white matte render alone cannot supply texture.
- At half coverage a pixel becomes eligible for that layer. The first eligible split owns it. Fractional coverage travels separately. Fine hair or transparency still needs a compositing matte.
- Metric Z defaults to the plate's `Z` when present. The project renderer supplies RGB and mattes, so provide separate Z for a project. Use `--depth-channel depth_raw.Z` to select unfiltered meters or `--ignore-depth` to omit unreliable embedded depth. Zero means unknown. Relative disparity needs calibration before use.
- Use matching full-frame, upright single-part images with identical origins and pixel aspect. Crop, overscan, deep data, gaps, non-finite samples, negative depths and mismatched geometry fail the job. The output preserves stored dimensions, display origin and pixel aspect. The script and EXRs use the first plate's frame rate when available, including the project rate on source renders. Set the Nuke project speed manually on untagged plates.
- `--max-side` caps the analysis long edge at 1920 by default. Increase it for thin detail, up to 16 megapixels of analysis. Each side needs at least 32 analysis pixels. The output stays at full resolution. Upsampling discards neighbors across matte or strong depth boundaries. Features missing from the analysis grid cannot be reconstructed.
- `--threads` defaults to 2. Allow space for the staged EXRs, cached reverse fields and, for projects, a temporary float source render. With three distances the uncompressed vector delivery is 88 bytes per pixel per frame before lossless ZIP. Start with a short range.

## Check the warp

1. Open `smart_vectors.nk` in its output folder. Keep the sequence beside the script. Check the moving checker at full resolution, especially at the first and last frames, corners and occlusions. Replace `CheckMotion` with full-frame art feeding `ReferenceArt`.
2. **FollowSmartVectors** uses the raw Read and VectorDistort. Change the reference on this node to try a different paint frame. Compare frame distance 1 against longer steps. The extractor computes aligned powers of two up to `--max-distance` (1–64, default 4), capped by the available shot span.
3. **FollowReferenceMap** uses a fixed FrameHold and the EXR's unpremultiplied RG coordinates. This STMap is a second way to carry the paint. Regenerate for a new reference. Its default is the middle frame, rounded down.
4. Inspect blue for reference confidence and `svConfidence_f01.red` / `.green` for previous / next confidence. Values below 0.3 count toward the report's low-confidence fractions. These are heuristic scores on the analysis grid. Hidden surfaces, repeated texture, motion blur, specular changes and depth errors need review. The alpha is the chosen surface coverage, maximum selected coverage otherwise, or one without masks. Use a verified matte for final compositing.

## How motion is estimated

The matching image is contrast-normalized grayscale. Ordered spline points can propose a projective warp when a single additive shape predicts its target matte. Otherwise interior feature tracks, checked in reverse, provide robust affine fits. A translating outline can guide a blank region. Separate depth bands and continuous depth comparisons reduce transfer between surfaces.

Bidirectional [Dense Inverse Search](https://arxiv.org/abs/1603.03590) estimates local deformation. The solver scores the fit against intensity, round-trip displacement, ownership, depth and image bounds. It repairs weak matches from nearby compatible samples and preserves rejection scores. This uses ideas from [EpicFlow](https://arxiv.org/abs/1501.02565) and [UnFlow](https://arxiv.org/abs/1711.07837). When a closer layer arrives, its reverse motion can seed an otherwise hidden lookup. A dedicated surface pass extends its motion by local travel plus a filter margin. The STMap compares a direct reference solve with a confidence-weighted chain of short links, inspired by [MFT](https://arxiv.org/abs/2305.12998).

[Foundry's VectorDistort](https://learn.foundry.com/nuke/content/reference_guide/transform_nodes/vectordistort.html) consumes the native layers. For each distance K, `smartvector_fKK_v01.n_u/n_v` gather from the earlier frame and `p_u/p_v` from the later one. For top-down current-to-target flow (dx, dy), store (−dx, dy) in full-resolution pixels. Aligned frames count from the first frame. Missing or unaligned directions are zero. See the [channel convention](https://github.com/gonzalo476/RaftVectors-for-nuke/blob/main/docs/smart-vectors.md). RG follows Nuke's AddSTMap pixel centers, with V increasing upward. Every output is decoded and checked per channel before the directory is published.

## Reproduce the checks

```sh
python -B -m unittest discover -s smart_vectors
python -B skills/rotoisfun-dev/scripts/smoke_smart_vectors.py --keep /tmp/vector-example
# Use a fresh licensed NukeX terminal process on the synthetic output only.
Nuke15.0 --safe --nukex -t -i smart_vectors/verify_nuke.py /tmp/vector-example --compare
```

The smoke test moves a textured 80 × 50 card over a stationary background, accelerating in two axes over five 192 × 112 frames at 25 fps. It checks signed motion, skipped levels, endpoint zeros, occlusion confidence and reference coordinates for both a linked project and an RGB/matte/Z master. In NukeX 15.0v1 the saved and reopened graphs rendered both branches. The maximum measured coordinate error across 2,880 foreground samples, including the outermost corners, was 0.011 pixel rounded up with `--surface hero`.

The optional comparison renders a coordinate ramp with the same VectorDistort reference (1003), distance (4) and 360 sample positions. These are measurements from one run. The card has known ground truth and a precise matte. Errors on a real plate can be much larger.

| VectorDistort input | Mean error (px) | 95th percentile (px) | Maximum (px) |
| --- | ---: | ---: | ---: |
| SmartVector with default settings, RGB | 3.093 | 8.023 | 10.188 |
| SmartVector with foreground matte and inpainting | 2.577 | 7.395 | 11.859 |
| RotoIsFun with RGB, matte, Z and surface padding | 0.000 | 0.000 | 0.000 |

These are rendered samples. The raw EXR fields have finite estimation error. For this master the largest foreground 95th percentile across the tested raw directions and reference maps was 0.024 pixel rounded up.
