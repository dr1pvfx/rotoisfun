# Combining masks into a soft matte

For multiple passes, tracked selectors, automatic trimap handoff, edge stabilization and final composites, use [staged refinement](refinement.md). The single-pass `fuse` command below also works without a linked plate when color fitting is off.

Use `fuse` when two tools agree on **who to keep** but disagree on the boundary. A tracked spline or segmentation can identify the actor while a matting model estimates partial coverage through curls, fabric and motion blur. Simply adding the mattes would increase density wherever they overlap.

First [match motion and focus](../skills/rotoisfun/references/roto-practice.md#finish-shapes-ml-and-merged-mattes) with `guide practice`. Sample live curves at the measured shutter. Build interacting vector holdouts on their channel before exposure averaging. Fusion operates on rendered planes. Inspect both tails of the merged edge and every occlusion. Preserve the existing soft response or apply only the missing defocus using [guide tools](../skills/rotoisfun/references/tools.md#match-shutter-and-defocus). Check the baked `fused` plane at one sample and zero additional shutter.

## Choose a source for each decision

| Input channel | What to use | How it affects the result |
| --- | --- | --- |
| `base` | Tracked subject, rough roto or a calibrated segmentation | Defines which subject to keep and where to look for detail |
| `detail` | A full soft alpha for the same subject | Supplies the boundaries and existing translucent regions. Required except for trimap generation |
| `support` | Optional third, independent estimate of the same subject | Suppresses strong detail outliers when it agrees more closely with the base |
| `confidence` | Optional grayscale map of trust in the detail source | Black preserves base coverage. White allows full detail. Gray interpolates |
| `core` | Optional animated foreground keep mask | Raises coverage to at least this value after fusion |
| `holdout` | Optional animated occlusion or garbage mask | Removes coverage last, including overlaps with the core |

Use **distinct named channels** on a working project. The reserved `alpha` is the union of all channels, including controls. A model's confidence in its class label can differ substantially from physical opacity. Calibrate biased tails or use an explicit selector silhouette. An uncalibrated field with gray values over the whole image can make the entire frame uncertain.

Run `assist` once per model with different IDs and channels. Alternatively, [import matching sequences](format.md#media) with raster edits. Align resolution, exposure timing, frame numbers and polarity before mixing them. For this example the project already has a linked plate and the mattes are local files. Supply the actual revision and frame range.

```sh
rotoisfun apply shot.roto --revision 0 --json '[
  {"op":"raster","raster":{"id":"Subject selection","channel":"selector","source":"selection/matte.####.png","component":"luma","first":1001,"last":1070}},
  {"op":"raster","raster":{"id":"Person detail","channel":"soft","source":"detail/matte.####.png","component":"luma","first":1001,"last":1070}}
]'
rotoisfun fuse shot.roto --base selector --detail soft --output delivery/pass-01
```

The same MCP tool is `fuse`. To add a correction, draw a keep shape in channel `paint` and an occluder in `fence`, then use a **new output directory**.

```json
{
  "project":"shot.roto", "base":"selector", "detail":"soft",
  "core":"paint", "holdout":"fence", "erode":8, "dilate":16,
  "samples":8, "shutter":0.5, "refine":0.0, "output":"delivery/pass-02"
}
```

## Generate a trimap for a model

Some refiners take a plate and a trimap that marks background, unknown and foreground. Prepare the prior from just the selector, inspect it over the source, then supply the plate and matching trimap to the chosen model. This command works offline with the included vector example.

```sh
rotoisfun fuse examples/pendulum.roto --base ring --trimap-only \
  --erode 6 --dilate 12 --output delivery/ring-prior
```

For MCP set `trimap_only:true` and omit `detail`, `support` and `confidence`. The output is a grayscale PNG8 sequence `trimap.####.png` with values 0, 128 and 255. Check the target model's expected encoding. For a local inference pass, [register the ViTMatte adapter](vitmatte.md), add the trimap as a grayscale luma raster and pass its raster ID as the `trimap` option. Use the resulting soft channel as `detail`. Other compatible models can use the same prior through a [custom helper](helpers.md#build-an-adapter). The generic network profiles send one RGB input per job. They do not automatically submit a second trimap image.

- Coverage strictly between 1% and 99% starts unknown. The remaining coverage seeds background and foreground. A two-pass distance approximation expands uncertainty on each side of the edge. The frame boundary alone does not create an edge.
- `erode` controls the inner width in plate pixels, default 8. Raise it when a rough selector fills the spaces between curls. `dilate` controls the outer width, default 16. Raise it if motion blur or flyaways extend outside the band. Both accept 0 through 512. Zero leaves existing soft pixels available.
- Hard keep strokes set known foreground and hard holdouts set known background. Partial controls remain unknown for a later full-precision application.

## How the boundary is refined

1. Base coverage stays intact away from the band. Inside it, detail trust tapers smoothly towards the outer limits. A blank or all-white detail frame that contradicts the selector falls back to the base and appears in `first_detail_dropouts`. Losing the base entirely requires fixing the target track.
2. Optional support reduces trust when its distance from the detail exceeds its distance from the selector by more than 0.25 alpha. This suppression reaches full strength at a difference of 0.75. The confidence channel multiplies the remaining trust. A weak, correlated third model can erase useful detail. Leave it out unless it is reliable.
3. On pixels where the estimates differ by more than 0.01 a linked plate can refine the soft estimate. The solver searches out to 24 pixels in eight directions for clear and opaque samples agreed on by both inputs. It needs three samples per class, consistent color, good contrast and a small RGB residual. It projects the observed pixel onto the local background-to-foreground color line. `refine` caps the resulting change to the detail alpha, default 0 and maximum 0.5. By default fusion skips plate decoding to avoid introducing frame-by-frame variation. Try `--refine 0.1` on a separate take, then compare the results in motion. This heuristic operates on decoded 8-bit RGB. Mixed backgrounds, color spill, texture or incorrect transfer functions can invalidate it.
4. The selector and refined detail blend using that trust. Finally apply `max(fused, core) × (1 − holdout)`. The renderer samples any animated shapes before these operations. Defaults are one temporal sample and a shutter of 0.5 frames. Imported rasters already include their original blur and hold through exposure.

## Read the result and check motion

The source project is unchanged. The command stages a new directory and publishes it only after all selected frames finish. It makes no network or model calls.

| File | Meaning |
| --- | --- |
| `trimap.####.png` | Input uncertainty and hard artist constraints |
| `matte.####.png` | Final linear coverage as grayscale PNG16 |
| `disagreement.####.png` | Absolute base versus detail difference before controls, grayscale PNG16 |
| `fused.roto` | New project with a single raster channel `fused` and the original plate reference for QC |
| `fusion.json` | Settings, original revision, output paths and bounded diagnostics |

Trimap-only mode writes just the trimap and report. Use `first` and `last` to process a subrange. The review project keeps the original first frame for movie indexing. Its output layer covers the requested interval only. Pass that same range to review and delivery commands.

- Check `unknown_pixels`, `changed_pixels`, `refined_pixels`, `core_holdout_overlap_pixels` and `detail_dropouts`. `refined_pixels` counts corrections of at least one PNG16 code to the detail estimate before trust and artist controls.
- `disputed_pixels` counts absolute differences above 0.25. `peak_disagreement` names the frame with the most such pixels. `review_tile` gives the frame and a top-left `crop` array for the most concentrated 32 × 32 dispute, ready for MCP `preview`. Disagreement alone does not identify a better estimate.
- `qc` in the report is the raw temporal scan. Fusion is frame-local. Review chatter over the linked plate before delivery with [motion-aware QC](temporal.md). Check over black and white, inspect fast edges and review contact frames. Keep the original estimates when the result drifts. If the matte must reconstruct from several material splits, [check the sum](matte-qc.md) and update those splits before shipping.

```sh
rotoisfun qc delivery/pass-01/fused.roto --motion-aware
rotoisfun matte-check delivery/pass-01/fused.roto --channel fused --plate-edges
rotoisfun preview delivery/pass-01/fused.roto --frame 1001 --view white --output delivery/white.png
```

## What changed on a moving portrait

On the [daylight curls shot by Ivan S](https://www.pexels.com/video/a-woman-with-curly-hair-looking-at-the-camera-8488865/), the selector came from [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter) selfie segmentation. The detail source was the uncorrected [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) alpha. We used the original 70 frames at 1920 × 1080 with no extra shutter. The selector was coarse, so we expanded the inner band to 80 pixels and the outer band to 112. These widths are shot-specific. Both correction passes started from the same fusion with plate color fitting off.

| Estimate | Large temporal deviations | Weighted mean absolute error |
| --- | ---: | ---: |
| MediaPipe selector | 87,166 | 0.001908 |
| Raw RVM | 1,070 | 0.001678 |
| Fusion | 1,118 | 0.001679 |
| Fusion after conservative motion repair, cap 0.20 | 204 | 0.001653 |
| Fusion after detail recovery, cap 0.45 | 146 | 0.001637 |

The [independent check](../examples/check_motion_qc.py) uses OpenCV DIS flow to align neighbors over 68 three-frame windows. It counts alpha deviations above 0.20 with photometric confidence above 0.80. The [curl review](temporal.md#daylight-portrait-check) uses a separately tuned input and a different correction cap.

**The temporal gain came from motion repair.** Combining the masks alone slightly increased the raw RVM count. Enabling local color fitting at 0.12 increased the initial count to 1,300. With the stronger motion pass that variant reached 133. The conservative correction kept every pixel on its original side of half coverage. Detail recovery on the unrefined fusion changed that classification at 4,537 pixel samples. No hand-painted reference was available. Check fine strands and intentional gaps against the plate when choosing a version.

## Research and model options

- [The ONYX team's workflow discussion](https://onyxofx.com/interview/) and [ONYX Ai Matte documentation](https://onyxofx.com/docs/) describe independent selector tracking and edge refinement, including an external mask input and separate inside and outside trimap controls. This Rust implementation uses its own algorithm. It has no ONYX dependency and makes no assumptions about proprietary weights.
- [Matte Anything](https://github.com/hustvl/Matte-Anything) pairs prompt-based segmentation with trimap generation and a refiner. [ViTMatte](https://huggingface.co/docs/transformers/model_doc/vitmatte) consumes the image and trimap together. See the [ViTMatte model page](https://huggingface.co/hustvl/vitmatte-small-composition-1k) for weights and terms.
- [MatAnyone 2](https://github.com/pq-yang/MatAnyone2) uses a first-frame mask and video to estimate soft coverage. Its learned quality evaluator is part of the published research. The diagnostic maps here measure direct disagreement. For stateful video models, use a helper that sees the sequence or import their per-frame masks. Check model and data licenses for the intended use.
