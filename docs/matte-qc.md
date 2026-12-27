# Matte QC for a shot

Start with the brief. Identify the master silhouette, which splits must add back to it, which may overlap, and when each should disappear. Keep a versioned copy before corrections. Use the same frame range, samples and shutter as delivery. The examples use eight samples across half a frame. The default is one sample. [Raster mattes hold through the shutter](format.md).

Use [guide practice](../skills/rotoisfun/references/roto-practice.md) on every delivered plane and the merge. Compare the sharp pose, shutter result and convolved edge with the original. Check the 10%, 50% and 90% positions, lead and trail, faint tips and interior density at matched resolution. A good center offset can hide completely wrong edge widths. Use one sample and zero added shutter for raster-only finals. Recheck the exported masks under strong corrections in both directions. Fix and recheck any visible mismatch before release.

## 1. Scan every channel

Call MCP `matte_check` with these arguments, or run the CLI equivalent. MCP uses snake_case for options such as `plate_edges` and `small_pixels`.

```json
{"project":"shot.roto","all":true,"compact":true,"samples":8,"shutter":0.5}
```

```sh
rotoisfun matte-check shot.roto --all --compact --samples 8 --shutter 0.5
rotoisfun qc shot.roto --channel hair --samples 8 --shutter 0.5
```

For independently moving hair, run `qc` with `motion_aware: true` and a linked plate. Review `motion.first_events` and `motion.pulses` separately. A moving curl can be the strongest raw peak while an adjacent gap flickers. Use `repair_output` to write a new grayscale PNG16 sequence. Start with the contour locked. Inspect any `recover_detail` pass for changes to gaps and thin strands. [Motion review and repair](temporal.md#separate-moving-hair-from-chatter) describes the checks.

Use `compact` for the first flag and peak values with frame numbers. Drop `compact` for the full summary or a single-frame breakdown.

Read each entry under `channels`, including combined `alpha`. Use `spatial.metrics` to find extrema and their frames, then `spatial.examples` to locate suspects. These measurements are separate from the flag counts.

- **Topology.** At 50% coverage, `islands` counts small connected foreground components and `pinholes` counts small enclosed gaps. Both include areas up to `--small-pixels` (default 16). Check `border_sides` for unexpected clipping. A gap between curls or a limb leaving frame may be correct.
- **Density.** `residue_pixels` counts pixels with alpha strictly between 1% and 99% and no 50% crossing in the surrounding 7 × 7 neighborhood. Check for a thin core or a milky background. Hair, glass and broad motion blur can legitimately register here. `softness_px` is an edge-width estimate.
- **Timing.** `flag_count` includes empty or full frames and area jumps above 25%. `temporal.flag_count` counts frames with dropout, flash, position jitter, coverage flicker or local alpha reversal. `matte_check` lists the first four flagged frames per channel. Single-channel `qc` lists up to 100 and checks plate decoding when linked.

The [temporal scan](temporal.md) needs three frames, with an additional five-frame position test. Include two handles on either side where possible. Local comparisons align mattes by centroid. Steady drift can escape detection and real occlusion can trigger a warning. Review endpoints manually.

## 2. Inspect the evidence

Start with the most intricate frame and vary the background, as in [Adobe’s keying guidance](https://helpx.adobe.com/after-effects/desktop/animate-in-after-effects/keying/keying.html). Step through each suspect frame and its neighbors at full resolution. [Boris FX’s roto breakdown](https://www.borisfxlive.com/news/the-invisible-art-of-roto/) recommends viewing the matte, the composite and a color overlay. Start with `--samples 1 --shutter 0` to see the animated shape. Repeat at the intended shutter to check both ends of a blurred edge. The browser workspace offers a **Matte QC** menu for a quick review.

```sh
rotoisfun matte-check shot.roto --channel hair --first 1012 --last 1012 --plate-edges --samples 8 --shutter 0.5
rotoisfun preview shot.roto --channel hair --frame 1012 --view edges --crop 320 180 256 256 --max 0 --samples 8 --shutter 0.5 --output hair-1012.png
```

One frame automatically includes `frames` detail. For ranges, `--detail` allows up to 256 channel-frames. Center the crop around a reported `tile_origin` or `worst_xy`. MCP `preview` returns the PNG directly. Omit `output` and pass `crop` as `[left, top, width, height]` in full-resolution pixels from the top left. Set `max` to zero to preserve scale.

| View | What to check |
| --- | --- |
| `plate`, `overlay`, `edges` | Compare features with the yellow 50% contour. Cyan 10% and coral 90% guides show the transition. Match local defocus and directional blur. |
| `alpha`, `inverse`, `density` | Find leaks and holes. Density shows clear black, faint violet, 10–90% blue to teal, nearly opaque orange and solid white. |
| `black`, `white`, `gray`, `checker`, `split` | Look for bright and dark fringes. Split centers the wipe inside the crop and shows the plate on the left and a magenta background on the right. |

`--plate-edges` samples the 50% contour and searches ±5 px along its normal for an isolated plate edge. Check `measured` against `candidates` before trusting `p90_offset_px`. Positive `median_signed_px` places the detected plate edge outward. A null offset in a frame or an absent offset in the full summary means no usable measurement. Texture can mislead this test.

## 3. Check how the splits combine

```sh
rotoisfun matte-check shot.roto --channel subject --parts hair --parts skin --parts clothing --samples 8 --shutter 0.5
rotoisfun matte-check shot.roto --channel eyes --compare face --samples 8 --shutter 0.5
rotoisfun preview shot.roto --frame 1012 --channel hair --view difference --reference prior.roto --samples 8 --shutter 0.5 --output change-1012.png
```

**Additive splits.** Repeat `--parts` for distinct named channels in this project, or pass an MCP `parts` array. Use a separate master such as `subject`. The default `alpha` is a composited union and can differ from an additive sum. `reconstruction` compares the unclamped sum to the master. `missing_pixels` and `excess_pixels` measure equivalent opaque area. `above_one_code` counts absolute errors greater than 1/255. Keep nested detail masks out of the sum.

**Containment or revisions.** A is `--channel`, B is `--compare` or the same channel in `--reference`. Reference projects need matching dimensions and frame numbers. For eyes contained in face, inspect `comparison.metrics.extra_pixels` for leakage. Missing coverage elsewhere on the face is expected. On a single frame, `extra_xy` and `missing_xy` locate the strongest error in each direction. In `difference`, pink shows amplified excess A and cyan shows missing coverage. In `overlap`, amber and teal show A and B contributions, magenta their shared coverage. Use `--all` separately from `--channel`, `--compare` and `--parts`.

### Reading revision differences

Use a reference aligned to the same plate and time base. Rotating or resizing one version invalidates the comparison. A previous version can show what changed. Only an independently checked reference can tell you whether it improved.

- `iou` measures agreement above the 50% threshold. `soft_iou` divides summed minima by summed maxima, preserving fractional coverage. Two empty mattes score one.
- `boundary_iou` compares a one-pixel inner rim including frame borders. A large object can have high area agreement and a visibly shifted outline. This fixed-width check follows the intuition of [Boundary IoU](https://arxiv.org/abs/2103.16562). The paper’s scale-dependent protocol differs.
- `sad`, `mae` and `mse` measure absolute total, mean absolute and mean squared alpha error. `gradient_mae` measures the average change in signed error across neighboring pixels. Use it to find a difference in edge rolloff. These local measures complement visual checks. They do not reproduce the [image matting benchmark](https://alphamatting.com/eval_26.php).

## 4. Correct and verify

Fix the smallest confirmed fault and rerun the same checks. A fringe with sound alpha may need [RGB edge decontamination](https://helpx.adobe.com/after-effects/desktop/apply-effects-and-animation-presets/list-of-effects/matte-effects.html). These previews composite the original plate colors. Review the rendered files over the intended background and [play the whole range at normal speed](https://borisfx.com/documentation/silhouette-2027.0/Silhouette-2027/Tutorials-Tracker.html). Export with `render --format png-splits` for separate 16-bit grayscale folders, or `--format exr` for named half-float planes. With `--check-temporal`, both formats withhold the output directory on temporal warnings. Spatial and comparison metrics require a separate judgment. Record the revision, checked range, channels, intentional exceptions and unresolved frames.

## Test the requested subject

MCP `matte_check` accepts `anchors`. The CLI accepts `--anchors points.json` with the array alone. A planned solve accepts the same array in `settings.anchors`. These checks are independent of edge and motion scores.

```json
{"project":"candidate.roto","compact":true,"anchors":[
  {"frame":1001,"x":90,"y":110,"radius":2,"min":0.95,"max":1},
  {"frame":1001,"x":102,"y":135,"min":0,"max":0.05}
]}
```

Coordinates refer to full plate pixels even with cropped inference. Test the mean in an inclusive square of radius 0–64, entirely inside the plate. The default radius of zero tests one pixel. Use a single pixel for thin wires. Set bounds for soft coverage only where justified. At most 512 tests can be submitted. With `all:true` the anchors apply to the union. Specify one channel to test a split. The result gives `anchors.checked`, `failed` and `samples` with the original index, expected bounds, mean and pass state. A failed solve check adds `anchor_mismatch`. It leaves the candidate available for diagnosis.

Test held-out features as well as model prompts. Check known empty bars, visible background through spokes and the nearest unwanted instance. A passing point cannot establish boundary accuracy. A one- or two-frame solve reports `temporal_range:false`. Longer jobs can still lack valid motion windows after cuts, absences or insufficient tracking support.
