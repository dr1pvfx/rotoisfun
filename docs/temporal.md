# Checking temporal stability

Look at every requested split as well as the combined matte. A glass shape can wobble several pixels inside a car while the outer silhouette stays still. Inspect at shot speed and step through the suspect area over the plate. A stable edge should follow its landmark even when the camera shakes.

## Read the report

```sh
rotoisfun qc shot.roto --channel glass --samples 8 --shutter 0.5
```

Use the delivery exposure and include at least two frames on both sides of the interval when available. `qc` checks source decoding when a plate is present and evaluates the rendered coverage. The default scan works from the matte. Add `--motion-aware` to compare against local motion in the plate.

- `flag_count` counts distinct flagged frames, including empty or full mattes and area changes over 25%. `first_flags` describes up to 100. Narrow a long report with `--first` and `--last`.
- `temporal.checked_windows` counts overlapping three-frame windows. With fewer than three frames there are no temporal comparisons. The endpoints have only one neighbor, so review them manually.
- `temporal.flag_count` counts frames with temporal warnings only. `temporal.first_flag` gives the first one even if the full report hit the 100-frame cap. The returned thresholds are in plate pixels and fractions.

| Warning | Evidence | Review |
| --- | --- | --- |
| Position jitter | A strong reversal with at least 0.65 px travel each way, or an isolated centroid deviation of at least 0.65 px with opposite acceleration on both sides in a five-frame window | `centroid_offset_px` gives the displacement from the midpoint of the neighboring positions. Check for genuine contact or camera shake. |
| Coverage flicker | A reversal in total alpha by at least 2% of the mean of the neighboring areas, with a minimum change of one opaque pixel | Look for a pulsing edge, inconsistent opacity or a new occlusion. |
| Local alpha reversal | At least two opaque pixels' worth of residual reversing coverage in a 16 × 16 tile after allowing for translation, subpixel motion and sampling noise | Inspect the area starting at `tile_origin` in top-left plate coordinates. Look for an unstable seam, a disappearing detail or a change in topology. |
| Single-frame dropout or flash | One frame with no coverage between two nonempty mattes or the reverse | Check frame numbering, active ranges and missing segmentation results. |

The scan keeps three 8-bit alpha planes for the local comparison. Area and centroid use the full floating-point render. The local comparison aligns neighboring planes by the channel centroid, skips unchanged tiles and measures changes that immediately reverse. Steady drift, long dropouts and very fine chatter can escape these tests. Several independently moving objects in a single channel, large deformations and deliberate changes can cause warnings. Split shots at cuts and judge flagged frames in context.

Try the included pendulum. The ring moves smoothly in its own split. In the combined matte the ring crosses a stationary marker and briefly hides it. That real change in visible area can trigger warnings around the crossing. Inspect the two splits before making a correction.

## Separate moving hair from chatter

With a linked plate, use `qc` on at least three frames. Use the same samples and shutter as the render. Review a proposed correction in memory first, then write it to a new directory.

```sh
rotoisfun qc shot.roto --channel hair --motion-aware
rotoisfun qc shot.roto --channel hair --repair-output review/hair-v2
```

The same MCP tool accepts a JSON object. Omit `repair_output` to simulate the changes.

```json
{"project":"shot.roto","channel":"hair","motion_aware":true,"max_correction":0.2,"repair_output":"review/hair-v2"}
```

1. **Check the raw peak.** The original report remains available. For every local reversal the motion pass tests the actual contributing pixels of the highest scoring 16 × 16 tile. It estimates bidirectional Lucas–Kanade flow on active 8 × 8 blocks from the plate alone, then retries weak tracks near the peak using a reverse-checked patch search. Independent fits of brightness versus alpha on the previous and next images can protect a curl against a locally uniform background. The fits require high contrast, stable endpoints and R² of at least 0.97.
2. **Read the evidence.** `motion.first_events` gives coordinates, classification and evidence weighted by how much each pixel contributed to the alert. `plate_motion` requires measured movement on at least half the weight plus support from alignment or color. `suspect_jitter` means at least two opaque pixels of unexplained change. The rest are `uncertain`. Review the last two groups using `review_local_peaks`. The usual position, dropout and coverage checks are separate.
3. **Look beyond the peak.** `motion.pulses.frames` counts frames where a single 8 × 8 block contains at least two opaque pixels of candidate changes anywhere in the image. Review `strongest` and `first` even if the original peak follows the plate. A smaller isolated change can still qualify for correction. The example lists are capped at 100.
4. **Inspect corrections.** The default correction requires matched neighbors on both sides, low RGB error, similar neighboring alpha and an unexplained reversal. It limits each change to 0.20 alpha and keeps every pixel on its original side of 50% coverage. `max_correction` accepts values above 0 through 1. This can leave an incorrectly filled gap in place.
5. **Recover detail only where needed.** For a gap that flashes closed, try `--recover-detail` (MCP `recover_detail: true`) in a separate pass. This can cross the 50% contour. It requires a concentrated pulse with at least eight contributing samples and a strong common direction. Within 15 pixels of such a block's center it refines the motion at half-pixel intervals against both neighboring plates. The two matches must agree on the change. It skips solid cores and clear background. Check `motion.repair.contour_changes` and step through the differences over black and white. Repetitive textures, lighting shifts and new occlusions can still mislead it.

`motion.repair` includes changed frame and pixel counts, the maximum change and a second raw temporal scan. The before/after reversal sums measure the original candidate locations against the same original neighbors. Neither pass iterates corrected frames into subsequent predictions. Endpoints, zero-coverage transitions and jumps above 25% of previous area are protected. Split at cuts first. A lower error is useful only if the plate still supports the fine detail.

`repair_output` implies motion review. It writes one grayscale PNG16 sequence for the chosen channel, exposed as `source` with `component: "luma"`. It leaves the original project, keyframes, media and other splits untouched. For a comparison project use the same dimensions, numbering, FPS and plate, with just this sequence as a raster. Avoid adding a second copy of the subject to the original alpha. Recheck any required split reconstruction before delivery. The render gate below still uses the original scan.

### Daylight portrait check

The [daylight portrait](https://www.pexels.com/video/a-woman-with-curly-hair-looking-at-the-camera-8488865/) by Ivan S was tested over 70 frames at 1920 × 1080 with one sample and no added shutter. Of 68 windows, 52 had a raw local reversal. All 52 winning tiles had evidence of plate motion. Other blocks showed concentrated pulses at 1004, 1005, 1030, 1037, 1047, 1049 and 1053. The strongest was at (664, 928) in frame 1053.

| Master alpha | Pixels changed | 50% crossings | Large deviations across shot | Frame 1053 crop |
| --- | ---: | ---: | ---: | ---: |
| Input | 0 | 0 | 311 | 86 |
| Contour locked, cap 0.35 | 796 | 0 | 245 | 66 |
| Detail recovery, cap 0.55 | 1,136 | 307 | 122 | 2 |

Each pass started from the original master. The stronger settings are for this example. All three produced 52 raw alerts. The [comparison](images/curl-qc.gif) holds on the largest pulse.

An independent Python check aligned the original and revised PNGs using OpenCV DIS on one-third-size plate luma. It compared each center alpha to the mean of its two warped neighbors, counting absolute errors over 0.20 where the product of photometric confidence weights exceeded 0.80. The crop starts at (630, 890) and measures 56 × 56. Mean weighted absolute error in this crop on frame 1053 changed from 0.0404 to 0.0165. No hand-painted truth was available. These measurements describe this shot only.

The [Video Matting Benchmark](https://videomatting.com/content/paper/videoMattingBenchmark.pdf#page=8) discusses temporal coherence and accuracy as distinct concerns. [UnFlow](https://arxiv.org/abs/1711.07837) describes the value of forward and backward consistency for identifying occlusions. The checks here use their own thresholds and classical tracking.

To repeat this comparison on a shot, install `numpy` and `opencv-python` in a separate Python environment. The [check script](../examples/check_motion_qc.py) reads two folders containing grayscale PNG16 files named `matte.####.png`. Use a plate whose first decoded frame matches `--first`. Render the original channel with the same exposure and range as the repair.

```sh
python3 examples/check_motion_qc.py plate.mp4 before after \
  --first 1001 --last 1070 --crop 630 890 56 56 > comparison.json
```

## Correct a dense track

Keep a copy of the pre-edit project. Compare the moving edge to a feature on the plate and pin confirmed poses. Use this example only on a shape with consecutive keys. Replace the ID, range, pinned keys and revision with the values from `inspect`.

```sh
rotoisfun apply shot.roto --revision 7 --json '[
  {"op":"stabilize","id":"Side glass","first":1010,"last":1030,
   "max_shift":1.0,"strength":0.8,"pinned":[1017,1025]}
]'
```

The operation computes a centered correction from the original anchors. At full strength the new position is `(previous + 2 × current + next) / 4`. Constant velocity stays unchanged. Strength from 0 to 1 scales the correction. If any full-strength displacement exceeds `max_shift` (0 < pixels ≤ 4096), the whole pose and its immediate neighbors are protected. The filter leaves pins, range endpoints, gaps and held transitions intact. Relative handles, feather, opacity and timing are preserved. It creates no keys.

Use one pass and compare the edge, including the frames next to pinned poses. Re-key bad sparse poses directly. For neural or imported mattes, repair tracking or propagation from a good frame, then use a local vector correction if needed. Avoid mixing misaligned raster frames. That can introduce a ghost edge.

## Check the actual delivery

```sh
rotoisfun render shot.roto --output delivery/v02 --format exr --samples 8 --shutter 0.5 --check-temporal
```

The MCP `render` argument is `"check_temporal": true`. This opt-in check runs on the same floating-point samples used to encode the files, in frame order. It needs at least three frames. The renderer still parallelizes scanlines. A temporal warning stops the job and discards the temporary directory. The error names the channel, suspect frame and reason. Ordinary coverage warnings remain available through `qc`.

A default multichannel EXR checks `alpha` and all named planes. A PNG or single-channel EXR checks only its chosen matte. On success `temporally_checked` lists the scanned planes. An empty list means the check was off. For host exports, run `qc` separately and check the host's own interpolation and motion blur.

Recheck after corrections. If the motion is intentional, document the reviewed frames and omit the render check for that delivery. A clean report still needs a visual comparison of the final files to the plate.
