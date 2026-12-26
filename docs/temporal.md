# Checking temporal stability

Look at every requested split as well as the combined matte. A glass shape can wobble several pixels inside a car while the outer silhouette stays still. Inspect at shot speed and step through the suspect area over the plate. A stable edge should follow its landmark even when the camera shakes.

## Read the report

```sh
rotoisfun qc shot.roto --channel glass --samples 8 --shutter 0.5
```

Use the delivery exposure and include at least two frames on both sides of the interval when available. `qc` checks source decoding when a plate is present and evaluates the rendered coverage. It doesn't estimate the object's true motion from the plate.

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
