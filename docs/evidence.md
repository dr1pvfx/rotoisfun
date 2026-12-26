# Compare two matte versions against the plate

Use MCP `evidence` to check a stabilization pass or a candidate repair. It reads two alpha versions, tracks motion from RGB alone and measures both versions at the same matched pixels. It never writes a matte. Use `qc` with `motion_aware=true` to find suspect frames and `matte_check` for spatial checks and split relationships.

## Make the comparison

For stages from one refinement, ask for the `finished` and `stable` channels explicitly. Combining every stage into one alpha loses the distinction. This example marks a cut before 1025 and an absence from 1040 through 1042. Supply your own range, boundaries and review coordinates.

```json
{
  "project": "test/stages.roto",
  "compare": "finished",
  "channel": "stable",
  "first": 1001,
  "last": 1050,
  "cuts": [1025],
  "absent": [[1040, 1042]],
  "tiles": [[1012, 435, 880], [1038, 304, 578]]
}
```

For separate versions, give `reference` as the earlier project and `project` as the candidate. MCP accepts the same settings shown here on the CLI.

```sh
rotoisfun evidence test/delivery.roto --reference test/before.roto \
  --first 1001 --last 1050 --cuts 1025 --absent 1040,1042 \
  --tiles 1012,435,880 --tiles 1038,304,578
```

- `channel` defaults to aggregate `alpha`. `compare` names the earlier channel and defaults to `channel` in the reference project. Omit `reference` to compare channels within one project. Both versions must use the same linked plate, dimensions, timeline origin, frame rate and requested range.
- `first` and `last` are inclusive and default to the candidate's range. For a partial bake, use its actual range. Match delivery `samples` and `shutter` for splines. Defaults are one sample and zero shutter. Baked rasters already include their original exposure.
- `cuts` lists the first frames of new shots. Use inclusive `absent` intervals for known absences. Neither motion estimates nor neighbor tests cross those boundaries. A one- or two-frame segment has no complete temporal windows.
- `tiles` takes up to 128 triples of project frame, left and top in plate pixels. Copy `frame` and `tile_origin` from local reversal events. For an 8 × 8 pulse, subtract four from each origin coordinate, clipping at zero, to center a 16 × 16 probe there. For `review_gif`, give **centers** by adding eight to both coordinates and clipping them to the plate. `search` sets the per-axis displacement limit per frame in plate pixels, default 24, range 1–256.

## Read the evidence

1. Inspect `summary.changed`, `half_contour_changes` and `endpoint_changes`. These count differing PNG16 samples, samples crossing 50% coverage and differing samples at visible segment ends respectively. Counts include pixels where motion could not be estimated. A contour-preserving symmetric cleanup should leave the last two at zero. Check `nonzero_absent_pixels` for leaks in the candidate.
2. Check `checked_windows`, `unmatched_windows`, `coverage` and `strong_pixels`. Missing tracks, occlusions, flat regions and large color changes reduce available support. Null errors mean no measured data. A low count with poor coverage is inconclusive.
3. Compare `before_high` and `after_high`. Each counts individual samples whose alpha differs by over 0.20 from the mean of the tracked neighbors at joint weight above 0.80. `before_mae` and `after_mae` are mean absolute errors weighted over matched samples. Review `worst_windows` for up to eight frames with the largest remaining counts.
4. Inspect both `tile` (16 × 16) and `context` (64 × 64), clipped to the image. Each reports local coverage, errors and `neighbors` for up to two frames each way. Neighbor measurements use the union of fractional edges in either version (3% through 97%). Compare `matched_edges` with `edge_pixels` before interpreting `median_motion_px`. Lower `aligned_mae` than `fixed_mae` suggests that plate motion explains some apparent change. The four-neighbor check counts deviations over 0.20 from the aligned median where all four matches exist. Tiles at segment ends or in absences report `skipped`.
5. Check the original frames alongside both mattes on black and white. Preserve genuine motion when the plate and tracked samples support it. Review low-support regions by eye. A lower temporal error can also result from losing thin strands or gaps.

The whole-frame scan uses the native bidirectional patch tracker on a reduced grid and checks full-resolution RGB and alpha at each supported pixel. RGB weight is one through a maximum component error of four 8-bit levels and falls linearly to zero at sixteen. Left and right weights multiply. Tile probes solve directly from the center frame with full-resolution queries. They can diverge from the coarser shot-wide result. The [OpenCV DIS study](refinement-test.md) used different flow and photometric weighting, so compare counts within a single method.


## How to interpret a real review

On the [daylight curl study](refinement-test.md), a release MCP call compared the new SAM 2.1, ViTMatte and RVM blend immediately before temporal processing against its own stabilized and repaired alpha. It covered all 70 frames at 1920 × 1080 with one sample and zero shutter. All 68 temporal windows had some support. Of 57,440,153 matched pixel samples, 53,593,883 met the strong confidence threshold. Large errors fell from 167 to 7. The first and last frames stayed identical and no sample crossed 50% coverage. The matched area was 40.7% of the possible samples. The native patch matcher rejects ambiguous regions, including much of the plain wall.

At frame 1038, the probe at (304, 578) matched 95% of the 16 × 16 area against both immediate neighbors. Against 1037, the median edge displacement was 7.55 pixels. Mean absolute error on the candidate edges fell from 0.306 at fixed image coordinates to 0.033 after alignment. This supported preserving the moving upper loop. At frame 1033 the probe at (368, 881) matched only 38% of the area. No pixel there matched all four neighbors, so the four-neighbor outlier field was null. The 64 × 64 context matched 86% against adjacent frames. Check the smaller loop visually at this point even though the larger area has better support.
