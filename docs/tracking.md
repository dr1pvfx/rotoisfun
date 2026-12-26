# Motion tracking

A sign can carry its lettering through perspective changes. A sleeve needs the edge to bend independently of its center. Treat these as different problems. The same MCP tool, `track`, returns an editable key for every new pose in either case. All generated points and handles use the existing .roto format, so they also work in the browser, Nuke and Flame exports.

Start with [the agent recipes](../skills/rotoisfun/references/tracking.md) or call `guide` with `{"section":"tracking"}` in the running server. The server exposes `trackers` for discovery, `track_points` for read-only trajectories and `track` for spline propagation. A dry run with `preview_frame` returns JSON and an image of the proposed composite. No GPU runtime, model downloads or Python interpreter are needed for tracking.

## Try a surface solve

For a project with an existing sign and lettering, use these CLI equivalents of the MCP calls. Replace the sample points and revision with measured values from your shot.

```sh
rotoisfun trackers
rotoisfun track-points shot.roto --from 1001 --to 1008 --points '[[242,142],[528,125],[540,324]]'
rotoisfun track shot.roto --id sign --also lettering --revision 4 --method planar \
  --from 1001 --to 1032 --strict --dry-run --preview-frame 1016 --output proposal.png
```

Look at the sign across the shot. Use a separate `--region` spline around details fixed to the same plane if the sign itself has no texture. Use `--exclude` to mask an independently moving foreground object. Both measurement shapes can be disabled. Never attach a passing car to the road plane. Break the track where the surface disappears.

After review, repeat with the same revision and omit `--dry-run --preview-frame 1016 --output proposal.png`. A stale revision fails. A failed decode leaves the file untouched. A weak solve can commit its successful prefix unless `strict` or `bidirectional` is set. Existing keys have priority in both directions. Each call holds its own motion state and all attached shapes share one decode per step. Independent MCP calls run on blocking workers. Use `--threads` to bound the shared Rayon pool.

## Inside the solve

1. **Sample the surface.** The renderer and tracker flatten the same closed cubic contours. The tracker samples inside the moving region and tests source and destination feature centers against holdouts. It can supplement scarce corners with contour anchors and a grid. The patch extends beyond its center, so leave a margin around occluders.
2. **Measure displacement.** `lk` uses the Rust [optical-flow-lk](https://github.com/den59k/lucas-shi-rust) implementation of Shi–Tomasi detection and pyramidal Lucas–Kanade. Reuse of gradients and grayscale pyramids keeps costs shared between targets. Matches must survive a reverse check and photometric tests. A finer starting level gets a second chance on uncertain coarse results. Images above 2048 × 1152 in pixel count use integer box reduction internally. Tiny features can disappear. Coordinates and limits remain in plate pixels.
3. **Cross-check with patches.** `patch` is an alternative native Rust implementation inspired by [Fast Optical Flow using Dense Inverse Search](https://arxiv.org/abs/1603.03590). It searches a multiscale grid of overlapping patches near requested points, refines subpixel displacements, checks the reverse direction and combines nearby votes. It computes results only at requested locations and omits the paper's full raster and variational stage. It can handle some exposure changes. Flat or ambiguous patches can return no match.
4. **Fit shared motion.** The Rust fitter normalizes the two point clouds and tests deterministic random hypotheses. It scores clipped squared reprojection errors, refits supported estimates and checks for degeneracy, reflection, poles, extreme scale and excessive travel. See the [MIT homographies chapter](https://visionbook.mit.edu/homography.html) and [OpenCV's MSAC discussion](https://docs.opencv.org/4.x/de/d3e/tutorial_usac.html). OpenCV is not a build dependency. `auto` penalizes extra degrees of freedom. Explicit `similarity`, `affine` and `planar` require at least 3, 5 and 7 supporting observations respectively.
5. **Carry the curves.** Positions follow the fitted matrix. Relative handles use its local derivative. This preserves projective endpoint tangents. The interior of a projected cubic is approximated by a new cubic. `flow` additionally measures individual anchors, smooths local differences along each contour and updates tangent directions from the change in neighboring points. Lost local evidence falls back to supported motion. Generated keys use continuous interpolation. Existing keys retain their opacity, feather and hold settings.
6. **Limit drift.** `bidirectional` solves each interval from both ends. With `flow`, a cubic motion estimate from keyed poses guides the local search. Measurements correct it. An existing correction on a follower never votes on the leader's motion. The two paths are compared before blending. Neither a failed reverse pass nor excessive blended travel can publish a partial result. `max_disagreement` can also withhold the result above a chosen separation.

For planning planes, separating layers and correcting anchors, compare [Silhouette's tracking workflow](https://borisfx.com/documentation/silhouette-2027.0/Silhouette-2027/Tutorials-Tracker.html). The implementation here runs independently of any host application.

## Read the evidence

| Response | Interpretation |
| --- | --- |
| `reached`, `stopped`, `withheld` | Check all three before relying on the result. A reverse pass or final check can fail after reaching the forward endpoint. |
| `proposed`, `written`, `revision` | The number of proposed and committed shape keys and the revision for the next edit. Dry runs write zero keys. |
| `samples`, `matches`, `inliers`, `rms` | Feature counts and RMS reprojection error on supporting matches, in pixels. They describe the sampled plane. |
| `matrix` with `detail` | Row-major source-to-destination 3×3. Multiply by [x,y,1] and divide by the third coordinate. Each step precedes deformation and blending. |
| `local.direct`, `local.total` | Accepted local displacements and attempted anchors for the flow step. Review heavy reliance on shared motion. |
| `low_confidence`, `drift_risk` | Review cues for weak support, accumulated residuals on long unanchored tracks or differences between directions. |
| `reverse.worst` | Largest separation per shape, up to eight shapes. A discrepancy indicates where to inspect. True edge error needs a reference. |

One single-plane model cannot describe parallax across unrelated surfaces. Long tracks can drift with good per-step residuals. Repeated patterns may even pass a round trip. Inspect edges against the plate and correct the most uncertain poses. Prefer another key over a wider search when an edge changes identity.

## Verify on your own footage

The [MCP measurement example](../examples/check_tracking.py) uses the Python 3.10+ standard library to create a fresh sibling project. It sends the original plate and **only the retained keys** to rotoisfun. It compares all other generated anchor positions against the dense reference. The reference and media must live under the same MCP root.

```sh
python3 examples/check_tracking.py reference.roto trial.roto --id Fuselage --group \
  --keep 1001 1017 1034 1051 1067 --backend lk > trial.json
```

Use `--group` only for related active splines. Without it, the example measures the primary shape alone. Try `--backend patch` with another output file. The report times the `track` MCP round trip including plate decoding and saving. It excludes server startup, seeding, reference comparison and rendering.

### Local airliner study

On an Apple M3, a release build tracked a 67-frame, 1920 × 1080 trim of [Grigoriy Bunkov's airliner shot](https://www.pexels.com/video/commercial-airplane-in-blue-sky-flight-32327610/) through local stdio MCP. The test used 31 linked curves, 175 points, bidirectional flow, search 32 and a previously fitted reference. Timings are individual runs. The reference includes assisted tracking and manual corrections, so agreement measures repeatability against that project. It does not establish independent ground truth.

| Backend | Poses kept | Withheld frames | Median point error | 90th percentile | Worst | Track time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LK | 5 | 62 | 0.41 px | 1.84 px | 11.57 px | 2.87 s |
| Patch | 5 | 62 | 0.50 px | 2.04 px | 10.97 px | 3.01 s |
| LK | 9 | 58 | 0.19 px | 0.76 px | 5.42 px | 2.82 s |

The nine-pose run also kept frames 1009, 1025, 1042 and 1059. On its 58 held-out frames, mean intersection over union of rendered mattes at 50% alpha was 99.59%. A far-wing control point was still 5.42 pixels away on 1062. The two-way check flagged at least one point on every generated frame. The independent [temporal scan](temporal.md) flagged 63 of 65 windows. Fast thin edges and real motion can trigger these checks. This is a review pass. No stock footage, models or executables are included in the repository.

For controlled tests with known motion, run `cargo test --locked`. The [perspective test](../tests/planar.rs) checks homography and tangent accuracy. The [deforming strip](../tests/flow.rs) compares local flow to similarity. The [bracket tests](../tests/brackets.rs) cover keyed corrections, loss of texture and travel limits. The [MCP round trip](../tests/workflow.rs) tests tool discovery, point loss, a proposed overlay image, holdouts, stale revisions and withheld writes.
