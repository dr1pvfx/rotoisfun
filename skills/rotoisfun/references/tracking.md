# Tracking with rotoisfun

Start from the reviewed [shot plan](shot-planning.md). Call `trackers` for installed methods, then `preview` the plate around motion changes within a continuous interval. Choose a hero pose with useful detail. Keep reference points in **full-size top-left pixels**. Set `search` a little above the greatest expected displacement on either axis in one frame. A huge search can find another copy of a repeated pattern.

## Probe before committing

`track_points` does not edit the project. Pass a few corners on the surface, such as a label, a fastener and the corner of a screen. Each row of `samples` keeps seed order. A lost point becomes null and stays lost. Check `first_lost` by index. The probe stops when every point is lost. For the CLI use `track-points` and pass the array as JSON to `--points`.

```json
{"project":"shot.roto","from":1001,"to":1008,"points":[[242,142],[528,125],[540,324]],"backend":"lk","search":24}
```

## Match the motion to the shot

| Method for `track` | What it follows | Good starting subject |
| --- | --- | --- |
| `auto` | Simplest well-supported similarity, affine or projective transform | A rigid surface with unknown motion |
| `similarity` | Position, angle and uniform scale | A badge on a turning wheel |
| `affine` | Adds shear and unequal axis scales | A moderately oblique surface |
| `planar` | Perspective homography | A sign, screen, wall or road |
| `flow` | Individual spline anchors relative to shared motion | A flexing edge, sleeve or changing silhouette |
| `translation` | One normalized correlation patch | A small translating detail. Default when method is omitted |

For a planar solve, distribute texture across the plane. Isolate moving reflections, parallax and foreground traffic. With `flow`, use a separate track for parts with unrelated movement. A shape with the same material surface across the shot is easier to follow than a silhouette whose visible surface changes. Split at cuts, reveals and major turns.

Use `lk` for the first pass. Try `patch` to cross-check uncertain features with overlapping patches. Both run locally on CPU. The default `features` budget is 160. Try 320 on a large detailed region. The default inlier `tolerance` is 2 plate pixels. A wider threshold admits more competing motion. Translation uses only its own patch and search controls.

## Track related splines in one request

Use `track` with `dry_run` and the revision returned by `inspect`. For example, a screen and its bezel move together while a hand crosses them. Create the named shapes first. Set the hand's keys to cover the crossing.

```json
{"project":"shot.roto","revision":4,"id":"screen","also":["bezel"],"exclude":["hand"],"method":"planar","from":1001,"to":1024,"search":36,"dry_run":true,"strict":true,"detail":true,"preview_frame":1013}
```

The feature region follows the primary shape. Supply `region` with a separate spline ID to measure a better textured area on that plane. It travels with the solution and resets at its existing keys. The region and `exclude` shapes remain unmodified. They can be disabled to keep them out of the matte. Exclusions mask sample centers on both plates. Leave clearance for the tracking window. On the CLI repeat `--also` and `--exclude` once per ID.

Read `reached`, `stopped`, `low_confidence` and `scores`. A high inlier count and low RMS describe the measured features. They cannot certify the silhouette. Check `local.direct` against `local.total` for flow. A long run without keys can accumulate drift even when every step looks plausible. Recheck at motion changes and at regular intervals. With `detail`, each 3×3 matrix maps pixels from the preceding processed frame to the reported frame before local deformation and two-way blending. The compact response keeps up to 64 scores. Request detail for up to 512 intervals.

With `dry_run`, set `preview_frame` to a frame inside the range for a PNG of the proposed combined matte over the plate, up to 1280 pixels on the long side. On the CLI use `--dry-run --preview-frame 1013 --output proposal.png`. A withheld solve or unreached frame returns `preview_unavailable`.

For a [staged matte](tools.md#refine-one-target), transfer the tested motion settings to `recipe.tracks`. Each entry needs `id`, `from` and `to`. Keep the project and revision on the outer `refine` call. Omit preview, dry-run, detail and strict flags. The recipe runs tracks in order, rejects partial results and saves editable poses in `tracked.roto`. Split each solve at confirmed cuts and target absences.

Repeat the verified request without `dry_run` and `preview_frame` to save. Both directions preserve all existing keys, including previous automated results. A retry should start on a fresh copy or remove only the unwanted keys. `strict` withholds the whole pass on early loss. Otherwise the verified prefix can be saved. Read `written` for the number of keys actually committed and `revision` before the next edit.

## Control drift between poses

Key all targets at both endpoints and important extremes. Use `bidirectional` to solve inward from every pair of keyed poses. For deformation, the keyed path guides optical flow. Local evidence refines the motion. If either pass fails, no keys are committed.

```json
{"project":"shot.roto","revision":7,"id":"sleeve","method":"flow","from":1032,"to":1016,"bidirectional":true,"max_disagreement":4,"dry_run":true}
```

Check `reverse.worst` for the shape ID, zero-based point, frame and pixel separation between independent passes before blending. Optional `max_disagreement` withholds the entire result when any point exceeds that limit. Add or correct a key at the worst pose and retry from the original bracket. Do not silently relax the threshold. During full occlusion, stop the visible track and start independently on the far side.

Inspect the overlay, rendered alpha and black/white composites at the worst frames and adjacent poses. Check at speed and run `qc` on each required split. A smooth path can still be on the wrong surface. Correct drift against the plate before considering any smoothing.
