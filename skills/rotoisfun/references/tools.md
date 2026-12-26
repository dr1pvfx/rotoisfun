# Tool recipes

Use native MCP tools when present. Otherwise use the same subcommands through the local `rotoisfun` executable. MCP paths are relative to its configured root, CLI paths to the current directory. CLI success returns JSON, errors go to stderr with nonzero status. Run `rotoisfun schema edits` for all operations or `rotoisfun schema project` for the file format.

## Assess and plan

```sh
rotoisfun init shot.roto --source 'plate.####.exr' --first 1001 --last 1080 --fps 24 --brief "Visible bicycle. Separate wheels. Exclude fence."
rotoisfun inspect shot.roto
rotoisfun assess shot.roto --output review-v1
rotoisfun assess-page review-v1 --page 1
rotoisfun preview shot.roto --frame 1001 --view plate --max 1280 --output plate-1001.png
```

MCP `assess` takes `{"project":"shot.roto","output":"review-v1"}`. Use a new directory inside the shot root. It contains source thumbnails. Check that `frames_scanned` matches the requested inclusive range, including handles. Open `assess_page` with `{"assessment":"review-v1","page":1}`, then follow `next_page` until null. The CLI returns the PNG path in `sheet`. Read each row left to right and check page boundaries. Repeat `assess` with an optional fixed `crop` in a fresh directory for a small detail. Retain the full-frame scan as context.

**Read the signals.** The scanner samples native pixels on every frame. `change` is mean absolute RGB change from the previous frame on a 0–1 scale. Large change (at least 0.08), low contrast, dense fine detail and broad edges each add a reason. No reasons gives easy, one gives medium, two or more gives hard. Change at least 0.18 or a possible cut also gives hard. Contrast, detail, edge width and change use the crop. Backing and cuts use the full plate. A colorful uniform border can suggest a screen. A flash can look like a cut. A tiny blink can leave the entire frame score unchanged. Follow the [visual rubric](shot-planning.md) for each target.

**Return visual labels.** In MCP pass the following object as `labels` in `plan` alongside `project` and `assessment`. In the CLI save just this object as `labels.json` and use `rotoisfun plan shot.roto --assessment review-v1 --labels labels.json`. This example assumes the wheel is briefly hidden behind the fence. Include every requested part in your own plan.

```json
{
  "targets": {
    "front wheel": [
      {"first":1001,"last":1032,"subject":"rigid","screen":"none","difficulty":"easy","note":"Distinct tire against pale road."},
      {"first":1033,"last":1034,"subject":"absent","screen":"none","difficulty":"easy","note":"Fence completely hides wheel."},
      {"first":1035,"last":1080,"subject":"rigid","screen":"none","difficulty":"hard","risks":["blur","fine_gaps"],"note":"Wheel returns with blurred spokes."}
    ]
  },
  "cuts":[],
  "dismissed":[]
}
```

- Each target needs ordered inclusive intervals from first through last. Subjects are `rigid`, `deforming`, `hair`, `glass`, `sky`, `absent` or `uncertain`. Screens are `none`, `green`, `blue` or `uncertain`. Optional risks are `blink`, `occlusion`, `blur`, `fine_gaps`, `low_contrast`, `perspective`, `spill` and `reflections`.
- Include each new shot's first frame in `cuts`. Begin a new interval there for every target. Record false cut candidates in `dismissed` after inspecting both sides. Check all pages, since the summary lists only the first 32 candidates.
- Compare `visual` and `pixel_difficulty` in the response. Review any discrepancy against the actual edge. Resolve `needs_review` before solving. Read `tools.actions` and `tools.key` for the proposed strategy and backing helper. Check the helper's runtime, input encoding and authorization before use. Planning runs no models.
- Save the decisions with `output` (CLI `--output review-v1/plan.json`) pointing at a new JSON file in an existing folder. Keep the labels with the work. Complete planning before changing the project revision. Rescan if media changes in place, even if paths and revision stay the same.

## Inspect and edit

Open the preview. For a movie, supply its path and desired first frame. Its decoded frame zero maps to that number. The tool reads dimensions and rate. Explicit last frames avoid silent truncation at gaps in numbered sequences. The .roto canvas is top-left, positive y down. Key times are integer frame numbers. Cubic points have absolute `p` and relative `i` and `o` offsets. Use zero offsets for corners. A shape holds outside its keyed span, limited by its optional inclusive lifetime.

A compact example of MCP `apply` arguments follows. Replace sample coordinates with observations from the plate. For CLI pass just the edits array via stdin, `--file` or `--json`, with the project and revision as separate arguments. For example, run `rotoisfun apply shot.roto --revision 0 --file edits.json`.

```json
{
  "project":"shot.roto","revision":0,
  "edits":[
    {"op":"put","shape":{"id":"front tire","channel":"wheel","keys":{"1001":{"feather":1,"points":[
      {"p":[150,100],"i":[-28,0],"o":[28,0]},
      {"p":[200,150],"i":[0,-28],"o":[0,28]},
      {"p":[150,200],"i":[28,0],"o":[-28,0]},
      {"p":[100,150],"i":[0,28],"o":[0,-28]}
    ]}}}},
    {"op":"transform","id":"front tire","frame":1011,"translate":[60,-3]},
    {"op":"polygon","id":"fence","channel":"wheel","frame":1001,"points":[[165,20],[172,20],[172,250],[165,250]]},
    {"op":"layer","id":"fence","mode":"subtract"}
  ]
}
```

`put` replaces a whole shape. Use `key`, `point` or `style` for smaller corrections. `transform` without a frame transforms every key. `split` inserts an anchor after a zero-based point index across all keys. For tracked poses, call `trackers` and see [point probes, planar solves, linked shapes, exclusion masks and two-way flow](tracking.md) or call `guide` with section `tracking`. Pass `method`, `from`, `to`, `search`, shape `id`, `revision` and `project` to `track`. Inspect `stopped`, `low_confidence` and the reached frame. Manual keys re-anchor the track. Later retries treat prior generated keys as anchors too.

## Use soft coverage

Check `models` for registered executables and inference profiles. A ComfyUI or HTTP profile sends one RGB image for every project frame. Check approval for the destination and costs first. Choose the profile by `helper` name in `assist` and use only its allowed options. Use the rotoisfun-dev skill to add providers. With matching local weights, call `assist` with helper `sam3` and options `{"text":"bicycle"}`, `sam2` and `{"box":[100,200,500,700]}`, or `corridorkey2` and `{}`. Supply an id, channel, project and revision. The built-in `chroma` accepts `{"screen":"blue"}` or `{"screen":"green"}`. Keep the generated .rotoisfun media directory.

For an exported matte from Sammie-Roto or another tool, use this edit with matching dimensions and numbering. Use component `luma` for grayscale, `alpha` for RGBA. Raster layers are below all vector operations. To extract an editable outline, call `trace` with a new id. Set `mute_raster` when evaluating only the new vector. Split off empty frames, holes and disjoint parts manually.

```json
[{"op":"raster","raster":{"id":"rough","channel":"hero","source":"masks/alpha.####.png","component":"luma","first":1001,"last":1080}}]
```

For a rough full-shot raster, try the built-in `guided` helper with `{"raster":"rough","radius":5,"epsilon":0.001}` and the same output channel. It fits coverage to local plate luminance and disables the original layer. Check for background texture leaking into the edge, especially on similarly bright surfaces. Disable the new result and re-enable the original if worse. Compare the [guided filtering paper](https://pubmed.ncbi.nlm.nih.gov/23599054/).

## Combine model outputs

Use `guide fusion` for the full contract. On a working copy, keep each input on its own named channel. The combined alpha of that working project includes all inputs. Call `fuse` with `{"project":"shot.roto","base":"selector","detail":"soft","output":"fusion-v1"}`. Add a third independent `support` channel if available. Use `core` to protect solid foreground and `holdout` for occluders. Review the trimap and disagreement maps over the plate. Run `qc` on `fusion-v1/fused.roto` with `motion_aware:true` and compare against individual source masks. A tighter trimap can cut out thin strands. Plate-color refinement can introduce chatter.

For ViTMatte first use `trimap_only:true` and omit `detail`. Attach the resulting `trimap.####.png` as a disabled luma raster named `guide`, spanning every frame. Run registered helper `vitmatte` via `assist` with `options:{"trimap":"guide"}` into a separate detail channel. Then fuse that channel with the original selector.

## Face cleanup and projection

Read `guide surface` and `models.surface_solvers`. Call `surface` with `{"project":"shot.roto","solver":"gnm","reference":1007,"channel":"skin","atlas":1024,"output":"fit-v1"}` using an actual visible-skin channel and clear reference pose. A registered MediaPipe solver gives an orthographic proxy. Use `mesh` instead of `solver` to reuse solved JSON. Check `manifest.json`, projection over the plate, UV seams, blinks and occlusions. Surface EXRs contain signed RGB normals, A coverage, Z depth, uv.RG and st.RG reference coordinates. Mask projection by `min(A, st.B)`. Keep data linear. The camera matches this face solve and does not establish a world-space camera track.

## Inspect matte quality

Call MCP `guide` with `{"section":"matte-qc"}` for the professional review workflow. A small first call is `matte_check` with `{"project":"shot.roto","all":true,"compact":true,"samples":8,"shutter":0.5}`. Check individual channels, including those hidden by opaque layers.

```sh
rotoisfun matte-check shot.roto --all --compact --samples 8 --shutter 0.5
rotoisfun matte-check shot.roto --channel hair --first 1006 --last 1006 --plate-edges --samples 8
rotoisfun preview shot.roto --channel hair --frame 1006 --view edges --crop 120 90 300 180 --max 0 --samples 8 --output edge.png
rotoisfun matte-check shot.roto --channel eyes --compare face --samples 8
rotoisfun matte-check shot.roto --channel alpha --parts hair --parts clothing --parts skin --samples 8
```

For a nested split check `comparison.metrics.extra_pixels.max` and inspect the peak with `overlap`. For a partition check `reconstruction.metrics.max_error`. Leave nested features out of the sum. Use `--reference old.roto` and `preview --view difference` to see the direction and location of changes. Specify `crop` as a full-plate [left, top, width, height] array in MCP. The returned origin plus scaled preview coordinates maps back to the full plate.

## Resolve temporal flags

Run `qc` for each requested split and `alpha`. Read `temporal.checked_windows`, `temporal.flag_count` and `first_flags`. Use `--first` and `--last` to narrow long reports. Preview the plate, alpha and overlay at the suspect frame and two frames each way. A `tile_origin` gives the top left of a suspect region in plate pixels. A single-frame dropout may indicate missing helper coverage. Re-run the affected track from a verified pose or patch that interval manually.

For hair on a linked plate use MCP `qc` with `{"project":"shot.roto","channel":"hair","motion_aware":true}`. Review `motion.first_events`, especially `uncertain` and `suspect_jitter`. Also inspect `motion.pulses.first` even when every peak tracks the plate. Add `"repair_output":"review/hair-v2"` for a new grayscale PNG16 sequence. The default correction is capped at 0.20 and preserves the 50% contour. If an actual opacity pulse fills a gap, test `recover_detail:true` on a fresh output and inspect `contour_changes` and the difference view. Compare neighboring frames of the resulting sequence. Check split sums again before replacing any delivered raster.

For a dense spline with verified chatter, work on a versioned copy. In this example the wheel has a key on every frame and frame 1012 is an approved pose. Supply this array to `apply` at the current revision.

```json
[{"op":"stabilize","id":"front tire","first":1001,"last":1020,"strength":0.8,"max_shift":1.0,"pinned":[1012]}]
```

The edit moves existing anchors toward their neighbors with a centered three-frame filter. `strength` runs from 0 to 1. `max_shift` bounds the full-strength correction in plate pixels. Larger changes protect the pose and its neighbors. The range endpoints, optional pins, holds, gaps, relative handles and styles stay intact. Sparse keys need manual adjustment. Compare the result against the plate before adopting it.

## Handoff

```sh
rotoisfun inspect shot.roto --id 'front tire' --frame 1006
rotoisfun preview shot.roto --frame 1006 --view overlay --max 0 --samples 8 --output check-1006.png
rotoisfun qc shot.roto --channel wheel --samples 8 --shutter 0.5
rotoisfun render shot.roto --output delivery/v01 --format exr --samples 8 --shutter 0.5 --check-temporal
rotoisfun export shot.roto --output delivery/shot.nk
rotoisfun export shot.roto --channel wheel --output delivery/wheel.mask
rotoisfun export shot.roto --output delivery/shot.py --samples 8 --shutter 0.5
```

For crisp graphics with no observed motion blur use `--samples 1 --shutter 0`. PNG is straight white RGBA16. Use `--format png-splits` without `--channel` for one 16-bit grayscale folder per channel plus `alpha` in a single render. EXR is premultiplied white RGBA half with `<channel>.A` split planes unless a single channel was selected. `alpha` is the union. Nuke receives editable curves plus reads for enabled rasters, with approximate feather. For Flame, use a separate `.mask` per channel to keep holdouts local. Load it in GMask Tracer. Only enabled vector shapes become splines. Inspect the returned shape count, skipped rasters and warnings. Verify the first and last keyed poses, a deforming in-between, holds and subtractive regions. Blur and tangent interpolation can differ. Rebuild XOR in Flame. Retain the reference EXRs for raster coverage and exact blur.

A `.py` export generates a Python Batch builder, an editable GMask Tracer setup per vector split and rendered matte clips. Running the builder inside Flame creates a new group and saves a native .batch. Report this as pending until performed and checked. Preserve any adjacent media folders. Do not modify a live host project without authorization.
