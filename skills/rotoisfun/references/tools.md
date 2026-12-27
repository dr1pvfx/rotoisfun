# Tool recipes

Use native MCP tools when present. Otherwise use the same subcommands through the local `rotoisfun` executable. MCP paths are relative to its configured root, CLI paths to the current directory. CLI success returns JSON, errors go to stderr with nonzero status. Run `rotoisfun schema edits` for all operations or `rotoisfun schema project` for the file format.

## Restore soft tracking detail

For motion blur or shallow focus, see [plate deblurring](../../../docs/plate-deblur.md) in the source checkout. Compare a short, local RGB16 pass with the original at speed. Use the restored sequence for a separate working project and verify edges against the plate. Keep the original for final coverage and picture delivery.

## Assess and plan

```sh
rotoisfun init shot.roto --source 'views/v01/plate.####.png' --first 1001 --last 1080 --fps 24 --brief "Visible bicycle. Separate wheels. Exclude fence."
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

- Each target needs ordered inclusive intervals from first through last. Subjects are `rigid`, `deforming`, `hair`, `fur`, `fine`, `atmosphere`, `emission`, `reflection`, `shadow`, `glass`, `sky`, `absent` or `uncertain`. Screens are `none`, `green`, `blue` or `uncertain`. Optional risks are `blink`, `occlusion`, `blur`, `fine_gaps`, `low_contrast`, `perspective`, `spill` and `reflections`.
- Include each new shot's first frame in `cuts`. Begin a new interval there for every target. Record false cut candidates in `dismissed` after inspecting both sides. Check all pages, since the summary lists only the first 32 candidates.
- Compare `visual` and `pixel_difficulty` in the response. Review any discrepancy against the actual edge. Resolve `needs_review` before solving. Read `tools.actions` and `tools.key` for the proposed strategy and backing helper. Check the helper's runtime, input encoding and authorization before use. Planning runs no models.
- Save the decisions with `output` (CLI `--output review-v1/plan.json`) pointing at a new JSON file in an existing folder. Keep the labels with the work. Complete planning before changing the project revision. Rescan if media changes in place, even if paths and revision stay the same.

For a complete planned target, read [solve](solve.md). Use the saved plan and current revision with `solve` or `submit_solve`. Decide whether the result warrants a reblend using `evidence` and `review_gif`. Check `render` with `verify:true` on PNG and EXR output.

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

Check `models` for registered executables and inference profiles. A ComfyUI or HTTP profile sends one RGB image per processed frame and a grayscale guide for trimap profiles. Check approval for the destination, pixels and cost first. Choose the profile by `helper` name in `assist` and use only its allowed options. Use the rotoisfun-dev skill to add providers. With matching local weights, call `assist` with helper `sam3` and options `{"text":"bicycle"}`, `sam2` and `{"box":[100,200,500,700]}`, or `corridorkey2` and `{}`. Supply an id, channel, project and revision. The built-in `chroma` accepts `{"screen":"blue"}` or `{"screen":"green"}`. Keep the generated .rotoisfun media directory.

For an exported matte from Sammie-Roto or another tool, use this edit with matching dimensions and numbering. Use component `luma` for grayscale, `alpha` for RGBA. Raster layers are below all vector operations. To extract an editable outline, call `trace` with a new id. Set `mute_raster` when evaluating only the new vector. Split off empty frames, holes and disjoint parts manually.

```json
[{"op":"raster","raster":{"id":"rough","channel":"hero","source":"masks/alpha.####.png","component":"luma","first":1001,"last":1080}}]
```

For a rough full-shot raster, try the built-in `guided` helper with `{"raster":"rough","radius":5,"epsilon":0.001}` and the same output channel. It fits coverage to local plate luminance and disables the original layer. Check for background texture leaking into the edge, especially on similarly bright surfaces. Disable the new result and re-enable the original if worse. Compare the [guided filtering paper](https://pubmed.ncbi.nlm.nih.gov/23599054/).

## Refine one target

After `assess`, visual review and `plan`, use `guide refinement` for the stage contract or `rotoisfun schema recipe` for valid fields. Start with a short comparison. Pick a **new output directory** for each run. Use the current source revision. The shot needs a linked plate and an enabled `base` channel. With a `selector` helper, give `base` an unused name instead. Recipe channel references use enabled source channels. Spline tracks refer to shape IDs.

This MCP `refine` call tests a trimap without loading a model. Assume an existing channel named `person`. The overlay should cover both sides of the hairline, flyaways and moving gaps through the curls. Check several frames at 1:1.

```json
{
  "project":"shot.roto","revision":3,"base":"person","first":1010,"last":1018,
  "output":"person-test",
  "recipe":{"passes":[{"mode":"trimap","band":{"erode":4,"dilate":10,"overlay":0.65}}]}
}
```

In the CLI, save only the inner `recipe` object as `edge.json`. Use the same input and range.

```sh
rotoisfun refine shot.roto --revision 3 --base person --first 1010 --last 1018 --output person-test --recipe edge.json
rotoisfun preview person-test/pass01_overlay.roto --frame 1014 --view plate --max 0 --output guide.png
rotoisfun preview person-test/stages.roto --frame 1014 --channel pass01_trimap --view alpha --max 0 --output change.png
```

White marks the input's 50% contour. Green and cyan mark inner and outer unknown pixels. Magenta identifies painted unknowns. Adjust the widths to the measured edge. To reach a few distant hairs, add a separate animated channel to `band.unknown`. Use `outside_only:true` to limit that extra region to the outside. Reducing the inner width can save a narrow foreground core. For a known opaque interior or clear background, set `band.core` or `band.background` to independent control channels.

**Choose a source.** Keep an existing good track. To propagate a tested pose inside a recipe, add a track such as `"tracks":[{"id":"door","method":"planar","from":1010,"to":1018}]`. First use `track` with `dry_run:true`. A lost recipe track aborts the bake. Split tracks at cuts and absences. For a helper selector use one of these alternatives.

- SAM 2.1 can use a rough channel as a mask. With `"selector":{"helper":"sam2","seed":"rough","options":{"frame":1014}}` it propagates from that frame in both directions. For multiple conditioning frames, put `"keyframes":[{"frame":1012,"mask":"seed"},{"frame":1016,"points":[[305,159],[373,177]],"labels":[1,0]}]` in `options` instead. Include at least one key per visible segment. Labels 1 and 0 mark foreground and background. Boxes and clicks use pixels relative to the padded crop, clipped at plate bounds.
- SAM 3 can follow the leftmost reference subject with `"selector":{"helper":"sam3","options":{"text":"person","frame":1014,"indices":[0]}}`. Omit `indices` for all instances. An optional `score_threshold` gates object scores. Check ID changes and missing detections. Use a single visible segment for an explicit reference frame.
- On a confirmed screen, test `"selector":{"helper":"corridorkey2"}` on display-ready footage and `"passes":[{"mode":"raw"}]` to preserve soft coverage. Review each split independently.

**Separate the problems.** Use a `trimap` pass to inspect and return the input unchanged. To confine binary cleanup to an animated face region, try `"cleanup":{"region":"face","fill_holes":8}`. Inspect the result against the neighboring curls. If auto propagation swaps subjects, try SAM 2 with `manual:true` and matching box or click keyframes. This solves each frame independently. Check temporal stability again.

**Refine in order.** A first `raw` pass uses leveled source alpha, `hard` uses binary cleanup and the default `guided` fits that binary edge to plate color. For fractional inputs, start directly with `native`, `detail` or `model` to use the prepared matte. These three modes can repeat. Each builds a new trimap from the preceding result. Test each addition against the previous pass. Use the simplest sequence that retains real detail.

For example, the following recipe mixes a second soft estimate named `key`, refines its edges with registered MEMatte, protects a reviewed pose during temporal filtering and removes a foreground pole. This assumes channels `person`, `key`, `flyaways` and `pole` already exist and the full test range is visible. Replace the model with `vitmatte` or an authorized trimap backend if needed. The pipeline supplies the guide automatically. Omit `stabilize` for the spatial comparison.

```json
{
  "passes":[
    {"mode":"detail","channel":"key","band":{"amount":0.6,"erode":4,"dilate":10}},
    {"mode":"model","inference":{"helper":"mematte"},
     "band":{"erode":3,"dilate":6,"unknown":"flyaways","overlay":0.65}}
  ],
  "pins":[1014],
  "stabilize":{"mode":"symmetric","strength":0.4,"max_correction":0.1,"preserve_contour":true},
  "composite":[{"channel":"pole","op":"holdout"}]
}
```

Use `cuts` for first frames after cuts and ordered inclusive `absent` pairs for complete disappearance. A pin keeps the finished alpha during stabilization. Final composites still apply in list order, except on absent frames.

For motion and lens matching use the [finishing recipes](#match-shutter-and-defocus) below before approving any bake.

**Diagnose the first bad stage.** Inspect `report.json` and the per-frame rows in `frames.jsonl`. Preview a named channel in `stages.roto`. Its combined alpha contains diagnostic layers.

| Signal | Check and action |
| --- | --- |
| Wrong subject or missing section | Compare `selector`, `raw`, `hard` and `prepared`. Correct the reference prompt, track, crop or cleanup before widening the band. |
| `selection.unexpected_empty` | Check identity, exits, cuts and missing input coverage at `selection.first_empty`. Do not replace missing coverage by spreading neighboring alphas. |
| `weak_guide_count`, `fallback_count` or `peak_disagreement` | Open the flagged frame and crop. Check `pass01_trimap` for missing foreground or background and `pass01_delta` for input versus estimate. Model passes also save `pass01_estimate`. A fallback can retain the base despite missing detail. Repeat for later passes. |
| `review.peak_correction`, lost gaps or lag | Compare `finished`, `stable` and `correction`. Symmetric mode needs both neighbors. Causal mode uses previous stabilized coverage. Check `stabilization.skipped` for cuts, coverage jumps and missing neighbors. Pin real events, raise sensitivity or reduce strength if movement is damped. |
| Errors only in `final` | Check the order, polarity and timing of `composite` channels. A holdout multiplies by one minus the occluder's alpha. Subtract removes coverage by arithmetic difference. |

Enable `recipe.motion_aware` on difficult shots for a plate-based check of the final matte per visible segment. Read `review.motion.first_review` and `first_pulses` separately. Inspect the flagged tiles and the per-segment motion records in `frames.jsonl`. A supported peak can coexist with a pulse elsewhere. This review does not modify the output.

Use `tracked.roto` for spline revisions. Run `matte_check` and motion-aware `qc` on `refined.roto` over the actual bake range, then review the `final` channel against the plate. A subrange can retain earlier project frame numbers for movie timing. Preserve the bake directory and original linked media. Use the final PNG16 luma sequence when attaching the approved pass to a split project. Keep the artist source separate.

## Combine model outputs

Use `guide fusion` for the full contract. On a working copy, keep each input on its own named channel. The combined alpha of that working project includes all inputs. Call `fuse` with `{"project":"shot.roto","base":"selector","detail":"soft","output":"fusion-v1"}`. Add a third independent `support` channel if available. Use `core` to protect solid foreground and `holdout` for occluders. Review the trimap and disagreement maps over the plate. Run `qc` on `fusion-v1/fused.roto` with `motion_aware:true` and compare against individual source masks. A tighter trimap can cut out thin strands. Plate-color refinement can introduce chatter.

For ViTMatte first use `trimap_only:true` and omit `detail`. Attach the resulting `trimap.####.png` as a disabled luma raster named `guide`, spanning every frame. Run registered helper `vitmatte` via `assist` with `options:{"trimap":"guide"}` into a separate detail channel. Then fuse that channel with the original selector.

## Match shutter and defocus

Read [guide practice](roto-practice.md#motion-blur) first. The numbers here illustrate a linked plate with real handles, a moving `tire` channel and five visible test frames. Replace every setting with plate evidence. Use fresh outputs. Choose **one** route for each boundary.

| Input to the operation | Where to set exposure |
| --- | --- |
| Live vectors, including new moving corrections on a raster | Set both `samples` and `shutter` in `solve.settings` or `refine.recipe`, or at top level for `fuse`, `preview`, `matte_check`, `qc` and `render`. Use the same values wherever those live curves are evaluated. The planned solve defaults to 1 sample and 0 shutter. |
| Raster only, including a solved or fused sequence | Use `"samples":1,"shutter":0`. Raster pixels are held even at higher settings. If missing motion, go back to curves or recover plate detail within a trimap. |
| Multiple planes requiring different focus or timing | Finish separately. Attach only the approved bakes to a clean project with original geometry and timing. Verify the merged edge and every split. |

**Animated shapes with Gaussian defocus.** Inspect the instantaneous pose and integrated motion first. This example assumes 24 fps, 1/48 s, converged sampling and a measured residual sigma of 1.5 px. The `raw` pass preserves the fractional shutter ramp. The default guided pass can change it.

```sh
rotoisfun preview wheel.roto --channel tire --frame 1003 --view edges --max 0 --samples 1 --shutter 0 --output pose.png
rotoisfun preview wheel.roto --channel tire --frame 1003 --view edges --max 0 --samples 48 --shutter 0.5 --output exposure.png
rotoisfun refine wheel.roto --base tire --first 1001 --last 1005 --output work/tire \
  --json '{"passes":[{"mode":"raw"}],"samples":48,"shutter":0.5,"finish":{"feather":1.5}}'
```

In MCP pass the inner JSON as `recipe` to `refine`. Only `refine` accepts `finish` and `finish_keys`. The `feather` there is Gaussian sigma in plate pixels (0–100, approximated above 6). Shape feather is a transition width. Trimap `pre_blur` affects guide construction. For a focus pull, set the start value in `finish` and add e.g. `"finish_keys":[{"frame":1003,"finish":{"feather":1.1}},{"frame":1005,"finish":{"feather":0.4}}]`. Keys interpolate linearly as full snapshots with neutral defaults for omitted fields. Compare the intermediate frames. Finish runs before stabilization and final composites.

**ML, key or mixed solve.** Compare against the untreated result first. For an approved bake skip straight to QC. For a measured residual only, run `refine` on `solve.candidate` with `--base` set to the returned `solve.channel` (`final` or `repair`), or on `fused.roto` with `--base fused`. Use the actual bake range. This example assumes the entire fused layer needs 0.6 px more Gaussian softness.

```sh
rotoisfun refine work/mix/fused.roto --base fused --first 1001 --last 1005 --output work/focus \
  --json '{"passes":[{"mode":"raw"}],"samples":1,"shutter":0,"finish":{"feather":0.6}}'
```

**Measured lens kernel.** For shaped bokeh, start from a motion-matched PNG16 luma sequence without the Gaussian finish above. Use `solve.candidate_source`, `fuse` output `matte.####.png`, `refine` output `final/matte.####.png` or a `render --format png-splits` channel. The [local skill script](../scripts/convolve_matte.py) needs Python with NumPy and OpenCV. It runs outside MCP. Use the actual skill path or [host Convolve](roto-practice.md#match-lens-defocus-with-convolution) when the script is unavailable.

Save the measured PSF as an odd-height, odd-width JSON matrix of finite nonnegative numbers in observed image orientation. The center pixel is the origin. Use one fixed response per run. A unit impulse `[[0,0,0],[0,1,0],[0,0,0]]` should return the input unchanged. The script normalizes the weights and preserves asymmetry. Check `kernel_centroid_offset_px` for unwanted shifts. Borders repeat the outer pixel. Supply overscan and crop afterward where that assumption fails.

```sh
python3 "${CODEX_HOME:-$HOME/.codex}/skills/rotoisfun/scripts/convolve_matte.py" \
  --source 'work/exposed/tire/matte.####.png' --first 1001 --last 1005 \
  --kernel psf.json --output work/tire-focus
```

**Return to the shot.** Use the [raster edit](#use-soft-coverage) with `component:"luma"` and the selected sequence, e.g. `work/tire-focus/matte.####.png`. Give the clean delivery project the requested split names. Keep controls and prior versions separate. For a grading inventory, a matching entry is `"masks":{"tire":{"source":"work/tire-focus/matte.####.png","first":1001}}` relative to the conform. Follow `guide grading` to map the first exported source frame.

**Protect the master.** For a tire nested in a car, test `rotoisfun matte-check shot.roto --channel tire --compare car` with the delivery exposure. Keep `car` as the master. Even two approved 50% edges produce 75% in the automatic `alpha` union. Grade through the named `car.A` and `tire.A` planes. If main A must equal the car, render a separate matte with `--channel car` and leave `source_rgba` off. For a requested additive partition, derive a remainder on the exposed master with a raw `refine` pass and `"composite":[{"op":"subtract","channel":"tire"}]` after containment passes. The project shape mode `subtract` is a holdout and gives a different result.

Review the chosen bake, including its **actual** first and last frames. For the first example, run the following before assembling splits. Repeat on the delivery project using its channel names, then inspect the graded result.

```sh
rotoisfun matte-check work/tire/refined.roto --first 1001 --last 1005 --all --compact --samples 1 --shutter 0
rotoisfun qc work/tire/refined.roto --first 1001 --last 1005 --channel final --motion-aware --samples 1 --shutter 0
rotoisfun preview work/tire/refined.roto --frame 1003 --channel final --view edges --max 0 --samples 1 --shutter 0 --output focus.png
```

## Face cleanup and projection

Read `guide surface` and `models.surface_solvers`. Call `surface` with `{"project":"shot.roto","solver":"gnm","reference":1007,"channel":"skin","atlas":1024,"output":"fit-v1"}` using an actual visible-skin channel and clear reference pose. A registered MediaPipe solver gives an orthographic proxy. Use `mesh` instead of `solver` to reuse solved JSON. Check `manifest.json`, projection over the plate, UV seams, blinks and occlusions. Surface EXRs contain signed RGB normals, A coverage, Z depth, uv.RG and st.RG reference coordinates. Mask projection by `min(A, st.B)`. Keep data linear. The camera matches this face solve and does not establish a world-space camera track.

## Inspect matte quality

Call MCP `guide` with `{"section":"matte-qc"}` for the professional review workflow. The QC and handoff examples assume live vectors and a tested half-frame shutter. Substitute the actual exposure. A small first call is `matte_check` with `{"project":"shot.roto","all":true,"compact":true,"samples":8,"shutter":0.5}`. Check individual channels, including those hidden by opaque layers.

```sh
rotoisfun matte-check shot.roto --all --compact --samples 8 --shutter 0.5
rotoisfun matte-check shot.roto --channel hair --first 1006 --last 1006 --plate-edges --samples 8 --shutter 0.5
rotoisfun preview shot.roto --channel hair --frame 1006 --view edges --crop 120 90 300 180 --max 0 --samples 8 --shutter 0.5 --output edge.png
rotoisfun matte-check shot.roto --channel eyes --compare face --samples 8 --shutter 0.5
rotoisfun matte-check shot.roto --channel person --parts hair --parts clothing --parts skin --samples 8 --shutter 0.5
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
rotoisfun render shot.roto --output delivery/v01 --format exr --verify --samples 8 --shutter 0.5 --check-temporal
rotoisfun export shot.roto --output delivery/shot.nk
rotoisfun export shot.roto --channel wheel --output delivery/wheel.mask
rotoisfun export shot.roto --output delivery/shot.py --samples 8 --shutter 0.5
```

For crisp graphics with no observed motion blur use `--samples 1 --shutter 0`. PNG is straight white RGBA16. Use `--format png-splits` without `--channel` for one 16-bit grayscale folder per channel plus `alpha` in a single render. Use `guide color` before init for EXR or log image inputs. On EXR output copy the OCIO result’s `render` fields for display origin and pixel aspect. EXR is premultiplied white RGBA half (or float with `exr_float:true`) with `<channel>.A` split planes unless a single channel was selected. `alpha` is the union. Nuke receives editable curves plus reads for enabled rasters, with approximate feather. For Flame, use a separate `.mask` per channel to keep holdouts local. Load it in GMask Tracer. Only enabled vector shapes become splines. Inspect the returned shape count, skipped rasters and warnings. Verify the first and last keyed poses, a deforming in-between, holds and subtractive regions. Blur and tangent interpolation can differ. Rebuild XOR in Flame. Retain the reference EXRs for raster coverage and exact blur.

A `.py` export generates a Python Batch builder, an editable GMask Tracer setup per vector split and rendered matte clips. Running the builder inside Flame creates a new group and saves a native .batch. Report this as pending until performed and checked. Preserve any adjacent media folders. Do not modify a live host project without authorization.
