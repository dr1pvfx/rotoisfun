# From a brief to a checked matte

Use the MCP tools in this order. The vision agent decides identity, prompts and whether an edge is intentional. Rust handles the full frame range, model calls, temporal state and comparison. Leave the source untouched. Work inside the shot root. A model registration provides a name, not proof of quality or permission to upload.

## Plan before inference

1. Call `init` or `inspect`. Confirm the plate origin, rate, size, edit range, handles, subject and split names. Read `guide shot-planning`. Run `assess` over the full plate. Inspect every `assess_page`, boundaries included. Use native-size `preview` crops to resolve backing, hair gaps, glass, blur and occlusion.
2. Call `plan` with `project`, `assessment`, visual `labels` and a fresh `output` such as `plan.json`. See [the label recipe](tools.md#assess-and-plan). Keep the scan directory. Address every candidate cut in `cuts` or `dismissed`. Mark target absences explicitly. Resolve uncertain intervals with a closer look. Create a fresh assessment and plan when the media changes, even in place.
3. Call `models` and `trackers`. Use registered, authorized helpers and appropriate viewing transforms. Keep remote service credentials out of all tool arguments. Check authorization, cost, frame range and retention before a network test or retry. The portrait preset only selects local registrations implicitly. Name approved remote roles explicitly.
4. Save animated controls with `apply` at the current revision. The saved plan remains usable for new edits on the same assessed plate and range. Use the latest revision in `solve`. Give each job its own output. A target name can contain spaces. A channel cannot, so set a valid `base`.

## Choose one route per continuous material

| Observed edge | Action |
| --- | --- |
| Hard panel, prop or rigid silhouette | Key sparse curves. Test `track_points` and a dry-run affine or planar solve on stable texture. Exclude reflections. Use the spline channel as `base`. Rigid starts with raw rendered coverage. Match shutter with `samples` and `shutter`. Check wheels separately. |
| Deforming fabric or body | Use separate parts, flow between keyed anchors and manual corrections at crossings. Preserve holes and true blinks. The default uses the original alpha and moderate symmetric stabilization. |
| Person with hair against natural surroundings | Label the whole-person target `hair` when its boundary needs strand detail. Use `portrait:true` with a tracked base or explicit selector. Keep unrelated people, eyes, clothing and hair-only splits separate. RVM can select all people. |
| Fur or fine fibers | Use `fur` for animals and `fine` for narrow structures. Start with a suitable selector. Use `refiner` for trimap inference or test the native fit. Only add an independent `detail` helper trained for this material. |
| Smoke, flame, reflections or shadows | Use `atmosphere`, `emission`, `reflection` or `shadow`. These preserve raw input by default. See `guide shot-planning` for sample keys and additional passes. |
| Glass, veils or transmitted light | Separate rim, transmission and reflections. Start with fractional coverage and raw output. Test the composite on both light and dark backgrounds. |
| Natural sky | Use a sky-white channel or selector. Inspect through branches, wires and window openings. The native fit or a trimap model can refine the skyline. Check polarity. Avoid treating bright clouds as holes. |
| Confirmed green or blue screen | This route takes priority over material. Use an existing key or explicitly choose `selector:{"helper":"corridorkey2","options":{}}` for compatible footage. With no base or selector the built-in `chroma` key uses the reviewed color. Protect matching wardrobe. Verify spill and foreground RGB separately. |

Split at method changes with `first` and `last`. Use separate prompts for each visible segment. Cuts and absences are clipped from the plan and reset inference, stabilization, repair and evidence. Split explicit tracks at every such boundary. For a wholly absent interval, leave the target empty. For a multi-part job, solve each target, then attach the selected single-channel sequences to a fresh master with distinct names and correct raster ranges. Use `matte_check` on all splits and test holdouts and reconstruction only as required by the brief.

For a finished candidate, use `settings.anchors` to test actual coverage at key points. A failed bound raises `anchor_mismatch`. Read `solve.anchors.samples` before accepting the result. A still or pair returns `temporal_range:false`. It has no three-frame evidence. See `guide matte-qc`.

## Set exposure before solving

Follow [guide practice](roto-practice.md#motion-blur) for each target. `solve` defaults to a sharp instant. For live moving vectors set both fields explicitly, for example `"settings":{"samples":32,"shutter":0.5}` only for a verified half-frame exposure with sufficient samples. Inspect a fast edge after any native or model pass. A hard selector still needs soft coverage. Sampling a raster alone cannot supply it.

Check `solve.candidate` and `solve.channel` at one sample and zero shutter. If focus is short, use [guide tools](tools.md#match-shutter-and-defocus) for a raw `refine` pass or measured convolution on the chosen layer. Keep `finish` out of `solve.settings`. A later finish changes the candidate. Repeat anchors, edge, temporal and split checks on that new result and use it in place of the earlier bake.

## Run a planned solve

Example for a previously reviewed 1080p shot. Replace the paths, revision, target, reference and coordinates. Choose a clear, representative pose. Use positive clicks on the intended subject and negative clicks on nearby distractors. Never use these numbers as shot defaults.

```json
{
  "project":"shot.roto","plan":"plan.json","target":"person","base":"selector",
  "revision":0,"output":"work/portrait-v1","dry_run":true,
  "settings":{
    "portrait":true,
    "selector":{"helper":"sam2","options":{
      "frame":1053,"box":[223,62,1650,1078],
      "points":[[872,524],[134,464],[1594,300]],"labels":[1,0,0]
    }}
  }
}
```

- `dry_run:true` validates the proposed route, helper roles and channel names. It performs no inference. Check readiness with a real short test. Omit `selector` to use an existing enabled `base`. A generated selector needs a new base name. A SAM 3 text selector is another option. Check identity at every crossing. Use SAM 2 keyframes for multiple segments. Include a prompt inside each tested range.
- For a long or expensive shot, remove `dry_run`, set `settings.guide_only:true` and use a new directory. This runs selection and saves a trimap overlay without the refiner or detail model. Inspect `solve.overlay` in plate view and the tracked base at the hardest frames. Use `tracked.roto` with its current revision, keep the same range, original plan and base, remove selector, tracks and guide_only, then solve to a new directory. A short test gives a partial selector. Track the full shot for final delivery.
- Use `solve` for a blocking call. For longer jobs submit the same payload once to `submit_solve` and poll `solve_status` with `{"job":"returned-id"}` every 3–10 seconds on the same live server. Read `stage` and `elapsed_seconds`. On `completed`, take `result`, or read the output's `report.json` if `result_omitted`. On `failed`, inspect the error and correct the cause before resubmitting. The server allows four concurrent background jobs, retains the latest 16 finished reports and has no restart recovery. Budget GPU memory and disk space across concurrent shots.
- For CLI, save the inner settings object as `settings.json`. Use `rotoisfun solve shot.roto --revision 0 --plan plan.json --target person --base selector --settings settings.json --output work/v1`. See `rotoisfun schema solve`. Advanced ordering is available via `guide refinement`.

## Protect fine edges

The portrait preset uses the spatial ViTMatte result, then mixes an independent RVM estimate from RGB. `refiner` replaces the trimap helper. `detail` replaces the independent helper. Both take the same helper object as `selector`. Use `detail_channel` instead for a saved estimate. Do not mix a generated and an existing detail source.

At 1080 short-side pixels the hair trimap starts 48 px inward and 96 outward. The second band starts at 92 and 96. Widths scale with the shorter side. Adjust `band` and `detail_band` as [inner, outer] in pixels. Width must reflect the subject size, blur and expected error. A thin object can lose its entire known interior. Inspect `weak_guide_count`, `fallback_count`, `selection.unexpected_empty` and the overlay before trusting a result.

- Confine small-hole and island cleanup to a confirmed solid `cleanup_region`. Avoid global morphology on hair, wire and leaf gaps. Add a moving `unknown` polygon where the selector drops fine tips.
- The hair detail weight starts at 0.82. With `adaptive:true` the local mean spatial alpha lowers that vote to about 0.18 around isolated strands. This density heuristic can mistake thin clothing or noisy interiors for loose hair. Compare adjacent frames at the root and tip.
- To override it, add an opaque full-frame polygon on a `confidence` channel. Subtract an animated, feathered polygon over the loose spiral, starting near 0.78 opacity. Keep it off the dense root. Key the window using observed poses or tracked landmarks. Confidence replaces adaptive weighting unless both are explicitly enabled. Check the control as alpha at several in-betweens. For another edge change `amount` and the band's reach independently.
- For a full-plate independent helper the response includes `solve.reblend`. Merge those fields with the original plan, target and a fresh output. Edit controls in the returned mix project and update the revision if needed. This reuses the saved spatial result and independent estimate without invoking either model. A change to selection, cleanup or the first trimap needs an earlier restart. Cropped estimates have no full-plate replay preset.
- The default hair stabilization is symmetric at 0.83 strength with a scaled six-pixel edge band. Set `strength:0` for an untreated control. Pin important frames with `pins`. The extra bounded repair defaults on for stabilized hair, and off with final composite operations so it cannot change a holdout. Inspect both versions if `solve.repair` is present. A rejected trial remains separate.

## Review and iterate

1. Read `solve.warnings`, `solve.motion`, `solve.matte_check`, `solve.evidence` and `solve.repair`. `solve.candidate` is a single-channel project. The top-level `project` is the pre-repair version. `solve.before` contains the spatial matte with the same holdouts. The aggregate of `stages.roto`, `mix.roto` or `tracked.roto` can include diagnostic controls. Never deliver that aggregate.
2. Inspect selection, trimap, model estimates, blend and stabilization in order. Fix the earliest bad stage. A wrong identity needs corrected tracking or prompts. A missing tip needs unknown coverage. An opening that flashes white in dense hair can need a wider detail band. Lower the detail vote on the isolated strand if fine holes close. Check both ends of a feathered window for new pulses. Avoid longer smoothing as a reflex.
3. Review all warning locations and neighboring images within the same visible segment. Use `qc` with `motion_aware:true` over continuous spans and `matte_check` on suspect frames. Split long queries into overlapping windows when example lists truncate. A local reversal can follow a genuine curl while other pixels flicker. Keep dense pulses and position warnings separate. Inspect pins, endpoints, occlusions, restarts and any fallbacks.
4. For earlier warnings, supply `settings.tiles` as [frame,left,top] origins. Repeat `evidence` on candidate versus prior version with the same cuts and absences. Compare both 16×16 and 64×64 support. Look for up to two matches each way. A moving edge with much lower aligned than fixed error supports real motion. Zero high deviations with little tracking support is inconclusive. Check black, white, density and edges. A temporal score can improve by losing detail. If the repair creates a new problem, use the earlier version or fix and recheck. Keep genuine hair movement.
5. Read `guide review-gif`. Call `review_gif` with `project` from `solve.candidate`, `reference` from `solve.before` and the bake range. Use `points` from `solve.review_centers` with a small `window`, `zoom:4`, `radius:5`, `fps:8` and `gain:10`. For no peaks or a continuous loop, use a fixed crop or increasing `track` centers. Use one crop on both sides. Show the previous delivery separately if requested. Label the baseline. Enable `plate` only for approved private review.
6. Render the selected candidate using the returned range, one sample and zero additional shutter for baked alpha. Set `verify:true` for PNG, PNG splits or EXR. For EXR pass through the `render` geometry from `ocio prepare`. Set `check_temporal:true` on runs of at least three frames. If it stops, address every flagged event. After visual review of intentional movement only, rerender with the gate off and supply `review_reason` naming frames and evidence. This writes `review.json`. Do not bypass unexamined flags. Verify `verified_files` against frames times output planes. Inspect EXR channels separately. Report residual cautions, unsupported pixels and untested intervals.
