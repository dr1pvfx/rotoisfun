# Track a subject, refine the edge and stabilize the matte

Use MCP `refine` or the matching CLI to make a reviewable bake from a linked plate. One job works on one target. Start with `assess`, review the contact sheets through `assess_page`, then use `plan` to choose a method for each visible stretch. Inspect a difficult frame, two neighbors and a clean reference before a long solve. For an existing selection, no weights or server are required.

For the planned workflow use [`solve`](../skills/rotoisfun/references/solve.md). This wraps the same engine, transfers cuts and absences, chooses a recipe by material, runs [evidence](evidence.md) and checks any bounded repair. `refine` is the lower-level option when you need to specify every pass. Only `solve` writes `delivery.roto`, `before.roto` and the optional `mix.roto`.

## Try a guide first

This MCP call uses the enabled channel `person` on an existing shot. Choose a new output directory. Set `revision` to the current source revision or omit the guard. Use the actual frame range.

```json
{
  "project":"shot.roto", "revision":3, "base":"person", "first":1010, "last":1018,
  "output":"review/guide",
  "recipe":{"passes":[{"mode":"trimap","band":{"erode":6,"dilate":18,"overlay":0.65}}]}
}
```

Open `review/guide/pass01_overlay.roto` with `preview`, view `plate`. White follows the input at 50%. Green covers the inner unknown band, cyan the outer band and magenta extra painted areas. Check that the entire soft transition fits and that solid foreground and clear background remain. Keep this overlay private if the plate is private.

```sh
rotoisfun schema recipe
rotoisfun refine shot.roto --revision 3 --base person --first 1010 --last 1018 \
  --output review/guide --json '{"passes":[{"mode":"trimap","band":{"erode":6,"dilate":18,"overlay":0.65}}]}'
rotoisfun preview review/guide/pass01_overlay.roto --frame 1014 --view plate --max 0 --output guide.png
```

## Build the solve

For CLI `--recipe edge.json`, save the **inner recipe object** alone. MCP accepts the same object under `recipe`. The following example needs a registered ViTMatte helper, a precomputed soft channel named `detail` and an occluder named `pole`. It refines the selector, uses the second estimate at reduced strength, stabilizes the visible edge and applies the pole last.

```json
{
  "passes":[
    {"mode":"model","inference":{"helper":"vitmatte"},"band":{"erode":6,"dilate":18,"overlay":0.65}},
    {"mode":"detail","channel":"detail","band":{"erode":3,"dilate":6,"amount":0.25}}
  ],
  "finish":{"guided_radius":2,"epsilon":0.001},
  "stabilize":{"mode":"symmetric","strength":0.6,"sensitivity":0.5,"preserve_contour":true},
  "motion_aware":true,
  "composite":[{"op":"holdout","channel":"pole"}]
}
```

```sh
rotoisfun --register "vitmatte=$PWD/helpers/vitmatte.py" refine shot.roto \
  --base person --recipe edge.json --output review/v1
rotoisfun preview review/v1/stages.roto --channel pass01 --compare pass02 \
  --view difference --frame 1014 --max 0 --output detail-change.png
rotoisfun qc review/v1/refined.roto --motion-aware
rotoisfun matte-check review/v1/refined.roto --all --compact
```

| Edge | First test | Stop and inspect |
| --- | --- | --- |
| Car panel, prop, sign | Key the silhouette on clean poses. Probe planar or affine motion on the same surface. Use `raw` on the rendered spline with matching shutter samples. | Reflections, parallax, gaps at wheels and disappearing edges. A hard threshold can erase the shutter. |
| Hair, fur, loose fibers | Keep a subject selector. Test `model` or `detail`, then compare a narrower second pass. | Painted flyaways, moving holes and soft alpha over black and white. Confine hole filling to an opaque core. |
| Sky, wires, trees | Start with sky-white coverage. Keep the horizon in a tracked region. Widen uncertainty around branches locally. | Cloud detail, reflections, thin poles, negative space and bright buildings. |
| Green or blue backing | Confirm the backing visually. Try [CorridorKey 2](corridorkey.md) or the built-in `chroma` helper with `screen` set to the observed color. Start with `raw`. | Matching wardrobe, spill, garbage mattes, defocus and transparency. This pipeline delivers alpha. Despill and foreground color need separate checks. |

## 1. Establish identity and motion

- Existing spline or raster channels work directly as `base`. Optional `tracks` run on an editable copy first. For example, `"tracks":[{"id":"door","method":"planar","from":1010,"to":1018,"exclude":["hand"]}]`. Use `track` with `dry_run:true` first. The recipe uses strict tracks and aborts on loss. Check the returned confidence. See [tracking](tracking.md) for anchors, secondary shapes, flow and bidirectional disagreement.
- To generate the selector, give `base` a new, unused name. Use `"selector":{"helper":"sam3","options":{"text":"cyclist","frame":1014,"indices":[0]}}` for the leftmost reference instance. Check crossings, occlusions and ID changes. Omitting `indices` includes all matches.
- [SAM 2.1](sam.md) accepts boxes, labeled clicks, corrective keyframes or a seed mask. Example for a tracked vector prompt is `"selector":{"helper":"sam2","seed":"rough","options":{"frame":1014}}`. A keyframe referring to this raster uses `"mask":"seed"`. For independent solves use `"manual":true` in options with matching box or click keyframes. This interpolates prompts linearly. Automatic video propagation is the default.
- All helper blocks accept `crop:[left,top,width,height]` plus integer `padding` up to 4096 px, clipped to the plate. Enter prompts relative to the **padded** crop. Keep moving objects inside throughout. A cropped selector is empty outside its crop. A cropped refiner has no vote there. Optional `srgb:true` applies a linear-to-sRGB transfer to the RGB8 inference proxy only. Leave it off on display-coded footage. Supply a suitable viewing transform for log/HDR sources.
- `cuts` lists first frames of new shots after the range start. `absent` lists ordered inclusive intervals, e.g. `[[1011,1012],[1016,1016]]`. Each breaks model and stabilization history. Absent frames remain clear even after compositing. Split tracks at boundaries. With SAM 2 keyframes, provide prompts in each visible segment. A single explicit reference frame requires one visible segment. Recheck identity after every cut.
- `samples` (1–256, default 1) and `shutter` (frames, default 0.5) affect the rendered vectors. Rasters hold through exposure. A binary selector needs a sampled contour or soft plate detail to recover missing motion. Preserve existing exposed alpha with a `raw` pass. Use one sample and zero shutter for a raster-only input.

## 2. Prepare the input

`cleanup` first applies normalized `black`, `white` and `gamma` to alpha, then `threshold` (default 0.5, pure zero stays off). Binary operations run in this order.

1. `remove_islands` removes 8-connected foreground components up to the given area.
2. `fill_holes` fills enclosed 4-connected background up to the given area. Both area limits are in pixels, 0–1,000,000.
3. `smooth` takes a majority vote within a 0–50 px box radius.
4. `grow` adjusts the edge by −50 to 50 px with a chamfer distance transform. Negative values shrink.

All four default to zero. Set `"cleanup":{"region":"face","fill_holes":24}` to apply binary changes only where an animated face channel reaches 50%. Topology is measured across the full frame. Input levels and threshold remain global. The `prepared` stage keeps fractional coverage except where a binary operation changes membership.

## 3. Refine in order

Supply 1–16 `passes`. Each reads its predecessor. The default is one `guided` pass.

| Mode | Operation |
| --- | --- |
| `raw` | First pass only. Use leveled soft alpha before binary changes. |
| `hard` | First pass only. Use the cleaned binary mask. |
| `guided` | First pass only. Fit the binary edge to plate color and recover narrow gaps. |
| `trimap` | Save the guide and optional overlay. Pass the incoming coverage through. Useful before a model call. |
| `native` | Use the guided estimate inside a trimap band. The first pass uses the cleaned binary mask for fitting. Later passes threshold at 50%. |
| `detail` | Blend a second input `channel` inside the band. |
| `model` | Call `inference` with the plate and generated guide, then blend inside the band. |
| `estimate` | Run an independent RGB estimate such as [RVM](rvm.md). Keep the unblended estimate and use the band only when mixing. |

For `guided` and `native`, the optional `smooth` object accepts `radius` (0–16 px, default 2), `smoothness` (0–0.2, default 0.05, zero uses spatial weights only), `open_gaps` (0–1, default 0.5) and `color_threshold` (0–1, default 0.1). Check that a narrow opening matches a real background gap.

**Band controls.** For the five trimap modes, start with `"band":{"erode":8,"dilate":16}`. Both widths are 0–512 px. Alpha between 1% and 99% starts unknown. Optional `pre_blur` (sigma 0–16 px) changes guide construction. `overlay` (0–1 opacity, default off) writes RGB review images. The actual guide remains grayscale 0, 128 and 255.

- Use separate source channels for `unknown`, `core`, `background`, `support` and `confidence`. Any positive `unknown` expands the unknown area. `outside_only:true` restricts the expansion to coverage below 50%. The identity of known pixels matters more than a wide band.
- For an independent detail pass, `isolation_radius` (0–256 px, default 0) attenuates the second vote around sparse strands. At a local mean input alpha of 0.16 or less the weight multiplier is 0.22. It rises smoothly to 1 by 0.47. An explicit confidence map multiplies this factor. Inspect the result near thin props and moving gaps. Use 0 for an artist-controlled weight alone.
- Inside the band, the weight tapers toward the limits. `amount` (0–1, default 1) and the per-pixel `confidence` channel scale it. Independent `support` reduces a vote when that channel sides with the input. `color_refine` (0–0.5, default 0) caps a local foreground/background color adjustment. See [fusion](fusion.md).
- On a blending pass, `core` imposes a minimum and `background` then cuts coverage proportionally. Solid values anchor the guide. For invariant final overrides, use `composite` last. An empty input, an empty estimate or an unexpectedly solid white estimate triggers fallback to the incoming matte before those controls. Inspect the reported frames.
- Use [ViTMatte](vitmatte.md), [MEMatte](mematte.md), a registered executable or a [trimap-enabled ComfyUI or HTTP profile](backends.md). Check `models`. The pipeline binds `options.trimap` internally. Keep model code, checkpoints and credentials outside the shot. Verify approval for transmission, storage and cost before a network run.

## 4. Finish and stabilize

Use [guide practice](../skills/rotoisfun/references/roto-practice.md#match-lens-defocus-with-convolution) to measure the missing optical response separately from motion. The [examples in guide tools](../skills/rotoisfun/references/tools.md#match-shutter-and-defocus) cover a sampled spline, a fused raster and a measured lens kernel. Use one optical treatment per edge. A final holdout is applied after this stage and needs its own correct edge.

`finish` applies a luminance-guided filter (`guided_radius` 0–48 px, `epsilon` 0.000001–0.1), Gaussian `feather` (sigma 0–100 px, fast approximation above 6), subpixel `offset` [right, down] in ±100 px, then output levels. Both sets of levels require 0 ≤ black < white ≤ 1 and gamma 0.1–10. Defaults are 0, 1 and 1.

Use strictly increasing `finish_keys` for focus or alignment changes. Example with a softening edge is `"finish_keys":[{"frame":1018,"finish":{"feather":1.5}}]`. Each key is a full snapshot with defaults for omitted fields. Values interpolate linearly from `finish` at the range start, rounding the guided radius, then hold after the last key. A first-frame key overrides the initial settings.

Omit `stabilize` to bypass temporal processing. An empty object enables the defaults below.

```json
{"stabilize":{"mode":"symmetric","strength":0.6,"sensitivity":0.4,"edge_width":4,"search":24,"max_correction":0.2,"preserve_contour":true}}
```

`symmetric` requires a reversal against both registered neighbors. `causal` uses the previous stabilized matte and can accumulate errors. Both estimate motion from the plate, check local flow and RGB agreement, reject suspect scene or coverage jumps and limit processing to the edge. Higher `sensitivity` rejects more disagreement. Strength, sensitivity and correction cap are 0–1. `edge_width` is 1–64 px, `search` 1–128 px. Keep `preserve_contour` on to prevent crossing 50% during stabilization. This can leave genuine contour jitter untouched. Repair bad keys or identity first. `pins` lists frames exempt from stabilization.

## 5. Composite and review

`composite` is an ordered array of channel operations applied after stabilization. For incoming A and channel B, `add` takes the maximum, `subtract` clips A − B at zero, `intersect` takes the minimum, `multiply` uses AB and `holdout` uses A(1 − B). These corrections never enter temporal feedback.

| Output | Use |
| --- | --- |
| `tracked.roto` | Editable tracked project with the generated selector if present. Retune from here without another selector call. |
| `stages.roto` | Preview named stages individually. Its aggregate alpha includes diagnostic channels. |
| `passNN_overlay.roto` | Optional plate-color trimap display. The path in each pass report is relative to the output directory. |
| `refined.roto` | Only the final channel. Use this for `render`, QC and handoff. The underlying `final/matte.####.png` files are PNG16 luma. |
| `report.json`, `frames.jsonl` | Compact summary and per-frame diagnostics. Inspect unexpected empty selections, weak guides missing a known class, fallback frames, peak disagreement, corrections, contour changes and QC. Keep your recipe separately. Helper options are omitted from reports. |

Set `"motion_aware":true` in the recipe for an independent check of the final PNG16 samples against the plate. It needs a plate at least 24 × 24. Each continuous visible segment of at least three frames contributes three-frame windows. Inspect `review.motion` for counts and the first eight review events and pulses. The `motion` entries in `frames.jsonl` include the per-segment QC reports and proposed repair statistics. This check is read-only. To bake an additional repair use `qc --motion-aware --repair-output` separately on uninterrupted frames and review final holdouts again.

For each pass compare `pass01`, `pass01_trimap`, `pass01_delta` (absolute input/estimate difference before mixing) and `pass01_estimate` (model or estimate) where applicable. Compare `finished` to `stable` using `correction`. Assess `final` on black and white. Check [motion-aware QC](temporal.md), [matte checks](matte-qc.md) and playback. A lower temporal score alone cannot prove correct detail.

Reuse a saved stage on a machine without model weights. Set the same first and last frame on a subrange bake and repeat relevant cuts, pins and absences. Movie projects preserve their original first frame for source timing. Use the returned bake range for delivery. Keep the source media linked.

```sh
rotoisfun refine review/v1/stages.roto --base finished --output review/v2 \
  --json '{"passes":[{"mode":"raw"}],"stabilize":{"strength":0.35}}'
```

The pipeline writes review planes to disk and keeps a small temporal window in memory. Allow space for all intermediate sequences. Each run publishes its new directory only after successful processing. Use separate directories for parallel sessions.

The [ONYX 4 manual](https://onyxofx.com/docs/) describes the artist workflow that informed this ordering. The Rust filters, temporal decisions, MCP tools and bake format are independent implementations. Model runtimes are optional. Host-specific OFX controls, proprietary models and identical results are outside this implementation.
