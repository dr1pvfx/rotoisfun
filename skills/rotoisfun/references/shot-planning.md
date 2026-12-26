# Plan a shot from the plate

Decide **what white means** for each requested matte. A car outline for a grade might include the windows. A background replacement needs the view through them. A sky matte may include clouds and exclude their reflection in the windshield. Resolve visible coverage, hidden extensions, shadows and reflections from the brief before choosing tools.

## Read every frame before solving

1. Start with a full-frame `assess`. Open every `assess_page` in order, including handles. Check the join between pages. Use full-size `preview` crops on small or ambiguous targets, fastest edges and both sides of each change. A missing frame is a coverage gap. Record what you could actually see.
2. Classify **each target on each frame**. Separate subject (`rigid`, `deforming`, `hair`, `glass`, `sky`, `absent`, `uncertain`) from backing (`none`, `green`, `blue`, `uncertain`). Look behind the actual edge. Blue sky, green paint and foliage can all resemble a screen in color statistics. Look for stage seams, markers, spill and consistent backing across the move. Check the brief. If still uncertain, inspect closer and defer keying.
3. Give a difficulty, visual reason and action for each interval. Group adjacent frames only while the observations and method hold. Cover the whole range once per target, including one-frame events, holds and absences. A clean panel and a problem window can occupy the same frame. Ignore unrelated background complexity when judging the panel. Submit `plan` before tracking or inference. See the [request example](tools.md#assess-and-plan) or `guide tools`.

| Difficulty | What the edge shows | First move |
| --- | --- | --- |
| `easy` | Clear separation, stable pose or simple motion, no competing edge | Sparse keys or a simple track. Verify the in-betweens. |
| `medium` | Perspective change, local deformation, mild blur or uneven backing with usable detail | Bracket the change with good poses. Probe motion or test a key and inspect its weakest edge. |
| `hard` | Fine gaps, transparency, strong blur, foreground crossing, loss of contrast or uncertain identity | Inspect at 1:1, separate passes and set manual constraints. Test the most difficult frames before committing the run. |

Confirm suspected cuts against flashes, whip pans and occlusion. Break tracks and reset temporal models at actual cuts. Check `trackers` and `models.available`. Registration alone cannot verify weights, runtime or quality. Keep footage local unless authorized.

## Route the plan into a test

Use [`refine`](tools.md#refine-one-target) or `guide refinement` for one target on a linked plate. Copy confirmed shot starts into `cuts` and that target's fully hidden intervals into `absent`. Partial occlusion needs an animated holdout. The plan does not populate these fields automatically. Choose a short range around the hardest event, with visible handles on both sides. Restrict recipe frames to that range. `refine` preserves movie timing on subranges. A standalone `assist` processes the full project, so testing a later movie section that way requires an aligned extract.

| Observed edge | First test | Evidence for the next step |
| --- | --- | --- |
| Clean car, architecture or rigid product | Dry-run a track, then render the spline with measured shutter samples and a `raw` pass. | Correct panel drift on the spline. For a jagged binary selector, compare `guided` on lettering, openings and specular highlights. |
| Curls, fabric, spokes or soft defocus | Track identity with splines or SAM. Inspect a `native` band overlay before running a `model` pass or mixing an existing soft `detail` channel. | Check the narrowest gaps, faintest strands and fastest edge. Paint missing unknown regions locally. Keep distinct foreground and background samples for the model. |
| Sky through foliage | Establish white sky, exclude reflections, then test a narrow `detail` or `model` band through the trees. | Check thin dark branches against bright sky and keep moving birds separate. A broad cleanup can close the holes between leaves. |
| Green or blue backing, glass or a supplied soft matte | Preserve the fractional estimate with `raw`. Compare it against a local band correction only where the key fails. | Check transmission, contact shadows, hair and matching wardrobe. Avoid adding shutter blur to baked coverage. |

Compare these tests on the same frames. Add temporal correction only after confirming chatter against the plate. A stable edge in the wrong place needs a new guide or track. Use separate jobs if the subject or required processing changes across a cut.

## Match the tool to each edge

### Rigid body, painted metal and wheels

Draw a few Bézier arcs through persistent landmarks. Probe seams, grille corners or trim with `track_points`. Dry-run `track` with `similarity` for uniform motion, `auto` when unsure, or `planar` for one textured plane turning in perspective. Mask out [moving reflections and shadows](https://borisfx.com/videos/mocha-tips-avoid-reflections-and-shadows/) with `exclude`. If the plane tracks but the silhouette changes, key the contour separately. Split body, mirrors, tires and rotating spokes. Preserve openings. Use soft raster coverage for spokes that merge into a blur.

### Glass and reflections

Track the frame and seals as rigid parts. Separate the aperture, occupants, transmitted background and reflections as required. Keep fractional coverage. Check against two replacement colors. A single plate can leave transmission and reflected light ambiguous. Flag that limit and use an aligned clean plate or supplied matte when available. Do not silently fill the pane.

### People, hair and fabric

Use anchored splines for opaque limbs. Try bidirectional `flow` between keyed poses for a sleeve or cheek. Keep eyes separate from skin. Tag `blink` and review the eyes on every frame at full size around closure. Key one- and two-frame reveals directly. Use perspective tracking only where the image supports a plane. Label the visible aperture `absent` at true closure and check that nested irises vanish with it. For curls, mesh or frayed edges, use tracked roto, a SAM 2 box or SAM 3 text to select the subject. Check identity through crossings.

Use a soft alpha from a screen key or [human video matting](https://github.com/PeterL1n/RobustVideoMatting) when available. For a trimap pass, keep gaps and flyaways unknown and try registered [ViTMatte](https://huggingface.co/docs/transformers/model_doc/vitmatte) or [MEMatte](https://github.com/linyiheng123/MEMatte). Fuse selector and detail for the **same target**. A whole-person matte needs additional separation for a hair split. Keep solid corrections inside opaque regions. Inspect curls over the collar and gaps against the plate. Avoid tracing strands into a solid outline.

### Natural sky

Track skyline geometry using roofs or terrain. Keep moving foliage, wires and birds separate. For a clean roofline use splines. For trees use a sky selector and a soft matte through the canopy. An imported luminance key can seed bright sky against dark branches. [Check fine edges independently](https://documents.blackmagicdesign.com/UserManuals/DaVinci-Resolve-20-Fusion-Visual-Effects.pdf#page=90), especially where white walls, clipped highlights or haze share sky values.

For strongly separated blue sky, try native `chroma` with `{"screen":"blue"}` on an isolated channel. It returns **black sky**. For white sky, follow the raster with an opaque, unfeathered full-canvas polygon in `xor` mode on that channel. This gives `1 − alpha`. Then `intersect` with a loose animated sky region to reject blue props. Inspect cloud loss, tree gaps and polarity. Switch to a semantic selector or manually constrained matte where color fails. Render a reference matte for hosts that cannot reproduce XOR.

### Confirmed green or blue screen

Start with registered [CorridorKey 2](https://github.com/nikopueringer/CorridorKey2.0#choosing-an-inference-mode). Use `assist` helper `corridorkey2` with `{}` for either color on display-coded footage. Use `{"linear":true}` for scene-linear frame sequences only. If identity is ambiguous, supply an absolute `hint_first_frame` matte with white subject, or a synchronized `hint_video` for entries and crossings. Set `hint_quality` to match reliability. Reserve `no_carry_hint:true` for a trusted full hint video.

For a simple backing or fallback, use native `chroma` with `{"screen":"green"}` or `{"screen":"blue"}`. Keep a [loose garbage matte and protect matching wardrobe](https://helpx.adobe.com/after-effects/desktop/animate-in-after-effects/keying/keying.html). In `fuse`, `core` restores opaque interiors and `holdout` removes unwanted coverage. Retain the soft key around hair, blur and glass. Check floor shadows and markers. Fix RGB spill separately from alpha.

## Reassess at changes

For a visible car badge passing behind a post on location, use `none` for the backing throughout. [Work from both sides of the occlusion](https://borisfx.com/videos/mocha-tips-how-to-track-occluded-object/).

| Frames | Observation | Decision |
| --- | --- | --- |
| 1001–1017 | Sharp, translating badge | `rigid`, easy. Track the panel seam. |
| 1018–1019 | Post covers half the badge | `rigid`, hard. Exclude the post from tracking and subtract it from each affected visible split. |
| 1020–1021 | Fully hidden | `absent`, easy. End the first visible shape at 1019 and verify zero coverage. |
| 1022–1023 | Blurred reveal | `rigid`, hard. Track backward from 1024 and key the new visible edge. |
| 1024–1040 | Clean perspective turn | `rigid`, medium. Track the plane and check corner drift. |

On continuous motion, compare overlapping results before switching methods. A changing score alone should never switch the solver. Match defocus on a slow frame. Animate hard contours through the exposure center and sample the measured shutter. Preserve blur already baked into soft mattes.

Check each split and union with `matte_check`, then use motion-aware `qc` against the plate. Compare both sides of every switch, gap and reversal over black and white. Repair only confirmed chatter on a copy. Preserve real flyaways, blinks and crossing timing.
