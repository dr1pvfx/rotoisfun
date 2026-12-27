# RotoIsFun

> [!WARNING]
> **Research only.** The [project license](LICENSE.md) restricts all of RotoIsFun to noncommercial research, including workflows without models. Do not use it for client work or production.
>
> Check each model’s license and access requirements before downloading weights. [VGGT-Omega’s license](https://huggingface.co/facebook/VGGT-Omega/blob/main/LICENSE.txt) also restricts its outputs to noncommercial research.

**Copy this prompt into your coding agent**

```text
Set up https://github.com/dr1pvfx/rotoisfun for noncommercial research only.
Read LICENSE.md. Use only Hugging Face links for weights and review the
publisher’s terms before requesting access or downloading. Reuse my
checkout if present. Read skills/rotoisfun-dev/SKILL.md and skills/rotoisfun/SKILL.md.
Build the locked release, check FFmpeg, and install the CLI and both skills.
For technical plate prep also install skills/rotoisfun-denoise.
If unknown, ask which shots folder and inference backend I prefer. Offer
offline tools, a local model, my ComfyUI server, or a hosted matte API.
For tracked selections offer SAM 2.1 or SAM 3. For fine edges, show me how
to inspect a trimap and test native refinement, ViTMatte or MEMatte.
For whole-person hair, offer SAM 2.1, ViTMatte and recurrent RVM together.
Set up OpenImageIO and OpenColorIO for EXR, camera log and HDR. Check
the input tags and use a fixed Rec.709 SDR model view per shot. Preserve
original RGB and alpha for delivery. Only convert the master on request.
For Resolve grade prep, read guide grading, set up my local models,
test the offline EXR workflow, and configure local scripting if requested.
I want to choose external matte layers myself. Leave grades untouched.
For a camera solve, read guide matchmove, ask about lens and scale evidence,
and run the MCP camera smoke test. Use Blender for .blend and .abc if installed.
For metric depth, read guide depth and check my existing Z passes or
approved local models. Test depth over MCP with a synthetic EXR first.
For an RTX PRO 6000 Blackwell, read docs/blackwell.md and
docs/blackwell-roto.md. Measure a pilot before choosing resolution or
parallel jobs. Windows and CUDA settings still need hardware validation.
Test a planned solve, coverage anchors, motion evidence, a comparison GIF
and verified PNG and EXR outputs.
Offer GNM or MediaPipe if I need a face solve.
Configure my choice and connect stdio MCP to that shots folder. Preserve
my other client settings and keep credentials in my environment.
Verify CLI and MCP with the bundled synthetic smoke test. Ask before
sending footage to a service, downloading weights or incurring costs.
Show me how to assess every frame and plan each target before tracking
or inference. Tell me what passed and what still needs setup.
```

[Setup and development skill](skills/rotoisfun-dev/SKILL.md) · [Choose an inference backend](docs/backends.md) · [Artist skill](skills/rotoisfun/SKILL.md)

<p align="center">
  <img src="docs/images/wordmark.svg" width="100%" alt="rotoisfun — Rotoscoping for agents and artists">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#connect-an-agent">MCP &amp; CLI</a> &nbsp;·&nbsp;
  <a href="docs/workspace.md">Spline editor</a> &nbsp;·&nbsp;
  <a href="#plan-the-shot">Shot planning</a> &nbsp;·&nbsp;
  <a href="#from-a-brief-to-a-matte">Automated solve</a> &nbsp;·&nbsp;
  <a href="#motion-tracking">Tracking</a> &nbsp;·&nbsp;
  <a href="#portrait-studies">Portraits</a> &nbsp;·&nbsp;
  <a href="#staged-refinement">Refinement</a> &nbsp;·&nbsp;
  <a href="#combining-model-outputs">Fusion</a> &nbsp;·&nbsp;
  <a href="#camera-tracking-and-reconstruction">Matchmove</a> &nbsp;·&nbsp;
  <a href="#face-projection-and-relighting">Face 3D</a> &nbsp;·&nbsp;
  <a href="#hdri-lighting">HDRI lighting</a> &nbsp;·&nbsp;
  <a href="#resolve-grading-prep">Resolve grading prep</a> &nbsp;·&nbsp;
  <a href="#matte-qc">Matte QC</a> &nbsp;·&nbsp;
  <a href="#helpers-and-model-downloads">Models</a> &nbsp;·&nbsp;
  <a href="#deliver">Nuke &amp; Flame</a>
</p>

## Why this exists

**“Fix the front wheel arch on frame 1007.”** A small roto note should take a small amount of context. An LLM needs to see that edge, find the right curve, move a handle and check the frames on either side.

rotoisfun gives a vision agent direct access to the shot through **native MCP or a JSON CLI**. It can request a scaled preview, read a single pose in full-resolution coordinates and commit just the changed points. You can pick up those same animated Béziers in a browser. One Rust executable runs all three interfaces against the same `.roto` file.

> Roto car 27. Give me the paint, side glass and tires as separate mattes. Leave the window open on the paint pass. Keep the ground shadow out.

[![Coast Run. Animated Bézier curves follow car 27, then a wipe reveals the rendered alpha and separate paint, glass and wheel mattes.](docs/images/coast-run.gif)](docs/images/coast-run.gif)

**49 frames · 24 fps · 5 splines · 3 splits** &nbsp; [View stills](#inside-the-workspace) &nbsp;·&nbsp; [How temporal QC works](#temporal-stability)

*Coast Run* is an original illustration. The [scene generator](examples/showcase/coast.cjs) draws the plate and seeds the curves. The [GIF script](examples/showcase/reel.cjs) reads the animated control points from `inspect`, then plays the same frames in reverse to show the four mattes from `render`. Each matte uses eight shutter samples at 180°.

<details>
<summary><b>Recreate the 1920 × 1080 shot and the GIF</b></summary>

After the [quick start](#quick-start), use Node.js and Playwright from the checkout. Choose a new destination directory. The generator writes the illustrated JPEG sequence and project locally.

```sh
npm install --no-save --package-lock=false playwright
npx playwright install chromium
node examples/showcase/coast.cjs coast-run
rotoisfun serve coast-run/coast.roto
```

Select **Bodywork**, jump to frame **1007** and press **O** for onion skins. In **Matte**, choose **paint** to check the window cutout. To see the same pose through the CLI, run these in a second terminal.

```sh
rotoisfun inspect coast-run/coast.roto --id Bodywork --frame 1007
rotoisfun preview coast-run/coast.roto --frame 1007 --view overlay --output arch.png
rotoisfun export coast-run/coast.roto --channel paint --output delivery/paint.mask
```

With FFmpeg on PATH, rebuild the loop. Each pass runs temporal checks before the GIF is assembled. Choose a new filename if the output already exists.

```sh
node examples/showcase/reel.cjs coast-run/coast.roto coast-run/reel.gif
node examples/showcase/check-reel.cjs coast-run/coast.roto coast-run/reel.gif
```

The [motion check](examples/showcase/check-reel.cjs) decodes the final GIF and compares each matte's center of coverage with the authored motion across all 49 frames. The demo car translates as a rigid unit, so this gives us a known reference. The check fails at a deviation of 0.1 displayed pixels or more. It measures whole-matte motion and can miss local edge defects.

</details>

## From a brief to a matte

> Isolate the person, including loose curls and the shirt. Keep the little gaps where the wall shows through. Check any flicker against the source, then show me the before and after at 4×.

[![A moving curl at 2×. The binary SAM 2.1 selection fills the ringlets. The final alpha resolves the single strands and the gaps between them.](docs/images/curls-solve.gif)](docs/images/curls-solve.gif)

**70 frames · 1920 × 1080 · 25 fps** &nbsp; [Shot study](docs/refinement-test.md) · [MCP recipe](skills/rotoisfun/references/solve.md) · [Local RVM setup](docs/rvm.md)

The agent looks at the shot, identifies the subject and chooses a clear reference frame. On this [daylight portrait by Ivan S](https://www.pexels.com/video/a-woman-with-curly-hair-looking-at-the-camera-8488865/), SAM 2.1 tracked the person in both directions. ViTMatte recovered fractional coverage in a moving trimap. A separate recurrent RVM estimate helped inside the dense hair. An animated mask reduced its weight on the free spiral.

### Four trouble spots at 4×

[![Previous matte and fresh three-model matte at the four review frames. Each amber marker identifies the frame under review.](docs/images/curls-four.gif)](docs/images/curls-four.gif)

**Watch the opening inside the curl at 1012 and 1054.** These windows compare the previous MediaPipe and RVM matte with the fresh three-model result. The same independent OpenCV DIS check counted **118 → 22** large motion-aligned pixel deviations across the shot. Three of the four original cautions cleared. **1038 stayed uncertain**. The upper loop moved about 7.5 pixels between frames, and the neighboring plate frames supported that movement. We kept it.

<details>
<summary><b>Isolate the temporal corrections · half speed · 10× difference</b></summary>

[![The same three-model estimate before stabilization and after bounded repair. Amber shows changes amplified ten times.](docs/images/curls-temporal.gif)](docs/images/curls-temporal.gif)

Only the temporal stages change between these two views. The new blend had 49 frames with dense pulses before cleanup and zero after. The temporal passes preserved the 50% contour and both endpoints. These are consistency measurements on one shot. See the [QC method and limitations](docs/refinement-test.md).

</details>

### Give the agent the job

After `assess`, visual review and `plan` with `output:"plan.json"`, send this example to MCP `solve`. Replace the reference and box with plate coordinates for the actual person. Register all three helpers first. Use `dry_run:true` to validate routing before inference.

```json
{
  "project":"shot.roto", "revision":0, "plan":"plan.json",
  "target":"person", "base":"selector", "output":"work/v1",
  "settings":{
    "portrait":true,
    "selector":{"helper":"sam2","options":{"frame":1053,"box":[223,62,1650,1078]}}
  }
}
```

For long jobs call `submit_solve` with the same arguments, then poll `solve_status` on that server. The [artist skill](skills/rotoisfun/SKILL.md) explains when to use a spline, keyer or sky selection instead. `solve` carries cuts and absences into the bake. It returns an editable project, stage mattes, a review candidate and evidence for the agent to inspect. Use `review_gif` to show the changes and `render` with `verify:true` to read back every PNG16 alpha or every EXR plane.

## What 100 files taught us

A group portrait passed a foreground check while missing several people. A propeller selection included the engine behind it. The fixes were different. For the portrait, seven separate selections went through a shared edge pass. For the propeller, three blade shapes and a hub gave direct control over the gaps.

[Read the 100 case notes](docs/field-study.md) · [Choose a tool by material](skills/rotoisfun/references/shot-planning.md#choosing-a-method-after-the-100-file-study) · [Check expected coverage](docs/matte-qc.md#test-the-requested-subject)

The study used 99 photos and a 337-frame wildlife clip from the historical Pexels CC0 collection on Wikimedia Commons. A separate local check used six short film and TV excerpts. Source media, generated projects and film details stay out of this repository. The checks measure coverage at selected points, stability and file integrity. They cannot establish accuracy at every edge.

## Plan the shot

> Roto the car, the driver’s curls through the open window and the sky. Show me which frames need hand work. Keep the gaps in the trees.

Three edges can need three different treatments on the same frame. The [artist skill](skills/rotoisfun/SKILL.md) starts each new plate with a visual breakdown before committing to a track or a model.

| What the agent sees | Where to start | What to check |
| --- | --- | --- |
| Painted panel or badge | Sparse Béziers and a motion probe on seams or trim | Moving reflections, perspective turns and changing silhouettes |
| Window | Track the rim and split the aperture from reflections | Transmission and the view through the glass |
| Curls against a natural background | Subject selector, soft detail matte and a trimap | Flyaways, collar gaps and moving strands |
| Fur, feathers or fine structures | Separate the body and use a narrow trimap for the detail. Compare a local two-point key. | Mane edges, leg gaps, wire intersections and the background visible through them |
| Smoke, spray, light or shadow | Fit a density or light pass locally. Use clean plates and AOVs when available. | Contact, penumbra, double exposure and additive versus occluding elements |
| Natural sky | Follow the skyline and constrain a sky-white selection | Holes through branches, wires, clouds and blue props |
| Confirmed green or blue screen | [CorridorKey 2](docs/corridorkey.md) if registered, native chroma for a rough key | Matching wardrobe, spill, hair and blur |
| A blink or a brief occlusion | Hand-key partial visibility, end the shape at full closure and restart on reveal | No invented coverage during the gap |

**1 · Scan.** `assess` decodes the whole range once and saves numbered sheets and per-frame JSON in a new local directory. It flags changes, fine texture, soft edges, low contrast, possible cuts and possible backing colors. Each frame gets a provisional easy, medium or hard rating. The scan does not run inference.

**2 · Look.** The agent opens every `assess_page` in order, then uses full-resolution `preview` crops to resolve small or ambiguous edges. A blue sky can fill most of the picture. Only a visually confirmed backing should trigger a screen workflow.

**3 · Choose.** `plan` takes the agent’s observations and proposes tools for each target and interval. It rejects missing frames, overlaps, unresolved cut candidates and tracks planned across confirmed cuts. The material and backing are separate choices, so hair on a blue screen gets a screen key and a strand pass. An uncertain target goes back for review.

[Shot planning guide](skills/rotoisfun/references/shot-planning.md) · [MCP and CLI examples with labels](skills/rotoisfun/references/tools.md#assess-and-plan)

<details>
<summary><b>See a numbered review page from Coast Run</b> &nbsp;·&nbsp; Frames 1013–1024</summary>

[![Twelve consecutive Coast Run frames with absolute frame labels above each image](docs/images/coast-assessment.png)](docs/images/coast-assessment.png)

The body moves as a unit. The spokes turn inside the rims. Track the number and seams for the paint pass. The wheels need their own shapes, even on an easy shot. The [example labels](examples/showcase/coast-labels.json) classify the illustrated glass as a flat graphic and call out the low contrast under the tires.

After generating the example above, try the same plan from the checkout.

```sh
rotoisfun assess coast-run/coast.roto --output coast-run/review
rotoisfun assess-page coast-run/review --page 2
rotoisfun plan coast-run/coast.roto --assessment coast-run/review \
  --labels examples/showcase/coast-labels.json --output coast-run/review/plan.json
```

</details>

## Portrait studies

> Keep the fine curls and the gaps between them. Separate the wardrobe, skin and hair. Give me editable shapes for the face, brows, eyes, irises and lips. Let the eyes close on the blink.

[![Two animated portraits. The false-color breakdown at left follows the keyed Béziers. Nine rendered matte views show hair, clothing, alpha, face, brows, eye openings, irises, lips and skin.](docs/images/portraits.gif)](docs/images/portraits.gif)

**2 shots · 140 frames · 25 fps source · 8 animated Béziers per portrait** &nbsp; [Matte QC guide](docs/matte-qc.md)

Watch the eye and iris passes disappear together on studio frames **1018–1019**. The second shot tests a tilted head and fine curls against a light wall. The close-ups follow each feature, with the tilted eyes, brows and lips rotated for comparison. The GIF samples every other frame.

<details>
<summary><b>How the portraits were built and checked</b></summary>

The artist brief ran through the local MCP workflow. Shot-specific scripts used [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting), [MediaPipe segmentation](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter) and [facial landmarks](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python). We refined the curls against local background colors, aligned neighboring mattes with optical flow and corrected the jacket button and neckline. Each project combines continuous raster coverage with eight cubic shapes animated from four hand-set poses, tracked landmarks and flow. These portrait scripts are a worked example using external tools. The Rust renderer, inspection views and QC checks run without the models.

- **Split integrity** · Hair + clothing + exposed skin reproduced the full PNG16 alpha exactly across 244,944,000 pixels. A technical backing pass covers internal joins in the renderer. It stays out of that sum.
- **Feature containment** · The rendered iris mattes stayed inside the eye apertures. The eye apertures stayed inside the face on all 140 frames.
- **Motion** · The studio master had zero flagged temporal windows. See the [daylight curl comparison](#when-a-curl-moves) for a closer look at false positives and real chatter.

The public examples use rendered mattes and shaded geometry. The source clips stay local. The two source clips are by Ivan S on Pexels, [studio](https://www.pexels.com/video/a-medium-shot-of-a-woman-posing-for-the-camera-8496824/) and [daylight](https://www.pexels.com/video/a-woman-with-curly-hair-looking-at-the-camera-8488865/), under the [Pexels license](https://www.pexels.com/license/).

</details>

### When a curl moves

[![Magnified matte before repair, after repair and a map of the absolute changes. On frame 1053 a bright pulse briefly fills the gap between two curls.](docs/images/curl-qc.gif)](docs/images/curl-qc.gif)

**Watch the gap at frame 1053.** A centroid-based check flagged 52 frames in the daylight portrait. Local tracking and plate colors supported real movement at all 52 peak locations. Checking the rest of the image found seven frames with concentrated opacity pulses, including this gap. The original alerts stay in the report.

An independent check using OpenCV DIS flow counted **86 → 2** large deviations inside that 56 × 56 crop on frame 1053 and **311 → 122** across all 68 three-frame windows. This measures agreement with neighboring mattes. It cannot certify every strand. [See the method and limits](docs/temporal.md#daylight-portrait-check).

### Staged refinement

> Track the person from the clearest frame. Fill the tiny holes on the cheek, keep the space between the curls, and show me what changed before you render.

[![Moving curl detail. The selector becomes a trimap, the stable matte resolves strands, and amber shows the absolute temporal correction amplified eight times.](docs/images/refinement.gif)](docs/images/refinement.gif)

**70 frames · 1920 × 1080 source · 368 × 368 crop** &nbsp; [Recipe](examples/showcase/curls-refinement.json) · [Stage guide](docs/refinement.md) · [Rebuild the GIF](examples/showcase/refinement.cjs)

MCP `refine` takes one ordered recipe. Track splines or prompt a selector. Clean up the mask inside an animated region. Inspect the unknown band, shown in blue here. Feed it to one or more refiners. Animate feather and offsets, stabilize the edge, then apply final holdouts. Every stage is available for inspection or reuse, including on a machine without the original models.

```sh
rotoisfun refine shot.roto --base person --output review/edge \
  --json '{"passes":[{"mode":"native","band":{"overlay":0.65}}],"stabilize":{}}'
rotoisfun preview review/edge/pass01_overlay.roto --view plate --frame 1001 --output band.png
rotoisfun qc review/edge/refined.roto --motion-aware
```

The GIF uses an existing MediaPipe selector and RVM detail channel on the [daylight portrait](https://www.pexels.com/video/a-woman-with-curly-hair-looking-at-the-camera-8488865/). Across 68 three-frame windows, [independent motion checks](examples/check_motion_qc.py) counted **1,118 → 142** large alpha deviations after stabilization. A separate conservative QC repair reduced that to **118**. Neither step moved a sample across 50% coverage. Four peaks still needed review. These measurements describe consistency on one shot.

The [test notes](docs/refinement-test.md) follow the three-frame test through the full 70-frame solve, including the cost of global hole filling and how to repeat the checks.

### Combining model outputs

[![Frame 1053 curls from the selector, trimap, RVM, ViTMatte and three-model fusion](docs/images/fusion.png)](docs/images/fusion.png)

The three-model close-up uses a MediaPipe selection, an RVM estimate for support and ViTMatte for fine edges. We ran that combination on frames 1052–1054.

> Track which person to keep. Use the soft matte for curls, protect the face with a core shape and hold out the hand. Show me where the inputs disagree.

[`fuse`](docs/fusion.md) treats segmentation and edge coverage as separate decisions. Give it a selector from roto or segmentation, and soft coverage from a matting tool. Ask for a **trimap** to mark the uncertain band for [ViTMatte](docs/vitmatte.md). Add independent support, a confidence mask or artist keep and holdout shapes when needed.

```sh
rotoisfun fuse shot.roto --base selector --detail soft --output review/pass
rotoisfun qc review/pass/fused.roto --motion-aware --repair-output review/stable
```

In a separate two-model test across all 70 daylight frames, the raw RVM matte had 1,070 large motion-aligned deviations. Fusion with a MediaPipe selector had 1,118. Contour-preserving repair brought that to **204**. Stronger detail recovery reached **146**, with some changes to the silhouette. [Compare the measurements and settings](docs/fusion.md). These are separate runs from the tuned curl example above.

### Face projection and relighting

[![One GNM Head solve under a moving light, as signed camera normals remapped for display, and with an animated UV checker.](docs/images/face-projection.gif)](docs/images/face-projection.gif)

**70 frames · 12,466 skin vertices · 24,820 triangles · 1 UV tile**. The lighting test uses the exported normals. The grid uses the same solve's skin UVs. The display crop follows the face and samples every other frame.

Ask an agent to fit a face, pin a repair to a clean reference frame, or deliver normals for a relight. The native `surface` command writes signed float EXRs, depth, UV and ST maps, an optional inverse atlas, an animated USD mesh and matching projection camera. Reuse an existing mesh JSON, register [Google GNM Head](docs/gnm.md) for a perspective solve or use the lighter [MediaPipe proxy](docs/face-mesh.md).

```sh
rotoisfun surface shot.roto --mesh head.json --reference 1035 \
  --channel skin --atlas 1024 --obj --output review/face
```

For the daylight example we ran Google's small GLR landmark model, PnP initialization and temporal fitting with 120 steps per stage. The median of frame-level landmark errors was **1.42 px**. The [surface guide](docs/surface.md) explains the camera estimate, channel conventions, UV cleanup and validation. The projection is relative to the head. For a world camera track, use [matchmove](#camera-tracking-and-reconstruction) on the static background.

## Rec.709 for the models, original pixels for the grade

A log camera plate, a scene-linear EXR and a finished SDR video need different treatment. `init` and `grade_prep` share a [color policy](docs/color.md). They use a fixed Rec.709 SDR view for the model and keep original RGB, alpha and mask samples separate. The agent can inspect the selected transform, signal tags, range and assumptions before processing.

| Input | Model sees | Picture master |
| --- | --- | --- |
| LogC4 or ACEScg | OCIO Rec.709 SDR view | Original log or linear RGB |
| BT.2020 PQ / HLG | Fixed SDR highlight roll-off | Original HDR signal |
| Finished Rec.709 | Existing SDR signal | Original SDR signal |

```sh
rotoisfun ocio inspect --source plates/hero.mov
rotoisfun init hero.roto --source plates/hero.mov --input-space "ARRI LogC4"
# After solving and reviewing the mattes
rotoisfun render hero.roto --format exr --source-rgba --exr-float --output delivery/hero
```

Specify the actual camera space when container labels are incomplete or misleading. For a picture EXR, `--source-rgba` reopens the original plate. The combined matte goes to `alpha.A` alongside the individual masks. Keep the source and proxy manifest online. Use 32-bit float for matching decoded float samples.

## Denoise and regrain for VFX

> $rotoisfun-denoise Prep this ACEScg shot for paint under grain. Compare a careful temporal pass and a shot-trained neural pass against our Neat render. Check the moving edge and the signed residual, then prove add-back on the unedited clean.

Use [technical plate prep](docs/denoise.md) directly on HALF or FLOAT RGB(A) EXRs. This path keeps signed RGB at source resolution and outputs verified ZIP FLOAT clean and residual sequences. For Filmbox, use a matched grain-off render with `--method paired --clean-source 'off/p.####.exr' --strength 1`. The [research comparison](docs/denoise-research.md) covers controls, limitations and the RTX 6000 pilot. The optional neural method can [fit and reload custom FP32 checkpoints](docs/denoise.md#train-or-reuse-an-fp32-checkpoint) with or without a matched grain-off reference. No pretrained weights are needed.

```sh
rotoisfun denoise --source 'plate/p.####.exr' --domain linear --input-space ACEScg \
  --first 1001 --last 1048 --method temporal --dry-run
# After checking the profile, rerun with --output prep-v1 in place of --dry-run
rotoisfun regrain --source 'prep-v1/clean/clean.####.exr' \
  --residual 'prep-v1/residual/residual.####.exr' --first 1001 --last 1048 --output check-v1
```

[Artist skill](skills/rotoisfun-denoise/SKILL.md) · [Neural comparison and smoke tests](skills/rotoisfun-dev/SKILL.md#test-technical-denoise)

## Camera tracking and reconstruction

For an SDR movie, run `rotoisfun --grade-python "$PY" video-scene --source take.mov --output set-v001`. Open `scene.usda` with its projection textures and editable `looks.mtlx`. The [video scene guide](docs/matchmove.md#movie-to-usd-and-materialx) covers the standard solver and the 4DAnything and VGGT options. All are for research only.

> $rotoisfun Track this shot for a set extension. Hold the car out of the camera solve, track it separately as a rigid object, and give me a clean road, the projected set, both lens maps and a Blender scene. Check the camera against the measured depth.

![Synthetic camera dolly with the source, moving car holdout, reconstructed clean road and a Cycles render from the exported Blender scene](docs/images/matchmove.gif)

**The same matte does three jobs.** It protects the camera solve from the moving car, reveals where to search neighboring frames for road texture, and isolates the car's own motion. In this ten-frame MCP test, the camera moved 45 cm. Maximum camera-center error was 4.35 mm and all 5,262 excluded pixels at the reference frame were visible elsewhere. The lower right shows a render from the exported `.blend`.

[**Matchmove guide**](docs/matchmove.md) · [**Run the synthetic test**](skills/rotoisfun-dev/scripts/smoke_matchmove.py) · [**Measure against motion capture**](skills/rotoisfun-dev/scripts/benchmark_matchmove.py)

Use `matchmove` with `dry_run: true`, then `submit_matchmove` and `solve_status`. Supply raw-gate Z, a local metric depth model, or a shot with enough parallax. Use a known baseline for metric scale without Z. Calibrate spherical or anamorphic optics from a checkerboard or measured coordinates, and key lens states when focus or zoom changes. The worker fits a common overscan gate and exports float undistort and redistort STMaps.

| What to open | What you get |
| --- | --- |
| `review.png`, `report.json`, `solution.json` | Residuals, scale evidence, intrinsic matrix and per-frame poses |
| `projections/` | Textured surfaces, clean plate, coverage, recovered pixels and unresolved holes |
| `.blend`, `.abc`, `.usda`, `.nk`, `.obj`, two `.py` loaders | Animated camera and scene handoffs, including Houdini Solaris and Blender. OBJ is static geometry. |

On 70 calibrated [TUM office frames](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download), camera-center RMS error measured **6.66 mm** with sensor depth and **8.86 mm** with image tracks and measured endpoint scale. Check your own plate for drift. Actor meshes cover observed surfaces. A fully rigged human, a hidden car interior and texture behind a permanently occluded wall need additional assets. The Nuke and Houdini scripts still need in-host validation.

## HDRI lighting

Generate one 32-bit linear EXR and a USD dome per shot while preparing the roto. In the [workspace](docs/workspace.md) select **HDRI**, choose the frame range and lens, exclude a saved foreground matte, then check **Include a roto assessment**. The editor stays available during the run. Review **Coverage** to see how much of the sphere came from the plate.

```sh
# An overlapping camera pan with a known horizontal field of view
rotoisfun hdri --project shot.roto --assess --fov 74 --output prep/v01
# The original plate with an existing matchmove solution and saved holdout
rotoisfun hdri --project shot.roto --matchmove tracking/v01 --holdout actor --output light/v02
```

For measured highlights, use real exposure brackets or an HDR source. A finished SDR plate produces an estimate. For clipped SDR panoramas, the optional [DiffHDR_Pano integration and Blackwell setup](docs/hdri-expansion.md) support local CUDA runs or a separate GPU host. Unseen directions can receive diffuse fill or stay black. The [HDRI guide](docs/hdri.md) covers local Python setup, 360° panoramas, chrome balls, ordinary stills, automatic camera rotation and running alongside a matchmove job.

## Depth maps for grading and compositing

> $rotoisfun Add depth to this shot. Keep the original RGBA, give me foreground, midground and background controls, and compare the raw and processed depth at the moving edges.

[**Six-model comparison**](docs/depth-benchmark.md) · [**RTX PRO 6000 Blackwell tuning**](docs/blackwell.md) · [High-resolution roto](docs/blackwell-roto.md) · [Windows setup](docs/depth-windows.md)

**Start with the shot.** On four moving clips, Metric Video Depth Anything Small had the lowest average flicker and the strongest depth separation at eligible silhouettes. On nine indoor RGB-D frames, DA3 Metric Large had the lowest mean distance error, closely followed by MetricAnything. Those measurements are from an M3 Mac. **Windows and CUDA remain untested.**

Use `depth` for a standalone pass, or add `depth_model` to a beauty job. Models see the same Rec.709 SDR image as the roto tools. Depth stays in meters, even in a half-float picture master.

| EXR channel | Use |
| --- | --- |
| `Z` | Float32 camera-axis distance for depth effects |
| `depth_raw.Z` | Float32 estimate before optional temporal filtering |
| `depth_near.A`, `depth_mid.A`, `depth_far.A` | Soft distance bands with fixed thresholds across the shot |
| `depth_candidate.A`, `depth_disagree.A` | Optional hard silhouette proposal and changed pixels when `depth_hint` names an independent matte |

**Can depth help the roto?** On a deliberately loose aircraft matte the proposed contour raised overlap from 65.8% to 75.7%. With a tight starting mask it slipped from 93.4% to 93.1%. The worker keeps both versions. In the other direction, the matte gives the agent a subject distance range in QC. Forcing Z onto the mask increased average boundary error in all six tests, so the renderer preserves the depth.

The [setup and model downloads](docs/depth.md) cover **Apple Depth Pro 2** S, B, L and H+ with joint video inference, original **Depth Pro** in PyTorch or Transformers, **Depth Anything 3 Metric Large** and existing Z EXRs. Apple restricts [Depth Pro 2 weights](https://huggingface.co/apple/DepthPro2-S/blob/main/LICENSE) to noncommercial research. For research comparisons use a rendered Z pass or evaluate [DA3 Metric Large](https://huggingface.co/depth-anything/DA3METRIC-LARGE) with calibrated focal length. No weights ship with rotoisfun.

```sh
rotoisfun depth --source 'plates/car.####.exr' --first 1001 --last 1048 \
  --depth-source 'cg/z.####.exr' --depth-near 3 --depth-far 12 \
  --depth-feather 0.4 --output depth-v1
rotoisfun grade-preview --exr depth-v1/shot_0001/master/shot_0001_master.1001.exr \
  --channel Z --channel depth_raw.Z --channel depth_near --channel depth_mid \
  --channel depth_far --depth-range 0.5 50 --output depth-review.png
```

For moving subjects, the optional filter uses forward and backward optical flow and checks RGB and depth agreement before reusing a previous estimate. Mark cuts and review focus changes, glass, hair, fast motion and scale before using the result.

## Resolve grading prep

> $rotoisfun Grade prep the current Resolve cut. Masks only, 16-bit. Link each multichannel EXR back to its clip. I’ll choose the layers on the Color page. Keep my grades and nodes untouched.

The agent reads the active conform, prepares one raster sequence per cut, checks the exported pixels and attaches the EXR as an **external clip matte**. You pick the isolation when you need it. On the Color page right-click a correction and choose **Add Matte → the EXR**. Double-click **EXT MATTE**, then right-click **Select Matte** to choose a layer.

| What you want to adjust | Named layers |
| --- | --- |
| Subject and surroundings | `person`, `background`, `hair`, `clothing`, `accessories` |
| Skin and face | `skin`, `face`, `face_skin`, `body_skin` |
| Eyes and expression | `eyes`, `irises`, `eye_whites`, `brows`, `lips`, `mouth` |
| Specific objects or individual actors | Add existing selections from EXR or grayscale sequences with your own names |

The default **beauty** preset uses a local segmenter, facial landmarks and optional recurrent video matting. The layers can overlap and include multiple people. They store linear coverage, without Cryptomatte IDs. No splines are needed. Default `--mode source` passes decoded RGBA through. Use `--mode masks` for the masks-only brief above. Convert master RGB with `--mode convert --input-space "ARRI LogC4" --target-space ACEScg`. Choose half or float with `--bits 16` or `--bits 32`.

After [local setup](docs/grade-beauty.md), set `ROTOISFUN_GRADE_PYTHON` and `ROTOISFUN_GRADE_MODELS` to the interpreter and model directory. Enable [local Resolve scripting](docs/resolve.md). Use a new directory for each version.

```sh
rotoisfun resolve inventory --output edit-v1.json
rotoisfun grade-prep --conform edit-v1.json --mode masks --dry-run
rotoisfun grade-prep --conform edit-v1.json --mode masks --output grade-v1
rotoisfun resolve link --delivery grade-v1/delivery.json
```

The last command checks the proposed links. Add `--apply` to register them. Trimmed or shared clips may require `--accept-manual-alignment` and a sync check. The bridge verifies registration by reading the matte list back. It leaves project saving to you. Automated tests use a simulated Resolve project. Live node selection and alignment still need verification on your installed version.

<details>
<summary><b>Already have the EXRs? Link them without rendering again.</b></summary>

For a grading delivery from the same timeline, go straight to `rotoisfun resolve link --delivery grade-v1/delivery.json`. For other existing sequences, save a fresh `resolve inventory` in the folder containing the mattes. Keep the matching shots and preserve their identities and ranges. On each shot add a `mattes` array like this one.

```json
{
  "mattes": [
    {"name":"master","pattern":"car/matte.####.exr","first":1001,"last":1048}
  ]
}
```

The example is a field inside the shot. Use relative patterns with a single frame token before the extension. The EXRs need an alpha channel, matching display dimensions and exactly the cut or full-source frame numbers. Preflight the updated inventory with `resolve link --delivery`. If numbering or formats differ, use [custom masks](docs/grading.md#supply-existing-mattes) to align and package the supplied layers.

</details>

[Grading workflow and MCP calls](docs/grading.md) · [Models, limits and portrait tests](docs/grade-beauty.md) · [Linking and timing](docs/resolve.md)

## Quick start

Build from source with stable Rust. The included pendulum project works offline with no footage or model downloads. Install FFmpeg and ffprobe on your PATH for video and DPX.

```sh
git clone https://github.com/dr1pvfx/rotoisfun.git
cd rotoisfun
cargo install --locked --path .
cp examples/pendulum.roto demo.roto
rotoisfun serve demo.roto
```

Open the private local URL printed by the server. Scrub the timeline, drag a tangent and save. Switch to **Matte** to see the Rust render. The [workspace guide](docs/workspace.md) covers drawing, point selection, transforms, retiming, undo and stale saves.

### Inside the workspace

These screenshots show *Coast Run* in the local editor. Select an image to inspect the full-resolution view.

[![Car 27 in the rotoisfun workspace at frame 1025, with the bodywork spline selected and its animation keys below](docs/images/coast-run.png)](docs/images/coast-run.png)

| [![Wheel arch and hood close-up with Bézier handles and adjacent key poses](docs/images/coast-detail.png)](docs/images/coast-detail.png) | [![Isolated white bodywork matte with black window and wheel openings](docs/images/coast-matte.png)](docs/images/coast-matte.png) |
| --- | --- |
| **1007 · Check the curve**<br>Blue and orange show the neighboring keys. Look for drift where the arch meets the tire. | **1025 · Check the split**<br>Isolate `paint`. The glass and tires have their own channels, so the openings stay black. |

## Connect an agent

Give a vision-capable LLM the [rotoisfun skill](skills/rotoisfun/SKILL.md), the shot and a brief. The agent makes the creative decisions. The [roto practice guide](skills/rotoisfun/references/roto-practice.md) covers shape breakdown, occlusions, motion blur, edge checks and when to ask for review.

| What the agent needs | What it can request |
| --- | --- |
| Classify every frame | `assess` writes review pages, `assess_page` returns the PNG and signals, and `plan` checks the visual breakdown. |
| Find the edge | `preview` returns the plate, an overlay or a matte at a chosen frame and size. |
| Read just enough geometry | `inspect` returns a shot summary or one shape sampled at a frame. |
| Fix a drifting contour | `apply` commits a batch of point, tangent and key edits together. A stale revision is rejected. |
| Measure motion | `trackers` lists native methods. `track_points` probes landmarks. `track` propagates one or more Béziers and reports uncertain frames. |
| Get a mask | `assist` runs a registered helper or model profile and `trace` fits an outline to its result. |
| Track and refine | `refine` runs ordered passes with editable tracks, trimap previews, edge stabilization and final composites. See `guide refinement` and `schema recipe`. |
| Automate a planned target | `solve` runs a material-specific recipe. Use `submit_solve` and `solve_status` for background work. See `guide solve` and `schema solve`. |
| Compare versions | [`evidence`](docs/evidence.md) measures matched samples and checks four neighbors. [`review_gif`](docs/review-gif.md) exports moving crops and marked QC windows. |
| Combine models | `fuse` writes a new matte, disagreement maps and a trimap. Use `guide fusion` to choose controls. |
| Prepare EXRs under grain | Read `guide denoise`. Preflight `denoise` or `regrain` and use `submit_denoise` or `submit_regrain` with `solve_status`. |
| Generate shot lighting | `hdri` or `submit_hdri` with `solve_status`. See `guide hdri` and `schema hdri` for brackets, camera poses and coverage. |
| Generate metric depth | `depth` reads local models or registered Z passes. Use `guide depth` for focal calibration, temporal filtering and distance masks. |
| Prepare grading masks | `grade_prep` checks a conform. `submit_grade_prep` renders in the background. `grade_preview` shows named planes read from the EXR. |
| Attach mattes to Resolve clips | `resolve` reads an inventory, checks a delivery or registers external mattes when `apply:true`. Start MCP with `--enable-resolve` for live access. |
| Project a cleanup | `surface` accepts a saved mesh or a registered solver. Use `guide surface` to interpret the camera and data passes. |
| Check the result | Start with `matte_check` and `{"all":true,"compact":true}`. Use `preview` on a full-resolution crop and `qc` to expand temporal warnings. |

### Codex

From the checkout, link the skill and register the server. Replace the shot directory with an absolute path that contains the media and projects.

```sh
mkdir -p "$HOME/.codex/skills"
ln -s "$PWD/skills/rotoisfun" "$HOME/.codex/skills/rotoisfun"
ln -s "$PWD/skills/rotoisfun-dev" "$HOME/.codex/skills/rotoisfun-dev"
ln -s "$PWD/skills/rotoisfun-denoise" "$HOME/.codex/skills/rotoisfun-denoise"
codex mcp add rotoisfun -- "$(command -v rotoisfun)" mcp --root /absolute/path/to/shots
```

Start a new session and give it a shot-specific brief like this one.

> $rotoisfun Roto the cyclist in plate.mov starting at 1001. Split rider and bicycle. Hold out the fence, keep gaps between spokes open and match the motion blur. Deliver the editable project, split EXRs and a Nuke script. Flag uncertain frames.

<details>
<summary><b>Configure another MCP client</b></summary>

Use absolute paths to the installed executable and shot directory. This example limits the server to six render threads.

```json
{
  "mcpServers": {
    "rotoisfun": {
      "command": "/absolute/path/to/rotoisfun",
      "args": ["--threads", "6", "mcp", "--root", "/absolute/path/to/shots"]
    }
  }
}
```

Clients without a skill loader can call `guide` with `workflow`, `shot-planning`, `solve`, `evidence`, `review-gif`, `tools`, `tracking`, `matte-qc`, `fusion`, `refinement`, `surface` or `practice` as the section.

</details>

<details>
<summary><b>Work from the terminal</b> &nbsp;·&nbsp; init, preview, edit, track and check a shot</summary>

Use `rotoisfun guide tools` for [recipes](skills/rotoisfun/references/tools.md) and `rotoisfun schema edits` for the full edit vocabulary.

```sh
rotoisfun init shot.roto --source plate.mov --first 1001 --brief "Visible red sign. Exclude the post."
rotoisfun assess shot.roto --output review-v1
rotoisfun assess-page review-v1 --page 1
rotoisfun preview shot.roto --view plate --frame 1001 --output start.png
```

Movie frame zero maps to the project’s first frame. Ordinary SDR inputs can run directly. Managed inputs use the local OCIO environment. For an already prepared sequence use `--source 'views/v01/plate.####.png' --first 1001 --last 1080 --fps 24`.

### EXR sequences and ACES

Inspect sources with MCP `ocio` using `action:"inspect"`. Check `model_view` and declare the encoding for camera log or ambiguous EXRs. `init` creates a managed RGB16 model proxy for tagged HDR and EXR sources. `ocio prepare` gives explicit control over movie trim, part and channels. Tracking and previews still consume RGB8.

Pass the returned `render` fields into EXR delivery to preserve display origin and pixel aspect. The output has full-canvas linear coverage and named split planes. `--exr-float` selects 32-bit samples. `--verify` decodes every plane at the requested precision. The [color guide](docs/color.md) includes setup, CLI and MCP examples, associated alpha, moving data windows and the ACES 1.3, 2.0 and 2.1 smoke tests.

### Review and track

Open all review sheets and prepare [visual labels](skills/rotoisfun/references/tools.md#assess-and-plan) for the actual range. Run `rotoisfun plan shot.roto --assessment review-v1 --labels labels.json --output review-v1/plan.json`.

Substitute the sign's actual coordinates for this example. The revision is returned by each edit. A planar track uses texture across the sign and preserves existing poses. Check the returned inliers, RMS error and any early stop. Use only a range inside the shot.

```sh
rotoisfun apply shot.roto --revision 0 --json '[
  {"op":"polygon","id":"sign","channel":"hero","frame":1001,
   "points":[[230,130],[550,110],[565,345],[240,365]],"feather":1}
]'
rotoisfun track shot.roto --revision 1 --id sign --method planar --from 1001 --to 1010 --search 40 --strict
rotoisfun inspect shot.roto --id sign --frame 1005
rotoisfun preview shot.roto --view overlay --frame 1005 --max 0 --samples 8 --output edge.png
rotoisfun qc shot.roto --channel hero --samples 8
```

Review and refine the full shot before exporting. A stable matte can still follow the wrong subject or miss fine detail.

</details>

## Motion tracking

> Track the sign in perspective. Carry the lettering with it, ignore the passing cyclist and show me where the solve needs another key.

Start with MCP `trackers`, then probe a few landmarks with `track_points`. Once the three named splines exist, the agent can send this to `track` to test the shot without changing it.

```json
{
  "project": "shot.roto", "revision": 4,
  "id": "sign", "also": ["lettering"], "exclude": ["cyclist"],
  "method": "planar", "from": 1001, "to": 1032,
  "dry_run": true, "preview_frame": 1016, "strict": true, "detail": true
}
```

MCP returns a PNG of the proposed matte over the plate alongside the tracking report. Omit `dry_run` and `preview_frame` to commit after review.

| Subject | Native solve |
| --- | --- |
| A rigid part | `auto` chooses between similarity, affine and perspective. Pin the model with `similarity`, `affine` or `planar`. |
| A changing silhouette | `flow` follows individual anchors and adjusts their tangents. Use `bidirectional` between keyed poses to limit drift. |
| One small moving patch | `translation` uses normalized correlation. Existing calls without a method keep this behavior. |

**Two CPU flow engines ship in the Rust source.** The default `lk` uses pyramidal Lucas–Kanade. Choose `patch` for overlapping patch search. Both check matches in reverse and work offline without weights. With two-way tracking, `reverse.worst` identifies where the passes disagree. Set `max_disagreement` in pixels to withhold an uncertain solve.

[Agent recipes](skills/rotoisfun/references/tracking.md) &nbsp;·&nbsp; [Methods, limits and tests](docs/tracking.md) &nbsp;·&nbsp; [Run a held-out test over MCP](examples/check_tracking.py)

## Matte QC

**Start wide and zoom in.** Ask MCP for `matte_check` with `{"project":"shot.roto","all":true,"compact":true}`. Rust renders the stack once per frame and checks channels in parallel. Use the reported peak frames to request individual crops in plate coordinates.

| Question | Tool |
| --- | --- |
| Is the core solid? | Find pinholes, stray islands, border contact and partial coverage. Toggle `density` or `inverse` to inspect the pixels. |
| Does the edge sit on the plate? | Use `plate_edges` for local offsets, then inspect the 10%, 50% and 90% contours with `edges`. Low contrast and competing gradients can make this inconclusive. |
| Do splits leak or leave seams? | `compare` measures containment and overlap. `parts` checks the unclamped sum against a master. |
| What changed since the last version? | Give `reference` a second project. Inspect `difference`, boundary agreement and soft alpha error. |

In the [workspace](docs/workspace.md), select **Matte QC** to inspect saved mattes over a checkerboard, black, white or gray. Try these commands on the included project.

```sh
rotoisfun matte-check demo.roto --all --compact
rotoisfun matte-check demo.roto --channel ring --first 1006 --last 1006
mkdir -p delivery
rotoisfun preview demo.roto --frame 1006 --channel ring --view density --output delivery/density.png
rotoisfun guide matte-qc
```

[Read the QC playbook](docs/matte-qc.md) for the visual checks, thresholds, MCP arguments and revision workflow.

## Temporal stability

A matte can jump a pixel and keep exactly the same area. `qc` checks the motion of the silhouette, looks for local changes that reverse on the next frame and flags one-frame flashes or dropouts. Inspect the reported frame and its neighbors against the plate.

```sh
rotoisfun qc demo.roto --channel ring --samples 8 --shutter 0.5
rotoisfun render demo.roto --format exr --channel ring --output demo-exr --samples 8 --shutter 0.5 --check-temporal
```

For a linked plate, run `rotoisfun qc shot.roto --channel hair --motion-aware` to check local motion. Add `--repair-output review/hair-v2` to save a corrected PNG16 sequence. The original stays untouched. The default protects the half-coverage contour. [Detail recovery](docs/temporal.md#separate-moving-hair-from-chatter) can also reopen a pulsing gap.

**`--check-temporal`** checks every delivered plane before publishing the directory. A wobble in the glass can hide inside a perfect car silhouette. For a multichannel EXR or `png-splits`, a warning on any split or the combined alpha stops the render. The MCP equivalent is `"check_temporal": true`.

For verified chatter in densely keyed splines, [`stabilize`](docs/temporal.md#correct-a-dense-track) lets you pin approved poses and limit corrections in pixels. Review the result at speed. Deliberate reversals can trigger warnings, and a slow drift can pass. See [what the checks measure](docs/temporal.md).

## Helpers and model downloads

Run `rotoisfun models` for the machine-readable catalog and available registrations. Model links point only to Hugging Face. For local-only entries, supply a compatible checkpoint you have permission to use. Discovery lists registered names without testing the service, GPU or weights. Review each publisher's terms and access requirements before using a model.

| Helper | Use | Setup and weights |
| --- | --- | --- |
| `sample_key` | Fixed two-color RGB projection for localized fine edges, light and density | Built in |
| `chroma` | Rough green or blue dominance key | Built in |
| `guided` | Refine a matte against plate luminance | Built in |
| `sam3` | Track text matches or selected instance IDs | [Setup](docs/sam.md) · [SAM 3 weights](https://huggingface.co/facebook/sam3/tree/main) |
| `sam2` | Track from a mask, box or clicks, or interpolate manual prompts | [Setup and all sizes](docs/sam.md) · [SAM 2.1 Large](https://huggingface.co/facebook/sam2.1-hiera-large/tree/main) |
| `corridorkey2` | Green or blue screen, soft alpha, optional hints | [Setup](docs/corridorkey.md) · [CorridorKey 2.0 weights](https://huggingface.co/nikopueringer/CorridorKey2.0/tree/main) |
| `vitmatte` | Edge coverage from a plate and trimap | [Setup](docs/vitmatte.md) · [Small model](https://huggingface.co/hustvl/vitmatte-small-composition-1k/tree/main) |
| `mematte` | High-resolution trimap refinement with a tiled decoder | [Local checkpoint setup](docs/mematte.md) |
| `rvm` | Recurrent whole-person video alpha, separate detail estimate | [Local ONNX setup](docs/rvm.md) |
| `video-scene` | [Camera, depth and moving subjects](docs/matchmove.md#movie-to-usd-and-materialx) | [4DAnything](https://huggingface.co/ncc2/4DAnything) · [SAM 3D Objects](https://huggingface.co/facebook/sam-3d-objects) · [VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) · [VGGT-1B](https://huggingface.co/facebook/VGGT-1B) |
| `depth` models | Per-pixel distance and grading bands | [Model setup](docs/depth.md) · [Apple Depth Pro 2 S](https://huggingface.co/apple/DepthPro2-S) · [DA3 Metric](https://huggingface.co/depth-anything/DA3METRIC-LARGE) |
| `surface` solvers | Perspective GNM or orthographic MediaPipe | [GNM Head and GLR](docs/gnm.md) · [MediaPipe](docs/face-mesh.md) |
| `comfy-birefnet` | Foreground extraction through ComfyUI | [Setup](docs/backends.md) · [BiRefNet v2 weights](https://huggingface.co/Comfy-Org/BiRefNet-v2/tree/main/background_removal) |
| External masks | Import PNG or RGBA EXR sequences | [MatAnyone 2](https://huggingface.co/PeiqingYang/MatAnyone2) · Sammie-Roto · [MatAnyone weights](https://huggingface.co/PeiqingYang/MatAnyone/tree/main) |

[Extend the tool with an executable](docs/helpers.md) in any language. Helpers are registered explicitly at startup. No shell is exposed to MCP. Raster layers preserve fractional coverage. Vectorization follows the largest exterior and needs separate work for holes, fine hair, disjoint parts and changing topology.

### Use your own backend

One build supports offline tools, executable helpers, ComfyUI graphs and synchronous HTTP APIs. Pass a trusted profile file at launch. MCP callers pick a registered name with `assist` or `refine`. They cannot supply a new server URL or workflow. Each network pass sends **one RGB image per processed frame** plus a grayscale guide for trimap profiles. Check the destination, retention and cost before using real footage.

```sh
profiles="$PWD/examples/backends/profiles.json"
rotoisfun --backends "$profiles" models
rotoisfun --backends "$profiles" mcp --root /absolute/path/to/shots
```

[ComfyUI and HTTP setup](docs/backends.md) · [Example workflows and profiles](examples/backends/) · [Write your own adapter](skills/rotoisfun-dev/references/inference.md)

## Deliver

| Destination | What you get |
| --- | --- |
| [DaVinci Resolve](docs/grading.md) | Clip-linked multilayer EXR, optional RGB mask packs, channel map and per-frame QC. |
| [Nuke](docs/hosts.md#nuke) | A native `.nk` graph with editable Roto curves, per-channel outputs and Read nodes for baked rasters. |
| [Nuke SmartVectors](docs/smart-vectors.md) | Track paint with roto and depth. Get float EXRs, a reference STMap, confidence passes and a connected NukeX graph. |
| [Flame GMask Tracer](docs/hosts.md#flame-gmask-tracer) | An ASCII `.mask` setup with named, animated splines and Bézier handles. Use **Load Node** on a GMask Tracer. |
| [Flame Batch](docs/hosts.md#autodesk-flame-batch) | A Python builder with one Tracer setup per vector channel and combined and split EXRs. Run it inside Flame to save a native `.batch`. |
| [OpenEXR](docs/hosts.md#reference-mattes) | Premultiplied white RGBA half with combined alpha and named planes such as `paint.A`, `wheels.A` and `glass.A`. |
| PNG | Straight white RGBA16 with linear coverage in alpha. Select a split with `--channel`. |
| PNG splits | `png-splits` writes 16-bit grayscale mattes in one pass, organized as `alpha/matte.1001.png`, `hair/matte.1001.png` and so on. |

For paint on a moving surface, run the [offline extractor](docs/smart-vectors.md) from the checkout in the grading Python environment. Open the resulting `smart_vectors.nk` and replace the checker with your art.

```sh
python -m smart_vectors shot.roto --surface sign --reference 1012 \
  --depth 'depth.####.exr' --output delivery/sign-vectors
```

Try the handoffs on the two-channel project from the quick start.

```sh
rotoisfun export demo.roto --output delivery/demo.nk
rotoisfun export demo.roto --channel ring --output delivery/ring.mask
rotoisfun export demo.roto --output delivery/demo.py --samples 8 --shutter 0.5
rotoisfun render demo.roto --output delivery/exr --format exr --samples 8 --shutter 0.5
rotoisfun render demo.roto --output delivery/png --format png --channel ring
rotoisfun render demo.roto --output delivery/splits --format png-splits
```

**Check the handoff.** Keep generated media beside the scripts. A standalone `.mask` carries vectors only. Feather is approximate, XOR needs rebuilding in Flame and host motion blur needs setup. Compare with the rendered EXRs. Tests cover generated files and simulated hosts. Live validation in Flame and Nuke is still pending. The portrait studies used local MediaPipe, SAM 2.1 Hiera-Tiny, ViTMatte Small and RVM models. Other checkpoints and CorridorKey need separate validation.

## Parallel jobs and project files

Use one `.roto` per shot and a fresh output directory per render. One MCP server can process independent calls concurrently. The Rayon pool shares CPU work across frames and scanlines. Limit it with `--threads` when running several processes. Each helper invocation can load a separate model, so size GPU concurrency accordingly.

[Format and concurrency details](docs/format.md) cover coordinate conventions, frame numbering, per-channel operations, local media paths, atomic saves and stale revisions. Treat the MCP root as a trusted local shot directory. Keep executable helpers separate from writable shots. Use ordinary OS isolation for untrusted projects or code.

## Verify a build

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
python3 -m unittest discover -s tests -p 'test_*.py'
```

Run [the depth smoke test](skills/rotoisfun-dev/scripts/smoke_depth.py) with the grading interpreter and `--bin target/release/rotoisfun`. It checks mixed-precision Z and source RGBA through MCP without weights. Add `--model` for an installed checkpoint.

Run [the offline grading smoke test](skills/rotoisfun-dev/scripts/smoke_grading.py) with the grading interpreter and `--bin target/release/rotoisfun`. It checks real EXR output over MCP without opening Resolve.

Python helper tests use NumPy and Pillow. FFmpeg enables movie tests. The [optional browser test](docs/workspace.md#optional-browser-test) exercises live interaction and concurrent editing. For an end-to-end speed measurement, render the sample at full resolution and read the reported frame count, seconds and throughput. Compare like formats and sample counts on the same machine.
