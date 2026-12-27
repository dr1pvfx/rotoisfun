# Grading prep for DaVinci Resolve

> Grade prep the current Resolve conform. Export 16-bit masks only. Link one multichannel EXR sequence per cut to the original clips. Leave the node graph alone. I'll pick the layers myself.

This route makes raster mattes directly. It needs no spline project. The general default includes original RGBA. For this masks-only request set `mode:"masks"` on both preflight and render. Each sequence carries named **linear coverage** such as `skin.A` and `hair.A`. The controls are useful for secondary corrections. They may overlap and combine people. There are no hashed object IDs or Cryptomatte manifests. For separate actors or objects, supply individual mattes.

## Check the key under a grade

Apply [guide practice](../skills/rotoisfun/references/roto-practice.md) to every requested plane, including automatic selections. Compare the original with a strong light, dark and saturation change through each key and its inverse on a private preview. Play the full cut and step through fast moves, occlusions, focus pulls and split boundaries at 1:1. Look for an untreated outline, spill onto the background, doubled trails or softness that pulses. Check the named EXR planes again after packing. Keep test grades and work layers private.

`grade_prep` carries supplied coverage inside the active aperture. It cannot infer missing shutter trails or lens defocus. If a matte fails, use the [finishing recipes](../skills/rotoisfun/references/tools.md#match-shutter-and-defocus) in `guide tools` to repair that source. For example, match a tire's silhouette to hub travel and its tread to rotation before packing. Preserve soft detail that already matches. Use [custom masks](#supply-existing-mattes) with exact source mapping and avoid duplicate preset names. Withhold affected finals and links until the corrected planes pass.

## One-time setup

Use Python 3.10+ with NumPy, OpenImageIO and OpenColorIO in a dedicated environment. Movies also need FFmpeg and ffprobe on PATH. The [beauty model guide](grade-beauty.md) has direct downloads and setup. The `custom` preset needs no inference packages or weights. Use [local Resolve scripting](resolve.md) for a live conform or link. Keep the optional Resolve interpreter separate if required.

```sh
PY="$HOME/roto-grade/bin/python"
MODELS="$HOME/roto-grade/models"
rotoisfun --grade-python "$PY" --grade-models "$MODELS" \
  --enable-resolve --resolve-python /path/to/resolve/python3 \
  --grade-media /Volumes/plates mcp --root /Volumes/work/show
```

The server writes under its root. Repeat `--grade-media` for additional read-only plate or mask directories. Omit `--enable-resolve` for an offline server. Native EXR previews and the Resolve bridge do not depend on the grading Python environment.

## MCP recipe

1. **Read the cut.** Call `resolve` with `{"action":"inventory","output":"edit-v1.json"}` while the intended timeline is active. Review project, track, size, source trims, frame rate and unsupported items. Omit output to inspect inline. Preserve original IDs and stamps. For a known uniform edit, `current:true` can replace `conform` in grading calls.
2. **Choose layers per shot.** Use the actual camera space when the footage needs a viewing transform. Set explicit cuts within a long clip. Choose `people`, `beauty`, or supply external selections in `masks`. Avoid running a portrait preset on products or landscapes. Check the grade on challenging shots first using `shots` with timeline item IDs.
3. **Preflight.** Call `grade_prep` with `{"conform":"edit-v1.json","mode":"masks","preset":"beauty","bits":16,"dry_run":true}`. Check `ready`, missing presets, layers, first 20 shot settings, frame count and uncompressed display-window bytes. Supply a new `output` to also see available disk space. This inspects paths, ranges and example headers, without running a model. Review unsupported items before choosing specific shots or setting `skip_unsupported:true`.
4. **Render.** Submit `submit_grade_prep` once with `{"conform":"edit-v1.json","mode":"masks","output":"grade-v1"}` plus reviewed overrides. Poll `solve_status` with the returned `job` on the same server. Use synchronous `grade_prep` for short jobs. Models load once per preset in each job, reset per shot and cut, and process frames in order. The worker overlaps inference and verified EXR writes on smaller frames. It publishes the directory after all files pass readback.
5. **Inspect the actual files.** Use `delivery.json` for patterns, frame numbers, channel maps and color settings. Read each `qc.jsonl` for flags and per-frame coverage. Call `grade_preview` with e.g. `{"exr":"grade-v1/shot_0001/master/shot_0001_master.0014.exr","channels":["skin","hair","clothing"]}`. It returns a labeled PNG and statistics on the selected region. Use `crop:[left,top,width,height]` in display-relative pixels for eyes, mouths and edges. Compare with the plate at the head, middle, tail, difficult motion, blinks and flagged frames. Review up to 20 layers per sheet. Readback tests file integrity. Visual review determines usability.
6. **Link as external mattes.** Call `resolve` with `{"action":"link","delivery":"grade-v1/delivery.json"}`. The default check is read-only. Review target clips, grouped sequences and frame correspondence. For an authorized link, repeat with `apply:true`. Acknowledge required offset checks with `accept_manual_alignment:true` after reviewing partial or shared sources. Inspect added and existing counts. There is no automatic project save, node creation, offset change or picture replacement. Resolve may keep earlier additions if a later registration fails. Preflight again before retrying.
7. **Choose a layer manually.** On the Color page right-click a correction and choose **Add Matte → the EXR**. Double-click **EXT MATTE**, then right-click **Select Matte → the desired layer**. Check the key connection, mid-gray coverage, sizing and synchronization. Use Key palette Offset if necessary. See [Resolve clip linking](resolve.md) for the frame correspondence and [Blackmagic's matte layer preview](https://documents.blackmagicdesign.com/SupportNotes/DaVinci_Resolve_19_New_Features_Guide.pdf#page=50).

## CLI equivalents

The first command reads the active timeline. Use a fresh inventory and output path for each version. The final command adds matte references to the open project.

```sh
rotoisfun resolve inventory --output edit-v1.json
rotoisfun --grade-python "$PY" --grade-models "$MODELS" grade-prep \
  --conform edit-v1.json --mode masks --output grade-v1 --dry-run
rotoisfun --grade-python "$PY" --grade-models "$MODELS" grade-prep \
  --conform edit-v1.json --output grade-v1 --mode masks --bits 16
rotoisfun resolve link --delivery grade-v1/delivery.json
rotoisfun resolve link --delivery grade-v1/delivery.json --apply --accept-manual-alignment
```

For a single clip or a uniform conform use one of these alternatives. A standalone file has no Resolve media identity. To attach to the original clip automatically, start from a Resolve inventory or `--current`.

```sh
rotoisfun --grade-python "$PY" --grade-models "$MODELS" grade-prep \
  --source talent.mov --first 10 --last 59 --output test-v1 --mode source --bits 32
rotoisfun --grade-python "$PY" --grade-models "$MODELS" grade-prep \
  --current --mode convert --input-space "ARRI LogC4" --target-space ACEScg \
  --bits 16 --output aces-v1
rotoisfun grade-preview --exr test-v1/shot_0001/master/shot_0001_master.0010.exr \
  --channel hair --channel face_skin --channel irises --output checks.png
```

## Delivery options

| Mode | Main RGBA | Additional channels |
| --- | --- | --- |
| `masks` | First four masks in order, zero padding | Every selected mask as `name.A` |
| `source` (default) | Decoded RGB, original alpha or 1 for RGB sources | Same masks |
| `convert` | OCIO source-to-target RGB, original alpha or 1 | Same masks |

- **Precision.** Lossless ZIP, single-part scanline OpenEXR. Choose `bits:16` for half float or `bits:32` for float. Half rounds samples and rejects overflow. Use 32 for matching float source values. Source mode passes through decoded samples at the requested precision. FFmpeg must still decode compressed video and convert YUV to RGB. Check movie matrix, range and orientation. For critical matches to camera RAW or Resolve transforms, supply rendered RGB plates.
- **Color.** Use `config:"ocio://studio-config-latest"` or pin the chosen version from preflight. Load trusted shows with `--ocio-config /path/config.ocio` and `config:"show"`. Inspect spaces with `ocio` and the same config. The model sees a private [Rec.709 SDR view](color.md). Review `preview[].view`, `source_tags` and `output_space` in preflight. The view and exposure are fixed per shot. A supplied `input_space` overrides tags. Declare camera log explicitly, especially when a container says BT.709. In a mixed conform set the space per shot. Leave other shots on automatic detection. Use `display_ready:true` only for confirmed finished Rec.709. The worker refuses ambiguous EXR, DPX or conflicting HDR tags for inference. Set both `display` and `view` together only for an intentional override. Use associated alpha for premultiplied images and straight for unassociated ones. The view and exposure never enter delivered RGB. No OCIO transform touches masks or alpha.
- **Geometry.** Source and conversion preserve the selected display origin, aspect and overscan, filling missing data with transparent black. Coverage is zero off the display. Masks-only uses the display window. Output file numbers are inclusive source frames, including zero-based movie indices. `full_media:true` includes unused source frames for simpler clip sync. Check storage before using it on long camera originals.
- **Splits.** The `people` preset provides `person`, `background`, `hair`, `face`, `body_skin`, `clothing`, `accessories` and `skin`. Default `beauty` adds `face_skin`, `lips`, `mouth`, `eyes`, `eye_whites`, `irises` and `brows`. Check [limits and QC flags](grade-beauty.md). Use `channels` or repeated `--channel` to select and order output. `packs:true` also writes independent RGB trios with opaque alpha. These work as a fallback if the host cannot select named layers. Use link `selection:"packs"` or `"all"` for those.
- **Conform limits.** Use constant-rate, same-size source mapping for each shot. Check all tracks, speed ramps, transitions, orientation, nested edits, sizing and Fusion effects yourself. Render aligned plates when mapping is ambiguous. A shared Media Pool clip exposes its mattes to all its uses.

## Add distance controls

Use [metric depth](depth.md) to add float32 `Z`, `depth_raw.Z` and the three `depth_near.A`, `depth_mid.A`, `depth_far.A` masks to a grading delivery. Supply a local `depth_model` or aligned EXR `depth_source`. Use `preset:"depth"` for distance alone. A combined beauty and depth delivery has 18 named controls. If `channels` is set, include the desired distance masks explicitly. Raw Z never enters the RGB carriers or color transforms.

## Supply existing mattes

Use the following fields on a shot from Resolve. Keep its IDs, timing and source unchanged. A hand-authored version 1 conform also works offline. Paths resolve from the manifest directory. Movie frames start at 0. Sequence numbers are the actual filenames. This example matches a 48-frame trim to a separate mask sequence starting at 1001.

```json
{
  "version": 1,
  "fps": 24,
  "shots": [{
    "id": "car",
    "source": "plates/car.mov",
    "first": 120,
    "last": 167,
    "preset": "custom",
    "masks": {
      "paint": {"source":"mattes/car.####.exr","channel":"paint.A","first":1001},
      "glass": {"source":"mattes/glass.%04d.png","first":1001}
    }
  }]
}
```

Masks must be numeric single channels or an explicit plane in a still or numbered sequence, finite in [0,1] and matched to the display raster. Default to the only plane or A. The optional `first` maps to the first exported frame. Use `subimage` for multipart EXR. Custom inputs also work alongside generated masks with distinct names. Supply per-shot `layer` or `rgb_channels` (three or four names), `subimage`, `input_space`, `display`, `view`, `exposure`, `alpha`, `cuts` (first source frames after edits) or `aperture` (active x, y, width, height). Aperture keeps letterbox bars out of all mattes. The picture stays full-size.
