# External mattes for DaVinci Resolve

Read the active edit, render grading masks with `grade_prep`, then attach the selected EXRs as external mattes. The bridge adds references to the Media Pool. You choose the matte inputs, sync, sizing and grade in the Color page. Source clips, timeline edits, existing grades and original media stay in place.

## Set up local scripting

Open the intended project and timeline in Resolve Studio. Use a project copy for the first test. Enable local external scripting if using the CLI or MCP. Use the supported 64-bit Python interpreter for your Resolve installation. The bridge only needs Python's standard library and Blackmagic's `DaVinciResolveScript` module. Grading can use a separate Python environment.

The installed SDK's **Developer → Scripting → README.txt** lists platform paths, supported interpreters and script menus. The bridge tries its default Modules directory. To override on macOS, set these in the environment that starts the app.

```sh
export RESOLVE_SCRIPT_API="/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting"
export RESOLVE_SCRIPT_LIB="/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries/Fusion/fusionscript.so"
```

For MCP, opt in at server startup. Keep the delivery directory under the writable shot root. Add read-only media roots for original camera files stored elsewhere.

```sh
rotoisfun --enable-resolve --resolve-python /path/to/resolve/python3 \
  --grade-python /path/to/grade/python3 --grade-models /path/to/models \
  --grade-media /Volumes/plates mcp --root /Volumes/work/show
```

## Inventory and preflight

1. Call MCP `resolve` with `{"action":"inventory","output":"edit-v1.json"}`. Omit `output` to receive the inventory directly. Keep this file local. It contains clip IDs, names and media paths.
2. Review every `unsupported` entry. Choose the visible track and shots deliberately. Render a clean, constant-rate plate for a speed ramp, mixed frame rates, nested edits, transitions, Fusion composites or complex sizing. Equal endpoint durations alone cannot rule out a speed ramp. Check media that has been reinterpreted, cropped or rotated.
3. Call `grade_prep` with `{"conform":"edit-v1.json","preset":"beauty","mode":"masks","packs":true,"dry_run":true}`. Check source color spaces, viewing transforms and storage. For clip-relative coverage, `full_media:true` renders all source frames including unused handles. This can be much longer than the cut. Use the reviewed settings, omit `dry_run` and set a fresh `output`. See `guide grading` for the different EXR layouts.
4. Call `resolve` with `{"action":"link","delivery":"grade-v1/delivery.json","mode":"clip","selection":"packs"}`. This checks the entire requested batch without adding anything. Review the paths, shot IDs, target bin for timeline mattes, frame ranges, existing references and warnings.
5. On explicit approval, repeat the link request with `apply:true`. A pending trimmed, shared-source or timeline matte also needs `accept_manual_alignment:true`. This acknowledges a manual sync check. It leaves Resolve's Offset unchanged. Inspect the result before saving the project.

CLI equivalents for the Resolve operations follow. The last command changes the open project.

```sh
rotoisfun resolve inventory --output edit-v1.json
rotoisfun resolve link --delivery grade-v1/delivery.json --mode clip --selection packs
rotoisfun resolve link --delivery grade-v1/delivery.json --mode clip --selection packs \
  --apply --accept-manual-alignment
```

## Frame mapping

The inventory uses `version: 1`, `project_id`, `timeline_id`, `timeline_first`, `fps`, `shots` and `unsupported`. A shot stores timeline item `id`, `media_id`, `pool_item_id`, 1-based video `track`, name, raster dimensions, rate, source path, source stamp and the following inclusive ranges.

| Fields | Meaning |
| --- | --- |
| `source_first`, `source_last` | All available source frames. Movies count decoded frames from zero. Sequences use actual numbered files. |
| `first`, `last` | Source frames used by this edit. |
| `record_first`, `record_last` | Absolute timeline frames. Subtract the timeline start for an offset into the edit. |
| `mattes[].first`, `mattes[].last` | Output file numbers in the generated delivery. Each relative EXR pattern represents either the cut or the whole source. |

For a sequence starting at 1001, a cut using 1021–1050 starts 20 frames into the source. If the timeline starts at 86400 and the shot starts at 86520, its record offset is 120 frames. At that edit point a cut-only matte uses sample zero, while a full-media matte uses sample 20. The preflight reports these as `source_offset`, `timeline_offset` and `matte_offset`. They describe the correspondence. Resolve's timecode interpretation determines the adjustment to dial into Offset.

The bridge checks exclusive source and record out points against the duration and both extensions. It accepts integral, same-rate video items whose frame counts agree. Ambiguous sequences, disabled items, offline media and unsupported time mappings go to `unsupported`. Conform requests do not execute commands from clip metadata.

## Color page checks

- **Clip mode** attaches files to the underlying Media Pool item. Other uses of that source can see the same mattes. **Timeline mode** adds standalone matte items to the currently selected bin. Their use is independent of the timeline item that supplied the plate.
- **Master** selects the multilayer EXR, **packs** selects the RGB carriers, and **all** adds both. A pack carries up to three independent masks in R, G and B. Its alpha is opaque. Select the intended color output on the external matte node. Follow the generated channel map. The master may include source beauty, and availability of named planes depends on the host. A beauty alpha need not contain the desired isolation.
- In the Color page node editor, right-click the correction and choose the EXR under **Add Matte**. Double-click the new **EXT MATTE** node, then right-click it and choose the layer under **Select Matte**. Connect its key output to the intended correction. If the required layer is unavailable, use its RGB pack and select the corresponding channel. See [Extracting External Mattes from OpenEXR Layers in the Resolve reference manual](https://docs.imaster.org/davinci-resolve-21-manual/part-10-color/ch.-146-combining-keys-and-using-mattes).
- Keep mask values as raw linear coverage. Check an intermediate gray and a known opaque region for unintended display transforms or range conversions.
- Inspect the first and last used frames, an interior frame and a difficult moving edge. Adjust the external matte's Offset in the Key palette if necessary. Check letterbox edges, input sizing, aspect ratio and any change in framing. Keep Freeze and Loop off unless the shot calls for them. See Blackmagic's [Colorist Guide to DaVinci Resolve 20](https://documents.blackmagicdesign.com/UserManuals/DaVinci-Resolve-20-Colorist-Guide.pdf#page=246) for the sync controls.

## Safety and verification limits

Preflight matches the active project, timeline, shot and pool identifiers, frame rates, path, visible range, media bounds, track, record position and resolution. A source stamp checks sizes and modification times of the visible source files. A replacement with identical metadata can escape that check. Rebuild stale deliveries.

Every selected EXR needs a readable single-part header, required planes, matching display dimensions, a data window covering the display, stable origin and consistent channel set. The bridge checks each header against the channel names and origin in the grading report. Pixel verification belongs to the grading render. Resolve's Media Storage must show the exact consolidated sequence range. If individual frames appear, change sequence grouping and check for gaps or stray files before retrying.

Apply skips exact registrations, rechecks the live item and verifies each newly registered path through Resolve's matte list. A changed bin, conflicting range or unverifiable readback stops the run. Resolve provides no atomic batch rollback here. Inspect the Media Pool after an error and preflight again before adding anything else. Run one linking operation at a time per project. The bridge never deletes mattes, relinks originals, saves the project or modifies grade nodes.

Run `python3 -B tests/test_resolve_grade.py` for the simulated Resolve tests. In the grading environment, run `python3 -B tests/test_grade_link.py` for the real EXR round trip with synthetic masks and a simulated Media Pool. Live project registration, visual alignment and native node behavior still need verification on your installed build.

## Standalone Python

The [companion](../hosts/resolve_grade.py) accepts `--inventory FILE` or `--delivery FILE` with the same mode, selection and apply flags. With `--stdio` it reads one JSON request from stdin and writes one JSON result. From the Resolve Python console, use the built-in session directly.

```python
import runpy
bridge = runpy.run_path("/path/to/rotoisfun/hosts/resolve_grade.py")
edit = bridge["run"]({"action": "inventory"}, resolve)
preview = bridge["run"]({"action": "link", "delivery": "/path/to/delivery.json"}, resolve)
```
