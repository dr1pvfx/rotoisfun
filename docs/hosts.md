# Handing off a shot

Keep the `.roto` file and any external matte sequences as the editable source of truth. Use a new destination for each export. The commands below assume `shot.roto` contains a finished shot.

## Nuke

```sh
rotoisfun export shot.roto --output delivery/shot.nk
```

Open the script in a new session. Set the viewer to **alpha** and connect it to `RIF_alpha` for the composite or an individual `RIF_split_…` for a named matte. The graph contains the project format, frame range and fps. Add your own source Read for plate review.

* Each enabled spline becomes an editable Roto node. Control points use Nuke's bottom-left origin and tangent offsets flip vertically. A held key gets a guard key on the last held integer frame. Subframe interpolation at the end of a hold can differ.
* Native Merge nodes perform over, stencil, mask and xor in drawing order. A layer outside its lifetime bypasses its merge. [Foundry documents the merge equations](https://learn.foundry.com/nuke/content/comp_environment/merging/merge_operations.html).
* Grade and Blur carry animated opacity and approximate feather size. Configure motion blur in Nuke. For exact renderer coverage, deliver the [rendered EXRs](#reference-mattes) too.
* Vector-only exports are self-contained. Each enabled raster becomes a Read of a separate half-float EXR sequence. Keep the adjacent `*_mattes_*/` directory with the script. Paths resolve from the script location.

The exporter writes Nuke curve data directly. It embeds no Python callbacks. Foundry documents the [editable curve controls](https://learn.foundry.com/nuke/developers/latest/pythondevguide/_autosummary/nuke.rotopaint.ShapeControlPoint.html), but the serialized representation can vary between versions. Check a trusted export in a licensed Nuke terminal with the [host verifier](../hosts/verify_nuke.py).

```sh
Nuke --safe -t hosts/verify_nuke.py shot.roto delivery/shot.nk
```

This checks format, frame range and every enabled spline's keyed anchors and tangents. Compare feathering, lifetime changes and overlaps against the reference mattes before delivery.

## Flame GMask Tracer

To take an animated shape straight into Flame, export a native ASCII `.mask` setup. A direct export only needs the .roto document. It never decodes the plate or bakes images. The example uses the ring and its subtractive opening from the included demo.

```sh
rotoisfun export examples/pendulum.roto --channel ring --output delivery/ring.mask
```

With MCP, call `export` with `{"project":"shot.roto","output":"delivery/paint.mask","channel":"paint"}`. Omit `channel` for all enabled splines in one setup. For independent holdouts, export each split separately. A black spline in a combined setup can affect an earlier channel. The Batch builder below handles the split automatically.

1. In a new Batch, add a **GMask Tracer** node. Use **Load Node** to load the `.mask` setup. Use the Tracer node for this format. Classic Garbage Mask uses a different format. See [Autodesk's Tracer overview](https://help.autodesk.com/cloudhelp/2026/ENU/Flame-MaskingRotoscoping/files/GUID-810CED29-0984-4A6F-9B0F-52F6701E4909.html).
2. Match project rate, first frame and pixel dimensions. On versions before 2026.1, connect a matching Front clip. On newer versions, check the resolution in Node Prefs if working without a clip.
3. In the schematic, expand each Axis to edit its GMask. Inspect the shape channel at the first key, one middle key and the last key. Check that the plate and the first pose start on the same frame.
4. Compare the output with reference EXRs, especially at overlaps, lifetime boundaries and changes in tangent direction. Configure motion blur in the host. The standalone setup defaults to sharp sampling.

### What gets transferred

| .roto data | Tracer representation |
| --- | --- |
| Enabled contour | One named GMask with a parent Axis at the initial centroid |
| Cubic keys | Stable vertex IDs, centered Y-up coordinates, incoming and outgoing polar handles and a keyed shape channel |
| Linear or held timing | Linear or constant outgoing channel curves at the original frame numbers |
| Opacity and active range | Percentage transparency and visibility keys |
| Feather | Animated blur approximation |
| Add / subtract / intersect | White, black or inverted black splines. Inspect intersections with partial coverage |
| XOR | Editable white geometry with an export warning. Rebuild the exclusive overlap in Flame |
| Raster input | Omitted from spline files. Use `trace` to fit a solid outline or keep the EXRs for continuous alpha |

The exporter targets the Flame 2025.2 ASCII v4 layout. The [public LOGIK setup](https://github.com/flamelogik/LOGIK-PROJEKT/blob/4864cdce2a631e18497a33e6a0fc699025ad530e/cfg/site-cfg/logik-projekt-cfg/branding/wallpaper/LOGIK-PROJEKT-DESKTOP/batch_setups/LOGIK-PROJEKT-DESKTOP_comp_v0004_delta_pman/mask1.mask) and the [Logik Portal](https://logik-portal.com/) Planer Reverse Stabilize example informed the scene and animation structure. No template download is required. The [independent geometry tests](../tests/test_gmask.py) reconstruct the keyed anchors and tangents from exported text. Successful loading and pixel fidelity still need verification in a running Flame installation.

## Autodesk Flame Batch

```sh
rotoisfun export shot.roto --output delivery/shot.py --samples 8 --shutter 0.5
```

This writes one `.mask` per enabled vector channel alongside the rendered combined matte and split sequences in a `*_mattes_*/` directory. Raster-only projects keep the rendered handoff. The JSON result lists the setup paths and conversion warnings. Each rendered frame is a premultiplied white RGBA half-float EXR, with identical coverage in RGB and alpha. The first file is `000001` and maps to the project's first frame.

Copy the Python builder and its media directory together to their final location. Open a Flame project matching the plate frame rate. Run the trusted builder from the Flame Python Console.

```python
import runpy
runpy.run_path("/absolute/path/to/delivery/shot.py")
```

The script verifies the media, creates a new Batch group with a **Mattes** reel and the shot range, imports the sequences as Clip nodes, loads independent editable Tracer nodes and asks Flame to write `shot.batch`. It checks for an existing setup or group before creation. If import fails, inspect the new group before rerunning. The setup references the media by path. Keep the EXRs online and treat their alpha as linear coverage. The editable branches and reference clips are separate. If a Tracer setup fails to load, the builder leaves the clips available and stops before saving.

The builder targets Flame 2026.1 or later and uses the [Autodesk PyBatch API](https://help.autodesk.com/cloudhelp/2026/ENU/Flame-API/files/Python-API/Flame_API_Python_API_autodesk_flame_python_api_html.html). Native host validation is still required. Automated tests cover generated data and output media, and do not require commercial host licenses.

## Reference mattes

```sh
rotoisfun render shot.roto --output delivery/reference --format exr --samples 8 --shutter 0.5
```

Inspect the combined alpha, named `<channel>.A` planes and a representative fast move over black and white. Use a single temporal sample when existing soft mattes already carry all required motion blur and there are no moving vector corrections.
