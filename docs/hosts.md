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

## Autodesk Flame Batch

```sh
rotoisfun export shot.roto --output delivery/shot.py --samples 8 --shutter 0.5
```

This renders a combined matte and one sequence per channel in an adjacent `*_mattes_*/` directory. Each is a premultiplied white RGBA half-float EXR, with identical coverage in RGB and alpha. The first file is `000001` and maps to the project's first frame.

Copy the Python builder and its media directory together to their final location. Open a Flame project matching the plate frame rate. Run the trusted builder from the Flame Python Console.

```python
import runpy
runpy.run_path("/absolute/path/to/delivery/shot.py")
```

The script verifies the media, creates a new Batch group with a **Mattes** reel and the shot range, imports the sequences as Clip nodes and asks Flame to write `shot.batch`. It checks for an existing setup or group before creation. If import fails, inspect the new group before rerunning. The setup references the media by path. Keep the EXRs online and treat their alpha as linear coverage. This is a rendered handoff. Editable GMask vertices are outside this export.

The builder targets Autodesk's [Flame 2026 PyBatch API](https://help.autodesk.com/cloudhelp/2026/ENU/Flame-API/files/Python-API/Flame_API_Python_API_autodesk_flame_python_api_html.html). Native host validation is still required. Automated tests cover generated data and output media, and do not require commercial host licenses.

## Reference mattes

```sh
rotoisfun render shot.roto --output delivery/reference --format exr --samples 8 --shutter 0.5
```

Inspect the combined alpha, named `<channel>.A` planes and a representative fast move over black and white. Use a single temporal sample when existing soft mattes already carry all required motion blur and there are no moving vector corrections.
