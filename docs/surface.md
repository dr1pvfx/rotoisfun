# Face projection, cleanup and relighting

Use `surface` when a patch should follow an expression or a light should turn with a cheek. Start with one visible face and an undistorted shot. The input is a tracked mesh with stable vertex IDs, or a registered solver that generates it. The Rust exporter uses the same moving triangles for normals, UVs and reprojection. It works offline on an existing solve and leaves the project unchanged.

| Input | Useful for | Limits |
| --- | --- | --- |
| [Google GNM Head](gnm.md) | Perspective face fitting across a shot, expression changes, a consistent skin UV layout | Requires optional model assets and a fitting environment. Solves the head, scalp and neck. |
| [MediaPipe Face Landmarker](face-mesh.md) | A lightweight 468-point face proxy for quick projections | Relative depth and orthographic camera. Review the silhouette and mouth closely. |
| [Custom mesh JSON](#mesh-interchange) | Reusing an approved track or supplying another solver | Requires stable topology and known projection. |

## Run through MCP

Register trusted executables at launch. A wrapper pins the interpreter, weights and model settings outside the shot tree. See the solver guides above. Use `models` with `{}` and check `surface_solvers` for names. Registration does not test the model. Omit the registration when using a saved mesh.

```sh
rotoisfun --surface-solver gnm=/absolute/path/to/run-gnm \
  --surface-solver mediapipe=/absolute/path/to/run-mediapipe mcp --root /absolute/path/to/shots
```

Call `surface` on a shot with a visible-skin matte. Use `inspect` to find the channel name. Omit `channel` for the whole fitted mesh.

```json
{"project":"shot.roto","solver":"gnm","channel":"skin","reference":1035,"atlas":1024,"obj":true,"output":"surface-v1"}
```

The optional solver starts with the first source frame to preserve movie indexing and tracking history. It runs through the later of `last` and `reference`. The exporter writes the requested range only. Start with a short interval. Choose a new directory each time. If a solve or conversion fails, the staging directory is discarded. Use the resulting `mesh.json` to change the reference, occlusion matte or outputs without running the model again.

```sh
rotoisfun surface shot.roto --mesh surface-v1/mesh.json --reference 1035 \
  --channel skin --atlas 1024 --obj --output surface-v2
```

The equivalent MCP request replaces `solver` with `"mesh":"surface-v1/mesh.json"`. Provide exactly one input. `--no-maps` exports just the geometry and camera, and cannot be combined with a channel or atlas. Check `manifest.json` for empty frames and reference visibility. In MCP, paths are relative to the configured shot root.

## Read the passes

Read the EXRs as raw data, disabling display transforms, automatic premultiplication and color conversion. Values are 32-bit floats. Use **pixel centers** at `(x + 0.5, y + 0.5)` from the top left. ST and UV coordinates have a bottom-left origin, with 0 and 1 at the image edges. Values in the data channels are straight. Use the coverage and visibility channels once when merging.

| File | Channels | Interpretation |
| --- | --- | --- |
| `surface.####.exr` | `R G B` | Signed unit shading normal in camera space. +X right, +Y up, +Z toward the viewer. For display only, multiply by 0.5 and add 0.5. |
| | `A` | Frontmost visible sample times the optional shot matte. Outside the surface all channels are zero. |
| | `Z` | Depth before conversion to USD. Positive away from the viewer. MediaPipe depth is relative and may be negative. |
| | `uv.R uv.G uv.B` | Skin coordinates and current coverage. Use only R and G for texture lookup. |
| | `st.R st.G st.B` | Coordinates on the chosen reference plate and the reference visibility mask. Use `min(A, st.B)` for a shared soft edge to avoid applying the same feather twice. |
| `unwrap.####.exr` | `R G A` | At each atlas texel, coordinates on the current plate and visible coverage. Requested with `--atlas 64..4096`. |
| `surface.usda` | `/Surface/Head`, `/Surface/Camera` | Animated mesh with indexed face-varying `st` primvar and matching projection camera. Time codes use shot frame numbers. |
| `mesh.####.obj` | positions, texture coordinates, triangle indices | Optional OBJ sequence in the same space as the USD points. Import one file per frame. |
| `camera.json` | per-frame intrinsics, coordinates, clipping and solver metadata | Pair with the original plate dimensions, square pixels and a matching film fit. |

## Three compositing recipes

1. **Project a repair.** Choose a clean reference pose. Paint a small patch and its coverage on a held plate. Feed that patch to an STMap lookup using `st.R` and `st.G` from each output frame. Gate it by the current and reference masks. Hold out new foreground objects and inspect grazing angles. A second reference can cover a side of the face that turns into view.
2. **Work in UV space.** Sample each source plate with `unwrap.RG` to build a stabilized skin atlas. Use its alpha to ignore hidden areas. Paint or combine good frames there, pad texture seams, then sample the patch with `uv.RG` at plate resolution. Use the patch alpha and the current coverage to merge. Keep ears, eyelids, mouth openings, hair, glasses and occluding hands under separate review.
3. **Test a moving light.** In linear space, normalize a camera-space light vector `L` pointing toward the light. Use `max(0, dot(N, L))` as a diffuse lighting control. Grade or add the contribution through the skin mask. Reapply the plate's blur, grain and lens distortion after compositing. Normals describe shape. Albedo, specular roughness, cast shadows and the original lighting require separate work.

The map rasterizer uses a depth buffer, perspective-correct interpolation, area-weighted vertex normals and a single sample per pixel at the exact frame. Lookup visibility compares the projected point against the visible triangle or a neighboring triangle with a shared vertex and a small depth tolerance. There is no inferred motion blur or temporal hole filling. A skin matte can remove hair or hands that geometry alone would miss. These passes cannot replace a finished silhouette or certify a track.

## Mesh interchange

New solvers can write this versioned JSON directly. `triangles` and optional `uv_triangles` are zero-based. Supply one UV per vertex or a separate set of three UV indices per triangle for seams. Bake the chosen UDIM tile into [0, 1]. If UVs are absent, USD and OBJ approximate the projection at the vertices and the inverse atlas is unavailable. The EXR computes the reference projection at each pixel.

```json
{
  "version": 1, "provider": "example", "width": 640, "height": 480,
  "triangles": [[0, 1, 2]],
  "uv": [[0, 0], [1, 0], [0.5, 1]],
  "metadata": {"fps": 24, "units": "metres"},
  "frames": [{
    "frame": 1001,
    "camera": {"projection":"perspective","fx":600,"fy":600,"cx":320,"cy":240},
    "vertices": [[-0.1,0.1,1],[0.1,0.1,1],[0,-0.1,1]]
  }]
}
```

Use consecutive poses, constant vertex count and a single projection type. OpenCV camera axes are +X right, +Y down and +Z away. For `perspective`, projected coordinates are `(fx X/Z + cx, fy Y/Z + cy)` with positive Z. For `orthographic`, drop the division by Z. The USD geometry is `(X, -Y, -Z - offset)`. One constant offset moves relative-depth geometry in front of the camera. The [USD camera](https://openusd.org/release/api/class_usd_geom_camera.html) uses an equivalent filmback and focal length. Metric input should declare `metadata.units` as `metres`. Other units are arbitrary. A monocular face solve provides a relative projection, with no independent world camera path, calibrated distortion or measured physical scale.

A trusted solver receives `--input PLATE --output NEW_JSON --first N --last N --fps F`. Exit nonzero on missing frames or lost tracks. Respect `ROTOISFUN_ROOT` when reading sequence members. Keep diagnostics on stderr. The Rust reader limits a mesh JSON file to 512 MiB and map output to 16,777,216 pixels per frame. Split larger shots into coherent intervals.
