# Track a face with MediaPipe

Use the [local face solver](../helpers/face_mesh.py) for a single visible face, a fast lighting proxy or a UV patch that follows an expression. The Rust [surface exporter](surface.md) bakes normals, UVs and reprojection passes from the solved geometry. Test the actual cleanup over several frames before relying on the mesh.

## Install the optional solver

Use a separate Python environment. The 70-frame daylight portrait was tested on Apple silicon with Python 3.11 and MediaPipe 1.5.0. Movie decoding needs FFmpeg and ffprobe on PATH. The solver reads local assets only. [Google's SDK notes](https://pypi.org/project/mediapipe/) describe on-device input processing and separate usage and performance metrics. Review the SDK and model terms before using it with production media.

When approved, download Google's [Face Landmarker task model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) and the [canonical face OBJ from MediaPipe](https://github.com/google-ai-edge/mediapipe/blob/e41c6b6251f5a469f031e876ccd7d287568b0e2b/mediapipe/modules/face_geometry/data/canonical_face_model.obj). Keep both outside the writable shot tree. The OBJ supplies static topology and texture coordinates. Review the [upstream license](https://github.com/google-ai-edge/mediapipe/blob/e41c6b6251f5a469f031e876ccd7d287568b0e2b/LICENSE) and preserve applicable notices when sharing derived assets.

From the checkout, choose a new directory for the environment and downloads.

```sh
solver="$HOME/.local/share/rotoisfun/face"
mkdir -p "$solver"
python3.11 -m venv "$solver/venv"
"$solver/venv/bin/python" -m pip install mediapipe numpy opencv-contrib-python
curl -fL -o "$solver/face_landmarker.task" \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
curl -fL -o "$solver/canonical_face_model.obj" \
  https://raw.githubusercontent.com/google-ai-edge/mediapipe/e41c6b6251f5a469f031e876ccd7d287568b0e2b/mediapipe/modules/face_geometry/data/canonical_face_model.obj
```

## Register for MCP or the CLI

Create a trusted executable wrapper for this installation. Run these commands from the same checkout and shell. The wrapper fixes the Python executable, solver and model paths. Keep the checkout in place.

```sh
cat > "$solver/run" <<EOF
#!/bin/sh
exec "$solver/venv/bin/python" "$PWD/helpers/face_mesh.py" \\
  --canonical "$solver/canonical_face_model.obj" --model "$solver/face_landmarker.task" "\$@"
EOF
chmod +x "$solver/run"
rotoisfun --surface-solver "mediapipe=$solver/run" mcp --root /absolute/path/to/shots
```

Call `models` to check `surface_solvers`. Call `surface` with a fresh destination and a linked project.

```json
{"project":"shot.roto","solver":"mediapipe","output":"face-v1","atlas":1024,"obj":true}
```

Equivalent CLI call and a second export from the saved solve follow. The second call reuses the tracked geometry without running the network again.

```sh
rotoisfun --surface-solver "mediapipe=$solver/run" surface shot.roto \
  --solver mediapipe --output face-v1 --atlas 1024 --obj
rotoisfun surface shot.roto --mesh face-v1/mesh.json --output face-v2 --atlas 2048
```

Alternatively run the wrapper directly to create just the sidecar.

```sh
"$solver/run" --input plate.mp4 --first 1001 --last 1070 --fps 25 --output face.json
```

Movie frame zero is numbered `--first`. Without `--last` the solver reads through the end of the movie. For numbered plates use `--input 'plate.####.png'` or `--input 'plate.%04d.png'` and supply the inclusive first and last numbers. Use a display-ready RGB plate with the same crop and dimensions as the project. OpenCV reads stills and sequences as 8-bit RGB. Set `--fps` for image sequences or the solver assumes 24.

## Read the result

- **Depth and camera.** [Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) predicts 478 points. The first 468 match the [canonical face geometry](https://github.com/google-ai-edge/mediapipe/wiki/MediaPipe-Face-Mesh#face-geometry-module). The ten iris points have no triangles in that OBJ. The sidecar uses 898 triangles with independent vertex and UV indices. The orthographic proxy has plate-pixel X and Y, relative depth and a fixed projection. It provides no calibrated focal length, world camera track, metric scale, ears or back of head.
- **Orientation.** The helper detects on a square image to keep relative depth on the same scale as screen X. It maps the solve back into original plate coordinates. For a strongly tilted face try `--roll -45` to rotate the input clockwise, as used on the daylight portrait. Check that the rotation leaves the entire face in view. This adjustment does not rotate the delivered plate.
- **Motion.** The solver runs in VIDEO mode with monotonically increasing timestamps. Two-sided Lucas–Kanade flow checks small corrections against actual texture. It rejects large displacements, failed round trips and disagreeing neighbors. Only small reversing depth changes at accepted tracks qualify for additional smoothing. The first and last detections remain untouched. Compare with `--raw` to bypass this extra refinement. Split shots at cuts and track losses. A missing face or large discontinuity stops publication of the sidecar.
- **Review.** Check the eyelids, lips and far cheek while the subject blinks or turns. A face detector can change subjects in a crowd. Use a suitable visible-skin matte with `--channel skin` if the project contains one. Hold out occluding hands, hair and glasses. Inspect the normals under grazing light and view the projected patch against the original plate at full resolution. The proxy interpolates between sparse landmarks. Keep high-frequency skin detail in the plate.
