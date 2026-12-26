# Fit a face with Google GNM Head

Use [Google GNM Prediction](https://github.com/google/GNM/blob/69a73d4e70c0daacdb2af9e71cc8e52260868781/gnm/prediction/README.md) to solve a single face from a monocular shot. The optional [solver](../helpers/gnm_head.py) produces animated skin geometry with consistent vertex IDs, texture coordinates and an estimated pinhole camera. The [native surface exporter](surface.md) converts this solve into projection geometry, normal maps and cleanup passes. For a lighter orthographic proxy see [MediaPipe](face-mesh.md).

## Set up the local solver

Use a separate Python 3.12 or 3.13 environment. The solver uses the upstream `predict` extra with LiteRT for landmark inference and JAX for fitting. Install FFmpeg and ffprobe for movies. Keep both the solver and all local weights outside the writable shot tree.

The commands below assume a new installation, a POSIX shell and a checkout of rotoisfun as the current directory. Review the [upstream license](https://github.com/google/GNM/blob/69a73d4e70c0daacdb2af9e71cc8e52260868781/LICENSE), the [shape model](https://huggingface.co/google/gnm-v4) and [landmark model](https://huggingface.co/google/glr-v4) before downloading. The small configuration needs about 87 MB of model files in addition to the Python environment.

```sh
solver="$HOME/.local/share/rotoisfun/gnm"
mkdir -p "$solver/models/head" "$solver/models/glr"
python3.13 -m venv "$solver/venv"
"$solver/venv/bin/python" -m pip install \
  "google-gnm[predict] @ git+https://github.com/google/GNM.git@69a73d4e70c0daacdb2af9e71cc8e52260868781"

head=https://huggingface.co/google/gnm-v4/resolve/8d61589a34a9d2edbaf29a36bf280421f3aab632/v4_0
glr=https://huggingface.co/google/glr-v4/resolve/e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a/v4_0/tflite/glr_head_small
curl -fL "$head/gnm_head.npz" -o "$solver/models/head/gnm_head.npz"
curl -fL "$glr/metadata.json" -o "$solver/models/glr/metadata.json"
curl -fL "$glr/model.tflite" -o "$solver/models/glr/model.tflite"
```

The solver reads these local files. It never fetches missing checkpoints. A custom installation can supply `--models DIRECTORY` or set `ROTOISFUN_GNM_MODELS` to the directory containing `head/` and `glr/`.

## Run from MCP or CLI

Create a trusted wrapper in the same shell. Keep the checkout and Python environment at those paths. This example uses a shortened 120-step schedule to review framing. Omit `--steps 120` to run the default 2,000 optimization steps per stage and per temporal chunk. Compare before deciding which solve to use.

```sh
cat > "$solver/run" <<EOF
#!/bin/sh
exec "$solver/venv/bin/python" "$PWD/helpers/gnm_head.py" \\
  --models "$solver/models" --steps 120 "\$@"
EOF
chmod +x "$solver/run"
rotoisfun --surface-solver "gnm=$solver/run" mcp --root /absolute/path/to/shots
```

Call `models` and check `surface_solvers`. Try `surface` on a short interval first. Supply a visible-skin channel if available. Omit `channel` to see the full fitted surface.

```json
{"project":"shot.roto","solver":"gnm","first":1001,"last":1007,"output":"head-v1","channel":"skin","atlas":1024,"obj":true}
```

The equivalent CLI call and a second export using the saved geometry follow. Use new output paths for each pass.

```sh
rotoisfun --surface-solver "gnm=$solver/run" surface shot.roto \
  --solver gnm --first 1001 --last 1007 --output head-v1 --channel skin --atlas 1024 --obj
rotoisfun surface shot.roto --mesh head-v1/mesh.json \
  --first 1001 --last 1007 --output head-v2 --channel skin --atlas 2048
```

The wrapper also works standalone.

```sh
"$solver/run" --input plate.mp4 --first 1001 --last 1007 --fps 25 --output head.json
```

Number the first decoded movie frame with `--first`. Without `--last`, the solver reads the whole movie. For sequences use `--input 'plate.####.png'` or `--input 'plate.%04d.png'` and supply the inclusive first and last frame numbers. Use display-ready RGB with the same crop and resolution as the final plate. Standalone `--fps` records timing metadata and defaults to 25. The fit works on decoded frames in order.

Allow time for JAX compilation. The solver loads all requested frames before tracking. Start with a short clip on a laptop. The native exporter accepts sidecars up to 512 MiB. Split long sequences at cuts and avoid running several large JAX jobs at once.

## What the solve contains

- **Fit.** The default uses GLR `edge_xxs` landmarks and their predicted uncertainties, a neutral GNM v4 Head and a perspective-n-point initialization. The [video fitter](https://github.com/google/GNM/blob/69a73d4e70c0daacdb2af9e71cc8e52260868781/gnm/prediction/fitter/scenarios/presets.py) calibrates shared head shape and lens parameters, then optimizes pose and expression with temporal losses. A missing track, invalid camera or nonpositive solved depth stops publication.
- **Optional models.** For Google's larger landmark model, supply the matching [large GLR files](https://huggingface.co/google/glr-v4/tree/main/v4_0/tflite/glr_head_large) in a separate `glr/` directory. For the regressor initialization in [Google's example](https://github.com/google/GNM/blob/69a73d4e70c0daacdb2af9e71cc8e52260868781/gnm/prediction/examples/fit_gnm_to_video.py), add the [GMR checkpoint and metadata](https://huggingface.co/google/gmr-v4/tree/main/v4_0/tflite/gmr_head) under `gmr/` and pass `--with-gmr` in the wrapper. These options require about 1.6 GB and 1.9 GB respectively. Neither is required for the small configuration.
- **Camera.** Positions are in [OpenCV camera space](https://github.com/google/GNM/blob/69a73d4e70c0daacdb2af9e71cc8e52260868781/gnm/prediction/fitter/camera.py), in nominal model metres with positive Z away from the viewer. Focal lengths and the principal point are in plate pixels. A monocular fit cannot determine physical subject scale or independent world camera motion. Preserve the exported projection and plate dimensions. Undistort first if lens distortion matters.
- **Skin.** Only [UDIM 1001](https://github.com/google/GNM/blob/69a73d4e70c0daacdb2af9e71cc8e52260868781/gnm/shape/README_HEAD.md#uv-mapping) is exported. Its 12,466 vertices and 24,820 triangles cover face, scalp and neck. Independent UV indices preserve texture seams. The remaining tiles contain eye and mouth interiors and are excluded. Use a visible-skin matte to block hair, glasses, hands and clothing. Keep actual skin texture and hair detail in the plate. Google's [Body preview](https://github.com/google/GNM/blob/69a73d4e70c0daacdb2af9e71cc8e52260868781/gnm/shape/README_BODY.md) is a separate shape model. This adapter solves the head only.
- **Review.** Inspect `metadata.median_reprojection_px` in the saved mesh. Each value compares projected model landmarks with valid GLR detections on one frame. Set `--max-error PIXELS` on the wrapper to reject an entire solve when that median exceeds a shot-specific limit. A low residual measures agreement with the detector. It can miss tracking the wrong person, slipping eyelids or an occluded cheek. Check the moving silhouette, lip corners, brows and far cheek against the source before applying a UV cleanup or relight. Review applicable licenses and notices when redistributing derived assets.

## Daylight portrait check

A local Apple silicon run on the 70-frame [daylight portrait by Ivan S](https://www.pexels.com/video/a-woman-with-curly-hair-looking-at-the-camera-8488865/) used the small landmark model, neutral initialization and 120 optimization steps per stage or chunk. The helper exported 70 consecutive poses at 1920 × 1080 with positive camera depth and one shared perspective lens. The per-frame median error against the predicted landmarks ranged from 1.11 to 1.75 plate pixels. The largest median occurred on 1065. No ground-truth camera or scanned geometry was available. The larger GLR and GMR options were not exercised in this check.

## Portrait trial

The [daylight shot by Ivan S](https://www.pexels.com/video/a-woman-with-curly-hair-looking-at-the-camera-8488865/) ran through the small GLR model, PnP and 120-step temporal fit on all 70 frames at 1920 × 1080. The model's per-frame median error against its landmark detections ranged from 1.11 to 1.75 px, with a median of 1.42 px. A CPU solve took about 259 seconds under concurrent load on an Apple M3. The [OpenUSD check](../examples/check_surface.py) read the exported stage and reprojected 872,620 vertex positions. The maximum difference from the solver's projection was below 0.00002 px. That last value measures precision of interchange only.

With NumPy, usd-core and OpenEXR installed, run the following command against the solver output folder. For a saved external solve also supply `--mesh /path/to/mesh.json`.

```sh
python3 examples/check_surface.py head-v1 --maps
```
