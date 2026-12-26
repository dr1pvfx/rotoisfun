# Estimate edge alpha with ViTMatte

A tracked selection can identify the subject but miss a half-transparent curl. [ViTMatte](https://github.com/hustvl/ViTMatte) takes the RGB image together with a trimap. The [local adapter](../helpers/vitmatte.py) estimates continuous coverage in the gray band. Black stays exactly transparent and white stays exactly opaque.

## Configure a local model

Create a separate environment with PyTorch and a matching torchvision build for your device. Check the [PyTorch installer](https://pytorch.org/get-started/locally/) and [Transformers ViTMatte documentation](https://huggingface.co/docs/transformers/model_doc/vitmatte). For example, from a checkout on a CPU machine with Python 3.11 and FFmpeg on PATH, choose an unused directory.

```sh
solver="$HOME/.local/share/rotoisfun/vitmatte"
python3.11 -m venv "$solver/venv"
"$solver/venv/bin/python" -m pip install torch torchvision transformers safetensors numpy pillow opencv-python
```

Review the model terms. For [HUST's Composition-1k small model](https://huggingface.co/hustvl/vitmatte-small-composition-1k/tree/main), save the matching [model weights](https://huggingface.co/hustvl/vitmatte-small-composition-1k/resolve/main/model.safetensors), [config](https://huggingface.co/hustvl/vitmatte-small-composition-1k/resolve/main/config.json) and [processor settings](https://huggingface.co/hustvl/vitmatte-small-composition-1k/resolve/main/preprocessor_config.json) in `$solver/model/`. Keep model files, wrappers and the checkout outside the writable shot tree.

The model location is fixed at startup. The adapter only reads a local directory, requires safetensors, and disables Hugging Face Hub network access. Set `ROTOISFUN_VITMATTE_DEVICE` to `cpu`, `cuda` or `mps`. The default chooses CUDA when available, otherwise CPU. Test the chosen device on a short shot first. The solver works at full plate resolution and can require substantial memory on large images.

Create a trusted executable in the same shell. Keep the helper and its sibling modules together in the checkout.

```sh
cat > "$solver/run" <<EOF
#!/bin/sh
export ROTOISFUN_VITMATTE_MODEL="$solver/model"
exec "$solver/venv/bin/python" "$PWD/helpers/vitmatte.py"
EOF
chmod +x "$solver/run"
rotoisfun --register "vitmatte=$solver/run" models
```

## From a tracked selection to a soft matte

Work on a copy of a project containing a linked plate and a named channel `selector` from animated shapes, SAM or a mask import. The example assumes revision 1 and frames 1001 through 1070. Substitute the current revision, inclusive frame range and channel returned by `inspect`. Use a fresh output directory for each pass.

```sh
rotoisfun fuse shot.roto --base selector --trimap-only --erode 8 --dilate 16 --output guide
rotoisfun apply shot.roto --revision 1 --json '[
  {"op":"raster","raster":{"id":"guide","channel":"trimap","first":1001,"last":1070,
   "enabled":false,"source":"guide/trimap.####.png","component":"luma"}}
]'
rotoisfun --register "vitmatte=$solver/run" assist shot.roto --revision 2 \
  --helper vitmatte --id edge --channel detail --options '{"trimap":"guide"}'
rotoisfun fuse shot.roto --base selector --detail detail --erode 8 --dilate 16 --output soft
rotoisfun qc soft/fused.roto --motion-aware
```

For MCP, start the server with `rotoisfun --register "vitmatte=$solver/run" mcp --root /absolute/path/to/shots`. Use `fuse` with `trimap_only:true` and the same raster edit through `apply`. The `assist` arguments follow.

```json
{"project":"shot.roto","revision":2,"helper":"vitmatte","id":"edge","channel":"detail","options":{"trimap":"guide"}}
```

- **Guide.** The option `trimap` identifies an existing raster by ID. Leave that raster disabled so its labels do not affect the master alpha. Use a full-range, source-sized PNG8 grayscale sequence with values 0, 128 and 255, numbered like the project. Widen the band if the selector clips flyaways or fills a gap. Inspect the first and last frames and verify that artist constraints do not lock the wrong material.
- **Inference.** The helper reads the original plate as 8-bit RGB. Use a display-ready plate. Movies start at decoded frame zero. The [image processor](https://github.com/huggingface/transformers/blob/main/src/transformers/models/vitmatte/image_processing_vitmatte.py) pads right and bottom to multiples of 32. The adapter removes padding and preserves partial alpha in linear PNG16. Fully labeled frames skip model execution. An incomplete sequence, unexpected label, failed prediction or mismatched size fails the pass before any raster is attached.
- **Delivery.** The combined working alpha also contains the selector and can look too dense. Inspect the `detail` channel separately and review [the fused output](fusion.md) over multiple backgrounds. ViTMatte operates per frame. Check for flicker during motion, especially around thin strands and changing occlusions. Keep the original media and the project's `.rotoisfun/` folder.

## Verification

Run `python3 -B -m unittest discover -s tests -p test_vitmatte.py` with NumPy, OpenCV and Pillow. The tests use a stand-in predictor to check mask precision, frame numbering, model padding, path restrictions and failure cleanup. A separate local integration run exercised both movie and sequence input with Transformers 5.27.1, PyTorch 2.12.1 and a small randomly initialized ViTMatte network. These checks cover the interface. Evaluate the selected trained checkpoint on representative footage before production.

We also ran the [pretrained Composition-1k small checkpoint](https://huggingface.co/hustvl/vitmatte-small-composition-1k/tree/6a58ad7646403c1df626fbd746900aec7361ea1d) on frames 1052–1054 of the [daylight portrait](fusion.md). All 3,831,960 known trimap samples remained exact. The three output mattes matched the native PNG16 renders pixel for pixel. On Apple silicon a two-thread CPU run took about 90 seconds including startup and peaked at 6.28 GB of resident memory. This checks a short, full-resolution interval. It does not show stability over an entire shot.
