# Refine a trimap with MEMatte

[MEMatte](https://github.com/linyiheng123/MEMatte) estimates fractional alpha around fine edges. Its [adaptive token routing](https://arxiv.org/abs/2412.10702) can reduce attention memory on large plates. The [adapter](../helpers/mematte.py) uses the upstream overlapping patch decoder. The backbone still sees the entire picture. Use a tracked selection first and check motion after inference. Each frame is refined independently.

## Set up the optional model

1. Keep a trusted [upstream checkout](https://github.com/linyiheng123/MEMatte/tree/3c887e2a517b38f936b97f27d933c5897c6d47a1) and the checkpoint outside the writable shot tree. The upstream Python configuration runs locally when loaded. The project lists an [MIT code license](https://github.com/linyiheng123/MEMatte#license). Review the separate checkpoint and training data terms for the intended use before downloading, especially for commercial work.
2. Follow the [MEMatte dependency instructions](https://github.com/linyiheng123/MEMatte#quick-installation) and [Detectron2 build guide](https://detectron2.readthedocs.io/en/latest/tutorials/install.html) in an isolated Python environment. Install matching PyTorch and torchvision builds, NumPy, OpenCV, Pillow and the model dependencies including timm, fairscale and easydict. Use FFmpeg and ffprobe for movies. The original requirements include older pins that may need adjustment for newer Python and PyTorch releases.
3. Choose matching weights from the authors’ [results table](https://github.com/linyiheng123/MEMatte#results). Use variant `S` for [ViT-S Composition-1k](https://drive.google.com/file/d/122p3sdhJVb7vg4IXELeC9C3HEG9Mlh5z/view) or [ViT-S mixed training](https://drive.google.com/file/d/1R5NbgIpOudKjvLz1V9M9SxXr1ovAmu3u/view), and `B` for [ViT-B Composition-1k](https://drive.google.com/file/d/1NOV64zMSFtoKPASqvEvxQKI_PRY9m5IA/view). The adapter reads a local tensor state dictionary, directly or under `model`, via `torch.load(weights_only=True)`. Flat `.safetensors` files require the safetensors package. It removes the training-only teacher weights and requires a complete match for the inference network. If loading fails, check model variant and checkpoint format. There is no unrestricted pickle fallback.

From the rotoisfun checkout with the chosen Python environment active, adapt these paths to your local files.

```sh
export ROTOISFUN_MEMATTE_HOME="$HOME/models/MEMatte"
export ROTOISFUN_MEMATTE_MODEL="$HOME/models/MEMatte_ViTS_DIM.pth"
export ROTOISFUN_MEMATTE_VARIANT=S
export ROTOISFUN_MEMATTE_DEVICE=cpu
export ROTOISFUN_MEMATTE_MAX_TOKENS=18000
rotoisfun --register "mematte=$PWD/helpers/mematte.py" models
```

The device defaults to CUDA when available, otherwise CPU. The default variant is S. Lower the 18,000 token budget if global attention exceeds memory, then check fine features again. The helper loads the model once per invocation, on the first frame with unknown pixels. Model discovery only confirms registration.

## Run an integrated refinement pass

With a linked plate and a tracked channel named `selector`, save this recipe as `edge.json`. The [refinement pipeline](refinement.md) creates and connects the trimap for the model. Omit the `stabilize` block for a spatial-only comparison.

```json
{
  "passes": [{"mode":"model", "inference":{"helper":"mematte"}}],
  "stabilize": {}
}
```

```sh
rotoisfun --register "mematte=$PWD/helpers/mematte.py" refine shot.roto \
  --base selector --recipe edge.json --output review-v1
```

MCP takes this same JSON object as the `recipe` argument to `refine`. Inspect the saved trimap at the finest detail. If a strand lies outside its unknown region, expand or paint the region before judging the model.

## Reuse a separate ViTMatte guide

Follow the [trimap setup](vitmatte.md#from-a-tracked-selection-to-a-soft-matte) through the disabled raster named `guide`. Supply full-sized display-ready RGB media and PNG8 grayscale trimaps numbered for the entire project. Trimap labels 0 and 255 force clear and solid coverage. The network supplies the pixels labeled 128. Use the actual project revision and unused IDs.

```sh
rotoisfun --register "mematte=$PWD/helpers/mematte.py" assist shot.roto \
  --revision 2 --helper mematte --id edge --channel detail --options '{"trimap":"guide"}'
rotoisfun fuse shot.roto --base selector --detail detail --erode 8 --dilate 16 --output soft
rotoisfun qc soft/fused.roto --motion-aware
```

For MCP, provide the same Python environment, model variables and registration to the server at startup. The `assist` arguments are `{"project":"shot.roto","revision":2,"helper":"mematte","id":"edge","channel":"detail","options":{"trimap":"guide"}}`. Only the trimap raster ID is a helper option. Inspect `detail` separately and check the fused review project on both light and dark backgrounds. The helper emits grayscale PNG16. Keep the project's generated media directory with the shot.

## Verification

Run `python3 -B -m unittest discover -s tests -p 'test_*matte.py'` with NumPy, OpenCV and Pillow. Offline model doubles exercise strict loading, prompt constraints, path checks, precision and rollback. A separate local CPU check ran the upstream ViT-S architecture at revision `3c887e2` with Detectron2 `8b61e10`, PyTorch 2.12.1 and a randomly initialized checkpoint. Both 527 × 69 inputs crossed a decoder tile boundary and returned the expected size, fractional alpha and exact known labels. This verifies the [inference interface](https://github.com/linyiheng123/MEMatte/blob/main/inference.py). Trained checkpoint quality and GPU behavior remain unverified.
