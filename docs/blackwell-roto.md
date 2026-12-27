# High-resolution roto on RTX PRO 6000 Blackwell

Start with **one GPU solve at native resolution** on a difficult continuous interval. The [Workstation Edition](https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000/) has 96 GB of VRAM and [compute capability 12.0](https://developer.nvidia.com/cuda/gpus). Budget the machine’s 256 GB of host RAM separately. These are starting settings reviewed in December 2026. **Blackwell inference and throughput remain untested here.**

## Set up the MCP worker

Rust handles tracking, trimaps, blending, stabilization and QC. The model adapters need separately installed runtimes and checkpoints. Use [trusted executable wrappers](helpers.md#build-an-adapter) with a fixed interpreter per environment. Install [Blackwell-capable PyTorch](https://pytorch.org/blog/pytorch-2-7/) with CUDA 12.8 or newer compatible with each helper and the driver.

- Set `ROTOISFUN_SAM2_DEVICE=cuda` and `ROTOISFUN_VITMATTE_DEVICE=cuda`. Unset ViTMatte’s MPS memory and head chunk overrides.
- RVM defaults to CPU. To test `ROTOISFUN_RVM_DEVICE=cuda`, match the [ONNX Runtime GPU package](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) to CUDA and cuDNN. Check for `CUDAExecutionProvider` in that environment.

After following the [SAM](sam.md), [ViTMatte](vitmatte.md) and [RVM](rvm.md) setup guides, substitute your wrapper paths and shot root.

```sh
rotoisfun --register sam2=/opt/roto/sam2/run \
  --register vitmatte=/opt/roto/vitmatte/run --register rvm=/opt/roto/rvm/run \
  mcp --root /shots
```

## Test moving hair

Check `models`, confirm the [Rec.709 model view](color.md), run `assess`, inspect every `assess_page` and save a [plan](../skills/rotoisfun/references/solve.md). This MCP `solve` example assumes a whole person labeled `hair` against natural surroundings at 3840 × 2160. Replace the revision, target, range and full-resolution box. Use a fresh base name.

```json
{
  "project":"hero.roto", "revision":0, "plan":"plan.json", "target":"person",
  "base":"subject", "first":1001, "last":1016, "output":"review/uhd-v1",
  "dry_run":true,
  "settings":{
    "portrait":true, "adaptive":true, "overlay":true,
    "selector":{"helper":"sam2","options":{"frame":1008,"box":[790,60,2940,2140]}}
  }
}
```

1. Remove `dry_run` for inference. Use `settings.guide_only:true` first to inspect the trimap. UHD defaults extend 96 px inward and 192 outward. Check moving tips and gaps. Adjust `settings.band` in pixels or paint an `unknown` channel. Remove `guide_only` and change output directories for the full test.
2. If ViTMatte runs out of memory, set `settings.refiner` to e.g. `{"helper":"vitmatte","crop":[640,0,2480,2160],"padding":192}`. Keep the entire moving boundary in the padded crop. Outside it the refiner has no vote. Narrowing the trimap alone leaves the input dimensions unchanged.
3. Keep RVM full-frame for cached `solve.reblend`. Try the default ratio (0.125 at UHD) against `"detail":{"helper":"rvm","options":{"downsample_ratio":0.2,"warmup":3}}` inside `settings`. Run each ratio separately. Preview curls over black and white. Compare motion with [review_gif](review-gif.md), [motion-aware QC](temporal.md) and `evidence`. Reject smoother results that close gaps.
4. For longer runs use `submit_solve` and poll `solve_status` on the same server. Record peak VRAM, host RAM, scratch space and elapsed time per frame. Test a second independent shot only with headroom. The server’s four background slots share the GPU. Keep recurrent state continuous within each shot.

## From UHD to 8K

An 8K UHD frame has four times as many pixels as 4K UHD. A single 7680 × 4320 float alpha plane takes about 127 MiB in host memory. Measure the selector, refiner, recurrent pass and export separately. Keep the delivery aperture and frame numbering identical on every pass.

- For the same framing at double resolution, double box coordinates and the pixel width of a manually drawn review band. Refine the band from measured blur and strand length at 100% zoom. Inspect both sides of any crop seam and use full-image context for the first pass.
- RVM defaults to 480 divided by the long side, or 0.0625 at 7680 px. Compare against 0.10 before trying a full 0.125. Test the same motion and warm-up. A larger recurrent map cannot repair a missing selector or a cut inside the track.
- On a rigid car, start with planar tracks and separate shapes for independently moving parts. Test the motion-blurred coverage against the plate before trying a neural refiner. On sky replacements inspect foliage gaps, horizon spill and thin wires against a contrasting background. On screen keys prioritize the key and spill pass. Distance masks help isolate objects but cannot reconstruct those edges.

## Other routes and evidence

The [70-frame HD study](refinement-test.md) exercised [SAM 2.1 Tiny](https://github.com/facebookresearch/sam2#license) and [ViTMatte Small](https://huggingface.co/hustvl/vitmatte-small-composition-1k) (Apache 2.0) with [RVM](https://github.com/PeterL1n/RobustVideoMatting) (GPL-3.0 code) on CPU and Apple silicon. Review checkpoint terms separately. The alternatives below have no trained-model validation here.

| Need | Route |
| --- | --- |
| Text selection | Register [SAM 3](sam.md#sam-3) with gated `sam3.pt` under [Meta’s terms](https://github.com/facebookresearch/sam3/blob/main/LICENSE). [SAM 3.1 Object Multiplex](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md) needs a separate predictor and checkpoint. |
| Large trimap | Compare [MEMatte](mematte.md) via `settings.refiner={"helper":"mematte"}`. Its patch decoder retains a full-frame backbone. Check weight permissions separately from MIT code. |
| Confirmed green or blue | Compare built-in `chroma` with [CorridorKey 2](corridorkey.md) via `settings.selector={"helper":"corridorkey2","options":{}}` without portrait mode. Leave `linear` off on the model view. Start with [automatic windows](https://github.com/nikopueringer/CorridorKey2.0#hann-windows) and try `low_vram:true` under pressure. Review [seat, integration and service restrictions](https://github.com/nikopueringer/CorridorKey2.0/blob/master/LICENSE). |
| External video matting | [MatAnyone-E](https://github.com/Shuyun-Wang/MatAnyone-E) released inference code and weights in December 2026. Seed it with a first-frame mask and [import](helpers.md#import-a-mask-sequence) its `--save_image` alpha sequence. It and [MatAnyone 2](https://github.com/pq-yang/MatAnyone2/blob/main/LICENSE.txt) use [NTU S-Lab noncommercial terms](https://github.com/Shuyun-Wang/MatAnyone-E/blob/main/LICENSE). [SAM2Matting](https://github.com/FudanCVL/SAM2Matting) is also external and research-only under its published terms. |
