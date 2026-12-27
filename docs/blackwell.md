# RTX PRO 6000 Blackwell tuning

**Untested on Blackwell and CUDA.** Reviewed in December 2026. Start with one production-scale pilot. These are comparison settings, with no assumed speed, memory fit or production approval. See [Windows installation](depth-windows.md), [depth setup and downloads](depth.md), [roto recipes](blackwell-roto.md) and [the measured Mac comparison](depth-benchmark.md).

> Use rotoisfun over MCP. Identify the GPU, free VRAM and installed model versions. Keep my plate and source RGBA intact. Pick a continuous 64-frame section with parallax, fine edges and a disocclusion. Check its encoding and camera metadata. Compare VDA Small at 322 and 518 using four encoder frames per batch. If calibrated, also compare DA3 Metric at 504 and 1008. Review at delivery size with fixed depth ranges. Show me motion, depth disagreements, VRAM and elapsed time before choosing a configuration for the whole conform. Keep the original alpha and Z. Ask before downloading anything.

## Establish the hardware budget

The [Workstation Edition](https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000/) has 96 GB GDDR7 ECC. The workstation's 256 GB of system RAM helps with decoded images, EXR processing and other sessions. GPU allocations must still fit VRAM. Check the installed board and other GPU clients.

```sh
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch.cuda.get_arch_list(), torch.cuda.is_bf16_supported()); print((torch.ones(32,32,device='cuda') @ torch.ones(32,32,device='cuda')).mean().item())"
```

Use the **same interpreter as the grading worker**. Expect [compute capability 12.0](https://developer.nvidia.com/cuda/gpus) and a result of 32. Use a current [PyTorch CUDA wheel](https://pytorch.org/get-started/locally/) with Blackwell support. [PyTorch introduced Blackwell support with CUDA 12.8 builds](https://pytorch.org/blog/pytorch-2-7/). Check each compiled extension separately. Avoid older pinned demo environments or incompatible xFormers builds. Run the synthetic MCP test with `--hint` before using footage.

## Tune a shot through MCP

Start with `models` and `guide` for depth. Use registered Z when available. Model RGB should have a fixed Rec.709 SDR view. Keep high dynamic range masters separate. The following example assumes a display-ready 30 fps movie and a matching aircraft selection. Use the actual frame rate, color metadata, frame range and mask numbering. Omit the selection and `depth_hint` if no independent matte exists.

```json
{"version":1,"fps":30,"shots":[{"id":"hero","source":"hero.mov","first":0,"last":63,"masks":{"aircraft":{"source":"masks/plane.####.png","first":1001}}}]}
```

Pass this to `depth` for preflight. Then send it to `submit_grade_prep` with `preset:"depth"` and `dry_run:false`. Poll `solve_status` on the same connection. Give every test a fresh output directory.

```json
{"conform":"pilot.json","display_ready":true,"mode":"masks","dry_run":true,
 "depth_device":"cuda","depth_model":"vda-small","depth_size":518,
 "depth_encoder_batch":4,"depth_precision":"fp32","depth_strength":0,
 "depth_hint":"aircraft","depth_hint_radius":6,"output":"pilot-vda518-fp32"}
```

| Goal | Initial comparison | Next experiment |
| --- | --- | --- |
| Stable grading bands or moving edges | `vda-small`, 322 then 518, encoder batch 4, FP32 | Hold size fixed and compare BF16 with FP32. Try 728 then 1008 only if detail still improves. Drop the encoder batch to 2 or 1 first on memory pressure. |
| Calibrated hero frame | `da3-metric`, 504 then 1008, actual `depth_focal_px` | Test 1512 then 2016 only with headroom. Check meters again at every size. Compare raw Z first, then the 0.6 post-filter. |
| Fine foreground shapes with known optics | `metric-anything` and original `depth-pro`, fixed 1536-square pyramid | Compare to DA3 on three difficult frames before committing to a full run. Test temporal variation independently. |
| Compact fallback | `v2-indoor` for interiors or `v2-outdoor` for road scenes at 518 | Compare 770 or 1008 and check scale. Avoid crossing training domains. |
| Soft alpha, wisps or translucent edges | [Run a full-resolution matting pass](blackwell-roto.md) | Compare on moving crops, holdouts, light and dark backgrounds. Use depth disagreements as prompts for a new trimap. |

Omit VDA-only options for every other model. DA3 takes a long-side target, VDA and V2 a short-side target. Read the actual grid from `depth.prediction_size` in the shot QC. Keep the focal length in source-resolution pixels. The worker handles internal resizing. Never rescale each frame by its own depth extrema. A high-resolution EXR can still contain an interpolated prediction. Avoid independent monocular depth tiles, which can invent a different distance scale in each crop.

## Measure before increasing concurrency

1. **Memory.** Run `nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 1` in a second terminal. Record baseline and peak. Sampling can miss transient spikes. VDA can materialize quadratic attention buffers. The 32-frame temporal head still processes the complete window even at encoder batch 1. Reduce size if the head runs out of memory. For CUDA mixed precision inspect very far Z, NaNs, zeros and edge drift. EXR Z remains float32.
2. **Motion.** Check frames around the first VDA transition (zero-based 24–31), the next transition (46–53), tail flush and cuts. Compare identical crops with `grade_preview` on a fixed range. Check near/mid/far masks with a visible grade. Record flicker, edge recall, the original matte and the depth proposal separately. Inspect disocclusions at speed and step through blur. Check against known distances, especially when changing model grid.
3. **Storage.** An 8K UHD frame has 33,177,600 pixels. Two float Z planes require about 253 MiB before compression. Half RGBA adds 253 MiB. Each half mask adds about 63 MiB. At 4K UHD these figures divide by four. Use dry-run `raw_bytes`, fast local scratch and a short masks-only test before a full source render. Use `mode:"source"` and `bits:32` when preserving float samples is essential.
4. **Sessions.** Benchmark one job first. Test two independent shots only if both measured peaks plus other clients and headroom fit. Compare combined frames per second, decode time and EXR throughput. Each worker may load its own weights. Preserve sequence order, model state and cut resets inside a shot. The server queue limits jobs, without reserving VRAM.

### Pilot validation checklist

Keep the output directory and this record for each run. The [Mac results by shot](depth-benchmark.md#results-by-shot) illustrate why the clip matters. Measure the Blackwell results on the workstation.

- [ ] Record the commit, GPU, driver, torch build and checkpoint revision. Confirm the worker uses CUDA.
- [ ] Lock the source frames, lens, image transform, matte and preview range for every comparison.
- [ ] Record the actual network grid from QC, precision, encoder batch, peak VRAM and elapsed time per delivered frame.
- [ ] Compare the same moving edges and window transitions at delivery resolution. Note any scale drift, lost detail or chatter.
- [ ] Reopen the EXRs and verify both float Z planes and the original selection if supplied. In source mode also compare the decoded RGBA against the input. Check the proposal against the original before accepting changes.

## Current model choices

- [Metric Video Depth Anything Small](https://github.com/DepthAnything/Video-Depth-Anything) is the video baseline tested here. Its upstream default is 518. The small weights list Apache 2.0. Base and Large have different terms and are outside this adapter. On the Mac aircraft pilot the 518 run consumed much more memory and the proposal lost 1.2 IoU points compared with 322.
- [DA3 Metric Large](https://huggingface.co/depth-anything/DA3METRIC-LARGE) and [MetricAnything Student DepthMap](https://huggingface.co/yjh001/metricanything_student_depthmap) support calibrated controls. DA3 Nested Giant Large 1.1 uses [different scale handling and noncommercial weights](https://github.com/ByteDance-Seed/Depth-Anything-3#model-zoo). Do not substitute checkpoints.
- [Apple Depth Pro 2](https://arxiv.org/abs/2611.26603) targets full-resolution video. The S/B/L/H+ adapters are available. Trained weights were **not tested**. The [license](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL) excludes product development and commercial exploitation. For separately permitted research, [Apple's advice](https://github.com/apple-aiml-research/ml-depth-pro-2) is to reduce temporal window and overlap first under pressure. Test the default 16/4 against 8/2 and inspect seams.
- [MetaDepth HyDen](https://github.com/facebookresearch/metadepth#license) and [MoGe](https://github.com/microsoft/MoGe#license) are external geometry research options with noncommercial restrictions. They have no native adapter or measurements here. For an approved external estimator supply registered positive **camera-axis Z in meters** as `depth_source`. A normalized grayscale depth preview, ray length or relative disparity needs conversion and calibration first.
