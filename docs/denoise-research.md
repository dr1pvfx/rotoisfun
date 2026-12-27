# Choosing a technical denoiser for VFX plates

**Keep a well-profiled Neat Video render as the control.** For added Filmbox grain, ask for a matched grain-off render first. For baked grain or camera noise, [compare the temporal and neural methods](denoise.md) against Neat at equal remaining noise. None of the published tests below establishes a winner on signed camera-linear, ACEScg or graded Filmbox plates. This is a research comparison and a proposed acceptance test. No Neat, Filmbox or RTX 6000 benchmark is claimed.

## CPU pilot on synthetic HALF sequences

Two 12-frame 256×160 clips move a slanted, textured card by 2.375 pixels per frame. The linear case uses a signal-dependent variance plus a read-noise floor. The graded case uses spatially correlated colored noise. Both include negative samples and highlights above one. The graded recipe is synthetic and has no Filmbox calibration. The clean HALF reference was available only to the scorer. The trials used the same generated material during filter development, so these numbers are regression checks. Independent footage is needed for model selection.

Each run used a fixed 48×48 flat patch at (8,8), strength 0.75 and radius 2 for temporal and neural. The neural fit ran 300 steps on an Apple silicon CPU in PyTorch 2.12.1. RMSE is in source sample units over RGB. “Trail” is the 5-pixel strip just revealed behind the card. “Contrast” is the regression slope on the centered reference texture, where 1 is unchanged. Read each domain separately.

| Clip | Method | Flat RMSE | Edge RMSE | Trail RMSE | Overall RMSE | Contrast |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Linear | Noisy | 0.009740 | 0.012381 | 0.009752 | 0.012332 | 0.9987 |
| Linear | Spatial | 0.006956 | 0.012184 | 0.006624 | 0.011143 | 0.9987 |
| Linear | Temporal | 0.004022 | 0.012184 | 0.006624 | 0.010337 | 0.9987 |
| Linear | Neural | 0.003591 | 0.012184 | 0.006624 | 0.010254 | 0.9987 |
| Graded | Noisy | 0.017653 | 0.021197 | 0.017445 | 0.019939 | 1.0012 |
| Graded | Spatial | 0.014463 | 0.019548 | 0.014276 | 0.017913 | 0.9794 |
| Graded | Temporal | 0.011279 | 0.019548 | 0.014193 | 0.016644 | 0.9779 |
| Graded | Neural | 0.010171 | 0.019548 | 0.014162 | 0.016230 | 0.9711 |

**Decision.** The neural fit reduced flat-region error by about 11% relative to temporal on linear and 10% on graded. Across the whole image the improvement was about 0.8% and 2.5%. It reduced graded detail contrast further. Keep temporal as the first baked-plate test. The identical edge scores reflect a common protected spatial filter at the hard contour. In the linear texture region almost all noise also survived. This conservative trade is visible in the amplified residual. No filter here proves superior to Neat.

**Profile sensitivity.** I also tested automatic profiling on the same sequences. Temporal flat RMSE rose from 0.004022 to 0.004151 on linear and from 0.011279 to 0.012253 on graded. Graded detail contrast rose from 0.9779 to 0.9849. Review both texture and noise. A single flat sample can misrepresent very different light levels.

All six filtered runs passed exact numerical reconstruction and FLOAT EXR readback. A separate three-frame 1920×1080 HALF test with a short CPU neural fit also recovered all source RGB after regrain. The paired test recovered all 12 graded clean frames and regrained originals exactly. The separate disk round-trip test in [test_plate_prep.py](../tests/test_plate_prep.py) exercised all 63,488 finite HALF encodings against a different clean signal. Every decoded RGB value matched numerically, treating positive and negative zero as equal. Those are precision checks. They say nothing about whether an artist would approve filtering over hair, defocus or rolling shutter.

### Can a frozen custom checkpoint beat the temporal filter?

A separate [supervised trial](denoise.md#train-or-reuse-an-fp32-checkpoint) trained a 10,932-parameter FP32 mixer for each sequence on noisy and reference frames 1001–1008 for 300 steps. Each checkpoint was reloaded and evaluated on 1009–1012 with no temporal access to the training frames. The temporal baseline used exactly that same four-frame window. Both used radius 2, the same flat patch and strength 0.75.

| Sequence | Noisy RGB RMSE | Temporal | Frozen mixer | Reduction vs temporal |
| --- | ---: | ---: | ---: | ---: |
| Linear | 0.012342 | 0.010443 | 0.010338 | 1.0% |
| Graded | 0.019964 | 0.016988 | 0.016465 | 3.1% |

Both held-out ranges had exact add-back. The CLI reproduced the loaded worker's clean pixels. Frames from the same scene are a limited test of reuse. Validate on a different shot and compare with Neat at matched noise before using a checkpoint in production. For real matched grain-on and grain-off renders use the grain-off image directly whenever it is available.

### Checking the clean plate before add-back

[Range tests](../tests/test_plate_range.py) exercise linear and graded modes, HALF and FLOAT, across paired, spatial, temporal and neural runs. They read the actual clean EXRs independently. The source has signed patches from −8 through 1000 and a woven signal around 2.0. All 16 combinations retained negative values and superwhite detail. The three filters reduced variance on the −0.125 and 1.01 plateaus. This catches a bad clamp even if the residual could undo it. Only the motion estimator sees an 8-bit guide. The signed curve compresses the tails and can lose motion contrast at extreme exposures. Inspect bright moving edges and dark texture in the full float files.

### Reproduce and score Neat

Follow the [developer instructions](../skills/rotoisfun-dev/SKILL.md#test-technical-denoise) to generate fixtures, measurements and a self-contained HTML comparison. The preview is 8-bit for viewing only. Use the actual EXRs for grading. Render each `src.####.exr` with the profiled control at the original encoding and resolution. Disable enhancement, sharpening and automatic framing. Keep frame numbers 1001–1012. Run this for each domain with the corresponding output pattern.

```sh
python3 -B skills/rotoisfun-dev/scripts/denoise_benchmark.py \
  --score delivery/pilot/linear --clean 'external/neat-linear.####.exr'
```

## When the grade is available

[Filmbox](https://videovillage.com/learn/filmbox/full-guide/negative/grain.html) varies grain with negative density and has a per-clip time offset. Render the same frames twice, switching only grain. Lock time offset, frame origin, raster, scale, grade, dust, halation and gate weave. Use the grain-on render as source and the grain-off render as `--clean-source` for `--method paired --strength 1`. Check registration by subtraction. A matched pair isolates the **effect of that switch** in delivery space. The grain-off picture can still contain camera noise. [Halation & Grain Only](https://videovillage.com/learn/filmbox/full-guide/plugin-modes) also exposes other effects, so bypassing that whole node can change edges.

For an untouched area, adding the signed difference back in the same encoding and frame restores the original appearance. Across a paint-out, replacement or exposure change, the old residual can carry the removed object or the wrong grain amplitude. Prefer running the approved grain stage once on the new image in its original place in the grade. Otherwise use a `regrain --mask` with white over unchanged areas and black over replacements. Match fresh moving grain separately over the replacements in comp. A perfect add-back can also be obtained from a badly blurred plate. It tests the arithmetic only.

## Why train on the shot?

The experimental convolutional network learns how much to mix the original, spatially filtered and motion-aligned samples. Restricting its choices limits inventions. A wrong correspondence can still produce a convincing double edge. The approach draws on three lines of research.

- [Noise2Noise](https://proceedings.mlr.press/v80/lehtinen18a.html) explains why squared-error fitting to noisy targets can work when their conditional mean agrees with the clean target. [Frame-to-frame training](https://openaccess.thecvf.com/content_CVPR_2019/papers/Ehret_Model-Blind_Video_Denoising_via_Frame-To-Frame_Training_CVPR_2019_paper.pdf) and [multi-frame training](https://centreborelli.github.io/mf2f/) use neighboring observations. Hold the target neighbor out of the input mix for that example. Occlusions, interpolation, lighting changes, frozen grain and fixed-pattern noise can all bias this estimate. A low fitting loss cannot certify a shot.
- [Kernel prediction networks](https://research.google/pubs/burst-denoising-with-kernel-prediction-networks/) learn local filters for bursts. [Jin et al., CVPR 2025](https://arxiv.org/abs/2504.03136) predict controls for temporal Wiener and spatial bilateral filtering, including tests on compressed film grain. Their [project](https://srameo.github.io/projects/levd/) reports source unavailable. These are design precedents. The app does not reproduce those networks or inherit their scores.
- [UDVD](https://github.com/sreyas-mohan/udvd) demonstrates training even on a single short noisy clip. A blind spot can leave predictable noise when neighboring pixels share grain. [Patch-Craft](https://github.com/grishavak/pcst) addresses spatially correlated noise but assumes roughly homogeneous noise statistics. Check shadows and highlights independently.

## Other candidates

| Candidate | What to compare or rule out |
| --- | --- |
| [Neat Video](https://www.neatvideo.com/features) | Check the profile on a texture-free area and verify [input gamma](https://www.neatvideo.com/user-guides/nv6/NVOFXUG.pdf#page=11) in the host. Tune temporal and spatial passes. Disable sharpening, dust and flicker repairs for this comparison. |
| [Resolve Studio AI UltraNR](https://documents.blackmagicdesign.com/UserManuals/DaVinci-Resolve-20-Colorist-Guide.pdf#page=392) | Practical licensed spatial AI control. Compare it alone and with Resolve temporal NR to identify motion damage. |
| [FastDVDnet](https://github.com/m-tassano/fastdvdnet) | MIT repository with [pretrained weights](https://github.com/m-tassano/fastdvdnet/blob/master/model.pth) for Gaussian noise levels 5–55 on a 255 scale. Its [reference wrapper](https://github.com/m-tassano/fastdvdnet/blob/master/fastdvdnet.py) clamps predictions to 0–1, which would discard signed shadows and HDR highlights. |
| [PVDD](https://github.com/Marinyyt/PVDD) | MIT repository with [pretrained models](https://github.com/Marinyyt/PVDD#pre-trained-models) and separate RAW and sRGB paths. Its [sRGB demo](https://github.com/Marinyyt/PVDD/blob/main/test_video_pvdd_server.py) clamps to 0–1. A demosaiced wide-gamut linear EXR matches neither training representation. |
| [RVRT](https://github.com/JingyunLiang/RVRT) | Gaussian denoising checkpoint. The project specifies CC BY-NC. Exclude from commercial trials without separate rights. |
| [DeepFilmGrain](https://github.com/InterDigitalInc/DeepFilmGrain) | Paired image training for compression and synthesis. Useful experimental design, with no demonstrated match to Filmbox timing or color. |
| [Open Image Denoise RT](https://www.openimagedenoise.org/documentation.html) | Targets Monte Carlo rendering and expects nonnegative HDR beauty values. Reserve for suitable CG passes. |

Check the exact weights, code and training material terms separately before production use.

## RTX 6000 acceptance test

The workstation must have the [CUDA build of PyTorch](https://pytorch.org/get-started/locally/) appropriate to the exact board and driver. No CUDA kernel ran in this Mac pilot. The local worker rejected a CUDA request as unavailable. Use the same interpreter as the grading worker, with the environment activated. Set `ROTOISFUN_BIN` to the built executable or pass `--bin`.

```sh
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
python -B skills/rotoisfun-dev/scripts/smoke_denoise.py --neural --device cuda
python -B skills/rotoisfun-dev/scripts/denoise_benchmark.py --device cuda --output pilot-cuda > pilot-cuda.json
python -B skills/rotoisfun-dev/scripts/denoise_review.py --pilot pilot-cuda --metrics pilot-cuda.json --output pilot-cuda.html
```


1. **Separate the footage types.** Include a camera-native linear shot, ACEScg shot and graded pair. For a pilot, try 48 consecutive native-resolution frames per shot with handles. Include a slow pan, moving hair over fine texture, disocclusion and a bright transient. Split at cuts. Keep the clean reference out of tuning and fitting. For camera noise, add a controlled test with known clean RGB, signal-dependent noise and measured channel correlations. Judge actual production material separately.
2. **Prove precision on disk.** Include negative channels, values above 1, near-black ramps, close HALF steps and an alpha edge. [ACEScg](https://docs.acescentral.com/specifications/acescg) permits negative components. [OpenEXR](https://openexr.com/en/latest/TechnicalIntroduction.html) HALF expands losslessly to FLOAT. Use FLOAT processing and lossless ZIP. Read back bypass, clean, residual and add-back. Check finite values, alpha, windows, pixel aspect, primaries and frame IDs. Count differences after rounding the add-back to the source type and report maximum absolute error before rounding. Investigate every HALF mismatch.
3. **Match noise reduction first.** On aligned flat patches in three exposure bands, compare RMS per channel after removing the patch mean. With a clean reference use the error image. Without one, measure frame differences on locked patches and flag correlated noise. Record residual color covariance, spatial spectrum and lag-one correlation. Compare edge width, overshoot, texture contrast and trailing errors at matched noise. Track several points through motion and inspect surrounding frames at full size and show speed under the same viewing transform.
4. **Try the comp.** Blind-review the plate, clean, amplified signed residual and regrained repair. Reject readable text, persistent strands or silhouettes in removed grain, waxy skin, ringing, tile seams, unstable grain, ghosts and double grain at the matte. Favor the gentler treatment if the gain disappears after the comp.
5. **Record reproducibility.** Log GPU model and VRAM, driver, PyTorch/CUDA build, seed, fit settings, raster, tile overlap, peak memory, fit time and total render time. Start with IEEE FP32 including [CUDA convolutions and matrix multiplies](https://docs.pytorch.org/docs/stable/notes/cuda.html). Repeat the run. For tiled processing, compare the same crop in a full-frame and a tiled render. Extra VRAM buys room for larger tests, with no guarantee of better detail.
