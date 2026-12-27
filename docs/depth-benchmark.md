# Which depth model should I try first?

**For moving grading masks start with Metric Video Depth Anything Small. For a calibrated camera try DA3 Metric Large and compare MetricAnything on hero frames.** A matte is useful for measuring the subject's distance. An aggressive correction to a good silhouette can do damage.

These are local December 2026 trials on **Apple M3, 24 GB, PyTorch MPS**. Windows, CUDA, Blackwell performance and the trained Apple Depth Pro 2 weights remain untested. See the [installation and MCP guide](depth.md), [Blackwell trials](blackwell.md) and [high-resolution matting](blackwell-roto.md). Checkpoint links are in the guide and `models`. No source footage, sensor data or checkpoints ship with this test.

## Measured distance

One synchronized RGB and sensor Z pair from each of nine indoor TUM sequences, 2,028,408 valid samples. Every scene gets the same weight. Values in percent. Smaller errors are better. The 1.25 column counts predictions within a factor of 1.25 of measured depth. The last column rescales each frame to the sensor median to separate shape from scale. Never use that alignment for delivery.

| Model | Absolute relative error ↓ | Within 1.25× ↑ | Median-aligned error ↓ |
| --- | ---: | ---: | ---: |
| DA3 Metric Large | **23.11** | **70.34** | **8.12** |
| MetricAnything Student DepthMap | 23.56 | 68.58 | 8.21 |
| Metric Video Depth Anything Small | 24.43 | 48.14 | 10.58 |
| DA V2 Small, Hypersim indoor | 26.09 | 56.97 | 9.72 |
| Apple Depth Pro, original | 28.73 | 48.02 | 8.35 |
| DA V2 Small, VKITTI outdoor | 211.40 | 1.71 | 20.17 |

On this small sample the first two are close. The driving model is a deliberate domain mismatch. No outdoor sensor accuracy was measured. For surveyed distances use registered, calibrated depth. The original Apple and MetricAnything models took about 19.2 s and 38.2 s per still respectively (median, excluding initialization). Both used the full 1536-square pyramid with five-patch encoder batches, Apple FP16 and MetricAnything BF16. They were tested on the nine stills only.

## Moving plates

Four clips × 16 consecutive frames. Each clip counts equally. Predictions are raw, with the optional motion filter disabled. The timing is the median elapsed milliseconds per delivered frame on the three clips after the first. It includes transfer, inference, output resizing and window padding, excludes loading, media decode, EXR writing and MCP startup, and is sensitive to competing work on the Mac.

| Model and target | Flicker ↓ | Edge recall ↑ | ms/frame ↓ |
| --- | ---: | ---: | ---: |
| VDA Small, 322 short side | **0.77%** | **91.60%** | **170** |
| DA3 Metric, 504 long side | 1.25% | 82.86% | 593 |
| V2 Indoor, 518 short side | 2.29% | 76.69% | 286 |
| V2 Outdoor, 518 short side | 2.44% | 74.14% | 366 |

- **Flicker** measures the absolute difference between current log Z and the mean of the two motion-warped neighbors, multiplied by 100. DIS optical flow must pass a one-pixel round trip, RGB and alpha consistency tests and a border exclusion. There were 11,310,281 eligible samples per model. True acceleration and flow errors still contribute. A flat depth map would score perfectly on this measure alone.
- **Edge recall** tests whether the outside Z is more than 5% farther than the inside Z at ±3 pixels along a matte normal. Each model saw 21,094 eligible pairs, with foreground coverage ≥0.9 and background ≤0.1. This assumes a nearer subject and excludes many fine strands. It cannot measure false edges or final hair quality.

### Results by shot

Each cell shows **flicker ↓ / edge recall ↑** at the model settings above. Compare both values on the same row before choosing a model.

| Shot | VDA Small | DA3 Metric | V2 Indoor | V2 Outdoor |
| --- | ---: | ---: | ---: | ---: |
| Daylight curls | 0.87% / 99.87% | 0.77% / 98.89% | 0.75% / 99.52% | 0.86% / 98.81% |
| Studio portrait | 0.82% / 99.87% | 0.78% / 96.56% | 1.20% / 99.80% | 1.15% / 99.34% |
| Aircraft | 1.07% / 98.93% | 1.67% / 70.12% | 1.19% / 99.28% | 5.27% / 98.42% |
| Wildlife | 0.33% / 67.72% | 1.78% / 65.88% | 6.02% / 8.15% | 2.49% / 0.00% |

DA3 flickered slightly less than VDA on both portraits. VDA kept more depth separation at the studio silhouette. On the aircraft, V2 Indoor had the highest edge recall. On wildlife it missed most boundary pairs. Include both easy and difficult edges in a [Blackwell pilot](blackwell.md#pilot-validation-checklist).

VDA's 16-frame shots used a padded 32-frame window. Test longer transitions separately. A 53-frame CPU regression compares streamed results to the upstream batch implementation, including overlap and final flush.

## Does guidance help in either direction?

Use an independently estimated mask and the original raw Z. SAM 2.1 Tiny ran with one box chosen from RGB for each still or clip, predicted independently on each frame. The artist references were withheld from inference. The matte scores below are agreement with previous project mattes, which can include model assistance. They are proxies for quality. The sensor scores check actual distance.

| Test | Baseline | With hint | Interpretation |
| --- | ---: | ---: | --- |
| VDA subject distance error | 31.86% | **24.82%** | Median inside tight bounding box vs median inside the mask, compared with median valid sensor Z of the same selection |
| DA3 subject distance error | 25.13% | **23.26%** | Same test. The original Apple model got slightly worse, from 27.21% to 27.44% |
| VDA depth error at the SAM edge | **34.04%** | 37.49% | Forcing depth toward the corresponding core hurt on seven of nine scenes |
| MetricAnything depth error at the SAM edge | **29.78%** | 31.97% | Smallest raw boundary error here. Snapping was still harmful overall |
| VDA matte IoU, original SAM | 88.80% | 88.84% | Little change. Boundary F1 at 2 px went from 60.13% to 61.48% |
| VDA matte IoU, loose SAM | 76.84% | **79.91%** | Controlled four-pixel dilation. Boundary F1 went from 8.30% to 33.72% |
| V2 Indoor matte IoU, loose SAM | 76.84% | **81.36%** | Best average recovery in this stress test. Check each shot in motion |
| DA3 matte IoU, original SAM | **88.80%** | 87.88% | A good original selection can lose detail |

The same mask-to-Z experiment increased average boundary error for **all six** models. The evaluator pulls log Z toward local interior or exterior core estimates with a linear six-pixel taper, excluding unrelated depths. It scores all 113,478 valid sensor pixels in the edge bands. Sensor holes near occlusions can bias these results. Learned approaches like [layered mask-guided refinement](https://arxiv.org/abs/2206.03048) and [mask-guided video depth](https://journal.bit.edu.cn/jbit/en/article/doi/10.15918/j.jbit1004-0579.2024.092) use different methods. [BED-SAM2](https://arxiv.org/abs/2605.24893) integrates geometric cues into the segmentation network. None of those trained systems was run here.

The production option `depth_hint` therefore **measures the original mask and writes two independent review layers**. It never corrects the Z or alpha in place. Compare `depth_candidate.A` to the input, inspect `depth_disagree.A` and use accepted corrections for tracking or trimap refinement. The proposal is a per-frame binary estimate. Check for chatter on thin edges and retain the original coverage.

## What higher resolution changed

The same 16-frame Pexels aircraft selection, deliberately expanded by four pixels, went through the actual MCP worker at two VDA targets. Mean overlap with the reference went from 65.77% to **75.65% at 322** and **74.44% at 518** (encoder batch 4). The larger run placed the Mac under heavy memory pressure. Both preserved the source RGB and supplied mask through EXR readback. With a tight SAM input the 322 proposal slipped from 93.44% to 93.08%.

On a single calibrated teddy frame, increasing the DA3 long side from 504 to 1008 lowered distance error from 24.6% to 18.9%. This is a spot check, outside the nine-frame ranking. DA3 also had an unrelated sky-fill issue. Repeating an identical frame on CPU changed 104,081 of 307,200 depth pixels by up to 3.1 cm with the random upstream sky sample. The full non-sky percentile yielded identical predictions on that pair. This addresses one source of variation. Moving predictions still require review.

## Reproduce the scores on local material

- Sensor reference from J. Sturm et al., IROS 2012, [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Use the first RGB and depth image messages of the Freiburg 3 bags for teddy, cabinet, large_cabinet, long_office_household, sitting_static, walking_halfsphere, structure_texture_near, structure_notexture_far and nostructure_texture_far. Pair deltas were under 0.27 ms. Use registered float Z in meters, valid range 0.5–5 m, and [source fx 535.4 px](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats). VDA pads each still separately. Other shots use their real calibration when known. The uncalibrated videos used image width as a fixed focal proxy for comparison only.
- Video sources were [daylight curls](https://www.pexels.com/video/a-woman-with-curly-hair-looking-at-the-camera-8488865/) and [studio portrait](https://www.pexels.com/video/a-medium-shot-of-a-woman-posing-for-the-camera-8496824/) by Ivan S, [airplane](https://www.pexels.com/video/commercial-airplane-in-blue-sky-flight-32327610/) by Grigoriy Bunkov and one private wildlife excerpt. The working clips start at zero-based offsets 45, 12, 16 and 2. The studio frame is 468×572 and the others 640×360. Use your own licensed material and mattes. The private excerpt and previous project references are unavailable for exact public replication.
- Under a local test directory, put `gt/manifest.json` with rows such as `[{"id":"frame","z":"frame.npy"}]`. Use HW sensor arrays relative to `gt`. Put `plates/CLIP.npz` with `rgb` uint8 THW3 and `alpha` float THW in [0,1]. Place independent selections in `sam/ID.npy` and positive raw depth in meters in `METHOD/ID.npy`. Use matching IDs, geometries and frame counts. The two [hint](../skills/rotoisfun-dev/scripts/depth_hint_scores.py) and [motion](../skills/rotoisfun-dev/scripts/depth_video_scores.py) scripts work offline with NumPy and OpenCV. They score existing predictions and never fetch weights.

```sh
python skills/rotoisfun-dev/scripts/depth_hint_scores.py /data/test vda da3 --no-video
python skills/rotoisfun-dev/scripts/depth_hint_scores.py /data/test vda da3 --no-stills
python skills/rotoisfun-dev/scripts/depth_video_scores.py /data/test vda da3 --clips portrait aircraft
```

Compare equal support. Check missing samples, per-clip scores and negative controls before recommending a new default.
