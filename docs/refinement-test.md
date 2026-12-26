# Moving curls, from the first test to the full solve

The plate is [Ivan S's daylight portrait](https://www.pexels.com/video/a-woman-with-curly-hair-looking-at-the-camera-8488865/). The 1920 × 1080 sequence starts at project frame 1001. The repository includes generated matte previews and recipes. Bring your own aligned plate and masks to repeat these exercises.

## Full 70-frame solve with three fresh model passes

[![SAM 2.1 selection beside the final soft alpha of the moving spiral](images/curls-solve.gif)](images/curls-solve.gif)

The public GIFs show mattes only. The first run used the MCP building blocks that informed [the planned solve](../skills/rotoisfun/references/solve.md). It reused the movie and model weights. All 70 frames of the selector, trimap refiner and recurrent human estimate were generated from scratch. A vision agent reviewed all six assessment sheets, chose the prompt and placed animated control windows.

1. SAM 2.1 Hiera-Tiny tracked forward and backward from 1053 using the prompt below. CPU inference skipped the optional CUDA hole filling. The cleanup was restricted to the opaque interior. A separate animated window reached beyond the missed flyaways.
2. ViTMatte Small Composition-1k used a 48 px inner and 96 px outer band, including 32,573,640 unknown samples across the sequence. No weak guides or fallbacks were reported.
3. RVM MobileNetV3 FP32 started with three extra passes of the first frame and used an internal scale of 0.25. We widened the blend to 92 px inward and 96 px outward. The RVM vote reached 82% in dense hair. A feathered polygon animated over 15 poses reduced that to about 18% around the hanging spiral. Moving its top away from the dense root removed an extra pulse near 1044.
4. Symmetric stabilization ran at 0.83 strength with a six-pixel edge band. A separate bounded repair changed 408 further samples. The processing kept both endpoints identical and moved no sample through half coverage. We used one sample and zero added shutter.

| Version | Full-image deviations | Curl region deviations |
| --- | ---: | ---: |
| Previous MediaPipe and RVM delivery | 118 | 8 |
| Fresh three-model blend before temporal processing | 233 | 9 |
| Fresh stabilized and repaired delivery | 22 | 2 |

These are individual high-confidence pixel deviations measured with the same [OpenCV DIS script](../examples/check_motion_qc.py) on 68 three-frame windows. The curl region is [170, 501, 455, 579] in plate pixels. A lower number indicates greater consistency on supported pixels. The masks have no ground-truth reference. The [native evidence scan](evidence.md) uses a separate tracker and support test.

[![Four original review locations, previous matte versus fresh delivery at four times magnification](images/curls-four.gif)](images/curls-four.gif)

The raw gate flagged 38 local reversals. Comparing with the plate attributed 37 to motion and left one uncertain. The new blend's 49 dense pulse frames fell to zero. No suspected jitter was reported. Five-frame checks around the earlier cautions showed moving loops at 1012, 1033 and 1054. At **1038**, a loop lifted about 7.5 pixels between frames. The motion-aligned error there remained slightly higher than in the previous version. The agent reviewed adjacent frames and preserved the movement. All 70 rendered PNG16 alphas matched the selected masters exactly.

### Replay through MCP

One `solve` call reran all three models on all 70 frames with the reviewed SAM prompt and animated controls. It reported no empty selections, weak guides or model fallbacks. The integrated RVM adapter reads RGB through FFmpeg. The first study used OpenCV, so the two bakes differ slightly.

The [native evidence scan](evidence.md) counted **208 → 9** high-confidence pixel deviations from the spatial blend to the delivered alpha. It matched 40.7% of the image samples across 68 windows. Both endpoints and the 50% contour were unchanged. Reblending the cached estimates with the same controls through `submit_solve` reproduced all 70 finished PNGs byte for byte. Using adaptive weights in place of the animated confidence mask gave **204 → 9** on the same estimates.

The raw export gate stopped for review. Of 34 reversals, the motion check attributed 33 to the plate and left 1038 uncertain. It found no suspected jitter or dense pulses. We reviewed all 34 against neighboring frames, including the weak track at 1033 and the lifting spiral at 1038. We kept the motion, recorded the decision in `review.json` and verified all 70 PNG16 alpha planes against the masters.

### Repeat the recipe on this plate

Save a plan for target `person` with subject `hair` on natural backing. Register [SAM 2.1](sam.md), [ViTMatte](vitmatte.md) and [RVM](rvm.md). Supply the following as `settings` in `solve`, after drawing the three named control channels. For an automatic first pass omit the three channel names. The solver then uses an adaptive spatial weight on the second estimate, skips binary cleanup and relies on the band for unknown coverage. Expect that result to differ from the artist-directed bake. The integrated RVM adapter also uses a different RGB decoder from the original study.

```json
{
  "portrait":true,
  "selector":{"helper":"sam2","options":{"frame":1053,"box":[223,62,1650,1078],"points":[[872,524],[134,464],[1594,300]],"labels":[1,0,0]}},
  "cleanup_region":"face","unknown":"flyaways","confidence":"rvm_weight",
  "tiles":[[1012,435,880],[1033,368,881],[1038,304,578],[1054,304,816]]
}
```

The new four-window GIF was created with the native command below. For your own plate use the returned `solve.review_centers` or centers measured from that plate. Keep the two shots aligned.

```sh
rotoisfun review-gif new/delivery.roto --reference earlier/delivery.roto \
  --points 1012,443,888 --points 1033,376,889 --points 1038,312,586 --points 1054,312,824 \
  --window 96 96 --zoom 4 --fps 8 --shutter 0 --output comparison.gif
```

## A 70-frame temporal check

[![Moving hair from the selection through the trimap to stable detail and absolute correction](images/refinement.gif)](images/refinement.gif)

The first two controls were existing MediaPipe selection and Robust Video Matting coverage on separate enabled channels named `selector` and `detail`. The [recipe](../examples/showcase/curls-refinement.json) uses an 80 px inner and 112 px outer band to reach the distant flyaways. It holds the 50% contour during symmetric stabilization. The blue region is the generated unknown area. Amber is the magnitude of the temporal change multiplied by eight. The GIF shows the stage before the separate QC repair.

| PNG16 sequence | Large deviations | Samples crossing half coverage during this step |
| --- | ---: | ---: |
| `finished` after combining the estimates | 1,118 | baseline |
| `stable` after temporal stabilization | 142 | 0 |
| Separate conservative `qc` repair | 118 | 0 |

The [independent check](../examples/check_motion_qc.py) uses OpenCV DIS flow from the plate to align the previous and next alphas to the current frame. The count sums pixel samples with absolute error above 0.20 against the aligned average and photometric weight above 0.8, across 68 windows. A single moving feature can contribute many samples. There is no ground-truth alpha.

The first step changed 6,727,454 of 145,152,000 samples by at most 0.20. Both endpoints were unchanged. A second check with a different motion estimator proposed changes to 1,658 additional samples. We baked this as a separate version and reviewed it. No dense pulse events remained. Of 33 remaining local peaks, motion-aware QC attributed 29 to the plate and left four uncertain at 1012, 1033, 1038 and 1054. The crops show crossing and moving curls. The uncertain labels stay visible. A clean motion score cannot rule out a missing strand or a soft halo.

With FFmpeg and the [showcase dependencies](../README.md#why-this-exists) available, run the following from the repository. The numeric crop parameters for the GIF are start X, top, size and end X. The independent Python check requires NumPy and OpenCV. The first decoded frame of `plate.mp4` must match the first project frame.

```sh
rotoisfun refine input.roto --base selector --recipe examples/showcase/curls-refinement.json --output review/curls
rotoisfun qc review/curls/refined.roto --motion-aware --repair-output review/post
python3 examples/check_motion_qc.py plate.mp4 review/curls/finished review/curls/stable --last 1070 --crop 656 912 56 56
python3 examples/check_motion_qc.py plate.mp4 review/curls/stable review/post --last 1070 --crop 656 912 56 56
node examples/showcase/refinement.cjs review/curls review/curls.gif 354 704 368 199
```

The Python crop reports an additional local statistic. The counts in the table cover the entire image. Keep the two versions separate for artist comparison. For a shot with hard final holdouts, reapply those corrections after any additional repair.

## A fresh tracked selection and two refinement passes

For frames 1052–1054 we started the trained [SAM 2.1 Hiera-Tiny](sam.md) video predictor at 1053 with a box, one foreground click and two background clicks. It propagated in both directions. The tracked selection fed [ViTMatte Small Composition-1k](vitmatte.md). The second pass added an existing full-size RVM channel at 18% strength near uncertain edges. CPU inference skipped SAM's optional CUDA hole filling. The exact starting recipe follows. Register both helpers, use a project with an enabled `rvm` channel, choose an unused base name and limit the run to these three frames.

```json
{
  "selector":{"helper":"sam2","options":{"frame":1053,"box":[223,62,1650,1078],"points":[[872,524],[134,464],[1594,300]],"labels":[1,0,0]}},
  "cleanup":{"remove_islands":8},
  "passes":[
    {"mode":"model","inference":{"helper":"vitmatte"},"band":{"erode":48,"dilate":96,"overlay":0.62}},
    {"mode":"detail","channel":"rvm","band":{"erode":6,"dilate":12,"amount":0.18}}
  ],
  "stabilize":{"mode":"symmetric","strength":0.8,"edge_width":6},
  "shutter":0
}
```

The overlay exposed four small holes around the cheek and neck. Across frame 1053, global `fill_holes:24` filled 62 pixels including 24 in the curl crop. We reopened `tracked.roto`, copied it, added a polygon channel `face` over the cheek and neck, removed the `selector` block to reuse the tracking and set `"cleanup":{"region":"face","fill_holes":24,"remove_islands":8}`. The polygon corners were [584,470], [899,470], [922,762] and [571,763].

Regional binary cleanup changed only the 36 pixels in those four holes across all three frames. The neural estimate still changed elsewhere because it uses the image and trimap together. In this version the independent count fell from 174 to 140 during stabilization, with no change to the 50% contour. The single three-frame window still had an uncertain motion peak and a candidate pulse. Check longer handles before approving a shot. Neither these results nor the example widths predict performance on another subject.

See [the pipeline guide](refinement.md) for reusing stages, editing a guide, extending the backend and reviewing delivery.
