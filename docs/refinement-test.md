# Moving curls, two separate tests

The plate is [Ivan S's daylight portrait](https://www.pexels.com/video/a-woman-with-curly-hair-looking-at-the-camera-8488865/). The 1920 × 1080 sequence starts at project frame 1001. The repository includes generated matte previews and recipes. Bring your own aligned plate and masks to repeat these exercises.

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
