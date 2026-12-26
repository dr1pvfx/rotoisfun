# People and beauty mattes for grading

Choose `people` for wardrobe, silhouette, hair and broad skin adjustments. Choose `beauty` when you also need separate eyes, irises, lips or brows. Both presets return raster controls for the people visible in a frame. They combine people in each channel. To isolate one actor, supply a separate selection or use an artist-approved matte.

## Set up the models

Use a dedicated local Python environment. Install the color and model packages together so the grading worker uses one environment.

```sh
python3 -m venv "$HOME/roto-grade"
PY="$HOME/roto-grade/bin/python"
"$PY" -m pip install numpy OpenImageIO opencolorio mediapipe opencv-contrib-python onnxruntime
```

Save approved downloads under a trusted, absolute model directory outside the shot tree. Check each supplier's terms for your work. The app does not fetch models or send frames to a provider.

| Filename under `--grade-models` | Purpose | Optional absolute override |
| --- | --- | --- |
| [selfie.tflite](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite) | [MediaPipe Selfie Multiclass](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter#models) for both presets | `ROTOISFUN_SELFIE_MODEL` |
| [face_landmarker.task](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) | [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) for `beauty` | `ROTOISFUN_FACE_MODEL` |
| [rvm.onnx](https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx) | Optional [RVM MobileNetV3 FP32](https://github.com/PeterL1n/RobustVideoMatting/releases/tag/v1.0.0) for fine alpha and temporal state | `ROTOISFUN_RVM_MODEL` |

For a local check from the checkout, set the directory and run the tests.

```sh
export ROTOISFUN_GRADE_MODELS="$HOME/roto-grade/models"
"$PY" -B -c 'from helpers.grade_beauty import Beauty; print(Beauty.available())'
"$PY" -B -m unittest discover -s tests -p test_grade_beauty.py -v
```

Discovery checks packages and nonempty files. The optional model test actually opens the checkpoints and processes a synthetic frame. A skipped model test means availability is incomplete. An explicitly configured RVM checkpoint must be usable. Omitting RVM leaves both presets available with coarser segmentation and a `semantic_only` warning.

Start the grading server with the trusted paths. Replace the shot root with a real directory.

```sh
rotoisfun --grade-python "$PY" --grade-models "$ROTOISFUN_GRADE_MODELS" \
  mcp --root /absolute/path/to/shots
```

Per-model environment variables take precedence over the directory. Restart the server after changing them. For EXR or log footage, select the input space and viewing transform from the shot's color pipeline. The grading worker uses [Rec.709 SDR](color.md) for inference. It reads tagged inputs and accepts an explicit scene or display encoding per shot. Use the original plate as input. Keep the source master, alpha and numerical masks outside the model view.

## Choose a control

| Control | How to use it |
| --- | --- |
| `person`, `background` | Silhouette and exact complement. Check flyaways, translucent fabric and crossed limbs. |
| `hair`, `face`, `body_skin`, `clothing`, `accessories` | Five parts that sum to the person matte within float tolerance. The accessories channel holds the model's residual **others** category, which can include uncertain material. |
| `skin` | Broad face plus body in `people`. In `beauty`, combines body with the observed facial skin after feature exclusions. |
| `face_skin` | Supported facial area minus eyes, brows, lips and mouth interior. Kept at zero when no usable face is found. |
| `lips`, `mouth` | Lip tissue and the estimated mouth opening. Jaw motion and aperture help avoid treating the seam of closed lips as a hole. Mouth interior can contain teeth, tongue and shadow together. |
| `eyes`, `irises`, `eye_whites` | Estimated visible eye openings, iris disks including pupils, and the remaining opening. Irises stay inside the lids. Eye whites can include lashes and lid edges. |
| `brows` | A pair of fitted brow regions. Check alignment on fine brow hairs, profiles and stylized makeup. |

Only the first three rows apply to `people`. The controls overlap by design. For example, adding `skin` to `face` double-counts skin. Use `eyes` or the two eye subregions. Avoid stacking all three at full gain.

## Temporal behavior and review

The segmenter estimates six probabilities per pixel. Bidirectional DIS flow carries class evidence forward where the plate agrees in both directions. The weight falls near occlusions, lighting changes and incompatible predictions. A guided upsample follows full-size luma. Where RVM extends beyond the semantic edge, neighboring high-confidence materials guide the split. RVM warms up on the first frame and keeps four recurrent states. Inputs above 2048 pixels on their longest edge use a smaller RVM input and return to the display raster.

For facial detail the engine combines up to three landmark observations under small rotations. The original observation must exist. Forward and backward Lucas–Kanade tracks reduce residual jumps where local texture supports the movement. Lid shape and blink scores control iris visibility. Occluded or missing detections never reuse an old face shape. The detector considers up to four faces. A very small face can be detected yet provide no usable feature matte.

Inspect the `qc` record after each `process` call. Retain the per-frame flags with the delivery.

| Signal | Review action |
| --- | --- |
| `no_person`, `no_face`, `small_face` | Check absence against the plate. A face below 90 pixels across warrants review. Below 40 pixels the detail passes are withheld. |
| `multiple_faces`, `face_count_changed` | Inspect crossings, occlusions and mixed subjects. Check that the grade should affect every visible person. |
| `semantic_only`, `model_disagreement` | Check for an unavailable RVM pass or mean absolute disagreement above 0.12. Inspect the silhouette against the source. |
| `weak_flow`, `uncertain_edges` | Inspect low support and ambiguous classes. Measure at the collar, curl gaps, eyewear and hands. |
| `area_jump`, `cut_candidate` | Inspect the edit and motion. The engine resets automatically on frame gaps, dimension changes or a mean luma difference above 52 out of 255. Similar cuts may escape that heuristic. Reset explicitly at every known cut. |

The JSON record includes `frame`, `flags`, `faces`, `tracked_faces`, `blinks` (closed eyes), `flow_support`, `reset`, `rvm`, `person_fraction`, `area_change`, `model_disagreement` and `uncertain_fraction`. Area change is the absolute difference in average alpha. Uncertainty measures the fraction of semantic samples below 60% maximum class confidence. A zero flow-support value on reset means there is no previous frame. A zero disagreement value with `rvm=false` means there was no second estimate.

## Embed the worker

```python
from helpers.grade_beauty import Beauty

with Beauty("beauty") as engine:
    for frame, rgb in shot:
        masks = engine.process(rgb, frame)
        save(frame, masks, engine.qc)
```

Here `shot` yields integer frame numbers and H×W×3 uint8 display RGB arrays. Supply your own `save` callback. Values in the returned dictionary are H×W float32 coverage arrays between zero and one. Use a separate instance for each simultaneous shot and call `reset()` before a new cut if reusing the engine. A 1920 × 1080 beauty frame contains about 119 MiB of masks alone. Stream results to disk and release previous arrays.

## Portrait check

The full-frame CPU run on [Ivan S's daylight portrait](https://www.pexels.com/video/a-woman-with-curly-hair-looking-at-the-camera-8488865/) processed 70 frames at 1920 × 1080. All 15 outputs stayed finite and bounded. The five material controls reconstructed the person channel within 0.00000036. One face was detected on each frame and matched on all 69 transitions. The closed lip seam remained out of the mouth-interior channel.

An initial single-view landmark pass had a maximum adjacent eye-area change of 23.1% of its mean area. The additional observations and motion weighting reduced that figure to 4.5% on the same frames. This diagnostic can increase during a real blink.

On a 28-frame [studio portrait by Ivan S](https://www.pexels.com/video/a-medium-shot-of-a-woman-posing-for-the-camera-8496824/) we checked the blink against consecutive plate crops. An early pass retained partial iris coverage under closed lids. Reading lid shape before motion smoothing cleared both eye and iris channels at frames 1018 and 1019. They reopened on frame 1020.

These tests measured consistency without ground-truth mattes. Review individual edges at delivery resolution and expect manual corrections around loose curls, fabric and partial occlusions.
