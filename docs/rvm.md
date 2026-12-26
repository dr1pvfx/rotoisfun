# Recurrent human alpha with RVM

[Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) estimates soft coverage of people from RGB frames. The [local adapter](../helpers/rvm.py) streams one frame at a time and returns a grayscale PNG16 sequence at plate resolution. Use RVM to support a tracked **whole person**. It can include other people, miss fine isolated strands or fill a gap. For a face, eyes, hair alone or overlapping people, keep separate identity and holdout controls. Choose another method for cars, skies and screens.

## Local setup

Keep the helper, model and environment outside the writable shot tree. Review the [upstream release and terms](https://github.com/PeterL1n/RobustVideoMatting) and save the [MobileNetV3 FP32 ONNX checkpoint](https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx) in a trusted directory. No model is downloaded at inference time.

Run these commands from the checkout in a POSIX shell. Set `solver` to the directory containing the checkpoint. Movies require FFmpeg and ffprobe on PATH.

```sh
solver="$HOME/.local/share/rotoisfun/rvm"
python3 -m venv "$solver/venv"
"$solver/venv/bin/python" -m pip install numpy opencv-python-headless onnxruntime
cat > "$solver/run" <<EOF
#!/bin/sh
export ROTOISFUN_RVM_MODEL="$solver/rvm_mobilenetv3_fp32.onnx"
exec "$solver/venv/bin/python" "$PWD/helpers/rvm.py"
EOF
chmod +x "$solver/run"
rotoisfun --register "rvm=$solver/run" models
rotoisfun --register "rvm=$solver/run" mcp --root /absolute/path/to/shots
```

The operator can set `ROTOISFUN_RVM_THREADS` to 1–128 CPU threads per helper (default 2). Separate jobs own separate ONNX sessions and recurrent state. Budget threads and device memory across jobs. For CUDA, install an appropriate GPU build of ONNX Runtime in place of its CPU package and set `ROTOISFUN_RVM_DEVICE=cuda`. The default is `cpu`. An unavailable requested provider fails the job.

## Use from MCP

Run `assess`, inspect every `assess_page`, then save a `plan` for the target. For a reviewed whole person with a hair boundary against a natural background, register [SAM 2](sam.md), [ViTMatte](vitmatte.md) and RVM together. Use `solve` with `settings.portrait=true` and an explicit prompted selector or an existing subject channel. The plan divides the solve at confirmed cuts and absences. Each visible segment gets fresh recurrent state. Inspect the provisional trimap before long solves. To override RVM settings, pass e.g. `"detail":{"helper":"rvm","options":{"warmup":2,"downsample_ratio":0.4}}` in `settings`.

For a lower-level [refinement recipe](refinement.md), use an independent `estimate` pass after ViTMatte. The Rust pipeline handles the guide and blends the independent estimate within the band. The `pass02_estimate` channel in `stages.roto` remains available for reblending without inference. This 1080p portrait example assumes an enabled `subject` selection. Adjust widths for the observed edge uncertainty.

```json
{
  "project":"shot.roto","base":"subject","revision":1,"output":"review/portrait",
  "recipe":{
    "passes":[
      {"mode":"model","inference":{"helper":"vitmatte"},"band":{"erode":48,"dilate":96}},
      {"mode":"estimate","inference":{"helper":"rvm","options":{"warmup":3}},
       "band":{"erode":92,"dilate":96,"amount":0.82,"isolation_radius":40}}
    ],
    "stabilize":{"mode":"symmetric","edge_width":6,"strength":0.83,"preserve_contour":true},
    "motion_aware":true,"shutter":0
  }
}
```

Use `assist` for a standalone human alpha or an independent channel. The following example starts a second shot at project frame 1042. Omit `cuts` on a continuous shot. For `refine`, place cuts in the recipe so every stage observes them. For `solve`, put confirmed cuts in the plan.

```json
{"project":"shot.roto","revision":1,"helper":"rvm","channel":"rvm","id":"rvm","options":{"cuts":[1042]}}
```

The equivalent standalone command is

```sh
rotoisfun --register "rvm=$solver/run" assist shot.roto --revision 1 \
  --helper rvm --id rvm --channel rvm --options '{"cuts":[1042]}'
```

Read the returned revision and inspect the `rvm` channel individually. Adding a working channel changes the aggregate alpha. Keep helper media alongside the project. Compare the selected delivery matte over both black and white and check the moving edge with [motion-aware QC](temporal.md).

## Controls and checks

| Helper option | Behavior |
| --- | --- |
| `warmup` | Repeat the starting frame 0–16 extra times before emitting it, including after each cut. Default 3. Check fast entries and changes near the first frame. |
| `downsample_ratio` | Internal model scale in (0, 1]. Defaults to 1 up to a 512 px long side and 480 divided by the long side above that. This gives 0.25 at 1920 × 1080. Try 0.4 for a distant full body at that size, following the [upstream inference guide](https://github.com/PeterL1n/RobustVideoMatting/blob/master/documentation/inference.md). Output stays source-sized. |
| `cuts` | For standalone `assist`, supply increasing project frame numbers after the first frame, up to and including the last. Each marks the first frame of new content. |

Use display-ready RGB plates. The helper decodes movies by frame order through FFmpeg and reads OpenCV-supported stills or numbered sequences, such as `plate.####.png` and `plate.%05d.jpg`. It reduces inputs to 8-bit RGB. Make aligned viewing proxies for log, linear or unsupported material. Missing frames, dimension changes or invalid predictions abort the operation before attaching any output.

### Verification

`python3 -B -m unittest discover -s tests -p test_rvm.py` exercises state carry, resets, warmup, RGB order, frame numbering, PNG16 precision and failure handling with a stand-in runtime. The following separate local checks used MobileNetV3 FP32 through ONNX Runtime 1.22.1 on CPU.

- MCP `assist` processed all 70 frames of the [daylight portrait](refinement-test.md) at 1920 × 1080. This adapter shares ViTMatte's FFmpeg movie decoder. The earlier shot-specific script used OpenCV's movie reader. Their RVM alphas differed by about 0.00058 on average.
- In a numbered image sequence at 1052–1054, a state reset at 1053 produced the same two PNGs as starting a new project at 1053.
- A new three-frame MCP `solve` on that image sequence ran a prompted SAM 2.1 Hiera-Tiny selector on CPU, ViTMatte on MPS and RVM on CPU, with adaptive weighting. Both inference stages reported zero weak guides and zero fallbacks. A `review_gif` showed the curl before and after stabilization. The temporal gate passed its single three-frame window and the renderer verified all three PNG16 alpha planes. Check longer intervals for drift.

Test the chosen model and decode path on your own plate. CUDA was not exercised in these checks.
