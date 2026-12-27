# Local CUDA depth on Windows

**Untested on Windows and CUDA.** These PowerShell 7 steps target Windows x64, including GeForce RTX 4070 Ti SUPER and RTX PRO 6000 Blackwell workstations. Measure the installed GPU first. For larger jobs see [Blackwell tuning](blackwell.md).

Setup downloads source, packages and your approved checkpoints. Inference runs locally. No remote login, cloud backend, open port or Resolve connection is required. Keep trusted code, weights and shots in separate directories outside the checkout.

## Build and check EXR delivery

Install [Git](https://git-scm.com/install/windows), [MSVC Desktop development with C++](https://learn.microsoft.com/en-us/windows/dev-environment/rust/setup), [Rust stable MSVC](https://rust-lang.org/tools/install/) 1.90 or newer, [64-bit Python 3.11](https://www.python.org/downloads/windows/) and an [NVIDIA driver](https://www.nvidia.com/en-us/drivers/). For movies put [FFmpeg and ffprobe](https://ffmpeg.org/download.html) on PATH.

From the [source checkout](https://github.com/dr1pvfx/rotoisfun), run the blocks in order. Stop on any error.

```powershell
cargo build --release --locked
$bin = (Resolve-Path .\target\release\rotoisfun.exe).Path
$base = Join-Path $HOME 'roto-depth'
$venv = Join-Path $base 'venv'
$py = Join-Path $venv 'Scripts\python.exe'
$env:ROTOISFUN_GRADE_PYTHON = $py
$env:ROTOISFUN_DEPTH_MODELS = Join-Path $base 'models'
$smoke = '.\skills\rotoisfun-dev\scripts\smoke_depth.py'
New-Item -ItemType Directory -Force $env:ROTOISFUN_DEPTH_MODELS | Out-Null
py -3.11 -m venv $venv
& $py -m pip install numpy OpenImageIO opencolorio opencv-python-headless
& $py $smoke --hint --bin $bin
```

This checks seven synthetic frames over stdio MCP, including mixed-precision EXRs, cut reset and matte hints. It needs no model. If imports fail, check the Windows wheels for [OpenImageIO](https://pypi.org/project/OpenImageIO/), [OpenColorIO](https://pypi.org/project/opencolorio/) and [OpenCV](https://pypi.org/project/opencv-python-headless/). Install only one OpenCV variant.

## Verify CUDA and load one model

Run `nvidia-smi`. In the [PyTorch selector](https://pytorch.org/get-started/locally/) choose Stable, Windows, Pip, Python and a CUDA build compatible with the card and driver. Run its torch and torchvision command, replacing the initial `pip` or `pip3` with `& $py -m pip`. Preserve the wheel index. On Blackwell select a [Blackwell-capable build](https://pytorch.org/blog/pytorch-2-7/). Confirm an actual GPU operation succeeds.

```powershell
& $py -I -c "import torch, torchvision; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.get_device_capability()); print(torch.ones(8, device='cuda').sum().item())"
```

Start with [Metric Video Depth Anything Small](https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Small) for motion. After reviewing the [model setup and terms](depth.md#local-setup), save `metric_video_depth_anything_vits.pth` directly in `$env:ROTOISFUN_DEPTH_MODELS`. Install the [upstream network](https://github.com/DepthAnything/Video-Depth-Anything) once. The isolated worker ignores `PYTHONPATH`, so register only trusted source paths in the venv.

```powershell
$site = Join-Path $venv 'Lib\site-packages'
$vda = Join-Path $base 'Video-Depth-Anything'
git clone https://github.com/DepthAnything/Video-Depth-Anything.git $vda
git -C $vda checkout --detach 4f5ae23172ba60fd7bc11ef671cca678842c7072
& $py -m pip install einops easydict tqdm
Set-Content (Join-Path $site 'rotoisfun-vda.pth') $vda -Encoding utf8NoBOM
& $py $smoke --hint --bin $bin --model vda-small --device cuda --timeout 600
```

On Blackwell, keep the same fixture and change one setting at a time. This measures a cold seven-frame render with a cut, so it includes two padded video windows, loading, EXR writing and verification. Use it for compatibility. Use representative research footage for timing comparisons. The script prints the requested settings and the actual prediction grid.

```powershell
$check = @($smoke,'--hint','--bin',$bin,'--model','vda-small','--device','cuda','--timeout','600','--encoder-batch','4')
& $py @check --size 322 --precision fp32
& $py @check --size 518 --precision fp32
& $py @check --size 518 --precision bf16
```

For an **optional calibrated test**, follow [model setup](depth.md#local-setup) for [MetricAnything](https://github.com/metric-anything/metric-anything). Put [student_depthmap.pt](https://huggingface.co/yjh001/metricanything_student_depthmap) at the model root. Use compatible torch, torchvision, OpenCV, NumPy and the grading dependencies in the worker venv. The demo requirements pin torch below 2.5. Keep that demo environment separate from this Blackwell setup. For a trusted checkout at `$base\metric-anything`, register both paths. The 128 px focal length below is for the synthetic fixture only. Supply measured source-resolution pixels for real MetricAnything or DA3 shots. Omit focal length for VDA and V2.

```powershell
$student = Join-Path $base 'metric-anything\models\student_depthmap'
Set-Content (Join-Path $site 'rotoisfun-ma.pth') @($student, "$student\network") -Encoding utf8NoBOM
& $py $smoke --hint --bin $bin --model metric-anything --device cuda --focal-px 128 --timeout 600
```

## Benchmark and connect MCP

Choose a finished Rec.709 SDR movie with at least 48 frames. For log or HDR use [color management](color.md) instead of `--display-ready`. Run the preflight and check `ready`, missing dependencies and disk estimate.

```powershell
$shots = 'D:\Shots'
$plate = Join-Path $shots 'shot.mov'
$trial = @('depth','--source',$plate,'--first','0','--last','47','--display-ready',
           '--depth-model','vda-small','--depth-device','cuda')
& $bin @trial --dry-run
```

Time the same range for each model with a fresh output. This includes model loading, decoding, EXR writing and verification. Sample VRAM use with `nvidia-smi -l 1` in another shell. Compare `qc.jsonl`, motion, fine edges and `depth_raw.Z` against `Z` [before choosing](depth.md#review-and-calibrate).

```powershell
$out = Join-Path $shots ("trial-" + [guid]::NewGuid())
$elapsed = Measure-Command {
    & $bin @trial --output $out | Out-Host
    if ($LASTEXITCODE -ne 0) { throw 'Depth job failed' }
}
$elapsed.TotalSeconds
```

Start with one GPU job. System RAM and available GPU memory are separate budgets. On out-of-memory errors reduce the VDA encoder batch and size. Check for competing applications or try V2 Small. VDA uses a fixed 32-frame window even on short clips. If CUDA fails, recheck the driver, wheel and interpreter. Use `--device cpu` on the smoke test to isolate CUDA issues.

Configure the MCP client to launch this command with absolute paths. A manually started server waits for stdio input.

```powershell
& $bin --grade-python $py --depth-models $env:ROTOISFUN_DEPTH_MODELS mcp --root $shots
```

These variables last for this shell. In a new shell restore the path assignments. After changing code, stop the server, rebuild the locked release and rerun the smoke tests. Restart the MCP entry after any package, path or model change. Call `models`, then `depth` with `dry_run:true` and `depth_device:"cuda"` before submitting work.
