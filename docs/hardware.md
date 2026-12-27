# Tune a local worker

Use this guide from the source checkout or ask the CLI for `rotoisfun guide hardware`. An MCP client can call `guide` with `{"section":"hardware"}`. The Python scripts live in the source tree. Use the same revision as the executable.

## Give this to your coding agent

> Set up rotoisfun on the machines I authorize. Read the hardware guide and the development skill. First report the actual CPU and memory limits, available accelerators, free scratch and destination space, and the backends each requested operation supports. Keep the tests offline and use synthetic inputs first. Do not fetch models, transfer footage, stop services or reserve a shared worker without my permission. Run one small pilot on each viable backend. Estimate time and storage for the requested range including handles. Show me the quality checks, bottleneck and proposed settings before committing a fleet or starting an expensive optional pass. Leave a local, reproducible command and a rollback plan.

## 1. Verify the worker that will run the job

Record the source revision, binary version, OS and architecture. Use the same account, environment, filesystem mounts and resource limits as the actual worker. A successful test in a login shell does not establish what a service can import. Keep machine names, paths, credentials, footage and reports local.

From the repository root, use a POSIX shell and a dedicated Python environment. Set `BIN` to the executable you built and `PY` to the Python interpreter you will pass to the worker. On Windows use the corresponding executable paths and PowerShell environment syntax. If this environment uses uv without pip, replace the pip check with `uv pip check --python "$PY"`. See [source setup](../skills/rotoisfun-dev/SKILL.md) for the locked build and client configuration.

```sh
git rev-parse HEAD
"$BIN" --version
"$BIN" --help
"$PY" -I -B -m pip check
"$PY" -I -B - <<'PY'
import os, platform, sys
from importlib.util import find_spec

print("Python", sys.version.split()[0], platform.system(), platform.machine())
print("Logical CPUs", os.cpu_count())
if hasattr(os, "sched_getaffinity"):
    print("Affinity CPUs", len(os.sched_getaffinity(0)))
for module in ("numpy", "cv2", "OpenImageIO", "PyOpenColorIO", "torch", "onnxruntime"):
    print(module, "present" if find_spec(module) else "absent")
PY
```

Point `--grade-python` and `--ocio-python` at the intended absolute interpreter paths. The embedded grading and OCIO workers run Python in isolated mode. Test with `-I -B` so user packages and `PYTHONPATH` cannot hide missing dependencies. Standalone modules such as SmartVectors need the source checkout on the import path. Run them from the repository root without `-I`. If an isolated probe passes but a script loads the wrong native library, retry it in a subshell with `PYTHONHOME` and `PYTHONPATH` unset. Keep the parent shell and shared service settings intact.

When multiple builds share an output directory, record the executable checksum. A concurrent build can replace the binary on disk during a test. Serialize those builds or use a verified copy for each worker. Confirm that the CLI and the server started from that same executable both return this guide.

Check file metadata when comparing two image libraries. For example, on a synthetic 16-bit RGBA fixture, OpenImageIO 3.1.20.0 and 3.2.3.0 wrote sRGB, gamma and chromaticities into a PNG while leaving the TIFF untagged. Version 3.0.6.1 produced no such tags on either file. A mixed sequence can then fail the consistent-color check before processing starts. Test each format separately, inspect the tags and pin the validated environment. Keep the metadata check enabled.

Count the CPUs actually assigned to the process. Check container quotas and scheduler limits as well as affinity. Measure available RAM and free space on **both** scratch and delivery volumes. Confirm the worker can create, close, rename and reopen a temporary file in a new test directory on each. Check the actual shared mount from the DCC host too. A missing mount can turn an absolute output path into a local write.

A detected Python package still needs an import test. Install only the dependencies of the selected operation, using its guide. For a Torch helper run this in the helper's own environment. The small operation exercises a real kernel and explicitly synchronizes before reading the result.

```sh
"$PY" -I -B - <<'PY'
import torch

print("torch", torch.__version__, "CUDA build", torch.version.cuda)
devices = ["cpu"]
if torch.cuda.is_available():
    devices.append("cuda")
    print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    devices.append("mps")
for device in devices:
    x = torch.ones((64, 64), device=device)
    y = x @ x
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()
    if y.device.type != device or not (y == 64).all().item():
        raise RuntimeError(f"{device} matrix check failed")
    print(device, "matrix check passed")
PY
```

Check each runtime separately. For ONNX, inspect `onnxruntime.get_available_providers()` and the providers selected by the real inference session. Run the exact model and request an explicit device where supported. Record unexpected fallback. A passing matrix check says nothing about a specific model's operators, precision or memory footprint.

## 2. Route each operation to a suitable worker

| Operation | First test | What to measure or change |
|---|---|---|
| Core tracking, shape rendering and matte QC | One CPU process with `"$BIN" --threads 2 …` | Compare 2 and 4 threads on the same range. The Rust pool limit does not cap independent Python processes. |
| [SmartVectors](smart-vectors.md) | `"$PY" -m smart_vectors` with `--threads 2` | CPU optical flow, image decoding, resampling, EXR writing and readback. Test the analysis cap separately from the stored raster. |
| [Denoise](denoise.md) | Start with the temporal CPU path and `--dry-run` | Only `--method neural` accepts a CUDA device. Compare neural CPU and CUDA separately from the temporal baseline. Keep the matching residual. |
| Segmentation and [edge refinement](refinement.md) | One model and one continuous range | Check the specific adapter's CPU, CUDA, MPS or ONNX support. Time object propagation, refinement and temporal cleanup separately. |
| [Depth](depth.md) | Existing aligned depth first, then an approved local model | Compare temporal stability as well as fine edges. Record device, resolution, precision and encoder batch. Check the license of the actual weights. |
| [Matchmove](matchmove.md) | CPU solve, then a separate DCC import test | Measure feature tracking, solve and export separately. A licensed host can validate the result without being the fastest inference worker. |
| [Optional restoration](plate-deblur.md) | Time a draft first, then a short full-size trial | Test CPU, CUDA or MPS where supported. Motion and defocus together run two models for each spatial tile. Video mode has different window costs. |

Run the relevant synthetic checks before touching a plate. The first uses the built CLI and stdio MCP. The remaining checks need the corresponding Python dependencies. Use the same Python environment for the helper and the test harness. Use these checks for basic operation. Measure throughput separately.

```sh
S=skills/rotoisfun-dev/scripts
(
  set -e
  unset PYTHONHOME PYTHONPATH
  "$PY" "$S/smoke.py" --bin "$BIN"
  "$PY" "$S/smoke_denoise.py" --bin "$BIN"
  "$PY" "$S/smoke_smart_vectors.py" --bin "$BIN"
  "$PY" "$S/smoke_depth.py" --bin "$BIN"
)
```

## 3. Find the bottleneck

Start with one worker and at least one complete temporal window. Use enough consecutive frames to exercise startup, steady motion and both ends of a range. Keep the source, masks, view, model revision, raster and frame range fixed across candidates. Give every test a fresh output directory. Time model loading separately, warm up, then record end-to-end wall time over repeated runs. For GPU-only timings, synchronize the device at both ends. Include decode, transfer, validation and the final rename in the delivery estimate.

| Observation | Next controlled test |
|---|---|
| GPU is busy with spare memory | Compare one job with two independent jobs only if there is measured headroom. Keep the higher **combined verified frames per second**. VRAM use and GPU activity measure different things. |
| GPU has long idle gaps | Time decode, preprocessing, host-to-device copies, encode and readback. Compare local scratch with shared storage using the same sample and the same output verification. |
| Many CPU threads, little progress | Run a single process. Limit OpenMP and BLAS threads for that process and sweep the app's own thread count. Watch swap, RAM, CPU quotas and I/O wait. |
| More workers make each job much slower | Compare aggregate throughput, p95 frame time, peak resident memory and destination write latency. Back off at the first plateau. |
| Out of memory | Close only your own idle test processes. Reduce concurrency, then batch size, then tile size where supported. Recheck seams and model output. Keep the requested output raster. |
| Fast pilot, poor delivery time | Include first and last frames, model loads, reverse passes, archive copies, checksums and contention from other users. Measure the slowest queue separately. |

### CPU and storage

Start with one heavy job per allocation. To isolate nested thread pools in a POSIX shell, prefix a single test command with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`. These variables affect libraries that honor them. They do not replace the Rust pool limit, OpenCV thread settings or an external scheduler. Start with two SmartVector threads, try four, then increase only if useful. Its accepted range is 1–16. Compare an additional independent sequence only after checking peak RAM and scratch space.

A smaller SmartVector `--max-side` changes the analysis image. The output EXRs still have the source dimensions. For distances 1, 2 and 4, allow 22 float channels, or 88 uncompressed bytes per pixel per frame, before headers and compression. Include reverse fields, staging, temporary renders and the final copy in space planning. Measure actual compression on representative frames. Compare lossless ZIP and PIZ in the target reader when the writer offers both. Test uncached seeks and continuous play separately. Avoid lossy compression for mattes, vectors, Z and signed residuals.

### NVIDIA CUDA

Use a driver and framework build compatible with the card. Check the actual helper process and device, then sample utilization and memory while it runs. A resident model can reserve memory without doing work. Check shared allocations before starting. On a permitted NVIDIA worker use `nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv -l 1` and stop the sampler after the pilot.

Begin with the model's validated precision. If precision is configurable, compare reduced precision against a known-good reference on motion, gradients and difficult edges. Check for NaNs, infinities, clipped highlights and isolated large errors. Mean error alone can hide broken pixels. Reject an unstable fast path. For large NVIDIA cards see [depth tuning](blackwell.md) and [roto tuning](blackwell-roto.md). With VDA, try a smaller `depth_encoder_batch` before lowering image resolution. This leaves the temporal span unchanged.

### Apple Silicon and other backends

On Apple Silicon, check MPS in the exact Python runtime. Use Activity Monitor to watch memory pressure, swap and GPU activity. Unified memory is also used by the CPU, the DCC and the OS. Avoid equating total installed memory with a safe model budget. Test the same operation on CPU and MPS only when that adapter supports both. Check any fallback operators and verify output finiteness. If the GPU or backend is unsupported, use a tested CPU path or select a supported worker. Do not silently substitute a different model.

## 4. Estimate cost before dispatch

Use [the offline planner](../skills/rotoisfun-dev/scripts/hardware_plan.py) from a source checkout. It needs only the Python standard library. The following numbers are **invented examples**. Replace them with measurements from the user's own infrastructure. The first example includes all output files in the measured bytes per frame.

```sh
"$PY" "$S/hardware_plan.py" --width 1920 --height 1080 --frames 120 \
  --seconds-per-frame 2.5 --bytes-per-frame 8000000
"$PY" "$S/hardware_plan.py" --width 1920 --height 1080 --frames 120 \
  --tile 512 --overlap 96 --stages 2 --seconds-per-tile 0.25
```

The first estimate is 300 seconds on one worker and 960,000,000 bytes of output. Add staging and temporary files separately. The second uses a stride of 416 pixels. There are five horizontal and three vertical placements, or 15 tiles per frame. Two stages make 30 model calls per frame. The timing already covers **both** stages, so the estimate is 450 seconds of tile work. Do not multiply by two again.

For spatial tiling, the placement count per axis is `1 + ceil(max(0, length - tile) / (tile - overlap))`. The last placement can overlap more than the nominal overlap. Use the effective processing dimensions. For temporal models, recurrent state, changing tiles or multi-pass workflows prefer measured end-to-end time per finished frame. Never project a proxy's frame time directly onto the full raster.

For parallel delivery, divide whole continuous sequences between comparable workers. Keep one owner per output and avoid splitting recurrent state across a cut in the middle of an action. Estimate the time for each worker's assigned queue and take the longest, including measured transfer and verification time. Recalculate after the first complete output. Give optional passes separate estimates so the user can skip them without restarting the rest.

## 5. Accept a setting only after a quality check

- Preserve the original frame range, timestamps, stored dimensions, pixel aspect, data window and exact input color space. Use the agreed display transform for the model view. Keep numerical data raw. Inspect the desqueezed image and native pixels.
- Review edges in motion, including defocus, thin detail, occlusions and changing visibility. Use tracked shapes and manual anchors where propagation fails. Compare flow-aligned temporal variation on well-supported pixels and report the fraction excluded. A flat depth field can have low variation and still be wrong.
- For paint, compare the host's actual displacement with a coordinate ramp and the encoded field in both directions. Test an adjacent reference before trusting wider steps. Evaluate the reprojected source separately. Low confidence cannot establish that an object is stationary.
- For denoise, test clean plus signed residual and roundoff in float64 against the same decoded input. Keep the pair together. Independent decoders can round lossy inputs differently. Inspect a magnified residual for lost edges and grain pumping.
- For scene exports, reopen on a licensed host. Compare selected and expected geometry, reference-frame alignment, camera motion and the real color configuration. Separate estimated scale and inferred lighting from measured data.
- Verify every expected frame and reject extra or missing files, bad channels, non-finite pixels or incorrect metadata. Reopen files from the destination. Publish only validated outputs. On cancellation, stop only the intended process and remove it from retry and completion requirements. Keep partial output separate.

## Hand back a reproducible plan

Record the revision, runtime versions, selected device per operation, model and weight revision, process count, thread limits, tile and overlap, temporal window, input and output sizes, peak RAM and VRAM, cold startup, median and p95 frame time, elapsed time for all verified frames, output bytes and QC exceptions. Include the exact tested command with placeholder paths for any shared copy. State what was measured, what was estimated and what has yet to run. Keep the previous settings and verified outputs until the new delivery has been checked.
