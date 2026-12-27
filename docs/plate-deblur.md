# Restore a blurred plate

Run `python -m plate_deblur` from the repository root. This is an offline Python preprocessing workflow. It makes a new numbered RGB16 sequence for `rotoisfun init` and an optional scene-linear EXR version. It leaves the source, existing projects, and the MCP server alone.

| Mode | First use | What to check |
| --- | --- | --- |
| `motion` | Directional camera or object streaks. LAformer GoPro. | Double edges and residual trails. |
| `defocus` | Shallow depth of field. LAformer DPDD single-image. | False text, ringing and changing foliage. A single plate has no second lens view. |
| `both` | Motion followed by defocus on the same pixels. | Compare with each single pass. Two passes can amplify grain and halos. |
| `video` | Strong motion or mixed blur across consecutive frames. RealVDeblur with Wan2.1 1.3B. | Watch roof lines, spokes, identities and lettering at speed. Diffusion can invent texture. |

A restored edge is an estimate. Use a protected region for logos and faces, and check silhouettes against the original before tracing. If the plate lacks readable detail, a sharp-looking guess cannot establish what was there.

## Install once

Use Python 3.11 in an isolated environment. Choose a PyTorch build for the device. Install FFmpeg with libx264 for reviews. Allow about 6.6 GB for all pinned model files. The two LAformer modes together use about 200 MB.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install 'torch>=2.6' numpy einops 'Pillow>=10.1' opencv-python-headless OpenImageIO opencolorio safetensors tqdm
export ROTOISFUN_DEBLUR_MODELS="$HOME/.cache/rotoisfun/deblur"
python -m plate_deblur fetch --mode all
```

Only `fetch` downloads files. Select a single mode to reduce downloads. Keep this directory private and outside the shot and checkout. [The asset list](../plate_deblur/assets.py) pins each architecture and weight file by revision and SHA-256. A changed or missing file stops inference. Review upstream terms for the intended project. Inference uses local weights, does not contact a provider, and does not send footage anywhere.

## Start with a short comparison

Select one continuous shot. Include handles within the cut. For EXR declare its exact scene-linear input space. Match the show's OCIO config and context. If needed, pass both `--display` and `--view` to choose its Rec.709 SDR transform. For finished RGB PNG plates or prepared model views use `--input-space rec709` without OCIO options. See [the color contract](color.md).

```sh
for mode in motion defocus video; do
  python -m plate_deblur run --mode "$mode" --source 'plates/take.####.exr' \
    --first 1001 --last 1012 --fps 25 --input-space ACEScg \
    --max-side 480 --strength 0.75 --stabilize --output "review/$mode"
done
python -m plate_deblur.review review/motion review/defocus review/video \
  --slow 4 --output review/compare.mp4
rotoisfun init review/motion.roto --source 'review/motion/plate.####.png' \
  --first 1001 --last 1012 --fps 25
```

The review reopens the original alongside one to three verified runs, applies pixel aspect for viewing and writes a silent MP4. Use only trusted run folders. Keep the same OCIO context. Omit `--slow` to watch at speed. Private `run.json` files include paths, source size and modification time, frame IDs, geometry, color settings, model hashes and mean absolute change. Reviews verify a SHA-256 digest for every restored RGB frame. A source size and time stamp cannot detect all replacements. Never commit the caches, manifests or client frames.

- Input can be a still, `####` or `%04d`. Ranges are inclusive. Supply `--last` for a sequence. Video needs at least two frames. Each output directory must be new. A readback or inference failure discards staged results.
- Use `--mask 'mattes/soft.####.png'` for linear 8- or 16-bit grayscale coverage at stored plate size. White applies the chosen strength, black protects the input. A single file holds throughout. The models see the surrounding plate.
- `--stabilize` averages corrections from adjacent frames after bidirectional DIS flow alignment. It rejects inconsistent motion and color mismatches. Turn it off when a fine edge drags. It cannot detect every cut.
- `--device auto` prefers CUDA, then MPS, then CPU. The video model uses bfloat16 on GPU. Apple Silicon uses float32 rotary math and CPU timestep embeddings. The upstream command is CUDA-only. The adapter loads the pipeline directly.
- Defaults are a 512-pixel long edge, 512-pixel tiles with 96 pixels of overlap and seven frames per video window. Lower tile and overlap together to reduce device memory. Reduce `--window` to lower video memory. Larger tiles give more context. The video pass uses overlapping windows, cosine weights and a fixed seed per frame. It pads then crops back to the input extent. Check tile and window boundaries.
- The model sees stored pixel coordinates. Drafts are resized before the view. A resized project needs coordinate scaling to match the master. PNGs carry the working RGB only. Keep the original frame mapping and aspect from the manifest.

### Source protection

Keep the hidden `.rotoisfun-proxy` marker beside every restored sequence. With a resized view or PNG input, `render --source-rgba` rejects the working copy. To deliver from a reduced draft, scale the shapes to the native grid and relink to the original in a new project. Check tracking at native size.

For a native-size EXR input the workflow also writes a RotoIsFun `manifest.json`. With the exact `plate.####.png` pattern above, `render --format exr --source-rgba --exr-float` verifies the proxy digests and source stamps and reopens the original EXRs. The restored detail pass stays separate. Set `--ocio-python` to the environment above for the render.

## Scene-linear output

After approving motion, run the chosen mode with `--max-side 0 --linear-output` and a fresh destination. The input must be a flat, upright RGB or RGBA EXR with matching data and display windows. Flatten or isolate multipart, deep, overscan and auxiliary channels upstream. Associated alpha is the default. Use `--straight` for unassociated data.

The separate `linear/plate.####.exr` is a conservative detail transfer. The code measures a local change in log display luminance, removes broad shifts, bounds the gain to one stop, then applies the same gain to each source RGB channel. Alpha and zero-coverage pixels remain unchanged. The output preserves negative samples, highlights, origin and pixel aspect. RGB16 previews in this mode show the actual transformed EXR result. Expect differences from an SDR mix and from smaller drafts. Native runs keep several full float images in memory in addition to the model. Start with a short range. Check grain, clipping, masks and timecode before compositing.

## Why these models

The [ECCV 2026 LAformer authors](https://github.com/shallowdream204/LAformer) published [separate single-image and motion checkpoints](https://huggingface.co/shallowdream204/LAformer). The [RealVDeblur paper](https://arxiv.org/abs/2607.20628) and [inference release](https://github.com/OpenImagingLab/RealVDeblur) target real camera and subject motion with a one-step video prior. These choices cover both conservative restoration and a larger generative model with temporal context.

Other candidates have different constraints. [PickMoment](https://github.com/junsung6140/PickMoment) uses a 4B model but its authors mark the project noncommercial. [Refocusing Any Video](https://github.com/aiiu-lab/Refocusing-Any-Video) targets video defocus and requires a separate SVD setup with [additional licensing considerations](https://github.com/aiiu-lab/Refocusing-Any-Video/blob/main/THIRD_PARTY_NOTICES.md). [FideDiff](https://github.com/xyLiu339/FideDiff) targets single-image motion. Only LAformer and RealVDeblur were run here. Benchmark rankings on synthetic blur alone do not predict shot quality.

## Reproduce the checks

```sh
ROTOISFUN_BIN="$BIN" python -m unittest discover -s plate_deblur -v
python skills/rotoisfun-dev/scripts/smoke_plate_deblur.py \
  --bin "$BIN" --mode defocus --models "$ROTOISFUN_DEBLUR_MODELS"
```

The smoke uses actual weights, verifies RGB16 changes and opens a disposable RotoIsFun project. Pass `--reference` followed by ordered Rec.709 RGB16 PNGs to use an independent reference. The test adds a nine-pixel horizontal box, a 3.5-pixel disk or both, and measures mean per-frame RGB PSNR after excluding a 12-pixel border. Video uses the horizontal box. Scores measure recovery of the added blur only. Check the original shot separately for new detail and temporal errors.
