# CorridorKey 2.0

Use this optional local helper for a green or blue screen. It attaches soft coverage as an editable raster layer in the shot. Preserve fractional alpha for hair, reflections and motion blur. Trace a separate solid region only when the brief needs editable vector geometry.

## Set up the model

1. Follow the [CorridorKey 2.0 setup instructions](https://github.com/nikopueringer/CorridorKey2.0#setup) on a compatible NVIDIA workstation. The upstream runtime uses CUDA-enabled PyTorch and FFmpeg. Check the [Hugging Face model card](https://huggingface.co/nikopueringer/CorridorKey2.0) and supply authorized weights and foundation models locally. Review the [upstream license](https://github.com/nikopueringer/CorridorKey2.0/blob/master/LICENSE) and [third-party notices](https://github.com/nikopueringer/CorridorKey2.0/blob/master/THIRD_PARTY_NOTICES.md) before research use.
2. Set `CORRIDORKEY_HOME` to that checkout, containing `infer.py`. The bridge checks `venv`, then `.venv`, then falls back to its own Python interpreter. Use Python 3.10+ for the bridge. It downloads nothing and calls the separate CLI as a subprocess.
3. Register the trusted [helper](../helpers/corridorkey2.py) at startup. The example uses a POSIX shell in the rotoisfun checkout. For MCP, set the same environment variable on the server and put the same `--register` argument before `mcp`. Keep source frames and hints under the chosen MCP root.

```sh
export CORRIDORKEY_HOME=/path/to/CorridorKey2.0
rotoisfun init shot.roto --source '/plates/green.####.exr' --first 1001 --fps 24
rotoisfun --register "corridorkey2=$PWD/helpers/corridorkey2.py" assist shot.roto \
  --revision 0 --helper corridorkey2 --id key --channel hero \
  --options '{"linear":true}'
rotoisfun preview shot.roto --frame 1001 --channel hero --view alpha --output hero.png
```

For an existing shot, skip initialization and use the revision from `rotoisfun inspect shot.roto`. Check first, middle and last frames, plus crossings, fine edges and the fastest motion. Correct selection errors with better hints or vector holdouts. Review the result on contrasting backgrounds.

## Input and options

The bridge accepts a local movie, a still or a numbered EXR, PNG or JPEG sequence. It stages exactly the requested sequence frames in a private directory using symbolic links, with a copy fallback. A movie starts at decoded frame zero, which corresponds to the project's first frame.

| Option | Use |
| --- | --- |
| `linear` | Set to `true` for scene-linear frame sequences, especially linear EXR. Omit for display-coded media. Convert log or wide-gamut inputs upstream as needed. |
| `hint_first_frame` | Absolute path to a first-frame matte. Use white subject and black background, or a suitable alpha channel. |
| `hint_video` | Absolute path to a synchronized full-length matte movie. Choose one hint type. |
| `hint_quality` | Number from 0 to 1. Start lower for rough hints and higher for reviewed mattes. |
| `no_carry_hint` | Set to `true` when every frame of the supplied hint video should guide the result without feedback. |
| `low_vram` | Set to `true` to trade extra disk I/O for lower GPU memory use. |

Example options for a rough first-frame hint on display-coded footage follow the [upstream inference guidance](https://github.com/nikopueringer/CorridorKey2.0#choosing-an-inference-mode).

```json
{"hint_first_frame":"/plates/subject.png","hint_quality":0.75,"low_vram":true}
```

The bridge requests RGBA EXR cutouts, verifies a contiguous zero-based output sequence, then renames files to match project frame numbers. The Rust host reads their alpha. It preserves the EXRs in the project's `.rotoisfun/` directory, so include this directory when moving the shot and budget disk for full RGBA. RGB is a generated foreground and may contain information from the plate.

Run `python3 tests/test_corridorkey2.py` for simulated adapter tests. Real model inference requires the separate upstream environment.
