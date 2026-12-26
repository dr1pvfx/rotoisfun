# Rec.709 SDR for models, original RGBA for delivery

Keep two paths through the shot. Use a fixed **100 nit Rec.709 SDR** image for tracking, analysis and inference. Reopen the original pixels for a picture master. Coverage, alpha and other data planes never go through a color transform. This also applies to [grading prep](grading.md), which makes the model copy in memory.

## Start a shot

Install NumPy, OpenImageIO and OpenColorIO in a dedicated Python environment for managed inputs. Movies need FFmpeg and ffprobe. Use the same interpreter for `--ocio-python` and `--grade-python` if it has the grading dependencies. When the former is omitted, the OCIO worker uses the grading interpreter if configured, otherwise `python3`. Both run locally in isolated mode.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy OpenImageIO opencolorio
export ROTOISFUN_GRADE_PYTHON="$PWD/.venv/bin/python"
rotoisfun ocio inspect --source plates/hero.mov
rotoisfun init hero.roto --source plates/hero.mov --first 1001 --input-space "ARRI LogC4"
rotoisfun inspect hero.roto
```

With MCP, inspect the encoding first. The following requests are for `ocio`, then `init` on a confirmed scene-linear plate. Use the actual config returned by inspection.

```json
{"action":"inspect","source":"plates/comp.####.exr","first":1001,"input_space":"ACEScg"}
```

```json
{"project":"comp.roto","source":"plates/comp.####.exr","first":1001,"last":1080,"fps":24,"input_space":"ACEScg","layer":"beauty"}
```

Inspect `model_view`, `source_tags`, `resolved_by`, `recommended_sdr`, any `model_warning`, image parts, channels, alpha convention, aspect and windows. A generic container tag may describe the intended output monitor even when camera RGB is log. An explicit `input_space` from camera reports or the show wins. Do not infer the encoding from brightness or filename.

## How inputs are interpreted

| Input | Treatment before inference |
| --- | --- |
| LogC4, S-Log or another named camera space | Supply the exact scene input from the OCIO config. Use the studio config for camera transforms. |
| ACEScg, ACES2065-1, ACEScct or other scene inputs | Apply the show’s Rec.709 SDR rendering view and BT.1886 display encoding. Keep negative samples and highlights until that transform. |
| EXR | Prefer authored `colorInteropID`, `ocio:colorspace` and valid ACES container metadata. Matching chromaticities alone give a reported scene-linear assumption. Confirm the encoding before a master conversion. Ambiguous EXR and DPX require a declaration. |
| PQ or HLG signal with BT.2020 primaries | Decode to display light, apply a fixed highlight shoulder and compress out-of-gamut colors toward neutral. No frame-by-frame exposure changes. |
| Finished Rec.709 | Keep the SDR signal. There is no second scene rendering transform. Use `rec709` for explicitly finished SDR. |
| sRGB, Display P3, gamma 2.2 or Rec.2020 SDR | Convert display colorimetry to Rec.709. Recognition covers supported video tags, PNG cICP, gamma, sRGB, recognized ICC descriptions and EXIF sRGB. Supply an approved input for other profiles. |
| Ordinary untagged integer stills and movies | Assume display-ready SDR. Confirm untagged camera originals with the source owner. Use explicit input for log. |

The shorthand names `srgb`, `displayp3`, `g22`, `sdr2020`, `pq2020`, `hlg2020` and `rec709` refer to **display** signals. Use scene-referred names for textures or camera signals. A matrix tag alone cannot identify transfer or gamut. The movie decoder uses the recorded matrix and range, with fallback assumptions reported in `source_tags`. It expands YUV at source precision without applying a display curve. Check the decode assumptions and any unusual chroma siting, orientation, VFR or camera RAW upstream. Unsupported YUV matrices require a rendered RGB plate. Model processing of HDR assumes a 1,000 nit HLG reference display or absolute PQ, with 203 nit reference white. The fixed shoulder is an inference choice. Preserve the original HDR for mastering.

By default the studio config resolves to a versioned URI. Pin that URI for repeatability. Select a trusted local config and its LUTs at startup with `--ocio-config /absolute/path/config.ocio`, then use `config:"show"`. Built-in ACES 1.3 and 2.x views differ. The standard choice is `Rec.1886 Rec.709 - Display` with `ACES 1.0 - SDR Video` or `ACES 2.0 - SDR 100 nits (Rec.709)`. If a custom show lacks a clear pair, use `ocio prepare` with both `display` and `view` explicitly. Exposure in stops applies in the scene-linear role on the model branch only. An explicit `target_space` on `ocio prepare` overrides the model view and creates a bounded proxy. Only use such overrides when intended.

## Proxy storage and review

`init` automatically prepares EXR, DPX, tagged HDR, wide-gamut and other managed inputs under a new `PROJECT.model` folder. Untagged standard stills and regular Rec.709 movies may run directly. Force a consistent cached decode with `model_proxy` or `--model-proxy`. A project stores just the working plate. Registered inference helpers see the proxy. The original filenames, input stamps, transforms, proxy digests and mapping stay in a private adjacent manifest. Keep the originals online at the recorded paths. Moving a proxy alone does not move its sources.

For a separate preparation pass use `ocio prepare`. This is also the route for explicit channel mapping, custom show views or a movie trim.

```sh
rotoisfun ocio prepare --source plates/hero.mov --input-space "ARRI LogC4" \
  --movie-start 12 --first 1001 --last 1050 --output views/v01
rotoisfun init hero-trim.roto --source 'views/v01/plate.####.png' --first 1001 --last 1050 --fps 24
```

- A movie decode index of 12 becomes project frame 1001 in this example. Default decode start is zero. Set `last` when the container lacks frame count. Sequence numbers are actual file numbers. Use the returned `init` fields and the correct FPS.
- Choose one part with zero-based `subimage`, one prefix with `layer`, or exact ordered `channels:["left.R","left.G","left.B","left.A"]` with `ocio prepare`. Include A if the source master needs that channel. Flatten deep or volume data upstream.
- Associated RGB is unpremultiplied only for the view. Transparent black stays black. Use `alpha:"straight"` for unassociated RGB or `"ignore"` to process RGB independently. Preserve raw RGB and A in the master.
- The model sees display-window pixels at the original resolution, with moving data windows aligned and missing areas black. Coordinates start at the display’s top left. Non-square pixels stay in stored coordinates. The PNG cache is RGB16. Many readers consume RGB8.
- Review saturated spill, highlights, deep shadows, thin gaps and motion edges. Inspect `above_one` and `below_zero` after processing and before final clipping. Some gamut mappings already bound the signal. Check cuts and mixed look changes. Prepare fresh proxies and reassess after changing the view. Do not apply a second sRGB transfer or a helper's linear input setting. Rebuild old unmanaged projects against the prepared sequence before inference.
- Media and metadata stay within the MCP root. The grading worker also supports explicit read-only media roots. Keep private manifests off public servers.

## Choose a master

For a spline or raster project, use MCP `render` with the following fields to get original RGBA, combined `alpha.A` and named `split.A` channels. A single-channel request keeps just that named mask with RGBA.

```json
{"project":"comp.roto","format":"exr","output":"delivery/v01","source_rgba":true,"exr_float":true,"verify":true,"check_temporal":true}
```

```sh
rotoisfun render comp.roto --format exr --source-rgba --exr-float \
  --output delivery/v01 --verify --check-temporal
```

This checks staged matte samples, verifies proxy digests and source file metadata when recorded, then reopens the original images or movie frames. Source geometry and overscan take precedence. Changes to the cache or missing originals stop publication. A metadata stamp cannot detect a file replacement with identical size and modification time. The final EXRs are read back before publication. Half float rounds samples. Use 32-bit float to preserve decoded float values. Movie decoding always includes unpacking and any YUV-to-RGB conversion.

For matte-only `render`, leave `source_rgba` off. Use the returned `render` fields to carry the display origin and pixel aspect (`--exr-origin -20 7 --pixel-aspect 1.2`). For `grade_prep`, the default `mode:"source"` includes original RGBA. Use `mode:"masks"` for the masks-only Resolve brief. Use `mode:"convert"` for a deliberately transformed RGB master. None of these delivery choices changes model input.

References include [ACES output transform selection](https://docs.acescentral.com/system-components/output-transforms/implementer-notes/), [ITU-R BT.2408 HDR production guidance](https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-BT.2408-6-2023-PDF-E.pdf#page=8), [OpenEXR metadata consistency checks](https://openexr.com/en/latest/bin/exrinfo.html) and the [OCIO built-in configs](https://opencolorio.readthedocs.io/en/latest/configurations/aces_cg.html).
