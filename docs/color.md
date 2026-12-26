# Managed plates and linear mattes

Use the MCP tool `ocio` or the matching CLI before `init` for scene-linear EXRs, ACES, log or a show view. **The working plate is a display proxy.** Keep the original media and its processing manifest. Link the final alpha to the original in the compositor. Direct EXR reads remain available for unmanaged RGB, with a warning in the shot inventory. They can clip both highlights and negative values on the way to RGB8.

## Set up once

Install the optional Python stack in a dedicated environment. The Rust executable embeds the bridge. It runs only for this tool. Other workflows need none of these packages.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy OpenImageIO opencolorio
rotoisfun --ocio-python "$PWD/.venv/bin/python" ocio inspect
```

Set `--ocio-python` in the MCP launch arguments too. The default executable is `python3` in isolated mode. On Windows use the environment's python.exe. To use a studio config, launch with `--ocio-config /absolute/path/config.ocio` and request `"config":"show"`. Approve the config, LUTs and context variables together. The server accepts built-in `ocio://` names or this one startup config. Media stays inside the MCP root. The optional helper runs locally.

## Inspect the actual source

```json
{"action":"inspect","source":"plates/comp.####.exr","first":1001,"config":"ocio://default"}
```

Omit `source` to discover configs and transforms alone. Use the returned **resolved config** on the next call. The default changes with the OCIO release. Check roles, displays, views, part numbers, layers, names, data and display windows, alpha association, pixel aspect and available metadata. Confirm the input encoding with the show. ACEScg is linear AP1, ACES2065-1 is linear AP0, and ACEScct is a log encoding. An EXR suffix cannot establish the transform. Never process alpha, normals, depth, UV, Cryptomatte or IDs as picture RGB.

## Prepare a fresh proxy

This example uses the ACES 2.0 CG config available with OCIO 2.5 and newer. Use the actual display/view pair and config from inspection. For OCIO 2.4 the ACES 1.3 CG config can offer `ACES 1.0 - SDR Video` instead.

```json
{
  "action":"prepare","source":"plates/comp.####.exr","first":1001,"last":1080,
  "config":"ocio://cg-config-v4.0.0_aces-v2.0_ocio-v2.5",
  "input_space":"ACEScg","display":"sRGB - Display",
  "view":"ACES 2.0 - SDR 100 nits (Rec.709)","exposure":0,
  "subimage":0,"alpha":"associated","output":"views/v01"
}
```

```sh
rotoisfun ocio inspect --source 'plates/comp.%04d.exr' --first 1001
rotoisfun ocio prepare --source 'plates/comp.%04d.exr' --first 1001 --last 1080 \
  --config 'ocio://cg-config-v4.0.0_aces-v2.0_ocio-v2.5' --input-space ACEScg \
  --display 'sRGB - Display' --view 'ACES 2.0 - SDR 100 nits (Rec.709)' --output views/v01
rotoisfun init comp.roto --source 'views/v01/plate.####.png' --first 1001 --last 1080 --fps 24
```

- Set `layer:"beauty"` for beauty.R/G/B/A or provide exact ordered `channels:["left.R","left.G","left.B","left.A"]`. Choose one part with zero-based `subimage`. A three-channel mapping reads RGB only.
- `associated` unpremultiplies before the view when an associated alpha is present. Zero-coverage pixels become black. Use `straight` for already unassociated RGB or `ignore` to keep RGB independent of alpha. Neither option multiplies it. Original A stays in the source.
- Exposure is in stops in the config's scene-linear role. Use one view across a continuous shot. For an alternate model encoding choose `target_space` instead of the display and view. Both outputs are bounded viewing proxies. Never use a proxy as an HDR master.
- Inspect highlights, saturated spill, deep shadows, thin gaps and motion edges. Try a second fixed exposure in a new directory if the chosen view crushes detail. Compare `above_one` and `below_zero`, counts of RGB components outside the proxy range after processing. Do not apply a second sRGB transfer, a linear helper setting or a second display LUT to a display-ready proxy.
- Supply the inclusive last frame for a sequence, even for one member. The tool checks all paths, accepts up to 100,000 frames per request and refuses missing frames, non-finite color samples, deep/volume data, unnormalized orientation and inconsistent geometry or selected channels. Flatten deep plates upstream. Moving data windows are allowed. The output covers the display window, with missing areas black and overscan outside the display omitted. Use a larger agreed display window upstream if the job needs overscan.
- The manifest keeps frame mapping, source paths, SHA-256 of each proxy, the exact transform and cache IDs, window coordinates and sample ranges. Keep it private with the shot. Preserve the same directory structure when moving the working shot.

## Solve and deliver

Use the returned `init` fields with a project path, the correct FPS and brief. Assess this plate again after any view change. The RGB16 PNGs retain the transformed image before the 8-bit preview, tracker and many model inputs. Prompts, shapes and anchor tests are relative to the **top left of the display window**. Keep stored-pixel coordinates on anamorphic plates. A pixel-aspect tag does not desqueeze the agent's preview.

Pass the returned `render` fields to MCP `render` for EXR. For example, for an offset canvas and non-square pixels use

```json
{"project":"comp.roto","format":"exr","output":"matte/v01","exr_float":true,
 "exr_origin":[-20,7],"pixel_aspect":1.2,"verify":true,"check_temporal":true}
```

The CLI equivalents are `--exr-float --exr-origin -20 7 --pixel-aspect 1.2 --verify`. Defaults are half, origin zero and square pixels. Use the source display origin, not the changing crop. EXR writes one flat part with full-canvas data and display windows, premultiplied white RGBA and named `split.A` planes. A selected channel writes RGBA only. Matte values are linear coverage. No view is baked into them. `verify` decodes every file, comparing the windows, aspect, sampling, plane names, type and every sample after the chosen precision. Check the original plate and the master together in the host. A correct round trip alone says nothing about subject choice.

See the [ACES encoding overview](https://docs.acescentral.com/encodings/overview), [ACEScg specification](https://docs.acescentral.com/specifications/acescg), [OCIO built-in configs](https://opencolorio.readthedocs.io/en/latest/configurations/aces_cg.html), [OpenEXR technical introduction](https://openexr.com/en/latest/TechnicalIntroduction.html) and [OpenImageIO image API](https://openimageio.readthedocs.io/en/stable/imageioapi.html).
