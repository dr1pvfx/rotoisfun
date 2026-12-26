# Matte inference backends

Choose how to run inference when starting rotoisfun. The same Rust build supports local tools, ComfyUI servers and synchronous HTTP inference APIs. With no profiles configured the native tools work offline.

| Use case | Start here |
| --- | --- |
| Test a local ComfyUI connection without weights | [Channel round trip](../examples/backends/comfy-smoke.json) |
| Run a foreground model on ComfyUI | [BiRefNet graph](../examples/backends/comfy-birefnet.json) |
| Use a JSON inference endpoint | [HTTP profile template](../examples/backends/cloud.json) |
| Upload a PNG as multipart form data | [remove.bg example](../examples/backends/removebg.json) |
| Carry state through a video, call an SDK or poll a provider-specific job | [Executable helper contract](helpers.md#build-an-adapter) |

**Each network profile sends an 8-bit RGB PNG per frame.** [Trimap refiners](#use-a-trimap-refiner) also receive a grayscale guide. An `assist` call processes the entire project range. Test a new backend on a disposable one-frame project first. Check that the selected server, workflow, data retention and per-frame costs are authorized for the shot before submitting real footage. A local ComfyUI server can itself run nodes that contact other services. Both profile types require one result PNG per frame matching the submitted dimensions. The response PNG size limit is 8 bytes per plate pixel plus 1 MiB, capped at 128 MiB.

## Connect a local ComfyUI server

Start ComfyUI separately. The [example profiles](../examples/backends/profiles.json) use `http://127.0.0.1:8188/api`. Include the `/api` prefix to avoid [ComfyUI’s deprecation warning for unprefixed requests](https://github.com/Comfy-Org/ComfyUI/blob/master/server.py). From the checkout, set `profiles` to your own copy if the server address differs. Workflow paths are relative to the profiles file. The examples below assume the binary is on PATH and that the destination is new.

```sh
profiles="$PWD/examples/backends/profiles.json"
rotoisfun --backends "$profiles" models
mkdir -p delivery/comfy-check
rotoisfun preview examples/pendulum.roto --frame 1006 --view alpha \
  --max 512 --output delivery/comfy-check/plate.png
rotoisfun init delivery/comfy-check/test.roto --source delivery/comfy-check/plate.png --first 1006
rotoisfun --backends "$profiles" assist delivery/comfy-check/test.roto \
  --revision 0 --helper comfy-smoke --id check --channel test --options '{"channel":"red"}'
rotoisfun preview delivery/comfy-check/test.roto --frame 1006 --view alpha \
  --channel test --output delivery/comfy-check/result.png
```

The smoke graph extracts the [red channel](https://docs.comfy.org/built-in-nodes/ImageToMask) of the synthetic grayscale plate, converts the mask to an image and saves it. The ring and marker should reappear in the result. This checks transport and dimensions. It needs no learned weights.

For foreground extraction, check the server's [Load Background Removal Model](https://docs.comfy.org/built-in-nodes/LoadBackgroundRemovalModel) and [Remove Background](https://docs.comfy.org/built-in-nodes/RemoveBackground) nodes. The example uses [BiRefNet v2 DIS5K](https://huggingface.co/Comfy-Org/BiRefNet-v2/blob/main/background_removal/birefnet_v2_dis5k_bf16.safetensors). Review the model terms and put the file in `ComfyUI/models/background_removal/` on the **server**. Refresh the model list there. Work on a new project or use the revision from `inspect`.

```sh
rotoisfun --backends "$profiles" assist shot.roto --revision 0 \
  --helper comfy-birefnet --id person --channel subject --options '{"resolution":1024}'
rotoisfun matte-check shot.roto --channel subject --compact --plate-edges
```

BiRefNet estimates foreground per image. Keep the output soft, check hair and occlusion boundaries, then run [temporal review](temporal.md). If a model needs the previous frame's state, use a helper that processes the whole sequence.

## Give the same profiles to MCP

Pass the operator's file to the server once at startup. Keep configuration and credentials outside the writable shot tree.

```sh
rotoisfun --backends /absolute/path/profiles.json mcp --root /absolute/path/shots
```

Call `models` with `{}` to discover profile names, kinds, options and whether the endpoint is remote. This inventories configuration offline. It cannot certify server readiness or model availability. Call `inspect` on the project to get its current revision. An example `assist` call for a fresh shot follows.

```json
{
  "project": "shot.roto",
  "revision": 0,
  "helper": "comfy-birefnet",
  "id": "Foreground estimate",
  "channel": "subject",
  "options": {"resolution": 1024}
}
```

The result is a raster layer. Keep its adjacent `.rotoisfun/` folder. Review the saved data locally without keeping the service online. Each new helper pass adds a layer, so compare alternatives in separate project copies to keep the master alpha clean. On an error or revision conflict the current call leaves no new attached layer. Requests that already reached a service may still run, incur charges or leave uploads and results on that service.

## Add a model or workflow

1. Start with a trusted working graph on the chosen ComfyUI server. Include one [Load Image](https://docs.comfy.org/built-in-nodes/LoadImage) for the plate. Convert a MASK to grayscale with [Mask to Image](https://docs.comfy.org/built-in-nodes/MaskToImage) and end with [Save Image](https://docs.comfy.org/built-in-nodes/SaveImage). Return one full-resolution image on that output node per job. Disable cropping, padding and batch output.
2. Use [Export (API)](https://docs.comfy.org/development/deploy/overview) and inspect the JSON. Each node ID maps to an object with `class_type` and `inputs`. Keep the API graph alongside the trusted profile file.
3. Duplicate a profile under a unique helper name. Use 1–128 ASCII letters, digits, dots, underscores or hyphens. Set `workflow`, `input_node` and `output_node` to match the graph. Use string node IDs. The client fills the input node's `image` from the upload and selects the output node's image from job history.
4. Expose only intended scalar controls with `bindings`. For example `{"text":["12","prompt"]}` lets the caller set `options.text` on node 12's existing string input `prompt`. Keep graph links, file paths and network destinations operator-controlled. Restart MCP to load the new profiles.

rotoisfun calls the [ComfyUI server routes](https://docs.comfy.org/development/comfyui-server/comms_routes) by appending `upload/image`, `prompt`, `history/{prompt_id}` and `view` to the configured base URL. For a server mounted at `https://studio.example/comfy/api`, the first request is `POST /comfy/api/upload/image`. The client preserves that prefix for every subsequent request. A third-party managed deployment with different job, storage or authorization routes may need a gateway or a custom helper.

## Add an HTTP API

Use `kind: "http"` and the complete prediction URL. Edit a personal copy of [cloud.json](../examples/backends/cloud.json). Its placeholder URL is deliberately invalid. Profiles can coexist in one `profiles` object. For example, with `options: ["text"]` and `fields: {"model":"portrait-v1"}`, the default JSON request body for one frame looks like this.

```json
{"model":"portrait-v1","text":"foreground person","image":"<base64 PNG>"}
```

- **Send** static `fields` and caller-supplied scalar options as top-level fields. The PNG goes in `image_field` (default `image`). Set `multipart: true` for a file part and scalar text form fields.
- **Receive** a PNG response or a JSON object containing its base64 bytes in `mask_field` (default `mask`). Output dimensions must match the plate. Set `component` to `luma` for grayscale masks, `alpha` for RGBA cutouts, or the intended `red`, `green` or `blue` plane.
- **Authenticate** by setting `token_env` to the name of a variable supplied to the CLI or MCP process by the user's environment or secret manager. The default is bearer authentication. Set `token_header` for a raw API key in a custom header. Keep credentials out of prompts, URLs, profiles, projects and source control.
- **Authorize the destination** through the profile. Loopback can use plain HTTP. Remote endpoints require HTTPS and explicit `allow_remote: true`. Use a URL without credentials, query or fragment. The client bypasses proxy environment variables, refuses redirects and does not retry failed submissions. Set `timeout_seconds` per frame between 1 and 3600, with 120 as the default. Jobs that exceed this limit may continue server-side.

The [remove.bg example](../examples/backends/removebg.json) uses the [vendor's image upload API](https://www.remove.bg/api) with `X-Api-Key`, a multipart `image_file` and an RGBA PNG. This is a separate, optional paid-service template. Review the current API and account limits first. Downscaled results fail the resolution check. The local test suite exercises both HTTP examples with synthetic server responses. Live accounts and checkpoints need independent verification.

## Use a trimap refiner

For a model that accepts both RGB and a trimap, register a second input in the startup profile. These examples assume you supply a working ComfyUI API graph named `refiner.json` or a local HTTP endpoint that accepts two PNGs.

```json
{
  "profiles": {
    "comfy-refiner": {
      "kind": "comfyui", "url": "http://127.0.0.1:8188/api",
      "workflow": "refiner.json", "input_node": "1", "trimap_node": "5",
      "output_node": "4", "component": "luma"
    },
    "http-refiner": {
      "kind": "http", "url": "http://127.0.0.1:9000/refine",
      "image_field": "image", "trimap_field": "guide_png", "component": "luma"
    }
  }
}
```

- **ComfyUI** uploads two files for one job per frame. Set `trimap_node` to a second [Load Image](https://docs.comfy.org/built-in-nodes/LoadImage) node. Connect its IMAGE output to the model's guide input. If the graph needs a MASK, use [Image to Mask](https://docs.comfy.org/built-in-nodes/ImageToMask) on the red channel. The grayscale guide has no alpha channel.
- **HTTP** puts the guide in `trimap_field` as base64 in JSON, or as a second PNG file part with `multipart: true`. Give this field a distinct name from `image_field`, static fields and options.

Check `models` for `"trimap": true` on the chosen backend. The [refinement pipeline](refinement.md) generates the guide from the previous matte and binds it automatically. Cropping and padding apply to both inputs. Pass this request to MCP `refine` for a project with an existing `subject` channel.

```json
{
  "project": "shot.roto", "base": "subject", "output": "review",
  "recipe": {
    "passes": [{"mode": "model", "inference": {"helper": "comfy-refiner"}}]
  }
}
```

For standalone `assist`, supply `"options": {"trimap": "guide"}` where `guide` is the project raster **ID**. The raster can be disabled. It must use `luma`, cover the project range and contain plate-sized grayscale PNG8 images with only 0 (background), 128 (unknown) and 255 (foreground). The client checks every frame and its path before uploading, then re-encodes the pixels without filenames, metadata or raster IDs. Profiles without a second input reject the reserved `trimap` option.

## Test a backend change

```sh
cargo build --locked
python3 -B -m unittest discover -s tests -p test_backends.py
```

The tests launch a private loopback server and exercise the real CLI and stdio MCP. They check discovery, workflow inputs, job polling, PNG and JSON transport, error cleanup, option boundaries and credential handling. They do not download models or submit jobs to public services.
