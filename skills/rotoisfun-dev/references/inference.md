# Configure or extend inference

All routes produce a raster via `assist`. Choose a named profile for a compatible server or a registered executable for a custom runtime. Read `docs/backends.md` for the current transport contract and `docs/helpers.md` for the executable contract. Start with `BIN` set to the absolute path of the tested build and run commands at the checkout root.

## ComfyUI

1. Inspect `examples/backends/profiles.json` and its sibling API graphs. Copy the set into an operator-owned directory outside the shot root. Preserve relative workflow paths or set absolute ones. Update the server URL for the user's instance. Only use trusted graphs and node packages.
2. Set `PROFILES` to the absolute path of that copy. Confirm discovery with no server requests.

```sh
"$BIN" --backends "$PROFILES" models
python3 skills/rotoisfun-dev/scripts/smoke.py --bin "$BIN" \
  --backends "$PROFILES" --expect comfy-smoke --expect comfy-birefnet
```

3. When authorized to queue a synthetic job, run the graph without model weights. It extracts the red channel and must return the square exactly. The smoke script creates its own local plate. ComfyUI can retain uploaded files and generated results.

```sh
python3 skills/rotoisfun-dev/scripts/smoke.py --bin "$BIN" \
  --backends "$PROFILES" --probe comfy-smoke --expect-square
```

4. Add a profile with a unique name. Use an API-format graph keyed by node ID. Match its image input, saved output, component and named option bindings. Keep the chosen model and file paths under operator control. Expose only intended parameters to `assist`. Confirm that required nodes and weights exist on the server. An output mask must match the source frame dimensions. Check opacity direction and any resizing or padding with a known test frame.
5. To test an installed model, replace `--probe comfy-smoke --expect-square` with `--probe PROFILE` and any required `--options '{"name":"value"}'`. Adjust `--timeout` in seconds if the server needs longer. A real semantic model may reasonably produce an empty square test. Validate its quality with relevant, permitted media.

## Hosted API

Review `examples/backends/cloud.json` for a JSON endpoint and `examples/backends/removebg.json` for multipart uploads with a custom API key header. Configure an approved HTTPS URL, fixed model fields, permitted option names and returned mask component. Use `token_env` for the name of the credential variable. The default is Bearer authentication. Check that the launching client can supply it. The JSON example host is a placeholder. Set `allow_remote` only for an authorized remote destination.

Compare the provider's actual request and response with `docs/backends.md`. A different wire format, polling protocol or video model may need a custom adapter. Test discovery using `--expect NAME`. Use `--probe NAME` only after confirming the destination and any cost. A timeout can leave a job running remotely. Inspect its state before repeating an upload. Never put tokens, URLs or local file paths in agent-provided options.

## Local and custom helpers

For SAM 2, SAM 3 and CorridorKey 2 follow `docs/sam.md` and `docs/corridorkey.md`. Keep weights outside the checkout. Use separate environments and an executable wrapper with a fixed interpreter for conflicting dependencies. Set `HELPER` to an absolute executable path.

```sh
python3 skills/rotoisfun-dev/scripts/smoke.py --bin "$BIN" \
  --register "my-model=$HELPER" --expect my-model
```

For a new local model, copy the [executable starter](../assets/matte_adapter.py) into a trusted location. It reads JPEG and PNG stills or sequences and writes linear grayscale PNG16. Activate a Python 3.9+ environment with NumPy and Pillow. Check the original red-channel predictor before replacing `prepare` with code that loads the model once and returns a per-frame function.

```sh
adapter="$(mktemp -d "$HOME/roto-adapter.XXXXXXXX")"
python3 -m venv "$adapter/.venv"
. "$adapter/.venv/bin/activate"
python3 -m pip install numpy pillow
HELPER="$adapter/matte_adapter.py"
cp skills/rotoisfun-dev/assets/matte_adapter.py "$HELPER"
chmod +x "$HELPER"
python3 skills/rotoisfun-dev/scripts/smoke.py --bin "$BIN" \
  --register "starter=$HELPER" \
  --probe starter --expect-square
```

For a persistent MCP launch, use an executable wrapper that invokes the adapter with the absolute path to this environment’s Python. A desktop client may have a different PATH.

For a new executable use the JSON protocol in `docs/helpers.md`. Inspect `helpers/_roto_sam.py` for decoding and path checks. Read one request on stdin with `project`, `options` and `output`. Resolve individual input frames within `ROTOISFUN_ROOT` when present. Reject unknown options. Pass only needed pixels and approved fields to an external process or provider. Avoid shell evaluation. Write one source-sized matte per inclusive project frame in the assigned directory, then return one JSON object with `source` and `component`. Use stderr for redacted diagnostics and exit nonzero on any failure. A stateful video model can retain context inside this single process for the shot.

## Use from either surface

Use the same global flags when registering MCP and invoking the CLI. Each profile is selected by its name in `helper`. The app uses one revision for the whole operation. An authorized call may process every frame of the project.

```sh
"$BIN" --backends "$PROFILES" inspect shot.roto
"$BIN" --backends "$PROFILES" assist shot.roto --revision 0 \
  --helper comfy-birefnet --id subject-v1 --channel subject --options '{"resolution":1024}'
```

For MCP call `assist` with an object. Replace the revision in either example with the current one and choose an unused ID.

```json
{"project":"shot.roto","revision":0,"helper":"comfy-birefnet","id":"subject-v1","channel":"subject","options":{"resolution":1024}}
```

Run `matte_check` on that channel and inspect edge crops, including partial coverage. Keep the hidden `.rotoisfun/` directory with the shot. Profile changes take effect after server restart. If a new native transport is required, follow the [development reference](development.md) and test with local fixtures before live calls.


## Multi-model and geometry workflows

Use the native `fuse` command for combining named matte channels or generating a three-level trimap. See `docs/fusion.md` and `docs/vitmatte.md` for a new refiner. Evaluate integrated results on both temporal consistency and fine-detail retention. Keep individual inputs so a failing stage can be isolated.

Register geometry solvers separately with `--surface-solver NAME=EXECUTABLE`. The process receives explicit local shot, frame range, rate and output arguments. Geometry uses the stable JSON format in `docs/surface.md`. Follow `docs/gnm.md` for a perspective head or `docs/face-mesh.md` for a lightweight proxy. Check `models.surface_solvers` and verify on a short sequence before a long fit. Avoid reporting an estimated face projection as a world-space matchmove.
