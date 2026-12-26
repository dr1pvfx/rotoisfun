# rotoisfun

Animated Bézier rotoscoping for artists and their agents. A Rust executable runs the CLI, a native stdio MCP server and a local browser workspace. All three edit the same versioned `.roto` file.

> Rotoscope the cyclist in plate.mov from frame 1001. Keep the rider and bike on separate mattes. Cut out the foreground fence, keep the gaps between spokes open and match the motion blur. Deliver the editable project, split EXRs and a Nuke script. Flag uncertain frames.

Give a vision-capable agent the [rotoisfun skill](skills/rotoisfun/SKILL.md) and access to the footage. The agent interprets the assignment, inspects actual images, operates the tools, checks the results and chooses corrections. The core works offline without model weights. Text-prompted segmentation, box tracking and neural screen keying are optional local helpers.

## Build from source

Use a current stable Rust toolchain. Install FFmpeg and ffprobe on PATH for video and DPX. There are no prebuilt releases, model files or sample plates in this repository.

```sh
git clone https://github.com/dr1pvfx/rotoisfun.git
cd rotoisfun
cargo install --locked --path .
rotoisfun --help
```

Try an animated two-channel project with no extra downloads. Open the private loopback URL printed by the last command, choose **Matte** and scrub the timeline.

```sh
cp examples/pendulum.roto demo.roto
rotoisfun render demo.roto --format exr --output demo-exr --samples 8 --shutter 0.5
rotoisfun serve demo.roto
```

The [workspace guide](docs/workspace.md) covers pen and tangent editing, marquee selection, transform handles, onion skins, retiming, channel previews, undo and stale-save recovery. Unsaved drafts approximate vector coverage. Save to view the Rust composite, including raster layers.

## Connect an agent

For a project-scoped MCP service, use an absolute path to the executable and a directory containing the shot and its media. Adjust the paths before adding this entry to an MCP client.

```json
{
  "mcpServers": {
    "rotoisfun": {
      "command": "/absolute/path/to/rotoisfun",
      "args": ["--threads", "6", "mcp", "--root", "/absolute/path/to/shots"]
    }
  }
}
```

For Codex, run these from the checkout with your actual shot directory. The symlink keeps the skill up to date with the checkout.

```sh
mkdir -p "$HOME/.codex/skills"
ln -s "$PWD/skills/rotoisfun" "$HOME/.codex/skills/rotoisfun"
codex mcp add rotoisfun -- "$(command -v rotoisfun)" mcp --root /absolute/path/to/shots
```

Start a new session and give it the brief above, prefixed with `$rotoisfun`. Clients without a skill loader can call `guide` with `workflow`, `tools` or `practice` as the section. CLI-only agents can use `rotoisfun guide tools` and `rotoisfun schema edits`. The [agent recipes](skills/rotoisfun/references/tools.md) include a complete cubic key and examples of plate review, motion work, mask import, QC and delivery. The [practice guide](skills/rotoisfun/references/roto-practice.md) includes the training references.

| Task | Tools |
| --- | --- |
| Understand the brief and inspect visual evidence | `init`, `inspect`, `preview`, `guide` |
| Build, track and correct a matte | `apply`, `track`, `trace` |
| Discover or invoke installed helpers | `models`, `assist` |
| Check a range and deliver | `qc`, `render`, `export` |

## Work from the terminal

```sh
rotoisfun init shot.roto --source plate.mov --first 1001 --brief "Visible red sign. Exclude the post."
rotoisfun preview shot.roto --view plate --frame 1001 --output start.png
```

For a numbered sequence use `--source 'plate.####.exr' --first 1001 --last 1080 --fps 24`. The plate can also be a still. JPEG, PNG, TIFF, WebP, BMP and RGB(A) EXR have native readers. Movie frame zero maps to the project's first frame. Review images and the built-in tracker use 8-bit RGB. Make a display-ready proxy at identical dimensions for log or HDR review when needed.

Substitute the sign's actual coordinates for this example. The revision is returned by each edit. The tracker estimates translation from local detail, respects manually keyed anchors and reports low confidence or early stops. Use only a range inside the shot.

```sh
rotoisfun apply shot.roto --revision 0 --json '[
  {"op":"polygon","id":"sign","channel":"hero","frame":1001,
   "points":[[230,130],[550,110],[565,345],[240,365]],"feather":1}
]'
rotoisfun track shot.roto --revision 1 --id sign --from 1001 --to 1010 --search 40
rotoisfun inspect shot.roto --id sign --frame 1005
rotoisfun preview shot.roto --view overlay --frame 1005 --max 0 --samples 8 --output edge.png
rotoisfun qc shot.roto --channel hero --samples 8
```

Review and refine the full shot before exporting. A coverage scan flags suspicious changes. It cannot recognize a wrong subject, matte chatter or missed hair.

## Helpers and model downloads

Run `rotoisfun models` for the machine-readable catalog and available registrations. Registration identifies an executable. It does not check the runtime, GPU or weights. Review each publisher's terms and access requirements before using a model.

| Helper | Use | Setup and weights |
| --- | --- | --- |
| `chroma` | Rough green or blue dominance key | Built in |
| `guided` | Refine a matte against plate luminance | Built in |
| `sam3` | Segment matching objects from text | [Setup](docs/sam.md) · [SAM 3 weights](https://huggingface.co/facebook/sam3/tree/main) |
| `sam2` | Follow an instance from a box | [Setup and all sizes](docs/sam.md) · [SAM 2.1 Large](https://huggingface.co/facebook/sam2.1-hiera-large/tree/main) |
| `corridorkey2` | Green or blue screen, soft alpha, optional hints | [Setup](docs/corridorkey.md) · [CorridorKey 2.0 weights](https://huggingface.co/nikopueringer/CorridorKey2.0/tree/main) |
| External masks | Import PNG or RGBA EXR sequences | [Sammie-Roto](https://github.com/Zarxrax/Sammie-Roto) · [MatAnyone weights](https://huggingface.co/PeiqingYang/MatAnyone/tree/main) |

[Extend the tool with an executable](docs/helpers.md) in any language. Helpers are registered explicitly at startup. No shell is exposed to MCP. Raster layers preserve fractional coverage. Vectorization follows the largest exterior and needs separate work for holes, fine hair, disjoint parts and changing topology.

## Deliver

```sh
rotoisfun render shot.roto --output delivery/png --format png --samples 8 --shutter 0.5
rotoisfun render shot.roto --output delivery/exr --format exr --samples 8 --shutter 0.5
rotoisfun export shot.roto --output delivery/shot.nk
rotoisfun export shot.roto --output delivery/shot.py --samples 8 --shutter 0.5
```

* **PNG** writes straight white RGBA16 with linear coverage in alpha. Choose a split with `--channel hero`.
* **OpenEXR** writes premultiplied white RGBA half with combined alpha and named planes such as `hero.A` unless one channel is selected.
* **Nuke** receives a native `.nk` graph with editable Roto curves, animated Grade and Blur approximations, per-channel outputs and Read nodes for baked rasters. Set host motion blur in Nuke.
* **Flame** receives a Python Batch builder with combined and split EXR sequences. Running it in Flame creates a new group and saves a native `.batch`. It hands off rendered clips. Editable GMask geometry is outside this exporter.

Follow the [host handoff guide](docs/hosts.md) and keep the generated media directories with the scripts. Commercial host validation and live inference with third-party checkpoints are pending. The automated tests use file checks, simulated hosts and predictor doubles.

## Parallel jobs and project files

Use one `.roto` per shot and a fresh output directory per render. One MCP server can process independent calls concurrently. The Rayon pool shares CPU work across frames and scanlines. Limit it with `--threads` when running several processes. Each helper invocation can load a separate model, so size GPU concurrency accordingly.

[Format and concurrency details](docs/format.md) cover coordinate conventions, frame numbering, per-channel operations, local media paths, atomic saves and stale revisions. Treat the MCP root as a trusted local shot directory. Keep executable helpers separate from writable shots. Use ordinary OS isolation for untrusted projects or code.

## Verify a build

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
python3 -m unittest discover -s tests -p 'test_*.py'
```

Python helper tests use NumPy and Pillow. FFmpeg enables movie tests. The [optional browser test](docs/workspace.md#optional-browser-test) exercises live interaction and concurrent editing. For an end-to-end speed measurement, render the sample at full resolution and read the reported frame count, seconds and throughput. Compare like formats and sample counts on the same machine.
