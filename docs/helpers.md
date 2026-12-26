# Extend rotoisfun

## Import a mask sequence

[Sammie-Roto](https://github.com/Zarxrax/Sammie-Roto) can export PNG masks. Export at plate resolution, check the first frame and rename or remap the files to the project numbering. For [MatAnyone](https://github.com/pq-yang/MatAnyone), export its human matte as a matching image sequence. These tools use file interchange. They do not have to run in the same environment as rotoisfun.

```sh
rotoisfun apply shot.roto --revision 0 --json '[
  {"op":"raster","raster":{"id":"rough","channel":"hero","first":1001,"last":1080,
    "source":"masks/alpha.####.png","component":"luma"}}
]'
```

For a white RGBA image with variable opacity use `alpha`. For grayscale pixels use `luma`. The color components `red`, `green` and `blue` also work. A single still is held for the specified range. The first file is checked on import. Run `qc` for the rest. Keep the original media available.

For a solid contour, test the largest exterior at sparse poses before adding many keys. The tracer walks pixel boundaries, resamples the perimeter and rotates correspondence to minimize travel from the previous key. An empty frame stops the operation. Trim the range or split the track. `--mute-raster` disables the original while preserving its reference.

```sh
rotoisfun trace shot.roto --revision 1 --raster rough --id outline --points 40 --step 5 --mute-raster
```

## Native helpers

For even green or blue screens, start with a soft transition between two color-dominance thresholds in normalized RGB. Verify the subject's own clothing or reflections did not disappear.

```sh
rotoisfun assist shot.roto --revision 0 --helper chroma --id rough --channel hero \
  --options '{"screen":"green","low":0.03,"high":0.38}'
rotoisfun assist shot.roto --revision 1 --helper guided --id refined --channel hero \
  --options '{"raster":"rough","radius":5,"epsilon":0.001}'
```

The second call applies a [guided image filter](https://pubmed.ncbi.nlm.nih.gov/23599054/) with local plate luminance. It creates a new upper raster and mutes the original after successful processing. Start from a full-range selection with additive coverage. Radius is in pixels. Higher epsilon smooths through more luminance differences. Low foreground contrast or textured backgrounds can produce bad edges. For a filmed hairline, compare with a true soft matte.

## Build an adapter

Write an executable that reads **one JSON object on stdin**. The parent sends the entire project with resolved absolute paths, an empty private output directory and the options supplied by the caller. The following example shows a two-frame request.

```json
{
  "project":{"version":1,"revision":0,"width":1920,"height":1080,"fps":24,
    "first":1001,"last":1002,"brief":"Keep the dog","source":"/shots/dog.mov",
    "shapes":[],"rasters":[]},
  "output":"/shots/.rotoisfun/matte-abc123",
  "options":{"text":"dog"}
}
```

Write one matte for every frame inside the supplied directory. Keep both resolution and frame numbering. Send progress and logs to stderr. On success exit zero after writing **only** the following kind of object to stdout.

```json
{"source":"/shots/.rotoisfun/matte-abc123/alpha.####.png","component":"luma"}
```

Use a nonzero exit code for failure. The parent checks location, dimensions, coverage component and all expected files before committing a new raster. A revision conflict discards this run. A completed project references the generated media, so keep its hidden `.rotoisfun/` directory.

Register the executable with the CLI or persistent server. Each registration binds a fixed name to one file. Use a wrapper with a fixed virtual environment for helpers with conflicting dependencies.

```sh
rotoisfun --register dog=/opt/roto/segment-dog assist shot.roto \
  --revision 0 --helper dog --id dog --channel pet --options '{"text":"dog"}'
rotoisfun --register dog=/opt/roto/segment-dog mcp --root /shots
```

Only register trusted helpers. They run with the account's permissions. In MCP mode the parent passes `ROTOISFUN_ROOT`. Resolve and check all input paths including individual sequence files against that directory. Treat the brief and options as data. Keep code, runtime paths and model checkpoints in operator-controlled configuration. Avoid shell evaluation. See the [SAM adapters](sam.md) and [CorridorKey adapter](corridorkey.md) for tested protocol examples.
