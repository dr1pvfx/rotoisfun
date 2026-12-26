# Before and after loops

Call MCP `review_gif` to write a new local GIF and return its path, dimensions, frame count and duration. The two alpha panels share one display transform. A lime playhead moves with the frame number. Amber marks the center frame of each requested QC window. Plate pixels are **off by default**. Set `plate: true` only for a review that may contain the original footage in grayscale. Keep that file in the approved shot directory.

## Review a solve

Use the returned candidate as `project`, the before project as `reference` and the selected `review_centers` as `points`. This example visits two spots for 11 frames each, if the handles allow it.

```json
{
  "project": "work/delivery.roto",
  "reference": "work/before.roto",
  "output": "review/changes-v01.gif",
  "points": [[1012,443,888],[1038,312,586]],
  "window": [96,96],
  "radius": 5,
  "zoom": 4,
  "fps": 8,
  "gain": 10
}
```

Pass a new destination on each run. Use the actual range from the solve when reviewing a partial bake. Visit peaks on both sides of a cut in separate calls with `first` and `last` set to the shot boundaries. To convert a raw QC tile origin to a center, add half the tile width and height and clamp to the final pixel. A local reversal uses a 16 × 16 tile. A dense pulse uses 8 × 8. The plate origin is top left.

```sh
rotoisfun review-gif work/delivery.roto --reference work/before.roto \
  --points 1012,443,888 --points 1038,312,586 --window 96 96 \
  --radius 5 --zoom 4 --fps 8 --gain 10 --output review/changes-v02.gif
```

## Compare stages or follow an edge

Use `channel` for the after panel and `compare` for the before panel. In a reference project the before channel defaults to the after channel name. Both default to alpha. Without a reference, choose two distinct channels from one project. For a multi-stage project always specify the individual channels. Its combined alpha includes intermediate estimates.

```json
{
  "project": "work/stages.roto",
  "channel": "final",
  "compare": "selector",
  "output": "review/selector-to-final-v01.gif",
  "track": [[1001,462,891],[1016,413,925],[1036,360,939],[1056,304,891],[1070,324,911]],
  "window": [240,200],
  "zoom": 2
}
```

- Omit framing options to fit the full shot. For a fixed region supply `crop` as `[left,top,width,height]` in plate pixels. A static crop is often best for judging drift.
- Supply `track` as increasing `[frame,x,y]` center keys derived from an observed feature or tracker. The display crop interpolates at subpixel precision and holds the first and last centers beyond the keys. It leaves the actual matte unchanged.
- Supply `points` for independent fixed windows in the given order, each trimmed to the requested range. Overlapping windows replay frames. `radius` defaults to 5. Zero shows only the marked frames.
- Pick one framing mode. `window` sets the source width and height for `points` or `track`. Each defaults to 192 pixels or the image extent if smaller. Near borders the crop shifts inward. Use a smaller window for narrow plates.

## Interpretation and limits

Both projects need matching dimensions, frame rate and coverage of the reviewed frame numbers. Ensure their plate timing is aligned. Match `samples` and `shutter` to delivery for vectors. For baked alpha use one sample and zero shutter. Playback defaults to source speed capped at 50 fps. Choose 0.1–50 fps to slow action. The encoder distributes GIF timing rounding over the loop.

A positive integer `gain` up to 100 adds an amber panel. It magnifies absolute differences measured **before** resizing and palette quantization. It can reveal a repair, drift or a real change in detail. Inspect flagged areas over the plate and compare `evidence` before accepting. A GIF is a quantized preview. Keep the 16-bit masters for compositing.

The default zoom fits a 640-pixel panel with up to 4× magnification. Explicit zoom is positive and at most 16. Each panel can measure up to 1024 pixels per side. One loop can include at most 1,000 frames and 320 million total displayed pixels including labels. Reduce zoom, shorten the interval or batch points for longer shots. The Rust encoder streams complete frames to a temporary file beside the requested output. It publishes only a completed GIF and refuses to replace an existing file.
