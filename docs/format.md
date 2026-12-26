# The .roto document

Version 1 is UTF-8 JSON. Run `rotoisfun schema project` for JSON Schema and `rotoisfun schema edits` for the array accepted by `apply`. The loader also validates ranges, stable vertex counts, channel names and IDs across layers. Use canonical, unpadded frame numbers as key strings. The [example project](../examples/pendulum.roto) contains an animated ring, an animated cutout and a separate marker.

## Coordinate and timing contract

A minimal project can omit `source`, `brief`, `shapes` and `rasters`.

```json
{
  "version":1,"revision":0,"width":640,"height":360,
  "first":1001,"last":1010,"fps":24,
  "shapes":[{
    "id":"card","channel":"hero","mode":"add",
    "keys":{
      "1001":{"points":[{"p":[80,90]},{"p":[240,90]},{"p":[240,180]},{"p":[80,180]}]},
      "1010":{"points":[{"p":[90,80]},{"p":[250,80]},{"p":[250,170]},{"p":[90,170]}]}
    }
  }]
}
```

- The origin is at the top left of the frame. Pixel centers are at half-integer coordinates. Positive x is right. Positive y is down. Positions and feather widths are full-resolution pixels. Shapes may extend off screen.
- Each shape is a closed cubic Bézier. A segment from point A to B uses the four positions `A.p`, `A.p + A.o`, `B.p + B.i`, `B.p`. Missing handle offsets default to zero. Use 3–4096 points with the same count, order and winding across the shot. Fill uses even/odd crossings.
- Key defaults are `opacity=1`, `feather=0`, `hold=false`. Opacity is in [0,1]. Feather is the width of a symmetric softened transition in [0,4096]. Anchor positions, offsets, opacity and feather interpolate linearly. A held key keeps its value until the next key. Outside the key range the nearest key holds.
- Frame ranges are inclusive. Shape `start` and `end` limit visibility, with each visible frame owning half a frame to either side. Use `enabled=false` to mute a layer. Rasters use `first` and `last` and are held through each exposure. Their coverage is clamped to [0,1].
- The renderer samples at temporal bin centers, clamps to shot bounds, composites at each time and then averages. The shutter is measured in frames and centered on the sample time. `--samples 1` or `--shutter 0` selects a sharp instant. For a 180° shutter try `--shutter 0.5 --samples 8`, then raise samples as needed.
- The intended maximum for one frame is 128 megapixels, up to 32768 per axis. The sum of output matte planes has a separate 2 GiB guard. Actual memory includes raster planes, encoders, temporary buffers and any simultaneous requests.

## Layer stack

IDs are unique across vectors and rasters. Each channel is an ASCII identifier starting with a letter or underscore, up to 240 bytes. The default is `main`. The reserved `alpha` is the union of all finished channels. Channels can overlap. They are not mutually exclusive labels.

Start from zero on each channel. Apply the raster array in order, followed by the shape array in order. With incoming coverage A and accumulated coverage B, the operations are as follows.

| Mode | Result |
| --- | --- |
| `add` | A + B × (1 − A) |
| `subtract` | B × (1 − A) |
| `intersect` | A × B |
| `xor` | A × (1 − B) + B × (1 − A) |

A subtract or intersect on an empty stack produces zero. A disabled or inactive layer is skipped entirely. A muted layer's channel can still appear as an empty split.

## Media

Project files contain references, never pixel payloads. Commands resolve input from the working directory or MCP root. Files under the project directory are stored relative to the document where possible. External paths remain absolute. Keep generated `.rotoisfun/` media with the shot. Use `{"op":"relink","source":"new.mov"}` in an edit array for a replacement plate of the same size and timing. Use the raster edit with its existing ID to replace a matte.

A sequence has a single `####`, `%04d` or `%d` token in the filename. A token of four characters means a minimum of four digits, including any minus sign. Project frame 1001 loads file 1001. Unless a last frame was given, discovery stops at the first gap. For critical deliveries give an explicit range and use `qc` to check availability. A still with an explicit range repeats. A video starts at decoded frame zero. The first video stream determines dimensions. Playback uses frame index, ignoring display rotation. FFprobe may estimate length from duration and average frame rate if a frame count is unavailable. Conform variable-rate, interlaced or anamorphic material and prepare appropriate viewing transforms before precision work.

## Coordination and recovery

Every successful mutation increments the revision once. A failed operation leaves the preceding project intact. Call `inspect` to discover the current revision. Supply it to `apply`, `assist`, `trace` or `track`. Each command works on a snapshot, then locks a persistent sibling `.roto.lock`, checks the revision again and publishes a complete replacement from the same directory. Locks release when the process exits. Do not remove the lock file during work. Use a filesystem with reliable advisory locks and atomic rename.

Concurrent readers, render jobs and independent shots can proceed while an edit is prepared. A conflicting writer gets an error. Read the new revision, compare the affected shapes and rebase the operation. For a large shot, let workers operate on separate project copies, then import selected shapes with `put` after reconciling IDs and channel ordering. Saving by hand outside the tool bypasses revision checks. Use versioned copies for milestones.

Renders publish a fresh directory after all requested frames finish. They return the revision of the snapshot rendered. Host exports also expect new destinations. A tracking operation can stop early on weak detail and commit only the reliable prefix. Inspect `reached`, `written`, `stopped` and `low_confidence`.
