# Spline workspace

```sh
rotoisfun serve shot.roto
```

Open the loopback URL printed in your terminal. Keep it private since anyone on this machine with the URL can edit the shot. Each server gets its own port and URL. Leave the command running while you work and stop it with Ctrl+C. The Rust executable embeds the browser UI, so rebuilding after changing `ui/` refreshes the assets.

## Animate a shape

1. Read **Brief** if the project contains one. Use the frame box or scrub along the ruler to find a clear pose.
2. Choose **P** for a closed Bézier. Click for corners, drag for tangents and finish by clicking the first point or pressing **Enter**. **Backspace** retracts a point during drawing. **Esc** cancels. **R** and **E** drag out a rectangle or ellipse. Hold Shift to constrain proportions.
3. In the inspector, name the shape and choose a matte channel. A new shape inherits the selected channel, defaulting to `main`. Set the **Active** range when the subject enters or leaves frame. Blank limits use the ends of the shot.
4. Go to a second pose. With **V**, drag inside a shape to move it or drag a point to reshape it. Shift-click points to toggle selection or Shift-drag a box to add them. Adjust tangent handles directly. Hold Alt to break a tangent, or Command/Ctrl-drag a point to pull out a new pair. **Smooth** and **Corner** operate on selected points, or the whole shape when none are selected.
5. Press **T** for a transform box. Drag the shape to translate, corners to scale or the round handle to rotate. Shift constrains scaling or snaps rotation to 15° increments. Edits to geometry, opacity or feather create a key at the current frame. The inspector uses plate pixels from the top left. The position fields describe the center of the selected points’ bounding box.
6. Press **O** for the adjacent key poses in dashed blue and orange. Inspect the in-betweens. Linear keys interpolate to the next pose, while Hold keeps the outgoing pose unchanged. The first and last poses extend to the active limits.
7. Save with **Command/Ctrl+S** and check **Matte**. The green dot beside the plate name indicates unsaved work.

Double-click a segment to insert a point with the same Bézier subdivision on every key. Delete removes selected points from every key, keeping at least three. With no points selected, Delete removes the shape. Command/Ctrl+Z undoes an edit and Shift+Command/Ctrl+Z redoes it. The tab keeps up to 64 undo steps.

## Layers and viewing

The stack evaluates from bottom to top within each channel. Start with **Add**. Use **Subtract** for holes, **Intersect** for clipping and **Xor** for exclusive coverage. The arrow buttons reorder shapes. The eye changes the saved enable flag. The lock protects shape edits within this tab. Raster inputs appear below vectors. Click one to inspect its source and component. Use the CLI or MCP to add or relink inputs.

| Shortcut | Action |
| --- | --- |
| 1 / 2 / 3 | Plate / overlay / matte |
| H / O | Toggle outlines / neighboring poses |
| Wheel / middle drag | Zoom at pointer / pan |
| F / 0 | Fit / actual pixels |
| Space / arrows | Play or pause / step a frame |
| Home / End | First / last frame |
| [ / ] | Previous / next key on the selected shape |
| K | Set or remove a key |
| Command/Ctrl+C / V | Copy or paste a pose within the tab, including opacity and feather. Point counts must match. |
| Command/Ctrl+D | Duplicate a shape with its animation |
| Tab / ? | Toggle inspector / show shortcuts |

Drag a timeline diamond to retime it to an empty frame. Wheel over the ruler to zoom, Shift-wheel to pan or wheel over the names to reach additional tracks. Drag the top edge of the timeline to resize. Playback waits for frames to decode and can run slower than the shot rate.

**Overlay** tints individual vectors to help with picking. **Matte** shows the selected alpha. Use the channel dropdown to isolate a named split or choose **Alpha** for the union.

## Review a matte

Choose **Matte QC** beside **Matte** and pick a view. The selected channel stays active when switching views. Step with the arrow keys, press **0** for actual pixels and **3** to return to the plain matte.

| View | What to look for |
| --- | --- |
| **Edges** | Cyan, yellow and coral follow the 10%, 50% and 90% alpha contours on the plate. Check for drift and changing edge width. |
| **Density** | Violet reveals faint coverage, blue to teal shows midtones and orange marks nearly opaque pixels. Check the black background and white core. |
| **Inverse** | Inspect gaps and tiny leaks with the matte polarity reversed. |
| **Black**, **White**, **Gray**, **Checker** | Composite the plate over contrasting backgrounds to expose fringes. |
| **Split** | Compare the original plate on the left with a magenta composite on the right. |

Unsaved edits show a labeled vector draft. Save to restore the selected QC view with raster inputs and feathering from the Rust compositor. The workspace displays an 8-bit preview at one instant. Use [CLI or MCP matte QC](matte-qc.md) for shutter sampling, channel comparisons and temporal checks.

## Generate an HDRI while editing

Use the [HDRI setup and capture guide](hdri.md) to prepare the local Python environment. Open a project with a linked plate, save your edits and click **HDRI** in the header.

To reuse the shot's solved camera and lens maps, start the editor with `rotoisfun serve shot.roto --matchmove solve/`. If the first project frame corresponds to a differently numbered camera frame, add `--camera-first 0` for camera frame zero or supply the matching frame number. The browser only offers the solve selected at startup.

1. Select one continuous shot or **Current** for a still. For a perspective plate, **Matchmove solve** uses the supplied camera by default, including for a single frame. Otherwise choose **Track rotation** for overlapping views or **Locked off** for a stationary camera and set the horizontal field of view. Use **360° panorama** for a 2:1 latitude–longitude plate or **Mirror ball** for a tight square crop of the sphere.
2. For exposure brackets, enter one offset per frame in capture order, such as `−2, 0, +2`. Leave this blank for a normal shot. Select a saved channel in **Exclude matte** to keep moving subjects out of the environment. White excludes the subject.
3. Choose how to treat unseen directions and SDR highlights. Diffuse fill estimates missing light. Black leaves gaps unlit. The default preserves original highlight levels. For clipped, unbracketed SDR panoramas, select **DiffHDR on CUDA server** or **Prepare for DiffHDR** for a [separate GPU run](hdri-expansion.md). Either choice sets the output to 2K. Manual gain can also brighten white surfaces.
4. Choose the EXR size. Check **Include a roto assessment** to scan the entire project into the `assessment/` subdirectory, even if the HDRI uses a shorter range. Click **Generate HDRI** and keep editing. The render uses the saved revision at submission. Keep the server running and the browser tab open.

Open **HDRI** again to check status or review the preview and warnings. Select **Lighting** to check diffuse, glossy and mirror reflections and **Estimates** for DiffHDR replacements. Select **Coverage** to see observed directions in white and gaps in black. The percentage measures the fraction of the sphere observed. **Copy path** copies the selected path, normally `environment.exr`, in a fresh directory beside the project. Each render keeps its own files. Check the coverage and assumptions before using this map for lighting or reflections.

## Sharing a shot with an agent

Save before handing work to another session. The refresh button reloads edits from disk and clears the local undo history. Concurrent saves use the project revision. If another writer saves first, the workspace keeps the local edits and offers a recovery download. Keep the recovered `.roto` file separate while reconciling changes. Unfinished pen strokes are outside the saved project until closed.

## Optional browser test

With Node.js, Playwright and a browser available, run `cargo build` then `node --test tests/workspace.mjs` from the checkout. The test uses Playwright's Chromium by default. Set `CHROME_BIN` to an installed Chrome executable or `ROTOISFUN_BIN` to a custom build. It creates a temporary shot, checks spline animation and save/reload behavior, and verifies that a stale tab cannot overwrite a newer revision.

Set `ROTOISFUN_TEST_HDRI=1` with the HDRI dependencies installed to also exercise a bracketed panorama and parallel roto assessment through the private browser route.
