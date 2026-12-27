---
name: rotoisfun-denoise
description: Prepare scene-linear or graded VFX EXR plates for work under grain with rotoisfun. Use for technical denoise, degrain, grain-off Filmbox pairs, comparison with Neat Video, evaluating shot-trained AI, signed residuals, regrain and motion artifact review.
---

# Prepare a plate for compositing

**Research only.** Use RotoIsFun only for noncommercial research. Exclude client work and production use. Link to model weights only on Hugging Face. Check each model’s terms and access requirements before use.

Keep the original immutable and the footage local. Aim for the **least filtering that makes the actual paint, key or comp workable**. Preserve the lens, exposure, grade, texture, motion blur, camera defects and approved look. Keep sharpening, detail synthesis, deblocking, stabilization, flicker repair, upscaling and restoration off. If the brief explicitly asks for a rescue, establish which damage can be changed and keep that pass separate from technical prep.

Read `guide denoise` from the matching rotoisfun build. Check `schema denoise` and `schema regrain` or MCP discovery. For a skill linked from a checkout, resolve the symlink and go up two directories from the skill folder. Prefer that checkout’s `target/release/rotoisfun` and `--grade-python <checkout>/.venv/bin/python` when available. The global app or a running MCP server can belong to another branch.

## Choose a route

1. Confirm frame range with handles, cut list, data and display windows, pixel aspect, alpha, actual transfer, primaries and intended comp space. Inspect the plate under the show view. Use original HALF or FLOAT RGB(A) EXRs. Avoid the SDR segmentation proxy. Declare `domain: linear` for scene-linear ACEScg or linear camera primaries and `graded` for a finished grade. Identify the encoding separately with `input_space`. Do not guess from the EXR extension or primaries. Resolve ambiguous log, LUTs or mixed sources before filtering.
2. **Added grain with access to the grade** — get matching grain-on and grain-off renders. Change only the grain switch. Keep timing, random offsets, weave, halation, dirt, crop and color pipeline fixed. Use `method: paired`, `clean_source` and **strength 1**. Confirm the difference isolates grain. Treat any remaining camera noise as a separate decision.
3. **Baked grain or camera noise** — find a flat patch that stays clear of detail across the shot. Exclude bars, clipped blacks, bokeh edges, moving objects, fabric and LED patterns. Profile in the actual file encoding. Test temporal first at modest strength on a difficult contiguous interval with handles. Compare spatial on fast action or flashes. Trial neural only within continuous shots with independently changing noise. Repeated frames, frozen grain and fixed-pattern noise can bias the fit. Compare a carefully profiled Neat render with sharpening off at similar remaining noise when available.
4. Preflight with `dry_run: true`, inspect metadata, profiles, cuts, support requirements and storage. Explicitly mark the first frame after each cut. Split retimes, dissolves and grade changes into reviewed ranges. Render to fresh folders. For a long MCP job send `submit_denoise` or `submit_regrain` once, then poll `solve_status` on that server. Use the same fit across each continuous shot. Do not splice independently trained chunks.

## Custom weights

For matched training material, use `neural` with `save_checkpoint: true` and `clean_source` for supervised training. Omit the reference for a neighbor-trained fit. Keep a separate continuous shot for validation. Read `checkpoints` and use the matching `.safetensors` path as `checkpoint` without any training options on the held-out footage. Confirm color space, grain recipe, resolution and radius. Keep trained files local. Do not feed signed EXRs into generic 0–1 model wrappers. Verify the clean itself using `source_rgb` and `output_rgb` in QC, particularly texture above 1 and negative wide-gamut components.

## Inspect at full raster and in motion

Review original, clean, signed difference and regrain with identical framing. View the residual as raw data, with a fixed gain around neutral gray. Inspect individual channels and use fixed exposure offsets across the shot. Review `report.json`, `qc.jsonl`, head, middle, tail, both sides of cuts, fast and defocused edges, and flagged ranges with neighbors. Play forward at show speed and step through occlusions. If imagery or playback is unavailable, state what remains unreviewed.

| Observation | Response |
| --- | --- |
| Letters, hair, weave or pores persist in the residual, skin turns waxy or texture boils | Recheck the patch, reduce strength, try spatial and compare with the original at 1:1. Protect affected regions. |
| A moving contour doubles, smears, leaves a trail, or grain sticks to it | Shorten the radius, split transients, compare spatial. Check motion-blur width, water, reflections, occlusions and returning detail. |
| Bright or dark rims, edge halos, a crisp outline inside defocus, or colored fringes | Check sharpening in the host, premultiplication and transfer. Inspect highlight core and falloff. Reject artificial acutance. |
| Grain strength pumps, seams pulse, shadows crush or highlights flatten | Check source precision, tags, view, fixed exposure, profile consistency, training boundaries and cut isolation. Check negative channels and superwhites numerically. |

## Put the grain back

Work on `clean`. Verify `regrain` at unity on the untouched clean with its corresponding signed residual, including roundoff planes. Check saved pixels against the original. Exact add-back proves arithmetic, even if too much texture was removed.

For a comp, add once in the same encoding, coordinates and frame. On changed objects or luminance, an old residual can bring back the paint-out. Use a coverage mask with white on unchanged picture and black on replacements. Match fresh moving grain over the replacement, preferably by rerunning the approved grain stage in its original position. Avoid double grain, hard transitions, repeated tiles and frozen seeds. Check the finished comp in motion.

Report source space, method, profile, strength, radius, boundaries, device and files. Include actual reviewed ranges, numerical checks, failures and uncertainties. Keep technical completion separate from visual approval.
