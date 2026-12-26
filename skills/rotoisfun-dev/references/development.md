# Modify and test the app

Reproduce the behavior on a fresh synthetic shot first. Check the installed executable with `--version` and the local checkout with `git rev-parse HEAD`. A separate PATH install can lag the checkout. Use the same explicit binary for the CLI, MCP and integration tests.

## Source map

| Change | Files and expectations |
| --- | --- |
| Public operation | `src/api.rs` holds typed requests and `Run`. The CLI in `src/main.rs` and tools in `src/mcp.rs` share execution. `assess_page`, `preview` and `track` can return image content. |
| Shot assessment | `src/assess.rs` streams the plate into paged review data. See `src/assess/metrics.rs` for image signals, `sheet.rs` for thumbnails and `plan.rs` for visual labels and recommendations. Keep pixel cues separate from target identification. Test page boundaries, full target coverage, false screens, occlusions, cuts and fallback behavior with `cargo test --locked --test assess`. Update `guide shot-planning` and `guide tools` when routes change. |
| Project or mutation | `src/model.rs` defines shapes, keys and rasters. `src/edit.rs` handles atomic edit arrays. `src/store.rs` resolves paths, locks and persists revisions. Read `docs/format.md`. |
| Decode and render | `src/media.rs` reads plates, sequences and masks. `src/render.rs` composes layers and writes PNG and EXR. `src/trace.rs` turns a raster exterior into a vector. |
| Motion | `src/track.rs` handles translation. `src/motion.rs` and `src/motion/` implement point probes, flow, fitting and spline propagation. See `docs/tracking.md` and `examples/check_tracking.py`. |
| QC | `src/temporal.rs` scans rendered coverage. `src/motion_qc.rs` evaluates plate evidence for motion-aware QC. `src/matte_check.rs`, `matte_metrics.rs`, `matte_alignment.rs` and `matte_views.rs` implement spatial checks, comparisons and inspection views. See `docs/temporal.md` and `docs/matte-qc.md`. |
| Inference | `src/helpers.rs` handles registration, dispatch and raster validation. `src/backends.rs` handles profile-driven transports. `src/guided.rs` is a native refinement example. `helpers/` contains external adapter examples. `models.json` supplies the static catalog. |
| Fusion and trimaps | `src/fusion.rs` implements `fuse`. Check `tests/fusion.rs` and `helpers/vitmatte.py` for the refiner path. |
| Staged refinement | `src/refine.rs` validates the recipe and publishes a new bake. `src/motion.rs` runs strict tracks. In `src/refine/`, `inference.rs` isolates helper segments, `band.rs` builds and mixes trimaps, `overlay.rs` colors review copies, `polish.rs` handles cleanup, guided edges and finishing, `stabilize.rs` aligns neighbors and `timeline.rs` applies pins, composites and QC. |
| Face and camera | `src/surface.rs` validates the mesh and launches registered solvers. `src/surface/raster.rs` writes data passes and `geometry.rs` exports USD, camera JSON and OBJ. Check `tests/surface.rs` and the optional `helpers/gnm_head.py` and `helpers/face_mesh.py`. |
| Viewer | `src/viewer.rs` serves the assets in `ui/` over loopback. Keep the private route, stale-save checks and media restrictions intact. See `docs/workspace.md`. |
| Exports | `src/hosts.rs` generates Nuke and Flame handoffs. `src/gmask.rs` and `src/gmask/` write editable mask setups. Check `hosts/`, `docs/hosts.md` and host-specific tests. |

## Add a tool or change its parameters

1. Search for a similar capability first. Add one shared request with `clap::Args`, `serde::Deserialize`, `schemars::JsonSchema` and `#[serde(deny_unknown_fields)]`. Match defaults and limits on both surfaces. A custom CLI parser may need separate handling for JSON arrays, stdin or mutually exclusive arguments.
2. Expose a kebab-case CLI subcommand and a snake_case MCP tool. Keep heavy synchronous work on the existing blocking path. Return bounded structured data with optional detail. Send diagnostics to stderr. Handle MCP tool errors via `isError` even on a successful JSON-RPC response.
3. For writes, load and validate, check the expected revision, apply changes in memory and use the store's atomic save. Recheck under the lock. Stage generated media separately and keep it only after successful commit. Never bypass MCP root checks for a new path parameter or an individual sequence item.
4. Keep network endpoints, credentials and executable paths in startup configuration. For new native transports add validated profile parsing, controlled request fields, time and size bounds, credential redaction and failure cleanup. Use a loopback provider in tests. Verify collisions, bad credentials, malformed responses, wrong dimensions and a failure after at least one valid frame.
5. Update help, the README, relevant `docs/` and artist recipes under `skills/rotoisfun/`. Check `rotoisfun schema project`, `rotoisfun schema edits` and `tools/list` as applicable. Embedded guides, UI and catalog are compiled into the binary. Rebuild and restart after changing them.

## Test a planned solve

- `src/assess/plan.rs` validates the saved visual decisions against the assessment. `src/refine/solve.rs` builds an ordinary recipe. Use `src/refine/solve/review.rs` for repair acceptance, independent checks and reblend projects. Keep user prompts and provider options out of persisted diagnostics. A plan must never supply executable or backend options.
- Exercise `cargo test --locked --test solve`. This covers a native screen, material changes, unresolved labels, motion windows, cut and absence isolation, pins, role-specific stand-in helpers, offline reblending and verified output. Use `cargo test --locked evidence` and `cargo test --locked review_gif` for the motion and GIF code. Re-run the dev smoke test on the locked release.
- Test `submit_solve` and `solve_status` on one live server. Confirm unrelated inspect calls work while jobs are active. `src/mcp/jobs.rs` bounds active work and retained results. Synchronous and completed background reports must agree. Avoid launching a second expensive solve on a lost poll.
- Keep the candidate separate from the stabilized original. Assert endpoint, absent-frame and 50% contour invariants, review all flags and check change maps before recommending a repair. Measure support. A tile with no motion matches has no temporal verdict. Read `docs/evidence.md` and `docs/review-gif.md`. A plate-inclusive GIF is private shot media.
- For a trained-model regression, bind all three adapters and run a short, visually assessed clip over real MCP. Check stage counts, state resets, fallbacks and full-resolution output. Replay `solve.reblend` without registered helpers and compare the resulting matte. Keep model version, decoder, device, timing, crop and estimator constant across comparative measurements.

## Test a refinement change

1. Reproduce the smallest failure with `rotoisfun refine shot.roto --base subject --recipe case.json --output test-v1`. Record the source revision, range, command, recipe and helper versions. MCP takes the inner JSON directly as `recipe`. Compare the CLI schema (`rotoisfun schema recipe`), MCP tool schema and real parser errors. Keep unknown fields invalid. A schema alone cannot express the allowed pass order, channel constraints and frame relationships.
2. Locate the first wrong stage via `report.json`, `frames.jsonl` and named channels from `stages.roto`. Check quantities per frame, including `unknown`, `weak_guide`, `fallback`, disagreement location, temporal skip reasons and contour crossings. Use `pass01_overlay.roto` for a color review when enabled. Changing overlay opacity should leave the guide, inference and final alpha identical.
3. Keep the original media and source revision intact. Check that `tracked.roto` retains editable shapes and `refined.roto` reloads the PNG16 final sequence after moving the bake directory. Exercise a later movie subrange, a crop at the plate boundary, a failed track, a cut, an absence and a helper failure on a later frame. A failed operation must leave no partial bake and preserve existing output directories.
4. Compare `finished` with `stable` to isolate the temporal filter, then compare `stable` with `final` to isolate ordered composite operations. A pin protects the finished value during stabilization. Complete absence wins over all composites. Include an intentionally moving edge, a stationary pulse, a fade, a new reveal and a narrow hole. Check zero 50% contour changes under the default protection. Verify `finish_keys` interpolation at the first key, between keys and after the last key. The base finish anchors the range start unless a key occupies it.
5. Run `cargo test --locked refine` for internal tests and `cargo test --locked --test refine` for CLI integration. Also exercise `--test workflow`, the provider tests and an MCP call. Keep `docs/refinement.md`, the artist examples and `schema recipe` in sync. The first JSON blocks under “Assess and plan” and “Inspect and edit” in `skills/rotoisfun/references/tools.md` feed integration tests.

## Preserve data and image quality

- Keep backward compatibility with v1 JSON, typed defaults, inclusive frame ranges and IDs shared across rasters and shapes. For additive schema changes load an older fixture and round-trip it. Use full-plate, top-left pixel coordinates. Preserve point order and relative tangent offsets.
- Apply rasters then shapes in each channel. Composite channels into `alpha` before averaging shutter samples. Test fractional edges, overlapping splits and holdouts. Use `matte-check --parts` only for an intended additive partition. A nested eye pass belongs inside the face and needs a containment test.
- For motion changes, measure both residual flicker and retained thin detail. Include stationary hair, separately moving strands, an injected one-frame excursion, an intentional occlusion and an ambiguous low-contrast edge. Compare `qc` and `qc --motion-aware` on identical frames. Exercise `--repair-output` in a new directory and verify source pixels, project revision, endpoints and unaffected areas remain unchanged. For a deliberate gap recovery, also try `--recover-detail` and inspect the reported `contour_changes`. Use `examples/check_motion_qc.py` for an independent motion comparison. Review in motion and inspect zoomed differences before accepting any improvement.
- For performance, compare release builds on the same input, channel count, shutter samples, thread budget and cache state. Record wall time and peak memory. Keep state per shot, bound frame concurrency and test two projects concurrently plus a stale write to the same project.

## Test matrix

Run from the checkout. Use an isolated Python environment with NumPy and Pillow to enable the optional helper tests. Point `ROTOISFUN_BIN` at the build under test. Adapt the path for custom targets.

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo build --locked
export ROTOISFUN_BIN="$PWD/target/debug/rotoisfun"
python3 -B -m unittest discover -s tests -p 'test_*.py'
python3 skills/rotoisfun-dev/scripts/smoke.py --bin "$ROTOISFUN_BIN"
```

- Focus on `cargo test --locked --test workflow` for MCP parity, `--test matte_check` for raster and comparison behavior, `--test temporal` for temporal gates, `--test motion_qc` for plate-aware checks and repairs, and `--test planar`, `--test flow`, `--test brackets` for motion.
- Use `python3 -B -m unittest discover -s tests -p 'test_backends.py'` to exercise local provider fixtures. Check for skipped tests and report unavailable dependencies. Use live models only when authorized.
- For browser changes run `node --test tests/workspace.mjs` with Playwright and Chromium available. Set `CHROME_BIN` to a compatible local Chrome executable if needed. No frontend bundler is required.
- For exports inspect the generated artifact and run the relevant host verifier when available. Mock host tests cover structure. Record live Nuke or Flame checks separately.
- Update `Cargo.lock` only for intentional dependency changes. Inspect `git diff --check` and `git status -sb` for unintended artifacts. Repeat the release build and smoke test before switching the client's binary.
