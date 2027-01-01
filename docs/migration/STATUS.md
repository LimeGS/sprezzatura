# Sprezzatura integration · 20261212-main-01

**Open-source research candidate (MIT). Hold production.** P00 and the P02 import are closed
for this cut. P01 is the first incomplete qualification gate. Consult the
[release checklist](native-studio.md) before interpreting local results.

## Current workflow

- **`turn-slim` coarse/sparse `require_mask` and normal-clamped XYZ smoothing (branch `feat/elbow-mask-and-normal-clamped-smooth`, baseline `cd8b3a5d`):**
  - Added `GridSmoothOptions::max_normal_shift_um` (`grid_smooth_max_normal_um` JSON key) and `GridSmoothReport::normal_clamped_pixels` to clamp `|dot(xyz_smooth - xyz_orig, n_orig)|` during post-refinement masked Gaussian XYZ smoothing while preserving 100% of tangential smoothing (`sigma_px > 0` and valid pre-smoothing unit normal required; sign-invariant under `-n_orig`; incompatible with `material_fit`).
  - Fixed `turn-slim` `coarse_stride > 1` ignoring `require_mask`: added `build_coarse_mask_dilated` (exact `s == 1` slab copy, 1-cell dilated coarse mask for `s > 1`, `out_cell_active` exact exclusive upper bounds, and `max_cache_bytes / 2` wave-bounded remote `mask_cache->ensure_chunks`), `downsample_coarse_mask`, and Stage-2 sparse `FieldView::sparse_mask` + `mask_slab` (keeping Zarr masks on the low-RAM sparse path with independent chunk-vs-brick coord collection).
  - Files: `engine/include/wf/sheet_extract.hpp`, `engine/src/workflow/sheet_extract.cpp`, `engine/tests/sheet_extract.cpp` (adds `control19f` and `control19g`), and `docs/guides/surfaces/native-sheet-extract.md`.
  - Verified: Release + CUDA `-DWF_WERROR=ON` build (`0` warnings); `7/7` targeted CTests PASS (`workflow-sheet_extract` incl. multi-strip `control19f` and `control19g` covering differing chunk shapes, `z_range=[2,22]`, multi-slab Stage 2, remote wave-bounded `ZarrCache`, `float32` Zarr mask, and NPY fallback in `25.03 s`); `spec-check`, `spec-selftest` (`20/20`), `docs-check`, `docs-audit`, and `bench-check` PASS (`0` errors); independent read-only diff review (`385fc97a`) PASS; full 210 mm PHerc1447 `turn_-0098` `v4` E2E (`17.28 µm` CT, solid `CT > 0` `r=2`-dilated scan-envelope mask instead of thin-shell `observed.zarr`, `coarse_stride=16`, `grid_smooth_sigma_px=5.0`, `grid_smooth_max_normal_um=10.0`) completed with `grid_shape=[13246, 5187]`, `covered_pixels=36,542,062`, `CT==0` dome pixels `1,002,365 -> 810` (`-99.92%`), `max_seam=0.0`, `faces=410,268`, `0` deleted faces, `0` flips, `0` bisected charts, `uv_overlap_detected=false`, `converged=true` (`rtol`, `172` iters, `236` AA steps), `stretch_median=4.51%`, `stretch_p95=31.16%`, `ortho_error_deg_p95=10.76°`, `aspect_error_p95=0.2003`, `normal_clamped_pixels=9,106,099`, `displacement_um_p95=13.20 µm`, and `physical_acceptance=false`. Note: public `shared/observed.zarr` is a `~4.5`-voxel papyrus shell (`49%` zeros in inter-turn air gaps), not an outer scan-envelope mask; do not pass it with `require_mask: true`.

- **Flattening P0+P1, IPC boundary barrier, 2D CCD homotopy, and sleeve detachment (branch `feat/flattening-p0-p1-fixes`, commit `bb44df5`, merged to `main`):**
  - Added C² IPC log-barrier and `64×64` `LoopEdgeGrid2D` 2D boundary-loop CCD across all valid interior holes and `outer_loop`, `< 16`-face interior-hole underflow pocket detachment (`min_cluster = touches_outer ? 16 : 1`), expanded `< 5e-2` dual BFS sleeve detachment (up to 36 hops bounded by `nf / 16`), AA(5) flip-free and CCD homotopy checks, cuDSS capability gating before `gpu_fa_lib` dispatch, and `gpu_overlap.cu` LBVH stack hardening (`64 -> 128`) with atomic `pair_budget`.
  - Fixed FP64 catastrophic cancellation in `rx = vx - (ax + t * abx)` at `~10^5 µm` UV coordinates by using difference-first nearer-endpoint residuals and gating `guarded_loops` registration on finite `eval_hole_barrier` values.
  - Files: `engine/backends/cuda/slim/fibre_slim_cudss.cpp`, `engine/backends/cuda/surface/gpu_flattening.cu`, `engine/backends/cuda/surface/gpu_overlap.cu`, `engine/src/workflow/sheet_extract.cpp`, and `engine/tests/sheet_extract.cpp` (adds `control19e`).
  - Verified (`bb44df5`): Release + CUDA `-DWF_WERROR=ON` build (`0` warnings); `7/7` targeted CTests PASS (`field-solver`, `workflow-arrays`, `workflow-fetch`, `workflow-mesh`, `workflow-slim_cpu`, `workflow-sheet_extract` incl. `control19e`, `workflow-surface_cuda`); `spec-check` and `docs-check` PASS (`0` errors; `7 documents, 88 contracts, 448 requirements`); independent read-only scientific diff review (`0f5d4151`) PASS; full 210 mm PHerc1447 `turn_-0098` E2E (`17.28 µm` S3 CT, `sheet_lock: true`) completed with `grid_shape = [13658, 4947]`, `covered_pixels = 37,206,947`, `faces = 419,654`, `0` deleted faces, `0` flips, `0` bisected charts, `uv_overlap_detected = false`, `converged = true` (`rtol`, `247` iters, `224` AA steps), `stretch_median = 5.23%`, `stretch_p95 = 35.75%`, `ortho_error_deg_p95 = 13.04°`, `ct_gain_mean = +21.14`, `negative_edges 55,953 -> 3`, and `physical_acceptance = false`.

- **Public MIT open-source release preparation (branch `chore/prepare-public-release`, baseline `311c6c0`):**
  - Extended the root [MIT License](../../LICENSE) across the complete repository including `studio/`, added `studio/LICENSE` and `python/sprezzatura/LICENSE`, updated `python/sprezzatura/pyproject.toml` (removed `Private :: Do Not Upload`, added PEP 639 MIT metadata and URLs), `studio/pyproject.toml`, `studio/apps/web/package.json`, `tools/docs-ui/package.json`, `studio/README.md`, `studio/CONTRIBUTING.md`, `studio/SECURITY.md`, and `studio/docs/RUNBOOK.md`.
  - Added community health files (`CODE_OF_CONDUCT.md`, `CITATION.cff`, `SUPPORT.md`, `.github/ISSUE_TEMPLATE/{config.yml,bug_report.yml,feature_request.yml}`, `.github/dependabot.yml`), updated `CONTRIBUTING.md`, `SECURITY.md`, `.github/pull_request_template.md`, `README.md`, `.gitignore`, `CHANGELOG.md`, active docs, `docs/adr/0001-private-snapshots.md`, added `docs/adr/0013-public-mit-release.md`, and updated `docs/specs/{imports,operations}.md` (`SRC-003`, `SRC-004`, `OPS-040`) and `docs/specification.lock.json`.
  - Removed `github.event.repository.private` across all workflows, moved CPU CI (`ci-fast.yml`), GitHub Pages (`pages.yml`), Lean proofs (`lean-pilot.yml`), and Linux CPU migration jobs (`migration.yml`) to GitHub-hosted `ubuntu-latest` via `.github/actions/ubuntu-deps/action.yml`, kept `gpu-qualification.yml`, `preflight`, and `native-arm64` gated to maintainer `workflow_dispatch` on `main`, and updated `tests/integration/ci_workflows.{cpp,sh}` and `tests/unit/paths_test.sh`.
  - Sanitized host-specific internal paths, cloud instance identifiers, and non-runner `gpu-1` references across `docs/migration/`, `records/`, and `studio/docs/superpowers/`.
  - Physical sheet identity remains `unassessed` (`physical_acceptance: false`). Verification results are recorded in `records/state.json` under `public_mit_release`.

- **Native C++ Mesh extractor and Mesh flattener in Studio (branch `feat/studio-native-mesh-extractor-flattener`, baseline `111e061`, studio commit `d198359`):**
  - Kept the `/mesh-extractor` and `/mesh-flattener` Studio screens and removed all `winding-field` (`wf`) Python CLI execution from those paths, routing everything to native C++ `sprezzatura` (`run`, `sheets`, `extract-sheet`, and `POST /v1/projects/{id}/mesh-flatten`).
  - Added project-isolated `engine:<run_id>/<product>` staging with SHA-256 verification in `studio/services/api/studio_api/services/engine.py`, `engine:` field product discovery in `mesh_extraction.py` (using `storage.npy_header` without importing `numpy` in the API, and exposing `descriptor["source"]["url"]` for Zarr streams), native `flatten_mesh_native` in `flattening.py` (no longer archived under `native_only`), and `NativeRunMonitor` + `nativeMonitorHelpers` in the web UI.
  - Updated `apps/web/src/api/schema.ts`, Studio wiki pages (`Mesh-extractor.md`, `Mesh-flattener.md`, `API-and-MCP.md`, `Typical-workflows.md`, `WF-Builder.md`, `Home.md`), `IMPLEMENTATION_STATUS.md`, backend tests (including `test_real_cpp_extract_then_mesh_flatten_end_to_end` verified against a matching CPU `sprezzatura` + `libwf_solver.so` build), frontend unit tests (`54/54`), and Playwright specs.
  - Verified: `generate_client.py --check` PASS, `wiki.py --check` PASS, `ruff check .` PASS (`301/302` formatted; untouched frozen `zarr2.py` pre-existing), `npm run typecheck && npm run format:check && npm run test:unit && npm run build` PASS (`54/54`), full Studio `pytest` PASS except pre-existing `tests/unit/test_service_profiles.py::test_frozen_requirements_and_selected_modules` (`uv` binary absent on host). Independent diff review pending at commit `d198359`.
  - Refreshed `provenance/studio.json` to `586c14794d0ef962b29f09b16f1c7cf97c0b222f` (`HEAD:studio`). Physical acceptance stays `false`.

- The documentation portal uses Fumadocs and React. It contains nine interactive stage guides and local PHerc0139 examples.
- The command reference covers 90 catalogue entries. The recipe reference documents nested native settings and the environment reference lists runtime variables.
- Local checks cover command help, notebook examples, browser navigation and the synthetic pipeline. Physical identity remains unassessed.

- **Native whole-scroll CLI commands (branch `feat/native-whole-scroll-cli`, baseline `111e061`):**
  - Folded `tools/scroll/run_whole_scroll.sh` (713 lines) completely into native C++20 orchestration: `engine/include/wf/whole_scroll.hpp`, `engine/src/workflow/whole_scroll.cpp`, and `sprezzatura scroll whole-solve` / `sprezzatura scroll whole-extract` (`apps/native/workflow.cpp`, `apps/native/catalogue.json`, regenerated `python/sprezzatura/src/sprezzatura/{commands.py,_queue_catalogue.py}`, updated `python/sprezzatura/src/sprezzatura/workflow.py` `_FLAGS`, and `python/sprezzatura/docs_tools/{command_use.py,reconstruction_options.py,generate_reference.py}`). Removed `tools/scroll/run_whole_scroll.sh` (`tools/scroll/` gone).
  - Added thread-safe child-process `RunOptions::worker_env` overrides in `engine/include/wf/pipeline.hpp`, `engine/src/workflow/stream_worker.hpp`, and `engine/src/workflow/winding_stream.cpp` (zero `setenv`/`unsetenv`, zero undocumented env-var string literals; `scroll whole-solve` reads `SPREZZATURA_NN_CHECKPOINT_SHA256`, replacing the retired script's `SPREZZATURA_WINDING_SHA256`). Uses `--no-sheet-lock` on `scroll whole-extract` to avoid colliding with the existing valueless `--sheet-lock` flag.
  - Updated `notebooks/00_end_to_end/01_full_scroll_pipeline.ipynb`, `notebooks/02_field/05_build_field_from_drive.ipynb`, `docs/guides/field/native-whole-scroll-cuda.md`, `docs/getting-started/overview.md` (`90` catalogue entries, `Standalone whole-scroll tools`), `docs/engineering/architecture.md`, `benchmarks/paris4/README.md`, and `records/path-moves.csv` (CRLF preserved). Added `engine/tests/whole_scroll.cpp` (`workflow-whole_scroll`).
  - Verification (`feat/native-whole-scroll-cli`): `build/ci-fast` (`WF_WORKFLOW=OFF -DWF_WERROR=ON`, `20/20` PASS); `build/release` (`WF_WORKFLOW=ON -DWF_CT=ON -DWF_CUDA=ON -DWF_SCROLL=ON -DWF_WERROR=ON`, `sm_75`, 0 warnings); targeted CTest (`workflow-whole_scroll`, `workflow-winding_import`, `workflow-winding_stream`, `workflow-reconstruct`, `workflow-reconstruct-nn`, `workflow-benchmark`, `workflow-cli`, `workflow-sdk`, `workflow-sdk-inference`, `workflow-sdk-python`, `workflow-sdk-package` PASS); `sprezzatura-scroll-{pairs,audit,cuda} --self-test` (`14/14` CUDA controls PASS); `ldd build/release/sprezzatura` confirms zero CUDA/Eigen/CHOLMOD deps (`C-OPS-004`); `native_help_checks.py` (`90` entries), `portal_checks.py` (`14/14`), `sdk_commands_test.py` (`33/33`), Python SDK wrapper check, `notebooks_test.sh`, `colab_workflow.sh` (isolated CPU binary copy), `spec-check`/`spec-selftest` (`20/20`), `docs-audit`/`docs-audit-test`/`docs-portal-test`/`docs-ui-test` (`2/2` Py + `4/4` Node), `docs_site.sh` (`332` pages), Doxygen (`0` warnings in `whole_scroll.hpp`/`pipeline.hpp`), and non-`turn_slim` `paths_test.sh` PASS. Pure-Python STE grammar check on the three touched docs reported `0` hits after fixing `turn off` -> `disable` (`ste_audit.py` PDF dictionary check could not run because `build/ste/issue9.pdf` is not present on disk).
  - Live `2× GTX 1660` (`sm_75`) E2E (`sprezzatura scroll whole-solve` auto-discovering `sprezzatura-scroll-cuda` with no `--cuda-solver` flag + `sprezzatura scroll whole-extract --levels auto:2 --z-band-planes 0 --no-sheet-lock --audit`, zero Bash scripts): `PHASE_A_RECEIPT.json` (`sprezzatura-whole-scroll-phase-a-v1`, `count=11520`, `span=19.006401191663215`, `physical_acceptance=false`, `physical_review="unassessed"`), `EXTRACT_SUMMARY.json` (`sprezzatura-whole-scroll-phase-b-v1`, `count=2`, `audit_failures=0`, `level_0`: `verify=PASS`, `audit=NUMERICAL_CHECKS_PASSED`, `max_error_sheets=8.90349518556377e-08`, `max_stretch=1.0000000000000013`; `level_1`: `verify=PASS`, `audit=NUMERICAL_CHECKS_PASSED`, `max_error_sheets=2.829360568057382e-07`, `max_stretch=1.0000000000000013`).
  - Independent read-only diff review (`GOV-004`): `APPROVE_WITH_MINOR_NOTES` (0 High). Fixed Medium #1 (`winding_pages::legacy` for `PLAN.json` > 16 MiB and symlink/size checks on paged signed-tile files), Medium #2 (`SPREZZATURA_NN_CHECKPOINT_SHA256` migration note in `native-whole-scroll-cuda.md`), and Low findings (fd-0 `pipe2` dup ordering, `EINTR` handling on cancellation `waitpid`, self-copy guard on `PLAN.json`, halo/sliver overflow guards, removed dead `range_from_summary`, and STE/doc notes in `reconstruction_options.py`, `overview.md`, and `native-whole-scroll-cuda.md`). Re-ran `workflow-whole_scroll`, `workflow-sdk-package`, `portal_checks.py`, `native_help_checks.py`, `spec-check`, `docs-audit`, and `notebooks_test.sh` (all PASS).
  - Pre-existing `origin/main` baseline notes unchanged: `tests/unit/paths_test.sh` (52 `benchmarks/turn_slim/*.py` files), `sources` (`studio` active-tree drift), `docs-check` (`chunk_index.hpp`), `docs-ste` (absent `build/ste/issue9.pdf`), `sdk-unit` (3 `numpy` tests). Physical sheet identity stays `unassessed` (`physical_acceptance: false`).

- **Whole-scroll stack promotion and repository audit fixes (branch `chore/promote-scroll-stack-and-audit-fixes`, baseline `e091768`):**
  - Promoted 8 reusable C++20/CUDA whole-scroll files from `benchmarks/paris4/` to `engine/src/scroll/` and `run_whole_scroll.sh` to `tools/scroll/run_whole_scroll.sh`, keeping historical Paris4 bundles and `ribbon_schwarz.cpp` under `benchmarks/paris4/`.
  - Added `engine/src/scroll/CMakeLists.txt` (`WF_SCROLL`, default on full checkouts): `sprezzatura-scroll-pairs`, `sprezzatura-scroll-audit` (`if(WF_WORKFLOW)`), `sprezzatura-scroll-cuda` (`if(WF_CUDA)`, static CUDA runtime, `${OpenMP_CXX_LIBRARIES}`), and `sprezzatura-scroll-cpu` (`if(WF_SCROLL_CPU)`). Core `sprezzatura` keeps zero mandatory CUDA/Eigen/CHOLMOD deps (`C-OPS-004`).
  - Updated callers (`tools/scroll/run_whole_scroll.sh`, `apps/native/workflow.cpp`, `engine/include/wf/benchmark.hpp`, `engine/src/workflow/benchmark.cpp`, `apps/native/catalogue.json` + regenerated Python SDK wrappers, `benchmarks/Makefile` compat aliases, `tools/repo/docs_audit.cpp`, `notebooks/common.sh`, and 3 Colab notebooks). Added `docs/guides/field/native-whole-scroll-cuda.md` and `docs/getting-started/overview.md` (directory map, CLI tiers, maturity matrix).
  - Clarified `SRC-003`/`SRC-004` license/privacy scope in `README.md` (MIT excludes `studio/`) and documented `github.event.repository.private` in `.github/workflows/pages.yml`. Moved 17 portal/STE Python scripts into `python/sprezzatura/docs_tools/` (keeping `generate_commands.py` and `verify_runtime.py` at `python/sprezzatura/`), cross-linked `notebooks/README.md` and `docs/notebooks/README.md`, and appended 26 phase-6 rows to `records/path-moves.csv`.
  - Verification (isolated worktree `<isolated-worktree>`): `build/ci-fast` (`21/21` CTest incl. `scroll-pairs-selftest`), `build/release` (`-DWF_CUDA=ON -DWF_WERROR=ON`, `110/111` + `workflow-sdk-package` PASS after staging, `2` CUDA NN tests skipped rc 77, `scroll-pairs-selftest` PASS, `scroll-audit-selftest` PASS, `sprezzatura-scroll-cuda --device 0 --self-test` `14/14` PASS, `sprezzatura-scroll-cpu` `-DWF_SCROLL_CPU=ON` PASS), `benchmarks/Makefile` compat targets (`paris4_wsm_ridge_global_cuda`, `paris4_validate_scroll_physical`, `paris4_wsm_ridge_global`) PASS, `colab_workflow.sh` (isolated CPU binary copy) PASS, `spec-check`/`spec-selftest` (`20/20`) PASS, `docs-audit`/`docs-audit-test`/`docs-portal-test`/`docs-ui-test`/`docs_site.sh` (`330` articles) PASS, `notebooks_test.sh`/`ci_workflows.sh`/`generate_commands.py --check` PASS, non-`turn_slim` `paths_test.sh` PASS, `FAST` checks PASS except known pre-existing failures (`sources`: `studio` active-tree drift; `paths_test.sh`: `52` pre-existing `benchmarks/turn_slim/*.py` files; `docs-check`: pre-existing undocumented members in `engine/include/wf/chunk_index.hpp`; `sdk-unit`: `3` tests require `numpy`; `cpu-package`: requires clean committed tree; `docs-ste`: pre-existing baseline drift in untouched docs; `0` new grammar hits across our edited/added docs).
  - Physical sheet identity stays `unassessed` (`physical_acceptance: false`, `decision: "NO_GO / BLOCKED"`).

- **Stage-2 sparse `FieldBrickSampler`, coarse `pixel_lock_stride`, async `prefetch_chunks` & float32 collapse guard (`extract-sheet`, branch `fix/sheet-extract-vast-perf-robustness`, baseline `0a2ae4b`):**
  - Eliminated Stage-2 dense `load_crop(field)` / unused `load_crop(mask)` bottlenecks and
    reduced per-sheet peak RAM on 210 mm PHerc1447 sheets from `95.3 GB` to `39.55 GB`
    while cutting Stage 2 from `16–25 min` to `3.42 min` (`205.1 s`, `131.9 s` at `6 GiB` cap):
    - Added async `ZarrCache::prefetch_chunks`, `ZarrCache::is_uint8()`, and caller-owned
      `ZarrCache::crop(lo, hi, ArrayReader&)` (`engine/include/wf/fetch.hpp`,
      `engine/src/workflow/fetch.cpp`).
    - Added `SheetLockOptions::pixel_lock_stride` (`[1, 8]`, default `1`, rejecting
      `recto_edges`) with strided CT/prob scanning, recursive coarse Huber-IRLS solve
      (`pixel_smoothness / S`), masked bilinear upsample + `3x3` fallback, and compact
      `float` normal recomputation (`engine/include/wf/sheet_extract.hpp`,
      `engine/src/workflow/sheet_extract.cpp`, `docs/guides/surfaces/native-sheet-extract.md`).
    - Extended `BrickSampler` with `max_brick_dim`, `BrickTransform` post-load hook, direct
      `uint8` `zcache_->bytes()` fast path, thread-local `ArrayReader` reuse, compact
      `float32` brick packing after `transform_` (with `<f8` overflow fallback and lossless
      `<f8` retention), `sample_cell_corners`, `sample_grad`, `z_limit_hi` upper Z clamp,
      and `warm_bricks` (dynamic cache floor capped at `3072 MiB`).
    - Added `FieldView` sparse adapter with strict `[z_lo, z_hi)` clamping, skipped `b_mask`
      when `require_mask=false`, kept `field_cache` chunk coordinates separate from
      `brick_dim` coordinates, tightened `active_w_rng` (`5.0 + correction_turns_max_abs +
      max(lock_turns, 1.0)`) and `look_pad` (`max_lock_um + 25.0`), added parallel
      deterministic Z-slab partitioning and coord collectors, and added
      `stage2 slab summary` timing logs (`"mode": "batch"|"single"`).
    - Added `wf::flow::sheet_detail::separate_float32_collapsed_neighbors` (matching
      `render.cpp`'s `min_element(ct_geo.spacing)` and `min(ct_geo.origin, min_covered_xyz)`,
      with sign preservation and unique pixel count) to separate degenerate float32-collapsed
      boundary-skirt neighbor pairs before `export_tifxyz` without weakening `render.cpp`.
  - Extended `engine/tests/fetch.cpp` (`prefetch_chunks`, `is_uint8()`, `crop(reader)`) and
    `engine/tests/sheet_extract.cpp` (`control18` strides `{2, 4, 8}` single+batch +
    non-banded `stride=4`, `control18b` sparse Zarr `<f8`/`<f4` + `phase_calibration` +
    remote `ZarrCache` `chunk=[6,16,16] != brick=[32,32,32]`, `control18c` real anisotropic
    collapse separation with `origin < ct_geo.origin`, sign preservation, and idempotency).
  - Verified on Release + CUDA (`sm_89`, `-DWF_WERROR=ON`, `0` warnings across 166 targets):
    `workflow-fetch` (`1.17 s`), `workflow-render` (`2.26 s`), `workflow-surface_cuda`
    (`1.66 s`), `workflow-sheet_extract` (`41.94 s`, incl. `control18/18b/18c`): all `4/4`
    PASS. Local `spec-check`, `spec-selftest` (`20` tests), `docs-audit` (`0` errors, `43`
    advisory), and `bench-check`: PASS.
  - Real 210 mm PHerc1447 `turn_-0081` benchmark (`z_band_planes=256`, `pixel_lock_stride=4`,
    sparse `FieldBrickSampler`, concurrent with 2 old workers): `572.58 s` (`9.54 min`) vs
    `913.6 s` dense `stride=4` vs `~1500–2100 s` baseline; `max_rss=39.55 GB` (vs `62.3 GB` /
    `95.3 GB`); `field.chunks_hit=26626` (vs `56350`), `mask.chunks_hit=0` (vs `43937`),
    `ct.bytes_downloaded=0`; parity vs baseline `0` flips, `CT>=80` `82.4%` vs `81.5%`,
    `ct_gain_mean` `25.8640` vs `25.8625`, `stretch_p50/p95` `5.67%/27.59%` vs `5.66%/27.50%`,
    `neg_edges_after` `269` vs `307`, `disp_um_med/p95` `5.79/19.78` vs `6.64/21.80`, `VERIFIED`
    TIFXYZ, visually inspected continuous sheet with sharp 90° H/V fibres.
  - Independent read-only review (`Sparse FieldBrickSampler & Stage2 Diff Reviewer`): Round 1
    `REQUEST_CHANGES` (0 Critical, 5 Important, 5 Minor — all resolved), Round 2 `APPROVE`.
    `physical_acceptance` stays `false` and `physical_registration` stays `PENDING`.

- **Bulk-only bounded anisotropic `(s_u, s_v)` pre-scaling guard on Tier-2 Tutte seeds (`extract-sheet`, branch `fix/sheet-extract-vast-perf-robustness`, baseline `987b008`):**
  - Fixed a scale blow-up observed on real 210 mm PHerc1447 `turn_-0082`, where the new
    area-based barrel width produced the exact physical width (`w_phys = 85244.4 µm`,
    `d_z = 184798.3 µm`), but `987b008`'s `try_scale` evaluated full `compute_energy`
    dominated by ~200 crushed boundary triangles (`cur_e = 8.475e27 -> best_e = 2.126e25`),
    clamping both `su = 20.0` and `sv = 20.0` (`400x` area inflation, `158218 x 317398` px
    exceeding `kStitchedMaxPixels`).
  - Updated `engine/src/workflow/sheet_extract.cpp` to accumulate closed-form sums only over
    well-conditioned bulk faces (`minor >= 0.05 && major <= 20.0`), require `n_blk * 2 >= nf`,
    anchor area scaling to `s_area_ref = clamp(sqrt(total_area_3d / total_area_uv), 0.5, 2.0)`
    with per-axis clamps `[0.25, 4.0]`, test both bounded optimal and pure area-preserving
    candidates, enforce `min_minor_sv >= 1e-12`, finite full `compute_energy`, and strict
    decrease of `compute_bulk_energy` (unweighted Symmetric Dirichlet; when
    `align_weight > 0` or `border_weight > 0`, bulk SD may drop while initial full energy
    rises), apply winning scales to both `uv` and `apex_uv`, and reset
    `e_seed_cached = NaN`.
  - Extended `control17` in `engine/tests/sheet_extract.cpp` with `bbox_ratio` bounds on the
    jagged tall scroll and a flush `~1e-4`-aspect bottom-edge sliver regression on
    `control10a`'s Tier-2 hole-capped overhang mesh (`!used_poisson_seed`).
  - Verified with Release + CUDA 13.5 (`sm_75`, `-DWF_WERROR=ON`, zero warnings):
    `workflow-sheet_extract` PASS (`17.35 s`; `control17 sliver Tier-2 PASS: poisson=0 med=0.0511571 p95=0.320714 bbox_ratio=1.08244`, jagged tall scroll `med=0.00127083 aspect95=0.00190805 bbox_ratio=1.14432`), `workflow-surface_cuda` PASS (`2.42 s`),
    and repo checks (`spec-check`, `spec-selftest` `20` tests, `docs-audit`, `bench-check`:
    PASS). On real PHerc1447 `turn_-0082` (cloud GPU `68963143`), flattening and row-striped
    GPU rasterization succeeded under `1 GiB` VRAM with no `max_pixels` error (Stage-2
    `sheet_lock` still running at handoff).
  - Independent read-only review (`Bulk Pre-Scale Diff Reviewer`): Round 1
    `CHANGES_REQUESTED` (production math PASS; test setup fixes requested), Round 2
    `APPROVE`. `physical_acceptance` stays `false` and `physical_registration` stays
    `PENDING`.

- **cloud GPU extraction robustness and CPU/CUDA scaling fixes (`extract-sheet`, branch `fix/sheet-extract-vast-perf-robustness`, baseline `153d44d`):**
  - **Row-striped VRAM-bounded CUDA rasterization + CPU OOM fallback:**
    Updated `engine/backends/cuda/surface/gpu_extraction.cu` to stripe `k_rast_bin_faces` and
    `k_rast_shade` by rows using global row indices within 65% of free VRAM capped at `2 GiB`
    (with `WF_CUDA_RAST_MAX_VRAM_BYTES`, overflow guards, and `cudaGetLastError()` checks), and
    updated `rasterize_smooth_grid` in `engine/src/workflow/sheet_extract.cpp` to fall back
    automatically to the CPU strip rasterizer on OOM with `events::log_warn` while rethrowing
    non-OOM errors.
  - **Early atomic `phase_calibration.lattice_out` persistence:**
    Added `PhaseCalibrationOptions::lattice_out_path` (`engine/include/wf/sheet_extract.hpp`)
    and `phase_calibration.lattice_out` (`engine/src/workflow/sheet_extract.cpp`,
    `docs/guides/surfaces/native-sheet-extract.md`) to publish the frozen `phase_lattice`
    bundle atomically via `transaction::Staging` immediately after `calibrate_field_phase_3d()`
    completes, rejecting combination with `lattice`, existing paths, and component-wise path
    overlaps with `output`.
  - **Multi-core CPU scaling and Stage-2/render throughput:**
    Raised the default `surface_thread_cap()` from `16` to `64` (`WF_SURFACE_THREADS`, max
    `128`) in `engine/src/workflow/surface_pool.hpp` and removed hardcoded 16-thread caps
    across `render.cpp`, `sheet_extract.cpp`, `mesh.cpp`, `slim_cpu.cpp`, and
    `surface_solver.cpp`; parallelized `ChunkMinMaxIndex::update_from_slab`
    (`engine/src/workflow/chunk_index.cpp`), coarse subsampling, `ensure_grid_chunks`, and
    tile slice copy; cached `ScrollSpatialIndex` once with conservative `active_raw_w_range`
    culling (including `max_shift_sheets` and `correction_turns_max_abs`) in Stage-2
    `apply_phase_calibration`; scaled `BrickSampler::SharedCache` to available host RAM
    (`WF_BRICK_CACHE_MB`); lowered Stage-2 slab grain from `4096` to `1024`; and parallelized
    `render.cpp` (`kTileBatch = 256`, `validate_grid`, deterministic row-reduced `metadata`,
    and `to_physical`) while keeping `plane()` readback and `verify_tifxyz()` intact.
  - **Flattening aspect and anisotropic pre-scaling guard:**
    Replaced perimeter-based barrel-rectangle width in `solve_convex_lens_tutte_with_holes`
    with `total_area_3d / d_z` clamped to `[0.25, 2.0] * w_cyl` (with finiteness guard and
    dead `sum_xy_arc` removed) and added guarded closed-form anisotropic `(s_u, s_v)`
    Symmetric Dirichlet pre-scaling on Tier-2 Tutte seeds for both `uv` and `apex_uv`
    (with `long double` fourth-root overflow hardening).
  - **Verification and review:**
    Clean zero-warning Release + CUDA 13.5 (`sm_75`, `-DWF_WERROR=ON`) build passed all
    affected tests: `ctest` `9/9 PASS` in `28.48 s` (`workflow-arrays` `0.02 s`,
    `workflow-fetch` `0.13 s`, `workflow-mesh` `0.14 s`, `workflow-slim_cpu` `0.10 s`,
    `workflow-render` `3.17 s`, `workflow-turn` `0.35 s`, `workflow-sheet_extract`
    `21.53 s` including `control17`, `workflow-multi_turn` `1.32 s`,
    `workflow-surface_cuda` `1.71 s` including multi-strip `h_r >= 6`, CPU OOM fallback,
    and GPU PCG jagged-border holed tall scroll), `ct_test` (`CT_TEST_OK`), and
    `WF_SURFACE_THREADS=32 workflow_render_test` (`RENDER_T32_OK`).
    Repository checks passed for `spec-check`, `spec-selftest` (`20 tests passed`),
    `docs-audit` (`0` errors, `43` advisory findings), `docs-audit-test`, and
    `bench-check`; `docs-check` (Doxygen) reported zero errors in `sheet_extract.hpp` /
    `lattice_out_path` and failed only on pre-existing undocumented symbols in other headers
    (`surface_cuda.h`, `benchmark.hpp`, `chunk_index.hpp`, `observations.hpp`).
    `make check-fast` stops at pre-existing `sources: active tree drift studio` from
    `86e5c3e`/`286d999` (no edits to `studio/` or `provenance/`).
    Independent read-only review: Round 1 (`Independent Scientific Diff Reviewer`:
    `CHANGES_REQUESTED`, zero critical/race/math defects; 3 Important hardening items and
    actionable Nits resolved including digit-first env-var parsing in all 3 `strtoull` sites,
    `max_shift_sheets` margin guard, and `long double` fourth-root safety), Round 2
    (`Round 2 Scientific Diff Reviewer`: `APPROVE`).
    Physical validation on PHerc1447 and full-scroll qualification remain pending;
    `physical_acceptance` stays `false` and `physical_registration` stays `PENDING`.

- **Phase calibration v2.1 — cycle-consistent scroll unwrapping, open-anchor protection & local monotonicity/tail guards (`extract-sheet`):**
  - Hardened `phase_calibration` (`engine/include/wf/sheet_extract.hpp`,
    `engine/src/workflow/sheet_extract.cpp`, `docs/guides/surfaces/native-sheet-extract.md`)
    in response to the instrumented `D0–D8` post-mortem on `4ee1117`:
    - In `"scroll"` mode, Stage 1 partitions active nodes via anchor-first Prim MST
      (`16 * dphi^2` edge penalty, 2-hop bridges at factor `0.10`), downweights
      MST-vetoed Laplacian edges by `0.01`, unwraps cyclic components (`n_c >= 4`)
      with warm-started cycle-consistent Huber Edge-IRLS (`delta_e = max(0.08, huber_turns)`,
      SGS-preconditioned CG up to `3000` iters guarded by full finiteness and exact
      Huber-cost monotonicity with rollback/MST fallback), and centers components by
      robust `weighted_median` of open-sheet anchors (external anchors keep weighted mean).
    - Stage 2 protects both external and open-sheet anchors from nodal IRLS integer
      reassignments and keeps isolated zero-probe Laplacian components (`lap_has_data`)
      strictly at `0.0`; Stage 3A replaces global smoothing escalation and global
      contraction with a one-sided local monotonicity guard (local edge stiffening plus
      cyclic Gauss-Seidel projection); Stage 3B runs a single `weighted_median`
      recentering allowing minimax override only when feasible within
      `max_correction_turns` and within `0.60` turns of the anchor center; Stage 3C
      applies local 1-Lipschitz tail clamping for `|delta_phi| > max_correction_turns`.
    - In `"cartesian"` mode, open-sheet anchors are protected from nodal IRLS integer
      reassignments and `recenter_global()` uses the weighted mean with the same `0.60`
      minimax gate, retaining global escalation / two-sided slope damping / global
      contraction (`slope_edges_clamped = 0`, `tail_nodes_clamped = 0`).
    - Added 14 stage diagnostic fields (`irls_int_jumps`, `irls_anchor_int_jumps`,
      `unwrapped_outside_limit_nodes`, `slope_edges_clamped`, `tail_nodes_clamped`,
      `unwrapped_min`, `unwrapped_max`, `irls_wrapped_error_rms`, `recenter_r_bar`,
      `recenter_k_pick`, `open_anchor_dp_median`, `open_anchor_dp_p05`,
      `open_anchor_dp_p95`, `open_anchor_abs_gt_half_frac`) across
      `PhaseCalibrationLattice`, `phase_lattice.json` (optional backward-compatible
      defaults plus domain/ordering validation), and `SHEET-EXTRACT.json` receipts.
  - Verified with clean zero-warning Release build (`WF_CURL=ON`, GNU 14.2.0,
    `sprezzatura` + `workflow_sheet_extract_test`), `workflow-sheet_extract`
    (`control1`–`control16h`, 100% PASS in `19.54 s`, including `16h-1` unwrapped
    bulk error `0.0155/0.0310` turns and RMS `0.3886->0.0193`, `16h-2` `k_pick=0`,
    `tail_clamped=45`, `iso_zero=9`, `conn_extrap=15`, `16h-3` local slope clamp
    `edges=15`, `max_slope=0.2213`, RMS `0.3118->0.0629`, `16h-4` one-sided expansion
    `0` vs compression `171`, `16h-5` 14 nonzero sentinels, legacy omit defaults, 5
    negative checks and receipt keys, and `16h-6` minimax triggers and Stage-3A anchor
    pinning), independent diff review (`Phase Calibration v2.1 Diff Reviewer`:
    `APPROVE` after resolving all 3 Major findings and requested Minor fixes), and
    repo checks (`state.json` valid, `bench-check OK`, `docs-audit-test OK`,
    `docs-audit`: 0 errors / 43 advisory findings / 20 tests passed; `make check-fast`
    stopped at pre-existing `sources: active tree drift studio` from `86e5c3e`/`286d999`
    without touching `provenance/studio.json`). Physical validation on PHerc1447 and
    full-scroll qualification remain pending; `physical_acceptance` stays `false`.

- **Phase calibration v2 — scroll-adapted `W / sheet_step` contour lattice, open-sheet/external anchors, MST veto & frozen SHA-256 bundle (`extract-sheet`):**
  - Extended `phase_calibration` (`engine/include/wf/sheet_extract.hpp`,
    `engine/src/workflow/sheet_extract.cpp`, `docs/guides/surfaces/native-sheet-extract.md`)
    in response to the blind PHerc1447 diagnostic (`diagnostico_fase_90de4ca`, which
    measured radial phase aliasing at 1 mm `0.252/0.251`, raw Scharr outperforming
    Gaussian pre-smoothing in both open and contact zones, and batch-dependent level-band
    shifts in `90de4ca`).
  - Added `lattice_type: "scroll"` (`scroll_step_turns`, `scroll_tangent_step_um = 500`,
    `scroll_z_step_um = 250`, anisotropic `radial_smoothness_scale`, `ScrollPhaseLattice`
    with unit 2D contour normals `node_g_xy` / `phase_scroll_gxy.npy`, global-voxel-anchored
    `blk × blk` tiles with per-voxel fallback when `n_lv > 8`, and expanded
    `ChunkMinMaxIndex` margins with `band_turns: 0` disabling pruning when `level_band` is
    unset), removed `hv_smooth_sigma_px` (raw Scharr only), added reinforced multi-ray
    `open_sheet_anchors` (strictly `>= 3/5` tangent rays, mean flanking air troughs,
    material-center agreement, `|c_r|` and CT–H/V gating) distinct from explicit external
    `PhaseAnchor` constraints (preserving external anchor branch under `max_correction_turns`
    or throwing), added hard MST edge-inconsistency veto (`max_edge_dphi_turns`, exact
    unique undirected `mst_edges_rejected_dphi`), and added fixed `level_band`,
    `unanchored_policy` (`"extrapolate"|"zero"|"fail"`), and SHA-256-verified frozen
    `phase_lattice.json` bundles (`sprezzatura-phase-lattice-v1`, supporting `"cartesian"`
    and `"scroll"`, `level_band`/`z_range` provenance, overflow/finiteness validation, and
    provenance preservation on re-save).
  - Verified with clean zero-warning Release build (`workflow_sheet_extract_test`),
    `workflow-sheet_extract` (`control1`–`control16g`, 100% PASS in `22.06 s`, including
    `16f-1..4` scroll shear+contact, 3-limb S-fold + tight 178 µm S-fold `blk=4`,
    external anchor `+1.15`/`+1.35` lock and `+2.15` throw, `wstep=2.0` anisotropic
    `30 vs 90`, `mst_veto=160`, `unanchored_policy`, and `16g` exact `0.0 µm`
    `coarse_stride=1` batch invariance, `stride=2 blk=4` `1.14e-13` 1-ULP parity,
    `pins.size() == 6`, tamper/mismatch/overflow/traversal/removed-key rejections), and
    independent diff review (`Scroll Phase Calibration v2 Diff Reviewer`: `APPROVE` after
    resolving all 5 Major `M1`–`M5` and 10 Minor findings, with 6 non-blocking notes
    recorded); `make check-fast` ran `docs-audit` (0 errors, 43 advisory findings,
    20 tests passed) then stopped at `sources` (`active tree drift studio`, pre-existing
    on `origin/main` `90de4ca` from `86e5c3e`/`286d999` modifying `studio/` without
    refreshing `provenance/studio.json`), while `bench-check`, `docs-audit-test`, and
    `records/state.json` JSON validation passed (remaining `check-fast` checks after
    `sources` not reached; physical validation on PHerc1447 reusing `cache_90de4ca` and
    GPU/full-scroll qualification remain pending, and `physical_acceptance` stays
    `false`).

- **Native 3D complex-harmonic CT + H/V fibre-transition quadrature phase calibration (`extract-sheet`):**
  - Added `wf::flow::PhaseCalibrationOptions`, `wf::flow::PhaseCalibrationLattice`,
    `wf::flow::calibrate_field_phase_3d`, and `wf::flow::apply_phase_calibration`
    (`engine/include/wf/sheet_extract.hpp`, `engine/src/workflow/sheet_extract.cpp`),
    optional JSON config key `phase_calibration` (boolean or tuning object, disabled by
    default; requires `turn` and `ct`, incompatible with `local_calibration`), and
    documentation in `docs/guides/surfaces/native-sheet-extract.md`.
  - Supports four modes (`"ct"`, `"validate"`, `"fuse"`, `"hv"`) on a cell-centered
    coarse 3D lattice (`delta_phi(z, y, x)` applied globally once as
    `W_cal = W - sheet_step * delta_phi` before extraction, projection, and sheet locking
    across `turn-slim` single/batch stride 1 & `> 1`, `isospiral`, `spiral`, and
    `fibre-slim` single/banded routes, with `ChunkMinMaxIndex` margin expansion and
    two-stage sparse remote `ZarrCache` prefetching).
  - Combines exact 4×4 Hann-windowed WLS 1st-harmonic fitting (eliminating DC/linear-ramp
    leakage with 2nd-harmonic rejection), optional 5-ray tangent bundling, tangent Scharr
    H/V fibre-transition quadrature rotated by a single global topological radial polarity
    (preserving in-phase H/V alignment on reversed S-fold/hairpin limbs and rescuing
    zero-air-gap touching-layer contacts in `"fuse"` mode), deterministic quality-guided
    Prim MST unwrapping with disconnected-component integer alignment, branch-preserving
    3D weighted Huber-IRLS Jacobi-PCG smoothing, minimax modulo-1 recentering, and a hard
    one-sided trilinear monotonicity/magnitude guard (`max_slope_ratio`, `max_correction_turns`).
  - Emits bounded `phase_calibration` diagnostics in single and batch receipts (plus
    optional `phase_lattice.npy` when `save_lattice: true`).
  - Verified with clean zero-warning Release build (`sprezzatura` +
    `workflow_sheet_extract_test`), `workflow-sheet_extract` (`control1`–`control16`,
    including `16a–16e` covering 1.9-turn 3D warps, CT+H/V quadrature across `+/- dW/dr`,
    `h = +1` genuine spirals, S-fold global polarity, touching-contact rescue, offline
    mock remote `ZarrCache` sparse CT prefetch, thin-slab default spacing, minimax
    recentering, one-sided slope/magnitude damping, 2nd-harmonic rejection, disconnected
    MST alignment, `z_range` `z_lo > 0`, batch `coarse_stride = 2`, `isospiral`/`spiral`/
    `fibre-slim`, `sheet_lock` + `require_mask`, and config/API rejections), independent
    diff review (`3D Phase Calibration Diff Reviewer`: `APPROVE` after resolving 1 Critical,
    4 Major, 3 Moderate, 6 Minor findings, and all test gaps), and `make check-fast`
    (21/22 checks plus `docs-audit` and `bench-check` passed, including `cpu-package` and
    `sheet-replay`; only `paths` failed pre-existing on `origin/main` `398dd8b` due to
    tracked `benchmarks/turn_slim/*.py`); physical validation on PHerc1447 `w058`/`w060`/
    `-90` and GPU/full-scroll qualification remain pending and `physical_acceptance` stays
    `false`.

- **Native masked 2D Gaussian XYZ smoothing & continuous outward normal propagation (`extract-sheet`):**
  - Added `wf::flow::smooth_grid_and_orient_normals` (`engine/include/wf/sheet_extract.hpp`,
    `engine/src/workflow/sheet_extract.cpp`) and optional JSON config keys
    `grid_smooth_sigma_px` (`[0, 64]`, default `0`, disabled) and
    `orient_grid_normals` (defaults to `true` when `grid_smooth_sigma_px > 0`,
    honors explicit `false`; incompatible with `material_fit`).
  - Runs post-`turn_metric::refine` immediately before `xyz.npy`/`normals.npy`/TIFXYZ
    export using exact strip-streamed separable `G_sigma(mask * XYZ) / G_sigma(mask)`,
    centered-difference unit normal recomputation, and `< 1 GB` scratch FIFO bucketed
    Prim MST normal orientation with strong umbilicus outward voting (`d < 0` toward
    umbilicus/recto, `d > 0` outward/verso).
  - Re-audits `turn_metric.export_xyz` and `turn_metric.tifxyz` on the delivered grid
    (using `uv_normal_sign` so outward-oriented `dW/dr < 0` charts preserve consistent
    orientation checks without weakening default `+1` strict audits) and records
    deterministic bounded `grid_smooth` diagnostics (`uv_normal_sign`,
    `displacement_um_*`, `negative_edges_*`, `normal_outward_fraction`,
    `d_normal_5x_*`) in single-sheet and batch receipts.
  - Verified with clean Release build (`sprezzatura` + `workflow_sheet_extract_test`),
    `workflow-sheet_extract` (`control1–control15`, including `15a–15f` strip/sigma64
    parity, inward-gradient `dW/dr < 0` strict `turn_metric`, `.npy` readback, batch
    mode, and degenerate/Möbius/wide-band checks), independent diff review (`Grid Smooth
    & Normal Propagation Reviewer`: `APPROVE` after resolving all 6 findings and test
    gaps), and `make check-fast` (21/22 checks plus `docs-audit` and `bench-check`
    passed, including `cpu-package` and `sheet-replay`; only `paths` failed pre-existing
    on `origin/main` `398dd8b` due to tracked `benchmarks/turn_slim/*.py`);
    GPU/full-scroll physical validation remains pending and `physical_acceptance` stays
    `false`.

- [E21](../../benchmarks/turn_slim/patch_turn.md) retains all E20 faces
  on PHerc1447 w058 and w060. Both continuous fits meet the distribution
  targets with zero new seams. Only the strict strip atlases meet the 1%
  maximum. They need 1,667 and 1,663 charts. The bounds cover straight
  unit-width strips. Ink quality remains open. E21 is offline.

- [E16 through E20](../../benchmarks/turn_slim/recto_reconstruction.md)
  test paired CT edges and a joint depth and UV fit on PHerc1447.
  Native raster changes lose physical coverage. Keep this mode optional.
  The offline fit retains all 11,069,260 previously unique vertex and
  centroid rays on w058 and w060. The 1% target is impossible on intact
  witness cells with up to 1.2 voxels of motion. Anatomical accuracy,
  continuous coverage and GPU execution remain unverified.

- The [E9 through E15 experiments](../../benchmarks/turn_slim/material.md)
  incorporate main `62838cf`. Eight PHerc1447 CPU crops give an uncut
  maximum between 71.56% exclusive and 71.652650% inclusive on fixed
  sampler triangles. Only independent charts meet 1%. The optional paired
  surface leaves the sampler unchanged. Full-turn scale, GPU execution
  and anatomical accuracy remain open.

- The turn metric experiment on `21bc0388` measures the final CT grid.
  The CPU sheet, multi-turn, SLIM and fan checks passed. All eight PHerc1447
  crops missed the one percent maximum. Fixed triangulations of w058 and w060
  have certified obstructions. This evidence does not qualify CUDA or a release.
  See [Final turn metric](../guides/surfaces/native-sheet-extract.md#final-turn-metric).

- On branch `fix/multi-turn-peer-review` (derived from `96d6547`), the multi-turn
  peer-review remediation promotes tracking, CT surfaces, cuts and hybrid fusion
  into `engine/include/wf/multi_turn.hpp` and `engine/src/workflow/multi_turn.cpp`,
  adds cross-tile 3D contact auditing (`audit_atlas_contacts`), streaming 3D DDA,
  decoupled CT sheet-lock probing at `0.005` turns, unbridged contact and gradual
  cumulative drift vetoes, triangle-connected H/V pruning, `OBSERVED`/`INFERRED`/
  `FORBIDDEN` evidence states, separate validated/exploratory hybrid rasters, and
  post-tracking cut validation (`NO_VALID_CUT`). CPU unit, adversarial (`touchgrad`,
  positive control, gradual drift, `BORDER_WEIGHT` sweep, `jump_guard_turns`) and
  Colab notebook integration checks pass; GPU checks and off-Git PHerc1447 A/B/C/D
  re-evaluation remain pending.
- Added opt-in remote Zarr v2/v3 streaming with persistent local disk cache (`wf::flow::ZarrCache`)
  and unified `wf::flow::VolumeSource` helper (`engine/include/wf/volume_source.hpp`)
  for Vesuvius S3 and HuggingFace `/resolve/` datasets, including Zarr v3 `sharding_indexed`
  HTTP `Range:` inner-chunk streaming with CRC32C index verification (`HF_TOKEN` from environment only,
  HTTPS-only redirects with `CURLOPT_UNRESTRICTED_AUTH=0`, atomic chunk staging, `.absent/`
  sparse 404 negative cache, optional LRU `max_cache_bytes`, pinned `crop()`/`bytes()`, and
  prefetching). Imported across `extract-sheet`, `audit-surface`, `calibrate-spiral`,
  `multi_turn` (`track_3d`/`ct_raster`/`hybrid`), `winding`, and `fibres`. Verified offline
  with mock transports (`workflow-arrays`, `workflow-fetch`, `workflow-sheet_extract`,
  `workflow-surface_audit`, `workflow-calibration`, `workflow-multi_turn`,
  `workflow-winding_stream`, `workflow-fibre_stream`, `tests/integration/colab_workflow.sh`,
  `WF_CURL=ON` and `WF_CURL=OFF`) and live against PHerc1447 HF sharded Zarr v3 (`wsm_fibres`
  + `observed`) and Vesuvius S3 CT; GPU parity remains pending.

- The experimental hybrid raster extends paired tracking with CT surfaces.
  The PHerc1447 contact still requires review.

- The optional CT surface experiment constructs material charts before
  winding checks. PHerc1447 still lacks a verified connection between
  the two flanks. The diagnostic output requires review.

- Experimental paired tracking tests adjacent CT bands with order,
  separation and continuous H/V segments. It leaves conflicting flank
  assignments unresolved and requires physical review.

- Joint CT tracking can retry rejected guide samples on connected patches
  with H/V anchors. The audit records each recovery and limits distortion
  on the new faces during UV refinement.

- Guarded CT tracking in the joint notebooks compares candidate paths
  and exports layer risk, source UV and a separate refined raster.
  Physical continuity at a contact remains unverified.

- The [joint notebook workflow](../../notebooks/README.md#joint-turns) checks
  H/V alignment, distortion and CT reassembly across consecutive turns.
  CPU tests cover both signs on synthetic data. The continuous guide,
  local CT calibration and weighted flattening produced a connected chart
  for each sign on 18 field planes of PHerc1447. Both require review.
  A shared cut search compares observed support, local bending, distortion
  and step errors against +X without moving raster samples.
  Optional CPU tracking uses CT paths from registered H/V anchors.
  On the same PHerc1447 crop, opposing paths disagree through the gap.
  No supported track spans the 233 target columns. Independent registration
  and winding checks, physical sheet identity and GPU checks remain open.
- The 288 auxiliary Python files tracked at `c5ec3d1` have moved to native
  tools, shell checks, SDK or Studio tests. Tracked Python remains limited to
  the SDK and Studio. The 15 Colab workflows run Bash cells; two Python examples
  belong to the SDK. Regenerate older sheet renders before audit: both the field
  and mask need digests.
- The [standalone oracles](../../tools/oracles/README.md) check CPU results
  independently with native programs. The historical Core Python restore,
  comparison scripts, reference packages and their checks were removed.
  Enable `WF_FIBRE_QUALITY` and `WF_QUANT_OFFLINE` for the offline suites.
  The local installed Zarr differential passed 288 v2 and 384 v3 cases.
  The `vc_reader` source archive matched the checked-in CUDA lock pins.
  All 40 files under `src/vc_reader` matched the installed sources.
- [Fast CI](ci-runner.md#operation) tests the solver, CT and CPU inference
  with a 15-minute job limit. After two pilot timeouts, fast CI builds the
  tools first and runs four groups of checks. The full Release CTest suite runs in the
  Linux workflow. Linux and Lean run nightly and on manual dispatch.
- [Reconstruct a synthetic sheet](../tutorials/quick-start.md) with the C++ CLI.
  The Python SDK installs `sprezzatura-sdk`. The former Python CLI is archived.
  The [Python binding tests](../../python/sprezzatura/tests) run from the
  checkout. The SDK wheel contains only the package under `src/` and its metadata.
- Historical Core Python is not restored or used. `make test-packages` builds
  native artifacts and the SDK and Studio wheels. The Lean proofs remain in
  the checkout under `components/core/lean-verification`.
  Studio reads stored mesh chunks through the SDK. Archive and rollback
  validate every chunk with the library bound to the writer lease.
  The arrays SDK uses NumPy
  and `WF_SOLVER_LIBRARY` for stencil preparation and checkpoint validation.
  [Archive and rollback](../guides/field/checkpoint-migration.md) verify
  the traversal for interrupted first sweeps and preserve coarse corrections.
  Historical warm-start conversion remains unavailable.
- [Studio](../guides/studio/architecture.md) dispatches through the SDK and a
  private native worker queue. Use the [runbook](../guides/studio/runbook.md)
  for local checks.
- [Native inference](../guides/field/native-networks.md) supports the
  explicitly pinned [Qual V2](../guides/field/native-networks.md#qual-v2)
  and [ScrollPrize WSM v3](../guides/field/native-networks.md#winding-surface-v3)
  checkpoints. WSM v1 and v2 weights remain retired.
- [OpenCode](../guides/development/opencode.md) supports independent review,
  experiment records, handoff and documentation audits.

## Integration review and Paris4 preparation

The local integration commit `6588bbf37ed1b2a9368c89ead948268c0b563957`
consolidates the parity changes against `b16108f`. The independent static
review **blocks integration**. The earlier results below apply to their
individual batches. Reproduce these cases on the same candidate before
changing the implementation:

| Case | Observation | Acceptance check |
| --- | --- | --- |
| Studio run schema | The saved HTTP and MCP WSM states from `parity.ro4bz4JJ` include `checkpoint_sha256` and `inference_cuda`. The closed `ENGINE_RUN` schema omits them, `precision_profile_sha256` and `online`. | Validate queued and terminal CPU, CUDA, profiled and fetch responses against OpenAPI and MCP. Reject invalid digest and boolean types. |
| Inline Schwarz | The queue checks zero halo before the inline CT reader has derived the shape. | Compare `plan` and `run` on a 6 × 8 × 32 CT in both forms. Accept one block of width 32. Reject width 16 with zero halo. |
| Incompatible solver options | The queue checks `coarse_factor` and root fibre keys. Inline options use `coarse-factor`. Native recipes nest the inputs under `fibres`. | Reject factor 1 and incompatible Schwarz fibre inputs before an attempt is published. Check both representations. |
| Prepared storage | The SDK-009 budget regression calls a private converter. | Test public `PreparedRun` with 191,488 edges. Distinguish explicit resident row limits from automatic historical spill and record when observation files are read. |

The documentation pass covered selected SDK examples, dispatch, inference,
Studio and the [real crop procedure](../tutorials/native-real-crop.md).
The complete documentation audit, generated help review, site build and
combined checks are pending. The replacement RTX 5090 server is authorized
for the Paris4 A build, pilot and verification. The existing runner is
limited to automatic PR and merge workflows and a private CPU comparison
of crop A with the development annotations.

The private Paris4 inventory includes a density map, three development
regions, one validation region, one reserve and an extra absolute control.
All six CT crops are staged in separate private archives. The pilot
package contains native sources from `195176c`. The server received only
development crop A. The source, launcher and crop archive digests matched.
The evaluation labels and the other five crops remain off the server.
The 60/20/20 split counts the five main regions. Independence from model
training and related annotations remains unconfirmed. PHerc0139 remains
reserved for external evaluation.

On 21 December 2026, the [Paris4 A pilot](../tutorials/native-real-crop.md#prepare-a-separate-paris4-winding-pilot)
passed numerical verification on one 512³ CT crop. The model download
timed out. Three incomplete segments were replaced from a local copy.
All 24 segments and the assembled checkpoint passed SHA-256 checks.
WSM v3 ran on one RTX 5090 with CUDA 13.4, FP32, TF32 disabled and
heuristic algorithms. All 27 windows ran. Sign synchronization reported
zero conflicts across 158 overlap edges. Replay retained all windows.
The first inference command took 28.55 s. The sampled peak GPU memory
was 12,900 MiB (one-second sampling). Replay checked reuse only.
A second run on the same server inferred all 27 windows from scratch.
The tile archives, manifest, field and mask matched byte for byte.

The resident CPU FP64 Jacobi PCG field command took 20.37 s. It converged
after 3,658 of 4,000 iterations. Verification over 64 blocks gave relative
residual `9.885109609e-11` at tolerance `1e-10` and zero anchor error.
A separate C++ calculation on the same saved arrays gave `9.885109612e-11`.
The observation mask covered 491,144 of 2,097,152 nodes. This count measures
model support. The XY field gradient pointed away from the interpolated
scroll axis at all 11,546 observed nodes with six observed neighbours.
These nodes cover 0.55% of the grid.

The private comparison required eight observed corners per point.
At 38.4 µm, no absolute or relative point met this rule. Seven same-wrap
points yielded one pair out of 4,159 within-collection pairs. The raw
absolute difference was 0.153 nominal turns over 1.63 mm. One pair cannot
establish drift across distances.

A separate A run halved the grid spacing to 19.2 µm. It used the same CT,
windows, model and support rule. It paused after `prepare`. All 2,097,152
shared mask entries agreed. The finer mask retained all seven supported
points and added 166. The counts below use the same interior points and
all unordered pairs within each collection.

| Reference | Points at 38.4 µm | Points at 19.2 µm | Pairs at 38.4 µm | Pairs at 19.2 µm |
| --- | ---: | ---: | ---: | ---: |
| Absolute | 0/5 | 1/5 | 0/10 | 0/10 |
| Relative | 0/27 | 6/27 | 0/175 | 7/175 |
| Same wrap | 7/360 | 166/360 | 1/4,159 | 972/4,159 |

The first fine solve exhausted 4,000 iterations after 199.55 s. Its relative
residual was `1.5682557e-4` at tolerance `1e-10`. Both convergence checks
failed. This attempt published no field.

A new solve changed only the iteration limit to 12,000. It reused the
predictions. The prepared data digest and mask matched the first attempt.
CPU FP64 Jacobi PCG converged after 9,315 iterations in 455.18 s.
Verification over 512 blocks took 14.44 s. The relative residual was
`9.943438979e-11` with zero anchor error. The separate C++ calculation
gave `9.943438979e-11` at the same precision shown here.

The 19.2 µm field underestimated the magnitude of all seven supported
relative differences in two collections. At the nominal scale the lower
median absolute error was 1.689 turns with the recorded polarity and
4.431 with reversed polarity. Six pairs came from one collection. The
972 supported same-wrap pairs had a lower median absolute difference of
0.0397 turns, p95 of 0.3185 and maximum of 0.5963. Pairs share points.
An independent Node.js calculation used the same eight-corner rule and
no recalibration. Across 979 pairs the largest discrepancy from the C++
phase calculations was `5.33e-15` nominal turns.
The XY gradient pointed inward at 51 of 1,315,847 fully observed stencils
relative to the interpolated scroll axis. These development results leave
physical correspondence unresolved.

The seven relative pairs span at most four independent differences.
Their field differences were 42.3% to 47.7% of the annotated separations.
The [angular term](../guides/surfaces/native-turn.md#coordinates-and-support)
about the interpolated CT axis changed a contrast by at most 0.00182 turns.
Cells with zero observed corners covered 55.2% to 71.8% of each straight
segment, even though both endpoints had eight observed corners.

Including the fixed node gave a residual norm of `1.532e-8` for the
unconstrained grid equations. The minimum edge weight and the grid
Laplacian spectral gap bound the estimated iteration error below 0.016
turns for every contrast. This floating-point estimate concerns the
minimizer of the saved equations. It provides no physical error bound.

The pair with the median error spanned three annotated turns. The fine
field difference was 1.311 turns. Over 59.8% of its straight segment, no
corner of the fine cell was observed. The [support rule](../ref/native-observations.md)
sets the target to zero at rejected nodes. The [solver](../ref/native-solve.md#inputs)
averages the two targets and the two weights separately. A boundary edge
with one observed node retains half of that node's gradient at weight
0.5005. Inside a gap, a node with six rejected neighbours and no support
of its own takes the mean of its neighbours in this recipe.

The complete 38.4 µm predictions provided a separate check along the same
segment. The integrated gradient changed from 3.177 to 3.170 turns after
projection and to 0.642 after masking. Across six routes per pair, masking
retained 13.4% to 22.3% of the projected integral. These are path integrals
of coarse inputs. No coarse field value was scored at a relative point.

The transfer stopped after four of the 27 fine prediction archives.
None covered the seven pairs. Outside overlaps, the four archives reproduced
the mask, weights and available target components at 1,843,200 nodes.
Edges with one observed end made up 8.44% of the internal edges. They
accounted for 92.15% of the weighted squared discrepancy between the local
model phase increments and the prepared targets. This percentage describes
the cost of the local phase in those windows.

On 178,266 axial intervals between consecutive observed nodes with at least
one rejected node between them, the sum of absolute field differences was
47.6% of the corresponding sum for the local phase. Matching by window,
axis, length, endpoint direction, gradient magnitude and phase contrast
retained 51,344 intervals. The ratio was 53.4% on these intervals and
89.0% on weighted controls with full support. Intervals share nodes.
Support masking is the leading hypothesis for the deficit. Direct analysis
of the fine inputs at the seven pairs and a test of any correction remain
open. No new solve or scale adjustment was made.

An inference pilot on A used the same 27 windows of 192³ samples, stride
160 and reduction 2. The [stream rate](../guides/operations/benchmark.md#read-the-result)
excludes model load and subsequent sign synchronization. The original FP32
run processed 1.05 windows/s. With channel-first storage, batch one, TF32
off and heuristic algorithms, BF16 processed 1.37 windows/s without fused
attention and 1.80 windows/s with it. A separate profile counted 280 fused
calls over one warmup window and 27 measured windows.
Fresh FP32 and fused BF16 runs with these settings reproduced their
respective manifests and ran at 1.07 and 1.70 windows/s. A separate
fused BF16 run with batch three reached 1.84 windows/s.

With TF32 allowed, two fused BF16 runs at batch one produced identical
manifests and averaged 1.85 windows/s over 54 windows. The two FP32
reference runs averaged 1.06 windows/s. Mean wall time per `winding`
command fell from 35.08 s to 24.33 s, including startup and synchronization.

Two unprofiled passes after warmup took 237 ms per window for input padding,
transfer and network evaluation, 22 ms for node reduction and 191 ms for
feather weights and NPZ encoding with fused BF16 and TF32 allowed. With
TF32 disabled, the first stage took 261 ms. These timings exclude
the host stream. A had no air windows. The historical 25.4% occupancy
estimate uses a different grid. Even [air windows](../guides/field/native-winding.md)
produce archives. Creating empty maps and encoding them in memory took
239 ms per window in a separate CPU test. The full-volume inference time
remains unmeasured.

Compared with FP32, both batch-one fused BF16 configurations lost 3,948 observed nodes and
gained 3,299. The same 173 of 392 development points retained all eight
observed corners. Across all 27 raw window outputs, the mean absolute
phase difference was 0.000914 in both cases. The maximum was 0.044304
with TF32 allowed and 0.044314 with TF32 disabled. The maximum
absolute difference of a normal component was 1.99989. These comparisons
include borders and repeated samples in overlaps. They establish neither
BF16 equivalence nor the effect on the solved field.

Sign and offset calibration, CT alignment and sheet identity remain open.
The full scroll is on hold.
At 19.2 µm a dense FP64 field alone would need 1.27 TB. The server had
1.07 TB free. A full run needs a separate storage and processing plan.

## Complete turns from fibres and the scroll axis

**NO-GO for engineering.** The six exploratory Paris4 fits below failed to
recover three turns on withheld AFV traces. Physical sheet identity remains
unresolved. The WSM pilot is frozen. Two external C++20
controls used CPU FP64 [consensus](../ref/consensus.md) at `195176c` with
angular targets supplied by the tests. Neither solved a field.

- Two increasing radial fields fit the same visible H/V traces and span
  13 turns. Their two gaps contain 2 + 2 and 3 + 1 turns. The largest
  visible residual was `5.33e-15` turns. Revealing a trace across either
  gap gave a residual range of one turn for the other candidate.
- On a supplied three-turn path, 24 H arcs and 23 V connections fixed the
  contrast from the start to each arc end. Removing two connections allowed
  a one- or two-turn shift inside the first turn while all three full
  returns stayed correct. A false match fit the shifted samples. Restoring
  the connections exposed a contradiction in all 16 variants. These tests
  assume known correspondences and do not measure a detection rate.

The [C++20 experiment](../../benchmarks/turns.cpp) now fits a scalar
volume on a synthetic sheet. It uses angular consensus on separate H/V
fragments, local slope agreement and explicit edge and curvature penalties.
The coefficients use quadratic B-splines in XY and linear interpolation in
Z. They are unsuitable for direct use as nodal values in `surface.turn`.
To reproduce with a matching CPU workflow build, run
`make -f benchmarks/Makefile BUILD=build/parity-cpu CXXFLAGS="-O2 -ffp-contract=off" build/benchmarks/turns`
and `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 build/benchmarks/turns`.

The first fit reached the 12,000-step limit. A 60,000-step budget kept
the residual tests unchanged and exposed a V drift of 0.115 turns. A
curvature penalty reduced drift but left 4–10 nonpositive H increments
per case. The spline fit still had 2–3 at the strongest edge penalty.
Adding slope agreement passed all six development cases: two supplied
orientations and three edge weights. Each case had 768 positive increments
on a separate three-turn H path. Maximum drift ranges were 0.02319 turns
for H and 0.00213 for V against a 0.10 development limit. Training
fragments share vertices. The paths and thresholds are synthetic, and
the six cases reuse the geometry.

A second synthetic geometry changed the radial profile with height and
reversed every third fragment. A uniqueness check caught a repeated
training vertex before solving. Staggering the samples removed exact
vertex matches. The frozen estimator passed all six cases with maximum
H/V ranges of 0.02256/0.00196 turns and zero nonpositive H increments.
Both geometries use dense noise-free traces and a supplied axis and sign.
The original sector check missed a gap confined to the second turn.
The fixture now checks all 24 unwrapped sectors at each training height
before fitting. Only the generator has these interval labels.

An additional test withheld whole V traces in the second turn from
1.375 through 1.5 turns and every H fragment intersecting that interval
at 2400 µm. Six of twelve diagnostic fits passed. The other six had
local reversals. In all four geometry and orientation combinations,
one unconstrained spline coefficient could shift a held-out contrast
by one turn without changing any observation or the gauge.

The benchmark now reports `support` separately from numerical `pass`.
Before regularization it checks the difference in basis weights between
each sample and its path origin. A nonzero difference at an unobserved
coefficient forces `ABSTAIN`. Without such a witness, uniqueness remains
unresolved. Even with all traces present, 28 of 3072 H contrasts at
1800 µm and 130 of 6144 V contrasts had such a witness. The largest
absolute weight difference was below 0.00034. Changing the prediction
by one turn this way could require a physically implausible coefficient.
With crossings withheld, the largest difference exceeded 0.56.

Independent uniform XY perturbations of up to 9.6 µm per coordinate
left 8 of 12 numerical passes on each of two seeds. A three-point
weighted average gave 11 of 12 on each seed. On clean data it moved
the middle V point by up to 53.90 µm and introduced an H reversal.
Filtering relative to the axis removed the aligned V displacement but
left the clean H reversal and gave 9 of 12 passes on each noisy seed.
These are synthetic sensitivity tests with shared geometry. The noise
amplitude has no calibration against Paris4.

A seven-point local quadratic fit on the long H traces retained the
axis-relative three-point filter on the short V traces. It passed the
12 clean cases and 24 noisy development cases. With two previously
unused noise seeds it passed 23 of 24. One aligned case reversed at
increment 768 of 768 (−0.000319 turns). The last increment counts.
This rejects robustness for the tested interval.

To test the boundary effect, the generator added ten separate H
fragments that cross the two ends of the target interval. It kept all
original samples, random draws and 768 evaluation increments. All 36
development cases passed numerically. With two new seeds, both the
original and extended inputs passed 24 of 24. The smallest final
increment increased from 0.000205 to 0.003587 turns. An exploratory
comparison found lower absolute final-step error in 21 of 24 pairs.
The maximum H drift range increased from 0.03368 to 0.03492 turns.
The integrated replay matched all numerical records. Before any
crossings were removed, every filtered input still required abstention:
12 of 12 development inputs and 16 of 16 paired inputs. Each input
shares observations across three edge weights. At least one tested
contrast per input depended on an unobserved coefficient.

To run the filtered benchmark use `build/benchmarks/turns G C SEED`.
Set `G` to 0 for aligned or 1 for staggered samples. Set `C` to 1 to
add the boundary fragments or 0 to omit them. Seed 0 keeps the input
noise-free. Use 20261221 and 20261222 for development and 20261225
and 20261226 to reproduce the paired comparison. The original run
without arguments keeps the unfiltered controls. Exit status tests
numerical criteria and regressions. Check `support` separately.

In a separate synthetic test without a solve, adding H samples at
the original five heights reduced the count of contrasts involving an
unobserved coefficient from 172 to 36 at 1024 samples per turn. Eight
additional intermediate heights reduced this count to zero across all
12,288 sampled contrasts. All four partial cases retained a witness in
the withheld region. These tests use additional analytic observations.
The coverage test alone leaves uniqueness unproven.

A separate rank test used the stored spline weights before
regularization. Multiplication by 2⁵³ gave integer weights with exact
unit mass after rescaling. Elimination modulo 65537 and 1000003 gave
matching lower bounds on the rank of within-fragment differences.
In three complete designs only the constant shift remained on observed
coefficients. In the fourth, two proportional columns gave a second
independent null direction. These directions account for the entire
nullspace on the observed coefficients. All 12,288 sampled contrasts
used only observed coefficients and cancelled every such direction.
This establishes invariance under exactly invisible perturbations for
these designs. Conditioning and physical correspondence remain separate
questions. One partial design reached maximum rank on observed
coefficients while an unseen coefficient still allowed a one-turn shift.

An external C++ experiment used installed Eigen 3.4 to factor the same
quadratic objective. It retained one offset per trace and eliminated
the two-sample slope offsets analytically. Native verification checked
the original equations at relative tolerance `5e-11`. On the original
sampling at edge weight `1e-6`, the maximum prediction difference from
the iterative fit was `1.30e-7` turns after rounding up. With the dense
observations, all 12 clean fits passed. The largest H and V drift ranges
were 0.00645 and 0.00150 turns, respectively.

Four seeds perturbed each vertex independently by up to 9.6 µm in X
and Y. Seeds 20261221 and 20261222 were for development. Seeds 20261227
and 20261228 were new. Both the raw and filtered inputs passed all 48
fits each. The largest H/V ranges were 0.06001/0.01145 turns for raw
inputs and 0.04584/0.00975 for filtered inputs, rounded up. The maximum
separation error was below 0.05754 turns. All 768 sampled H increments
were positive per fit. The largest relative residual was below `3.26e-13`.
Each noisy design was reused for three edge weights. Noise on overlapping
fragments was independent. The experiment supplies the correct sign and
axis. It does not establish robustness to correlated tracing errors.

The first rank check was inconclusive for four of the 32 noisy designs.
A subset of observed pairs retained all probe coefficients in each of
these four cases and reached rank one below its column count. Every
perturbation invisible on the full data is also invisible on that subset.
No observations were removed from the fit. Invariance concerns the
sampled contrasts and does not bound errors from small perturbations.

The local [Bruniss AFV v2](../../components/core/DATA.md) matched the frozen
digest. A read-only C++ audit checked SQLite integrity, all 1,892,445 blocks,
931,104 traces and 344,875,721 vertices. The outer Z bounds round outwards
to 7000–17000 at 9.6 µm (L0 divided by four). This covers only part of
Paris4. The selected 1,024-plane band lies inside. Each plane had H and V
vertices in all eight 45° sectors under both tested conversions (`L0/4`
and `(L0−1.5)/4`). This count includes isolated vertices.
The other local Qual archive declares scan `20230205180739` at 7.91 µm.
It cannot extend the `20260411134726` band without a validated registration.

After splitting at band exits, 58, 17 and 9 distinct H traces spanned at
least one, two and three angular turns respectively under each conversion.
No V fragment spanned one turn. Nine H traces reached three net turns.
Only three of nine had radial increments of consistent sign at the first
three full returns from the fragment start. Adjacent returns could differ
in Z by over 171 L2 voxels. These are aggregate counts of predicted traces.
An independent static review passed for the measurements. Parent identity
sets matched at all three thresholds in a subsequent comparison. Four
of the nine long fragments had identical source intervals. In each
conversion seven of the nine parents had a single in-band run. The
other two each had a separate run, which the comparison kept apart.

Sampling every eighth turn gives 17 one-turn radial differences per
long fragment. All 153 signs agreed across conversions. Only one of nine
fragments maintained a strict radial sign across all 17 differences.
The maximum adjacent-turn Z difference reached 222.19 L2 voxels.
These comparisons use each fragment's own start. They do not resolve
registration, the cause of radial changes or physical sheet identity.

The same seven parents had a single run in both conversions. Of 153
radial differences, 38 had the opposite sign to their own fragment's
first difference. A continuous synthetic sheet with positive separation
at fixed Z also exhibited sign changes along a path with varying Z.
The CT inventory required both ends of each difference under both
conversions, a 24-voxel margin and an upper interpolation corner. The
two local caches contained 12 of 300 requested blocks by path and size.
No pair met the full inventory rule. This check did not read CT values
or validate the intervening arcs.

The subsequent CT diagnostic used the 300 inventoried public L2 blocks
(600 MiB). Their lengths and single-part ETags matched the downloaded
bytes. All 12 cached blocks matched byte for byte. A second export
from the archived inventory reproduced the complete key list. The CT
was used only for this diagnostic.

For each of the nine long H fragments, the diagnostic sampled 25
points at eighth-turn intervals. It compared the trilinear CT intensity
at each point to the mean at six offsets of ±115.2 µm along X, Y and Z.
Every fragment had positive median contrast under both conversions.
All required corners were available and nonzero.

| L2 conversion | Positive points | Median contrast (uint8 levels) | Both ends positive, same sign as first radial difference | Both ends positive, opposite sign |
| --- | ---: | ---: | ---: | ---: |
| `(L0−1.5)/4` | 205/225 | 30.87 | 97/115 | 32/38 |
| `L0/4` | 209/225 | 33.39 | 101/115 | 33/38 |

A second C++ calculation using the same points and blocks reproduced
the counts. The largest aggregate discrepancy was below `8e-15` levels.
The points share fragments and the pairs share endpoints. This local
contrast supports correspondence to brighter material at the sampled
locations. It cannot determine the registration convention, explain
radial changes or establish continuity between the locations. Keep
these exploratory samples separate from blind acceptance.
An independent static review passed for this local diagnostic. The
unchanged executable rejected three additional synthetic cases: a zero
corner confined to a displaced control and a dark path in either
conversion alone.

### Paris4 exploratory fit on real fibre predictions

On 21 December 2026, a local experiment withheld all nine long H parents.
It excluded 158 more sampled parents at protected crossings. A separate
check matched all 18 selected intervals to the archive and found zero
shared parents or hits in 14,096 protected cells among 13,402 retained
parents. The smaller sample contained 3,379 of those parents. These are
nested samples from one archive. Independence of upstream errors is unknown.

Each conversion used the same three configurations. The fit used only
H/V predictions and the axis. Each field used nine Z planes at 1.2288 mm,
an angular slope scale of 0.5 mm, curvature weight `1e-4` and edge weight
`1e-6`. CPU FP64 factorization used installed Eigen and CHOLMOD. The largest
relative residual against the centered equations was below `2.39e-14`.

| XY spacing | Sampled parents after exclusions | Failed paths | Abstentions | Passed |
| --- | ---: | ---: | ---: | ---: |
| 2 mm | 3,379 | 18 | 0 | 0 |
| 1 mm | 3,379 | 0 | 18 | 0 |
| 1 mm | 13,402 | 18 | 0 | 0 |

Each row counts nine paths twice, once per conversion. A free coefficient
absent from observations affected each abstaining path. Absence of this
witness does not prove uniqueness. The numerical checks failed in all 54
cases. In the larger sample, after three angular turns the signed field
change ranged from −0.101 to 0.653 turns, rounded outwards. The expected
change was 3 ± 0.10 turns. Each path had 301–394 nonpositive increments
out of 768. The drift range on the original arc exceeded 2.81 turns in
every case. In a subsequent training check, only two input fragments in
each larger sample reached one net turn. Both failed the combined endpoint
and drift range check. This limits what the test can establish about
other sampling designs.

A separate calculation from the saved fields reproduced the uniform
metrics within `2.16e-13` turns and matched all 1,296 sector flags and
all 54 counts of nonpositive increments.
It shared the intervals and axis. An independent static review passed
for the corrected exploratory check. The corrected ten-voxel comparison
changed zero split decisions. The controls rejected a jump confined to
an intermediate vertex and required abstention on an unsupported path
with perfect numerical scores.

The available CT blocks and two caches lacked the lower interpolation
corner at 1,529 of 6,921 sampled positions for `(L0−1.5)/4` and 1,534 for
`L0/4`. Every path had gaps. This inventory used file availability only.
The result rules out advancing with these configurations. It cannot
distinguish estimator error from incorrect AFV associations or establish
whether the physical sheet changes. Keep these paths out of tuning and
blind acceptance.

### Why the Paris4 training fit lost turns

The postmortem kept the larger training sample and the 1 mm XY grid.
It used neither the nine withheld parents nor CT. Only two H fragments
reached one net turn in each conversion. The two parent IDs matched.
One source interval changed. About 96% of H fragments and all V fragments
advanced less than one eighth of a turn in absolute net angle. Both
families occupied all eight angular sectors.

The following check measures the absolute error at the first full
angular return, the absolute endpoint error and the range of field
minus unwrapped angle over each training fragment. The partial check
requires all three errors to be at most 0.10 turns. The counts refer
to one fragment from each of the same two parents per conversion.

| Terms retained in the fit | First return error (turns, rounded) | Within all three limits per conversion |
| --- | ---: | ---: |
| Only the two H fragments with a full return | 0.003–0.007 | 2/2 |
| All H | 0.021–0.072 | 1/2 |
| All H plus V vertex consensus only | 0.302–0.392 | 0/2 |
| All H plus V slope terms only | 0.260–0.337 | 0/2 |
| All H and V | 0.457–0.462 | 0/2 |
| All H and V without slope terms | 0.171–0.317 | 0/2 |
| All H and V with both spatial penalties divided by 1,000 | 0.458–0.463 | 0/2 |

The same grid can reproduce both training returns. Adding the other H
fragments raised the drift range of the second fragment above 0.17 turns.
Adding V to all H then reduced both predicted first returns to about
0.54 turns. Each V term alone was sufficient to exceed the first-return
limit with all H terms retained. The largest relative residual across
the 14 comparisons was below `3.03e-14`. The least-squares objective
allows these errors to reduce other residuals. It has a free offset
per fragment and no explicit
bound on errors over full turns.

At the original fit, a separate calculation tested the direction of
minimum coefficient norm that would restore each first return alone.
For the first fragment, V contributed the largest opposing derivative.
For the second, H fragments with less than one net turn did. These are
local derivatives. Removing a family and refitting changes the whole
field. The comparisons retain the original weights per observation;
the total weight changes with the sample. They do not identify faulty
individual traces or prove a cause for every withheld failure.

### Sparse full-turn constraints on training arcs

Assuming both training arcs were correct, a new fit kept the same
H/V subset and weights. It imposed a change of one turn over 360°
starting at 0°, 22.5° and 45° from the start of each arc. Both conversions
met all six equalities within `1e-10` turns. The relative stationarity
residual stayed below `2.39e-14`.

At 11.25°, 33.75° and 56.25°, every additional 360° contrast missed
the target by more than 0.14 turns (limit 0.10). The drift range
over all vertices was 0.665–0.744 turns, rounded. The first and second
arcs had 84 and 109 nonpositive increments out of 256 respectively in
each conversion. Local p95 errors at 1, 2 and 4 mm all exceeded 0.18
turns (limit 0.05), using linear interpolation of vertex residuals.
A second calculation on the saved coefficients reproduced the counts
and matched the reported arc metrics within `5.03e-14` turns.

Independent static review confirmed the negative result.
These three exact returns per arc were insufficient even on the training
paths. The additional contrasts share training data. Physical continuity
remains unverified.

### Distributed drift penalty on the two training arcs

The next fit retained the six equalities and multiplied the vertex
consensus weights of the two full-turn H fragments by 10,000. This
stress test applied a soft penalty at each vertex and checked the
0.10-turn range limit after solving. All other weights stayed fixed.
Both conversions met the limits on endpoint error, local drift and
all additional returns. The largest vertex range was 0.01435 turns
rounded up. The first arc still had four and three nonpositive
increments in the two conversions. The second had five in each.
Both arcs therefore failed in both conversions.

The comparison used the same remaining training fragments within each
conversion. It counted crossings of the 0.10-turn vertex range limit
relative to the sparse-return fit. Only the scoring process read the
earlier fields.

| L0 shift before division | Family | Fragments | Failed before | Failed after | Newly failed | Recovered |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1.5 | H | 7,563 | 231 | 249 | 30 | 12 |
| 1.5 | V | 5,886 | 147 | 218 | 76 | 5 |
| 0 | H | 7,556 | 231 | 250 | 30 | 11 |
| 0 | V | 5,885 | 148 | 219 | 77 | 6 |

The joint test rejected this weighting. The two long training arcs
improved at the expense of other observations, particularly V. This
does not establish that the constraints are physically incompatible.

### Qual Paris4 archive: separate DLS coordinates

The local all-length Qual v2 archive uses DLS `20230205180739` at
7.91 µm in native XYZ. Both checked copies of the spiral dataset axis
belong to the ESRF experiment. Neither establishes a DLS axis.
The Qual screen uses the central DLS band Z `[6508,7750)` by vertex.
It assumes no registration to the ESRF band. It uses no field, CT
intensities or annotations.

For a proposed minimum continuous radius `r` and upper bound `S` on
axis XY displacement per unit Z, three net turns require at least
`6πr` of axis-relative XY path length. Sum the XY length and `S`
times the total absolute Z movement for an upper bound. In each
coordinate, opposite cardinal directions also require five alternating
excursions of at least `2r − S × Z span` when this value is positive.
These are necessary conditions on one polygonal run. They cannot
establish actual turns, traversal order or physical sheet identity.

The archive contained 2,916,818 H and 3,570,085 V curves. The screen
tested H only. With a hypothetical `r = 2 mm` and `S = 0.25`, splitting
at edges longer than ten native voxels (79.1 µm) left 854,485 runs
from 297,762 parents. None met the length requirement. The screen
split 938,723 long edges and found no repeated consecutive vertices
within runs. No parent passed even at `r = 1 mm` and `S = 1`.

For diagnosis only, retaining long edges left 301,279 runs from
300,671 parents. At the prespecified 2 mm and 0.25 settings, 95 parents
met the length requirement and ten also met the excursion requirement.
Band exits still split runs. The archive records polyline simplification.
Long edges could reflect that simplification or gaps. The ten candidates
depend on retaining such edges and cannot establish continuous support.
The strict result excludes only a single stored run under the stated
assumptions. Combining fragments and measuring actual turns require
separate evidence.

The angular follow-up tested the ten diagnostic parents, one run each.
It covered possible mid-height centers on a 0.25 mm XY lattice. The
angular allowance includes axis movement across the run and the distance
to the nearest lattice point. Under the same radius and inclination
assumptions, four runs failed the necessary angular test. Four others
contained subarcs with more than three net turns about a constant
grid center and a minimum chord radius above 2 mm. The other two
passed the necessary test without such a witness on the lattice.
The two angle calculations agreed within `1.03e-14` turns on the
checked spans. They shared the same radial tests and accumulation.

Each witness may use a different center. This establishes geometric
possibility on four stored polylines. It leaves the long-edge gaps,
physical axis, local orientation and sheet identity unresolved.

The shared-center test kept the same four runs and the 0.25 mm grid.
Individually they admitted 689, 2, 661 and 5 constant centers for three
net turns with a 2 mm minimum radius. Requiring strictly monotone
angular traversal on the subdivided chords left 244, 2, 15 and 5
centers respectively. No tested constant center worked for all four,
even without the monotonicity requirement.

For an axis with XY displacement at most 0.25 per unit Z, the necessary
angular tests shared 74 grid points at the common reference plane
Z = 7129. These are possible rounded positions. They do not establish
that any single axis works. The test leaves both off-grid constant
centers and varying axes unresolved at that stage. Long edges remain
diagnostic only.

### Shared tilted axes on Qual polylines

The next screen tested 370 positions at Z = 7129, including four
subcell centers around each of the 74 grid points. A straight tilted
axis moves linearly in XY with Z. Each slope component used a step
of 0.05 and the slope norm was at most 0.25.

| Axis | Tested | Three net turns on all four | Strictly monotone on all four |
| --- | ---: | ---: | ---: |
| Vertical | 370 | 0 | 0 |
| Tilted | 29,600 | 25 | 0 |

The 25 witnesses establish that a shared straight axis can give all
four stored polylines three net turns at a minimum radius of 2 mm.
Each polyline may use a different subarc and traversal direction.
None of the sampled axes met the strict monotonicity test on all four.
The necessary angular bound retained 135 vertical and 9,485 tilted
cases, plus 2,007 of 7,400 rounding cases outside the slope limit.
The latter were ineligible as witnesses. The maximum difference
between the two angle calculations was below `1.51e-14` turns.

Off-grid monotonicity remains unresolved. These axes were tested on
the same diagnostic polylines used to select the search region.
They do not establish a physical DLS axis or continuous sheet support.

The off-grid search covered each of the 74 reference cells with a box
in two position and two slope coordinates. It split each root before
applying the angular bound because the initial radius uncertainty was
too large. It then bounded both traversal signs on each subarc, allowing
endpoints inside edges. The FP64 search stopped at the prespecified
200,000 visits. It split 12,502 boxes, rejected 9,428 outside the slope
disk and rejected 178,070 by the joint geometric test.

The result was `ABSTAIN`. No tested midpoint supported strict monotone
three-turn subarcs on all four runs. All 106 open boxes were unvisited
when the budget ran out. Their sizes can differ. Their count gives no
estimate of the fraction of parameter space remaining. The evidence
records aggregate counts and cannot resume the search directly.

The next experiment starts from the same 74 cells. It bounds radial
uncertainty separately at each vertex using that vertex's distance
from the reference plane. If every axis in a box places a vertex
inside the forbidden radius, a valid subarc cannot pass through it.
The test still allows either incident edge to contain a partial
endpoint. Each batch saves the unvisited nodes and records leaves
that reached the depth limit separately. The full run starts at the
roots and checks every reloaded list against its in-memory copy.

Five batches of 200,000 visits produced no shared monotone witness.
The search split 62,501 boxes and rejected 40,608 by slope and
346,625 by geometry. Another 550,266 reached depth nine without
resolution. The 90 unvisited boxes included 21 entire root cells.
The verdict remains `ABSTAIN`. Processing only the unvisited boxes
would leave the depth-limited cases unresolved.

The measured run used no external restart. Its saved lists alone
omit previous depth counts and the remaining budget. A separate
restart implementation checks a digest and preserves both counts.
It passed synthetic interruption and corruption tests. The real
archive run provides no evidence of external restart equivalence.

### Angular reversals on the 25 shared tilted axes

For each of the 100 axis and run combinations the diagnostic minimized
the largest angular fall from a peak to a later trough. It considered
both directions and contiguous windows of at least three net turns
on the previous subdivision, with the same chord radius constraint.
The scale of one development sampling interval (1/256 turn) served
only to describe magnitude. Strict monotonicity remains required.

All 25 axes had a smaller worst minimum fall than that interval.
Runs 1, 3 and 8 each had zero minimum fall on every axis. Run 5
had a positive minimum on each axis, from 0.01894° to 0.05516°
rounded. Its selected peaks were in the 225°–270° sector, between
1.99968 and 2.10922 turns from the selected start. Reversing file
order and using polar differences changed scores by less than
`2.23e-16` turns. Both calculations shared the same minimizer.

After review, an instrumented run reproduced all scores byte for byte.
The 25 selected peak and trough pairs mapped to the same consecutive
stored vertices on run 5. The edge measured 88.54 µm in XYZ, above
the strict 79.1 µm cutoff. The observations share that edge and do
not constitute independent replications. Other tied windows may exist.
This result cannot distinguish simplification, tracing error and
physical deformation. It does not measure drift of the field.

### Effect of simplifying the Qual trace

The archive reports Ramer–Douglas–Peucker simplification with a
maximum deviation of 0.25 native voxel (1.9775 µm). Assume that
retained vertices stayed fixed and that omitted points lie within
this distance of their replacement segment in XYZ. For each of the
25 tilted axes, project the segment and its surrounding tube into XY
along the axis. If the projected tube stays in one open half-plane
relative to the center, restoring points inside it preserves the net
angle between the endpoints. It can still change local angular steps.

On all 25 axes the lower bound on the projected tube's distance
from the center exceeded 8.094 mm. The net angle of the selected
edge remained negative under those assumptions. Restoring omitted
points alone cannot remove that reversal. The unsimplified parent
was unavailable for direct comparison among the checked local files.

Separately, allow both endpoints to move in XYZ and minimize the
larger displacement needed to make their angular difference zero.
The minimum ranged from 1.386 to 4.161 µm across axes, rounded.
Six minima fell below 1.9775 µm and 19 exceeded it. The simplification
bound supplies no error estimate for retained vertices. No points
were moved. This test addresses neither tracing accuracy nor drift
of the fitted field.

### One correction of shared drift and orientation violations

Each fit rebuilt the distributed solution from the training subset and
axis. Its first stage matched the earlier coefficients byte for byte.
For every fragment exceeding the range limit, a new term targeted a
0.05-turn residual difference between its previous maximum and minimum.
For each nonpositive first-turn step, another term targeted the signed
angular increment. Each term had weight 10,000. One simultaneous refit
retained the original terms and all six return equalities.

| L0 shift | Initially failing other H/V fragments | Recovered | Still failing at another pair | Newly failing | Nonpositive steps on the two full arcs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 467 | 115 | 352 | 790 | 39 and 52 |
| 0 | 469 | 112 | 357 | 787 | 39 and 51 |

All reconstructed original extreme pairs met the 0.10-turn limit after
the refit. Other pairs on most of those fragments still exceeded it.
Each conversion introduced 85 new nonpositive steps across the two
arcs. The joint test rejected this correction. Relative stationarity
remained below `7.18e-15`. A second evaluator matched arc metrics
within `4.16e-14` turns. The diagnostic checks selection counts;
ties could change the precise vertex pair.

This test leaves open whether simultaneous inequalities on all vertices
and steps are feasible. A bound on each fragment's residual about a
free center would cover all pairs without choosing extrema in advance.

### Accumulated drift inequalities on Bruniss training fragments

For each fragment, a center within 0.05 turns of every residual exists
if and only if the residual range is at most 0.10 turns. The next
experiment started from zero and scanned all vertices every round.
It accumulated inequalities for violating extreme pairs, retaining
earlier pairs. Each of 32 rounds used 32 cyclic projection sweeps.
Each sweep included all 512 signed first-turn steps and ended with
a joint projection onto the six exact return equalities. The inner
targets were 0.09999 turns for range and 0.000001 turns for steps.
Only the final scan determined the verdict.

| L0 shift | Retained pairs | H over limit | V over limit | Nonpositive steps |
| --- | ---: | ---: | ---: | ---: |
| 1.5 | 39,856 | 818/7,565 | 1,072/5,886 | 219/512 |
| 0 | 40,084 | 851/7,558 | 1,093/5,885 | 205/512 |

Both candidates failed. From round 1 to round 32 the number of V
violations rose from 372 to 1,072 and from 374 to 1,093. The worst
final V ranges exceeded one turn in both conversions. A second
evaluator used extended precision for all fragment ranges and the
two long arcs. It reproduced the counts and found maximum imposed
return error below `9.05e-14` turns. Exact returns can coexist with
large interior errors. Finite projection sweeps do not determine
whether a feasible field exists. These training checks establish
neither stationarity nor physical correspondence.

### Local compatibility of Bruniss training returns

The search tested three vertex pairs about one turn apart on each
of two long H fragments in both conversions. It tried to express each
field difference as a weighted sum of nearby differences within
shorter H/V fragments on the same 1 mm grid. The maximum angular
span among eligible donors was below 0.801 turns in both conversions.

All 12 searches abstained. Five local matrices failed the numerical
full-row-rank check. The other seven produced negative trial margins
after accounting for the 0.10-turn range allowance on each contrast.
The largest trial margin was −0.2671 turns. No real candidate reached
the exact arithmetic check. The search establishes neither a local
contradiction nor the existence of a jointly feasible field.

### Joint range infeasibility on the Bruniss 1 mm grid

Stacking the six windows per conversion resolved the previous
feasibility question for this grid. Each window contributed one
long H vertex pair and the same short H/V pairs as above. The
linear programs used shared global coefficient indices. The counts
include repeated rows. Both candidate fields failed the range test.

| L0 shift | Rows | Candidate errors above 0.10 | Candidate maximum (turns) | Certified lower bound (turns) |
| --- | ---: | ---: | ---: | ---: |
| 1.5 | 5,977 | 947 | 0.169040 or less | 0.168018751 |
| 0 | 5,490 | 933 | 0.167963 or less | 0.167137623 |

After the candidate failures, a supplemental test used the same
rows `A` and angular targets `u`. For each conversion it found
nonzero rational weights `w` with `Aᵀw = 0`. For every real vector
of spline coefficients `x`, the largest absolute error in `Ax − u`
is therefore at least `|wᵀu| / ||w||₁`. A separate integer calculation
checked cancellation at every coefficient and rounded each lower
bound down to nine decimal places. Both checks share the selection.

The selected pairs alone preclude a 0.10-turn range on every training
fragment with these binary64 rows, 1 mm XY spacing and nine Z planes.
Changing solver weights or iteration counts cannot satisfy this limit.
The certificate requires neither exact return equalities nor step
constraints. It does not identify a faulty trace or decide feasibility
on a finer grid. No blind data contributed to this test.

### Isotropic grid spacing on the same Bruniss pairs

All seven spacings admitted a coefficient vector satisfying every
selected pair in both conversions. The coarsest tested was 614.4 µm.
The largest absolute pair error across the 14 candidates was below
0.058372 turns. Exact rational checks used the stored binary64
coefficients. The original coarse row hashes matched in both modes.
Changing the spacing also changed Z resolution and spline placement.
These measurements do not locate a sharp resolution threshold.

Each step below compares consecutive samples on the first turn of
each of two training H arcs. A step is ambiguous if its difference
uses a coefficient absent from all selected pair differences. The
candidate sets unused coefficients to zero. Counts use 512 steps
per conversion in L0 shift order 1.5 and 0.

| Spacing (µm) | Ambiguous by pair support | Nonpositive in candidate |
| ---: | ---: | ---: |
| 19.2 | 512, 512 | 504, 504 |
| 34.56 | 512, 512 | 504, 504 |
| 38.4 | 512, 512 | 504, 504 |
| 76.8 | 512, 512 | 500, 500 |
| 153.6 | 510, 510 | 487, 486 |
| 307.2 | 496, 496 | 450, 457 |
| 614.4 | 409, 419 | 422, 420 |

A supplemental check examined the basis support of all 4,286,853
and 4,286,857 training vertices, including the two arcs. In ascending
spacing order, the counts of steps depending on an absent coefficient
were 24, 6, 16, 2, 4, 0, 0 and 36, 10, 2, 2, 0, 0, 0 respectively.
Only 307.2 and 614.4 µm cleared this necessary check in both modes.
The check did not fit all vertices. A coefficient can occur in a
vertex basis and still cancel in a contrast. Zero missing coefficients
cannot establish uniqueness, stability or positive advance.

### All training fragments at 307.2 µm

The 33 × 258 × 258 ZYX grid used the same 32 rounds of 32 projection
sweeps as the 1 mm comparison. Every round scanned all training
vertices in the frozen divisor-8 sample. The six imposed return errors
remained below `1e-10` turns. Both final candidates failed.

| L0 shift | H over limit | V over limit | Total over limit (1 mm → 307.2 µm) | Nonpositive steps out of 512 (1 mm → 307.2 µm) |
| --- | ---: | ---: | ---: | ---: |
| 1.5 | 155 | 150 | 1,890 → 305 | 219 → 286 |
| 0 | 146 | 157 | 1,944 → 303 | 205 → 211 |

All four endpoint errors were below 0.10 turns. The full residual
ranges on the same arcs were 0.3447 to 0.4518 turns, rounded.
The smaller grid spacing reduced the number of range violations
while increasing the number of nonpositive steps in both modes.
Feasibility at this spacing remains unresolved.

The original evaluator could substitute a later zero crossing for
the starting point after an initial reversal. A synthetic regression
reproduced the error in both orientations. The corrected evaluator
uses the first vertex at zero progress. All four training starts had
positive signed increments. Rechecking the saved fields produced
byte-identical reports.

### Equal first-turn steps at 307.2 µm

The next training experiment retained the six return equalities and
all inequalities. It also imposed a signed advance of 1/256 turn
on the first 255 steps of each long arc. The first return fixed the
last step by summation. The extended precision checker measured
all 512 steps and found a maximum error below `1.39e-13` turns.

| L0 shift | H over limit | V over limit | Nonpositive steps | Nonpositive half steps |
| --- | ---: | ---: | ---: | ---: |
| 1.5 | 157 | 144 | 0/512 | 188/1,024 |
| 0 | 144 | 153 | 0/512 | 181/1,024 |

The intermediate samples used first crossings at odd multiples of
1/512 turn. The largest absolute deviation from the mean of the
two bounding field values was 0.11861 and 0.09245 turns, rounded.
Total fragment violations fell from 305 to 301 and from 303 to 297.
Both candidates failed. Enforcing equal steps can conceal reversals
between samples. This test does not establish infeasibility of the
weaker positive-step requirement or a physical change of sheet.

### First-turn edge constraints at 307.2 µm

Each sweep added an advance target of 0.0001 turns/mm along every
training edge of the two first turns. The last edge ended at the
interpolated return. The 516 equalities and all earlier inequalities
remained in force. An extended precision diagnostic compared the saved
equal-step fields with the new fields on the same 10,108 edges.

| L0 shift | Nonpositive edges | Nonpositive half steps out of 1,024 | H over range limit | V over range limit |
| --- | ---: | ---: | ---: | ---: |
| 1.5 | 2,324 → 680 | 188 → 25 | 157 → 160 | 144 → 154 |
| 0 | 2,343 → 646 | 181 → 22 | 144 → 152 | 153 → 163 |

All 512 imposed steps advanced in both modes. The maximum absolute
midpoint deviation fell below 0.005 turns in both. The final fields
missed the internal slope target on 702 and 664 edges. Both candidates
failed the sign and range checks. The improvement between imposed
samples does not establish continuous monotonicity or feasibility.

### Last loss of advance in the final sweep

Instrumentation reproduced both fields, reports and round logs
byte for byte. All 10,108 edges advanced immediately after their
own projection in the last sweep. For each final nonpositive edge,
the diagnostic recorded the last change from positive to nonpositive.

| L0 shift | Later edge | H range | V range | Joint equalities | Ambiguous | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 317 | 2 | 14 | 347 | 0 | 680 |
| 0 | 320 | 5 | 16 | 305 | 0 | 646 |

No single operation accounted for a strict majority in both modes.
Before the joint equality projection, 665 and 653 edges lacked
positive advance. The final counts alone conceal sign changes in
both directions. These results describe the recorded projection
order. They do not establish that any constraint is incompatible.

### Equality-preserving corrections at 307.2 µm

After the zero scan, the solver imposed the 516 equalities before
the first inequality. It projected each correction direction into
the null space of the equality matrix. Across 1,024 sweep ends,
the maximum absolute equality error before rounding correction
was below `6.37e-13` turns in both modes.

| L0 shift | Nonpositive edges / 10,108 | Nonpositive half steps / 1,024 | H over limit | V over limit | Maximum V range (turns) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 680 → 199 | 25 → 5 | 160 → 158 | 154 → 153 | 0.1675 → 0.3075 |
| 0 | 646 → 209 | 22 → 2 | 152 → 152 | 163 → 158 | 0.1899 → 0.3926 |

Both modes met the comparison criterion for counts. The maximum
midpoint deviations rose to 0.0222 and 0.0280 turns, rounded.
All imposed steps advanced. Neither long arc passed in either mode.
Both candidates failed. Joint feasibility remains unresolved.

### Paired vertical range excess at 307.2 µm

For each V fragment, excess was the positive part of its residual
range minus 0.10 turns. The comparison paired the saved edge and
equality-preserving fits within each conversion. A fragment counted
as shared if its new maximum-minus-minimum contrast used a nonzero
coefficient of any of the 10,108 first-turn edge contrasts.

| L0 shift | Shared V | Share of positive excess changes | Sum of excesses (turns) | Range of the new worst V (turns) |
| --- | ---: | ---: | ---: | ---: |
| 1.5 | 83/5,886 | 22.29% | 1.1037 → 1.2480 | 0.1303 → 0.3075 |
| 0 | 80/5,885 | 28.05% | 0.9719 → 1.4312 | 0.1443 → 0.3926 |

The shared group had a larger mean increase per fragment in both
modes. It accounted for less than half of the increases in each,
so the predefined concentration criterion failed. Neither new worst
contrast shared a coefficient. This classification uses the new
extrema only. It does not exclude overlap elsewhere on the fragment
or indirect effects through other constraints.

### Last sweep of the worst vertical contrasts

For each conversion, the diagnostic fixed the two vertices of the
worst final V contrast and replayed sweep 1,024. Both fields, round
logs, peak errors and reports matched the original run byte for byte.
The table reports changes in turns. The last column counts increases
above `1e-12` turns from range cuts whose original coefficient support
intersected both the fixed contrast and the first-turn edge union.
The denominator includes every positive change.

| L0 shift | Start → end | Gross increase | Gross decrease | Share of increases |
| --- | ---: | ---: | ---: | ---: |
| 1.5 | 0.307328 → 0.307485 | 0.017340 | 0.017184 | 1.20% |
| 0 | 0.391535 → 0.392650 | 0.047924 | 0.046809 | 76.96% |

Only the second conversion met the strict majority criterion.
All measured changes came from range corrections. Both contrasts
already exceeded 0.30 turns at the start of the sweep. The replay
does not identify when the errors arose or establish a common cause.

### Onset of excess in the two fixed V contrasts

The full replay matched the coefficient hashes at all 1,024 sweep
ends in each mode. It checked the absolute residual contrast of the
same fixed vertex pairs after every operation. The minimum distance
to the 0.10 threshold exceeded `8.56e-6` turns in both modes.

| L0 shift | First excess sweep | Contrast before → after (turns) | Recoveries | Last entry sweep | Sweep ends over limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 33 | 0.00832 → 0.17774 | 25 | 195 | 957 |
| 0 | 33 | 0.02863 → 0.66326 | 143 | 994 | 654 |

In each mode the first crossing occurred at the 48th newly added
range cut of the second round. Both cuts were horizontal. Matching
positions do not establish matching fiber identities. The final
entries into excess were also horizontal. Only the first mode's
last cut shared raw support with both the V contrast and the edge
union. The predefined classes differed. Persistence refers only to
the remaining operations through sweep 1,024.

### Source of the first vertical threshold crossing

The 48th new cut in sweep 33 used the same H parent and the same
ordered pair of original vertices in both conversions. The fixed V
contrasts used the same V parent but different ordered pairs. The
reader verified the source coordinates before comparing indices.
Matching records do not certify physical sheet identity.

From the state immediately before that cut, the diagnostic applied
the H correction to a disposable copy without preserving the 516
equalities. The original replay retained them. Both updates reached
the H bound within `1e-10` turns. All values below are in turns.

| L0 shift | V before | V after on copy | V after preserving equalities | Maximum equality error on copy |
| --- | ---: | ---: | ---: | ---: |
| 1.5 | 0.00832 | 0.06868 | 0.17774 | 0.40314 |
| 0 | 0.02863 | 0.25838 | 0.66326 | 0.39864 |

Preserving equalities amplified both changes. Only the first copy
stayed within the V limit. Both copies violated the equality limit.
This single update does not establish joint infeasibility or explain
the later persistent crossings.

### Joint correction of the two training fragments

A disposable copy started immediately before the 48th new cut of
sweep 33. Projecting both selected contrasts to 0.09999 turns while
preserving the 516 equalities left the complete H and V fragments
over the limit in both modes. The next 1,024 local sweeps constrained
all vertices of both fragments. The table compares the original
H-only update with the resulting local correction at this point
in the fit. Ranges are in turns.

| L0 shift | H range | V range | Other fragments newly failing / recovered | Nonpositive edges / 10,108 |
| --- | ---: | ---: | ---: | ---: |
| 1.5 | 0.683818 → 0.099990 | 1.007971 → 0.099995 | 7 / 4 | 816 → 1,125 |
| 0 | 0.693301 → 0.099990 | 1.024734 → 0.099990 | 6 / 3 | 840 → 1,161 |

Both fragment ranges met the 0.10 limit together with the 516
equalities. Extended summation used the same binary64 basis rows
and angular targets. This numerical result covers the two selected
training fragments only. The correction transferred errors to other
fragments and failed orientation. Global feasibility remains open.

The supplemental check reproduced the local reports byte for byte.
It compared each edge with the original H-only update. At shift 1.5,
538 edges lost positive advance and 229 recovered. At shift 0, 625
lost positive advance and 304 recovered. Across the 1,024 local
sweeps the maximum equality error before rounding correction was
below `1.75e-14` turns in both modes.

### Preserving positive edges during the local correction

The next disposable branch protected every edge with positive
advance after the original H-only update at sweep 33. It applied
those inequalities after the local range cuts in each of 1,024
sweeps. Both selected fragment ranges stayed below 0.10 turns at
the final check. The maximum equality error before rounding was
below `1.34e-13` turns. No protected edge lost positive advance.

| L0 shift | Protected edges | Recovered edges | Remaining nonpositive / 10,108 | Other H newly failing | Other V newly failing |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 9,292 | 159 | 657 | 1 | 4 |
| 0 | 9,268 | 173 | 667 | 0 | 5 |

One other V recovered at shift 0. The local result establishes
compatibility of the two ranges, the 516 equalities and the selected
positive signs at the sampled edges. It still transfers range errors
and leaves earlier nonpositive edges unresolved. The branch did
not change the original fitted fields.

### Preserving passing ranges and positive edges together

The next local branch also protected every other fragment whose
range met the limit after the H-only update at sweep 33. It scanned
the protected set every 32 local sweeps and retained each detected
violator for all subsequent sweeps. The final scan covered every
training fragment. The largest selected range was below 0.099991
turns. All 516 equalities passed. No previously passing fragment
failed and no previously positive edge lost advance at the final
check. One additional V fragment recovered in each conversion.

| L0 shift | Protected fragments | Recovered edges | Remaining nonpositive edges | Other failing H / V with increased range | Largest range increase (turns) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 12,959 | 182 | 634 | 11 / 20 | 0.507663 |
| 0 | 12,949 | 180 | 660 | 12 / 20 | 0.518731 |

The increase counts use a difference above `1e-10` turns relative
to the H-only update. The largest increases occurred on V fragments.
This local result preserves pass status while allowing substantial
deterioration among earlier failures. The two copies still had 489
and 491 range failures. Neither copy qualifies for acceptance.

### Limiting deterioration of previously failing fragments

At sweep 33 the next local branch limited each other fragment to
the larger of 0.10 turns and its range after the H-only update.
The absolute pass limit remained 0.10. The initial implementation
could activate a cut on an unchanged fragment because it used
different precisions for the limit and the comparison. The corrected
run used extended sums for both. A separate decimal check compared
13,449 and 13,441 pairs of native ranges, excluding the two targets.

After 1,024 local sweeps both target ranges were below 0.099991
turns. No other previously failing range increased. No new range
or edge sign failure occurred at the final scan. One additional
V fragment recovered in each mode. The maximum error across 516
equalities before rounding correction was below `1.31e-13` turns.

| L0 shift | Recovered edges | Remaining nonpositive edges / 10,108 | Remaining range failures |
| --- | ---: | ---: | ---: |
| 1.5 | 184 | 632 | 489 |
| 0 | 187 | 653 | 491 |

The check shares the native geometry and widths. These results
apply to a disposable local correction. They leave global feasibility
and physical correspondence unresolved.

### Simultaneous reduction of excess ranges

At sweep 33 the next disposable branch retained 90% of every excess
above 0.10 turns present after the H-only update, using the same
1,024 local sweeps and prior protections. The two selected fragments
still targeted 0.10 turns. A decimal check compared every other
fragment against its individual contracted bound and abstained near
the comparison tolerance. Both modes reproduced all earlier checks.

| L0 shift | Range failures before → after | Recovered range failures | Nonpositive edges before → after | Recovered edges |
| --- | ---: | ---: | ---: | ---: |
| 1.5 | 490 → 484 | 6 | 816 → 614 | 202 |
| 0 | 492 → 488 | 4 | 840 → 647 | 193 |

No previously failing fragment missed the 10% contraction or grew;
there were no new range or sign failures. The maximum local equality
error before rounding was below `1.32e-13` turns. These checks cover
a local branch only. Global feasibility and physical correspondence
remain unresolved. The closing independent review of the tolerance
controls was not available because the reviewer reached a usage
limit; earlier observations were addressed and their tests passed.

### Absolute range compatibility at the local branch

The next disposable branch applied the fixed 0.10-turn cap to every
other fragment at the same sweep-33 baseline, with a 0.09999-turn
cut target, 1,024 sweeps and positive-edge guards. Both target
fragments and the 516 equalities stayed within tolerance. The final
paired check covered 13,449 and 13,441 other fragments and reported
maximum final ranges by family.

| L0 shift | Other range failures before → after | New range failures | Maximum final H / V range | New nonpositive edges | Remaining nonpositive edges |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 490 → 1 | 0 | 0.10000381 / 0.09999976 | 3 | 607 |
| 0 | 492 → 7 | 1 | 0.10019510 / 0.10001752 | 14 | 619 |

The hypothesis of simultaneous range satisfaction within this fixed
budget was not met: one other H fragment remained above 0.10 in the
first mode, and seven others in the second, including one new
failure. Protected-edge signs also changed. This is a negative
result for the local experiment within 1,024 sweeps, not a proof of
global infeasibility. Global feasibility and physical correspondence
remain open. The corrected evidence bundle passed independent static
review, which also confirmed the calculation of maximum final widths
and the paired checks.

### Convergence check with 4,096 local sweeps

Repeating the absolute 0.10-turn cap test with 4,096 sweeps at the
same sweep-33 baseline removed every other range failure in both
conversions. All 516 equalities and both target ranges passed.
The wall-clock watchdog was extended from 420 to 3,600 s because
the larger sweep count exceeded the inherited limit; no numerical
criterion changed.

| L0 shift | Other range failures | Maximum final H / V range | New nonpositive edges | Recovered edges | Remaining nonpositive edges |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 0 | 0.09999999 / 0.09999976 | 0 | 212 | 604 |
| 0 | 0 | 0.09999986 / 0.09999855 | 7 | 235 | 612 |

At shift 1.5 the local copy satisfied the absolute range, equality
and protected-edge criteria. At shift 0 every range also passed,
but 7 protected edges lost positive advance, so the combined check
remained inconclusive. This shows that the earlier one and seven
range failures were incomplete convergence within 1,024 sweeps;
under four times the budget the remaining observed failure is
edge-sign preservation in one mode. Global feasibility and physical
correspondence remain open.

### Convergence check with 8,192 local sweeps

Doubling the local budget to 8,192 preserved the absolute range
result in both conversions: no other fragment exceeded 0.10 turns,
and the targets and 516 equalities passed. In the second mode only
one protected edge still lost positive advance, down from seven at
4,096 sweeps and 14 at 1,024. The first mode retained zero lost
edges.

| L0 shift | Other range failures | Maximum final H / V range | New nonpositive edges | Recovered edges | Remaining nonpositive edges |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 0 | 0.09999999 / 0.09999976 | 0 | 212 | 604 |
| 0 | 0 | 0.09999986 / 0.09999987 | 1 | 236 | 605 |

The combined witness remains inconclusive because of that single
edge loss at shift 0. The decrease in lost edges with increased
sweeps is consistent with slow convergence rather than a demonstrated
global contradiction. Global feasibility and physical correspondence
remain open.

### Local witness with 16,384 sweeps

At 16,384 local sweeps the corrected branch met the absolute range
and equality criteria in both modes with zero new nonpositive edges.
Every previously passing range remained passing, every other failing
range recovered, and every edge with positive advance after the
H-only update retained it. Four hundred ninety and 492 range failures
recovered respectively. 212 and 236 edges recovered from the earlier
nonpositive set, leaving 604 nonpositive edges in each mode.

| L0 shift | Other range failures | Maximum final H / V range | New nonpositive edges | Recovered edges | Remaining nonpositive edges |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 0 | 0.09999999 / 0.09999976 | 0 | 212 | 604 |
| 0 | 0 | 0.09999986 / 0.09999855 | 0 | 236 | 604 |

This is a witness for the local constraint set at sweep 33 after
discarding the branch. The original fitted field is unchanged and
still fails training acceptance. The 604 pre-existing nonpositive
edges and all out-of-sample and physical checks remain unresolved.
Global feasibility and physical correspondence are not established.

### Final-field polish

Applying the same constrained projection to the actual final field
after the original 1,024-sweep replay produced a candidate satisfying
all fragment ranges, the 516 equalities, all 512 step inequalities
and preserving every originally positive edge. The original replay
artifacts remained byte-identical; the polished field hashes are
`f5ee6e664d1f4e8f32819310f6d831811765404e0c68064f2b90c0995ac997ae`
and
`c00a31cb1e4fa0951cb64f852332129a7df5fc26cb81ec3f8bee95ec387f6325`.

| L0 shift | Range failures | Max final H / V range | Step violations | New nonpositive edges | Recovered edges | Remaining nonpositive edges | Arc score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 0 | 0.09999999 / 0.09999963 | 0 | 0 | 33 | 166 | 0/2 |
| 0 | 0 | 0.09999997 / 0.09999998 | 0 | 0 | 32 | 177 | 0/2 |

This is a training-constraint witness on the actual field, not
scientific acceptance. Both long-arc scores remain 0/2 because the
local 1/2/4 mm drift criteria fail even though the total range meets
0.10 turns. Out-of-sample and physical validation remain pending.

### Final-field training witness with local drift constraints

Adding linear drift bounds at 1, 2 and 4 mm on both long arcs for the
actual final field raised the arc score to 2/2 in both conversions.
All fragment ranges, 516 equalities and 512 steps passed; no
originally positive edge lost advance. The largest median drift was
0.000623 turns and the largest p95 was 0.03900 turns. The polished
field hashes are
`67127ca8f85baca680b91d354638bdca1372cf37dac8b1a30d0c8b4c25676cda`
and
`15d43ad51feeb02992d06f2aaf538d78963a4d5a4f6b5077db520395f6bd6a3d`.

| L0 shift | Range failures | Step violations | Arc score | New nonpositive edges | Recovered edges | Remaining nonpositive edges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 0 | 0 | 2/2 | 0 | 42 | 157 |
| 0 | 0 | 0 | 2/2 | 0 | 30 | 179 |

This is a training-field witness only. Pre-existing nonpositive edges
remain and no reserved, independent physical or whole-scroll
validation has been performed. Scientific GO remains pending.

### Attempt to enforce all edge inequalities on the final field

Starting from the same replay with the same 16,384 polish sweeps and
drift constraints, guarding every one of the 10,108 edge inequalities
with an inner safety margin of `1e-9` turns did not reach the witness.
The paired decimal check validated 10,108 edge rows in each mode.

| L0 shift | Range failures | Maximum final H / V range | New nonpositive edges | Remaining nonpositive edges | Below target edges | Arc score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 5 + 12 | 0.100408 / 0.102881 | 24 | 88 | 176 | 1/2 |
| 0 | 3 + 10 | 0.101296 / 0.102559 | 25 | 83 | 170 | 1/2 |

The extra edge pressure recovered some earlier edges but degraded
ranges, drift arcs and previously positive edges. This is negative
within the fixed projection budget and does not prove infeasibility
of all-edge orientation. It shows that the tested ordering and
budget cannot satisfy the full combined training set.

### All-edge polish with 32,768 sweeps

Doubling only the final-field polish budget to 32,768 sweeps
improved some edge counts but still failed the combined training
criteria.

| L0 shift | Range failures | Maximum final H / V range | New nonpositive edges | Remaining nonpositive edges | Below target edges | Arc score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 4 + 11 | 0.100889 / 0.102007 | 18 | 73 | 145 | 1/2 |
| 0 | 3 + 11 | 0.100930 / 0.102303 | 23 | 74 | 148 | 1/2 |

The combined conflict persists despite the doubled budget, so more
sweeps alone do not resolve the interaction between all-edge guards,
range caps and local drift. This remains a negative result for the
tested projection scheme, not proof of global infeasibility.

### Isolating the all-edge conflict without drift cuts

Disabling the drift cuts at 16,384 polish sweeps still left conflicts
between all edges and range caps. In both modes ranges failed and
new nonpositive edges appeared, so local drift is not the cause of
the observed range/edge conflict in this projection scheme.

| L0 shift | Range failures | Maximum final H / V range | New nonpositive edges | Remaining nonpositive edges | Arc score |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 5 + 12 | 0.100126 / 0.102038 | 25 | 89 | 0/2 |
| 0 | 4 + 11 | 0.100122 / 0.102105 | 24 | 84 | 0/2 |

This negative diagnostic does not prove infeasibility; it localizes
the tested obstruction to the interaction between all-edge guards
and the range caps (or the iterative projection scheme), independent
of local drift.

### Two-phase warm start with all edges

Running 16,384 sweeps with positive-only edge guards and then
16,384 sweeps with all edge guards (retaining range and drift cuts)
still did not satisfy the combined training criteria.

| L0 shift | Range failures | Maximum final H / V range | New nonpositive edges | Remaining nonpositive edges | Arc score |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 5 + 14 | 0.100771 / 0.102602 | 25 | 88 | 1/2 |
| 0 | 5 + 13 | 0.100899 / 0.102291 | 25 | 82 | 1/2 |

Warm starting from the ranges/drift witness likewise did not resolve
the range/all-edge conflict under this projection scheme. The
result remains negative and inconclusive about global feasibility.

### Held-out evaluation of the frozen training witness

The frozen training-witness fields were evaluated without changes
on the nine reserved H traces per conversion. Every trace abstained:
640–750 of its 769 uniform samples depended on B-spline coefficients
not supported by the training vertices. `held_passed` was 0/9 in
both modes, but no trace is a valid pass or failure contrast under
the support rule. Extending observable support or using independent
physical evidence remains necessary; no reserves were used for
fitting.

Report incompatible constraints and abstain on unresolved returns.
Compare against the current objective on new development paths, with
false joins, missing turns and correlated errors as controls. A fitted
return cannot serve as an independent test of its own accuracy.

Verify trace registration and connectivity across the 360° band before
a blind fit. Reserve whole traces, crossings and their derivatives before
selecting links. The proposed criterion for limited engineering is a
blind reconstruction of at least
three consecutive turns selected in advance. Check the same physical sheet
throughout each turn and across each cut against independent CT traces.
Require correct orientation and separation, full coverage of the selected
path, no sheet jumps and independent review. Report abstentions by sector
and layer. An unresolved interval prevents acceptance of that path.
Full-scroll processing requires separate evidence.

## Verification and limits

The parity audit at `b16108f` found five P0, 40 P1 and 18 P2 issues.
Independent reviews cover all five P0, 40 P1 and 17 P2 issues within
the scopes below. `HIS-1` remains open.
`CAT-4` passed CPU review on `parity.JNpVhQRC/results.KgU969ke`.
The comparison covered 269 cases and bound 72 fields in 19 cases to
their producers. It rejected a common boolean-to-integer change, missing
or altered worker PIDs and CRLF in `COMMITTED`. Historical response
checks cover only the fields retained by the baseline.
Independent CPU review passed the five P0 cases on the frozen change
`edges-p0.diff`: Zarr decoding, Zarr edges, coarse norms, verification
recovery and C++ argument validation. On CPU candidate `parity.Rw3RfxwN`,
independent review also passed `NUM-1` through `NUM-7` and `ABI-2`.
On `parity.aVpE7UTZ`, `ABI-3` passed CPU review. The C11, C++20 and
ctypes layouts matched for 33 structures and 246 offsets. The C callback
probe passed Memcheck with zero errors and zero suppressions.
`SDK-7` passed CPU review on `parity.L24txcKK`. The field receipt has
16 common keys and five certificate keys. A requested bound that cannot
be represented is present with a null value.
`OPS-1` passed pilot review across separate CPU, GPU, TLS and recovery
candidates. Release qualification still requires a single frozen revision.
The callback regression on `parity.jKVskSKS` passed review. A stop
marker created by `before_publish` prevented delivery and left the
inbox empty. A later concurrent stop remains outside this test.
`WEB-5` passed 25 identifier cases and 15 isolation cases on SQLite
(`parity.JQEwdplk`). `CAT-2` passed 180 discovery queries and installed
signature checks on `parity.1TXI1j48` with curl enabled.
On `parity.kx4cFRjr`, CPU review passed `SDK-6` for the five compatibility
arguments and both Zarr sampling modes, `CAT-5` for 16 producer identity
crossovers, and `STU-12` for 22 continuations and three refinement cases.
The same candidate reproduced a confidence collision between a bridge
and a measured point on a different chain in the same family.
On `parity.wUTxn2h1`, `API-6` passed 44 SQLite cases per transport.
Two incompatible concurrent geometry declarations returned 200 and 409
and produced one audit event. For `CFG-5`, 12 AFV downloads from verified
revisions matched 24 local exports across six inputs. `CAT-6` passed
discovery and denial checks for local MCP and Studio MCP. Typed inventory
access through the main catalogue remains open.
`SDK-9` passed local CPU review on `parity.JNpVhQRC`. The 710 calls
included 14 typed WFROWS calls and 181 negative cases with independently
specified causes. The checks covered PCG iterations, Schwarz sweeps,
events and recovery from a previous generation.
`CFG-4` passed CPU review on `parity.VGGLCi5b` for 87 cases and six
additional page checks. Of the 87 cases, 59 included Studio. All six
interfaces distinguished invalid width, invalid height and a conflict
between pixel dimensions and physical pitch.
On `parity.e7bHNccz`, the package, documentation, fast and pilot checks
passed after restoring the approved Ridge requirements. This candidate
precedes the prediction and winding metadata checks.
On `parity.JNpVhQRC`, `CAT-3` passed CPU review for 694 arguments,
92 aliases, 19 paused cases and eight stage comparisons. On
`parity.Yj86JBKW`, 87 archive, rollback and conversion cases passed.
Additional tests exposed invalid cursors accepted without `--order`.
`SDK-10` passed review for historical uncompressed generations on
`parity.ahvz5qah`. The 36 cursor checks include both order modes.
The native reader also accepts DEFLATE with zlib. BZIP2 and LZMA
remain Python-only. Conversion to `blocks` or `prepared` remains closed.
`parity.9RwJtBHF` passed the package, documentation, fast and pilot
checks before the bridge angle and Studio response schema changes.
`CFG-3` passed CPU review on `parity.vdePBESg` with the subsequent
profile documentation. The 200 cases covered 800 calls through the
CLI and the C, C++ and Python interfaces.
On `parity.erN6wrjS`, review passed `STU-4` for the 100 historical
control cases: 44 completions, 41 pauses and 15 rejections.
On `parity.GJbAAfki`, review passed `STU-3` for five prepared resume
stages from two starting positions.
On `parity.VoTFbLP6`, review passed `SDK-3` for the eight prepare and
submit combinations and `SDK-5` for the installed CPU residual, including
four device rejections. The installed module and library hashes are in
`results.OMybVXrq` and `results.cyKMJvwW`.
On `parity.oSV8yoGR`, review passed `SDK-2` for resident execution,
session continuation, block verification and rejection of recipe changes
and cursor rollback before workspace mutation.
`SDK-4` passed for retention across 125 generations. A zero retention
request left the paused workspace unchanged before a valid continuation.
The same CPU review batch passed `STU-2` for 41 option comparisons and
four alternatives, `STU-5` for nine input representations and 157 file
pairs, and `STU-7` for delivery and isolation across 22 attempts per
transport. `parity.emgALyi6` resolves the two `observed.npy` paths in
the integration test and records eight passing browser tests.
On `parity.Y3mQxGBP`, `WEB-3` passed 32 HTTP and MCP checks for UTF-8
request sizes, revision integrity, document digests and worker progress.
On `parity.eexJwLUc`, `CFG-1` passed independent CPU review across 77
preparation contexts. The 25 controls and 237 mutations preserved 47 valid
follow-up solves and rejected all 17 previously deferred failures at preparation.
On `parity.LJl7nRJ3`, `NN-1` passed synthetic CPU review for profile
selection and isolation across six interfaces (`results.mkgSxWca`).
`NN-2` passed synthetic CPU review for fibre maps
at depths 5 and 3. `API-2` and `API-3` passed review on SQLite with
development identities. The checks included 688 role combinations and
432 additional requests to real handlers. PostgreSQL 16 also passed 59
filter cases and 32 additional checks on `parity.VuIJysFG`. OIDC and
inference with authorized weights remain pending.
On `parity.GodFsAzO`, `CAT-1` passed CPU review for 462 command and
option pairs and 49 retirements, including the nine additional geometry
commands. `API-4` passed CPU review for import recovery after interruption,
remote consent and revocation over HTTP and MCP.
On `parity.VuIJysFG`, `WEB-2` and `WEB-4` passed review for 38 transfer
cases, 242 historical GET requests and nine mesh bindings.
`API-5` passed CPU review for restoration, retention and the 64 TiB
reservation limit on SQLite with development identities.
On `parity.LZpCn93G`, `CFG-2` passed CPU review for 17 JSON and
Schwarz cases across the six interfaces.
`API-1` passed review for the six log streams, UTF-8 boundaries,
historical attempts and SSE reconnection in both Studio modes.
`STU-8` passed CPU review on `parity.GodFsAzO` for repeated stop requests,
checkpoint recovery, verification and the distinct audit failure exit code 4.
The same candidate passed `HIS-2` for eight historical actions, administrative
permissions and idempotency. `SDK-8` passed for 134 geometry and site cases
across six interfaces, including repeated inputs.
On `parity.qfmQjMWB`, `WEB-1` passed CPU review for 2,125 HTTP/MCP
comparisons and 38 additional cases. `STU-10` passed review for local
development transport across 89 tools. HTTPS and OIDC remain pending.
On `parity.rVJSMFWv`, `STU-10` also passed review for multipart downloads
through six interfaces and rejection of a truncated response.
On `parity.pdit0fSK`, all 37 `STU-1` starts ran through six interfaces.
Tests reused the portable recovery recipe and a private WFROWS session.
All six interfaces also loaded a WFROWS seed, evaluated five inline plans
and retrieved a pinned Zarr chunk from Vesuvius Challenge Open Data
(PHerc0009B, CC BY-NC 4.0). HTTP and MCP returned the original bytes
in ranges. Both rejected online access without administrative authorization.
`parity.uoOwHvdC` linked 109 pairs and 420 fields to 1,693 cases.
Earlier comparisons included private worker errors and partial MCP downloads.
The public comparison in `parity.pkvJCDgC/results.NBH87pDI` combined
1,402 cases from `parity.wUTxn2h1` with 291 from `parity.pkvJCDgC`.
It checked 10,158 diagnostics and 14,458 downloads per transport.
The response schema pilot on `parity.jJa8aYb0` compared 418 cases and
reproduced 1,344 observations. It checked the absence of 69 retired
observations. A separate queue test exposed an undeclared session cursor.
`STU-11` passed CPU review after the fix. `parity.5oVmeSlW` repeated
the matrix and `parity.6fABSLQ9` rejected string iteration counts at
both cursor locations. `STU-1` recorded the 14 inferred options in
`parity.pkvJCDgC/results.utZWFhIF`. A separate test showed that
`audit-surface` admitted a recipe with `args`.
`parity.pkvJCDgC/results.DKTMeodG` repeated the public comparison on
one candidate with the same counts. After the admission fix,
`parity.7z5RtwF4` checked 294 exact rejection causes per transport across
all 37 operations. `parity.LGD4FRpB` checked 66 assignments, their products
and cross-project session rejection. `parity.FKnPsfJX` verified UVW
diagnostics for CT level and spacing. `parity.GckVDN4l` passed 28 SDK
tests. `STU-1` passed CPU review for that worker and the frozen matrix.
`parity.Jed5NFhg` reconstructed the 1,402 general recipes to check the
admission change. It did not repeat their scientific execution.
The historical Studio suite had 25 failures on `parity.q9FPGVLH`.
On `parity.aUaE3RtH`, 24 affected tests passed with the complete native
build and frozen sources. The remaining profile test passed with uv
0.13.13 in `results.iSqgjOhv`. The subsequent JSON admission fix passed
review on `parity.6M0lQ0jB` (two targeted tests and three queue tests).
HTTP accepted a registered Winding manifest. HTTP and MCP rejected an
extra document even when its name matched a frame identifier.
The `HIS-1` inventory (`parity.vdePBESg/results.zR3gxOv4/his1.json`)
lists 1,381 parameters from 60 historical operations. The original
comparison identified 31 matching paths, 17 alternatives, eight unmatched
operations and four retired Atlas operations. Parameter conversion and
physical equivalence require separate evidence.
The parser replay in `results.htTDlmLz` stopped at a missing `tifffile`
import. The temporary server became unreachable before a retry. The
available synthetic inputs cannot establish physical equivalence.
`parity.2BMuvBD1` passed fast checks, pilot verification, distribution
tests, documentation checks and qualification planning before the final
UVW diagnostic and Studio admission edits. Full checks on the combined
candidate remain pending.
On `parity.G8wREwyG`, `STU-6` passed CPU review for AFV geometry,
9,234 physical rows and the analytical solution. `STU-9` passed for
attempt events, cursors and diagnostics. Studio exposes `status`,
`report` and `monitor` through run state and filtered events.
These decisions cover the frozen changes and their stated CPU cases.
Later interface changes require separate review.

On tree `a961b1aaa1c32569a3ecb723b89c1cd4090152e9`, the native field
pilot on two RTX 5090 GPUs passed (`parity.wA0l9gFx`). One and two GPUs
produced identical field hashes through 11 sweeps on 209,475 nodes.
On `parity.olfnhyL8`, both devices passed the FP32 and FP64 field oracles.
One device passed the SLIM volume, planar and direct checks with
cuDSS 1.0.0.35 (`results.Kh85sTST`).
The full CT crop converged on one GPU. The two-sweep split crop tested
restart and device order; it did not converge on CPU or two GPUs.
WSM v3 with published weights and synthetic CT produced identical archives
and manifests on one and two GPUs. Both runs reused all eight windows.
The extended campaign `parity.lgDOe3Al` stopped at the device occupancy
check. Physical review and release qualification remain open.
The extended `make test-multigpu` repeat (`parity.qlP0FgPD`) passed on
`c72fe610efb1627bbff473f29cb62aa7c75f38d8`. Its final receipts include
the native pipeline, real crop, both device oracles, SLIM and its profile.
`parity.ncEhKmBZ` passed both device oracles and workers, the pipeline,
real crop, heuristic WSM FP32 and BF16, CUDA quantization and SLIM.
These builds precede the fix for coincident points on different chains.
`parity.G5pAke4s` repeated both workers, both oracles, the pipeline,
the crop, heuristic WSM, both CUDA tests and SLIM after that fix.
It precedes the corrections for rounded reach and weak links next to bridges.
`parity.XLwz8Ov9` passed the same GPU checks after both corrections.
It precedes the angular and nearest-neighbour fixes. The CPU reproduction
on `parity.pkvJCDgC` rejected a straight diagonal and chose a more distant
neighbour when both squared distances rounded to one.
`parity.curTic3H` passed the GPU checks after those fixes. Reversing the
device order also gave identical WSM archives and manifests on one and
two GPUs with heuristic selection in FP32 and BF16. This build precedes
the bridge angle correction. On CPU, `parity.ahvz5qah/results.ISzCNffB`
split a straight diagonal into two chains at a turn limit of 1e-7 degrees.
`parity.Ht7bsp8i` passed the GPU checks after the diagonal fix. Subsequent
CPU tests on `parity.UHq6JELz` and `parity.64HG2Tuv` showed that rounding
could erase a turn or a gap increment above 1.5 samples.
`NN-3` passed CPU review on `parity.d1zrtd8Z` with eight gap checks,
67 tracing cases and six interfaces. The same diff on `parity.ro4bz4JJ`
passed the two CUDA tests, both device oracles, pipeline and crop checks.
Heuristic WSM FP32 and BF16 passed through HTTP on one GPU and MCP
on two GPUs on that candidate.
On `parity.olfnhyL8/results.lDGZ535c`, Studio completed WSM v3 inference
over HTTP on one GPU and MCP on two. With measured BF16 algorithms,
the two tiles had identical probabilities, normals and feather weights.
Phase differed by up to 0.00007439 and gradient components by up to
0.000000984 (`results.sPINuGgG`). This comparison varies both transport
and device count. It does not isolate the source of the differences.

On tree `2a24bccee39173bc76a6302af905fc482846e9cd` (`parity.rLJtjoxj`),
the heuristic algorithm selection produced equal values for all five
arrays in both tiles over HTTP on one GPU and MCP on two GPUs, in FP32
and BF16. The input was synthetic CT with published WSM v3 weights.
The reverse comparison used MCP on the second GPU and HTTP on both.
It also passed in both precisions. With channels last, both routes
passed on two GPUs. The CUDA BF16 and quantization tests passed.
Each GPU separately passed the Studio field comparison over both routes
on 1,536 nodes. The largest absolute difference from CPU was below
1.217e-13. These checks do not establish equivalence for measured algorithms.

On CPU, `parity.xdi9RfO9` reproduced a rejected Ridge link at a positive
slope. The corrected comparison retains the slope, slack and displacement
separately. The Ridge, AFV and fibre stream tests passed. Independent
review accepted the slope correction within this scope.
On `parity.aVpE7UTZ`, 67 instrumented CPU cases checked that 32 Ridge
and 24 Qual settings reached the native calls. `parity.JQEwdplk`
repeated those checks and passed review for independent confidence
at coincident positions across families. A separate translation test
exposed a missed neighbor during lateral thinning (`results.qIhOgaeG`).
The GPU build of the same diff (`parity.3XSsBARX`) passed the WSM
heuristic FP32 and BF16 comparisons, field checks on both devices,
pipeline, real crop, quantization and SLIM volume, planar and direct tests.

On `parity.v7AE7qOD`, 36 HTTP and MCP checks passed for Original CT
exports and rejections. A separate standalone array named `0` under a
directory named `0` failed with its own attributes. `parity.1TXI1j48`
passed review for 48 cases including a container with distinct attributes.
The event writer
test failed in parallel and passed ten isolated runs. Its cause remains
open. On `parity.L24txcKK`, the SDK rejected submission and recovery
while the queue stop marker was present.

On `parity.6TTAz0cq`, WFROWS seed and resume matched the CLI in both
HTTP/MCP orders. Each route rejected an incompatible seed and preserved
the parent session. Both routes rejected invalid online Zarr origins,
budgets and hashes. The build without curl rejected both online starts
on `parity.jqiFcCPn`. A separate local HTTPS pilot (`parity.8A2ih752`)
used two ephemeral OIDC identities and a private CA. Project lists and
details matched through REST and the native MCP client. On
`parity.uoOwHvdC/results.PP5uIV20`, both the CLI and shared library
matched four REST responses each. Both rejected a missing private CA,
an invalid PEM file and a hostname mismatch with a trusted CA. Production
identity, runtime lock and deployment checks remain pending.

On `feat/reconstruct-cli` (base `8085fe1`), `sprezzatura reconstruct` and
`sprezzatura.commands.reconstruct` orchestrate fibre tracing, WSM inference,
field solving, spiral calibration, surface extraction, flattening, rendering,
and audit purely from flags, generating immutable configs under `configs/`,
storing stages in disjoint subdirectories, and publishing `RECONSTRUCT.json`
with `physical_review: "unassessed"`. Worker subprocesses receive per-child
`SPREZZATURA_NN_CHECKPOINT_SHA256` overrides without mutating parent `environ`,
and omitted `--wsm-sha256` / `--fibres-sha256` default to the published WSM v3
and `fibre-v2` (Qual V2) digests. Verified on CPU: Release `-DWF_WERROR=ON`
build (`sprezzatura`, `sprezzatura_sdk`, `sprezzatura-nn`,
`workflow_reconstruct_test`, `native_inference_chain`), targeted CTest
(`workflow-fibre_stream`, `workflow-winding_stream`, `workflow-reconstruct`,
`workflow-reconstruct-nn`, `workflow-volume`, `workflow-sheets`, `workflow-sdk`,
`workflow-sdk-python`), `native_inference_chain`, Python SDK tests (`31/31`),
`generate_commands.py --check`, `tools/ci/run_clang_tidy.sh` (`0` diagnostics
on `reconstruct.cpp` and `workflow.cpp`), `make docs-check`, `make docs-audit`,
and independent read-only diff re-review (`APPROVED` after fixing 5 blockers).
Pending: CUDA runtime, macOS arm64, full real-scroll evaluation, and
`make verify` release qualification.

On `feat/accept-qual-v2-checkpoint` (base `b16108f`), `sprezzatura-nn` accepts
explicitly pinned Qual V2 (`network_weights/`) checkpoints alongside
`fibre_unet/` checkpoints and rejects ambiguous archives containing both.
WSM v1 and v2 remain retired, and Qual V2 has no production qualification.
Verified on CPU: Release `-DWF_WERROR=ON` build (`sprezzatura`,
`sprezzatura-nn`, `nn_test`, `native_inference_chain`), targeted CTest
(`11/11`), `native_inference_chain` (including synthetic `network_weights/`
stream, unpinned rejection, and ambiguous rejection), real unmodified
`checkpoint_final.pth` smoke test (rejected without pin; `TRACED` with pin,
`8/8` windows, `73` ridge nodes), `tools/ci/run_clang_tidy.sh` on
`engine/src/nn/serve.cpp` (`0` diagnostics), `make docs-check`,
`make docs-audit`, and independent read-only diff review (`APPROVED`, static
only). Pending: CUDA runtime, macOS arm64, full real-scroll evaluation, and
`make verify` release qualification.

At `96e138a`, the qualification tooling rejects native route comparison
reports and their rows, including copies in restart history, and reads ctest
JUnit suites without the optional errors attribute. Fast checks and the
documentation site pass on `main`. `make verify` uses independent native
oracles, the native certificate checker and Lean proof plus axiom audit
without Python Core. Historical comparison scripts and reference packaging
were removed. The private matrix still reports 247 open requirements.

At `09c5f5c` on `feat/remove-python-core`, a clean-tree local `make verify`
passed all 35 jobs with Lean 4.19.0, native and field oracles, Lean witness
certification, installed SDK profiles and isolated wheel checks, Studio tests
and browser checks. The receipt has no failures, blocked jobs or
inconclusive results (`result.json` SHA-256
`f40326a00c02681f281b7170f4b1745564f1930c57924442310082e5adb4b912`).
This is local verification evidence, not release qualification. The private
matrix remains open.

At `f74b311` on `feat/remove-python-core`, a clean-tree local `make verify`
passed all 36 jobs, including the installed arrays SDK checks in a NumPy-only
environment (10 tests; log SHA-256
`3af2b1672d912c9601c5d22f12a06bcb9ea5d86128dd081d171535ee8200f3f9`).
The receipt is recorded at
[`records/evidence/native-verify-f74b311.json`](../../records/evidence/native-verify-f74b311.json)
with SHA-256
`615b90910a53455f6b3af0cd82614d4927d4f586d8db7b1cf7828634460a2a54`.
This is local verification evidence, not release qualification. The private
matrix remains open.

At `0c150c2` on `feat/remove-python-core`, a clean-tree local `make verify`
passed all 36 jobs, including the installed arrays SDK checks in a NumPy-only
environment (10 tests; log SHA-256
`0e4dddde38faafe5b0ea51edd41ab5658b0922217e66d79af850159f24a24ef0`). The receipt is recorded at
[`records/evidence/native-verify-0c150c2.json`](../../records/evidence/native-verify-0c150c2.json)
with SHA-256
`e45b717881c84d80cc85a4380edf15c448750f738932c5940aa49c96e02abafa`.
This is local verification evidence, not release qualification. The private
matrix remains open.

At `e382466` on `feat/remove-python-core`, a clean-tree local `make verify`
passed all 37 jobs, including the restriction/gauge parity oracle
(`field-restrict`, 8 tests; log SHA-256
`e34e1871f4c67fd4f96d47dce96c402a3260cd5418bd001eaab29cf1be9bb2a5`) and the installed arrays SDK checks in a NumPy-only
environment (10 tests; log SHA-256
`d7251bfb0294181096cda6db422b5434155ba286f62cd2928f0ca1c205842f9a`). The receipt is recorded at
[`records/evidence/native-verify-e382466.json`](../../records/evidence/native-verify-e382466.json)
with SHA-256
`5d841e899d7355aca830490122a359f2a7ac1ed8ee74fa88bab821032cf94a5d`.
This is local verification evidence, not release qualification. The private
matrix remains open.

At `457ac5f`, the private matrix used the reviewed revision and all four
component trees. It reported 247 open requirements: 240 operation checks,
the Studio inventory, five campaign checks and P01. Of the 60 historical
routes, 31 kept the same path, 17 had alternatives, eight had no mapping
and four were retired. No operation received credit for a route match.

The installed SDK passed 56 tests on Linux. The coupled case passed in
a rootless Docker scratch image with the previously built solver.
The ordinary and reference SDK and Studio wheels matched byte for byte
under the same file creation mask. The extracted source file contents
matched, but the compressed archives had different SHA-256 values.

At `64cda87`, all 112 Linux Release tests passed with the offline quantization
and fibre quality suites enabled. The tests used tmpfs for temporary data.

At `40b31c7`, the native and historical [SLIM profilers](slim-direct.md#pinned-comparisons)
produced identical UV hashes for seven meshes on each of two GTX 1660 cards.
The largest difference in initial or final FP64 energy was `1.78e-15`.
Other clients used the cards during the checks. Keep both profilers and exclude timing claims.

At `9dddd64`, the installed SDK passed 56 integration tests. The ordinary and
reference builds produced identical SDK wheels. The local Docker socket was
unavailable for the scratch image check. The science inventory
still lists one gap: historical block conversion needs an independent observation operator.

The installed SDK and historical producer agreed on the mask of 71 observed
nodes with zero anchor error. The SDK field differed from the analytic solution
by at most `3.30e-13` turns. The largest difference between producers was
`5.38e-13` turns or less. `FieldSource` returned the exact mask for the
historical field used in the comparison.
The masked corner test recovered `-0.5` turns. The extracted CPU solver and
reconstruction each initialized eight shared objects without Python or CUDA.

Two [paired ramp runs](benchmarks.md) on shared storage timed out with nine
and five valid pairs. The same protocol passed all ten pairs on tmpfs.
These measurements do not establish a general speedup.

WSM v3 specifies `zscore_nonzero`. The previous worker applied the v2
`scaled` input to that checkpoint. After the correction, the FP32 band,
orientation, refined phase and half-resolution phase matched the PyTorch
reference on two synthetic 32³ cubes, including one with zero padding.
The largest absolute difference divided by the peak absolute reference
value of each map was below `1.4e-5` on CPU and `1.3e-5` on a GTX 1660.
Both streams reused the completed window on replay. The backend
self-tests passed on CPU and on the GTX 1660 in FP32 in both layouts.

At `9bf1c3f`, refined phase on a padded PHerc0139 crop exceeded the
exploratory `2e-4` peak-relative limit on both backends. Constructing
the Compass mixing matrix in FP64 in PyTorch reproduced the discrepancy.
WSM v3 now uses the published FP32 matrix. Legacy fixtures retain FP64.
All four maps passed on the same crop. The largest peak-relative errors
were `7.60e-5` or less on CPU and `4.63e-5` or less on the GTX 1660.
The largest phase differences were below `0.000043` and `0.000027`
turns, respectively. Rounding gave the same nearest integer on all
17,408 nonzero samples. Full-scroll accuracy, physical sheet identity
and production qualification remain open.

Field construction now shares CT observations and supports threaded PCG on
regular CPU grids. Geometric cycles and CUDA Graphs are optional. See the
[benchmark procedure](../ref/field-cpu.md#measure-field-construction).
CUDA sweep recovery binds the graph profile and checks the loaded
library on Linux. Large-volume throughput and physical review remain open.

Candidate `ec7698a` passed `make verify-lean` with Lean 4.19.0. The audit
covered 280 declarations. All 153 bridge and related tests passed. The
installed wheel and source distribution each certified ten valid native
results and rejected ten altered results.

`make test-cuda` passed on a GTX 1660. The SDK compared ordinary launches
and CUDA Graphs in FP32 and FP64. The native replay checked recovery and
refused a changed graph profile. The maximum absolute field difference from
the CPU on the PHerc0139 crop was `4.12e-14`. Separate eager and fused
Schwarz checks passed in both precisions.

`make test-multigpu` passed on two GTX 1660 cards at the same revision.
The SDK reproduced the field and checkpoint history when it resumed
from one GPU on two and from two on one in both precisions. The split
crop checked two sweeps only. It did not reach global convergence.

The separate [Core comparison](qualification.md#current-gpu-checks) at
`ec7698a` rejected a run that used only GPU 0. At `f958a90`, the test
coordinated the two workers after warm-up. Both GPUs returned solves
in the full and resumed runs. The three final FP64 fields matched byte
for byte.

Studio storage recovery: see the [upload and backup rules](../../studio/README.md#upload-and-backup-recovery)
and [failure cases](../../studio/tests/integration/test_storage_recovery.py).
The project restore checks archive contents in scratch storage. It does not
restore a running installation.

Local restart measurement with `build/release/sprezzatura worker --once`:
an empty queue took 0.049 s. Three restarts with 10,000 synthetic completed
attempts took 2.05, 2.16 and 2.16 s on warm local storage. These measurements
exclude history generation. Keep all [queue records](../ref/native-worker.md)
together for digest checks. Measure cold storage on the target host before
setting a recovery deadline.

Candidate `9336d10` passed all 13 local steps. The
[pilot result](../../records/evidence/private-cpu-9336d10.json) identifies
the tested binaries, images and logs. All eight starts matched across
CLI, SDK, HTTP, MCP and Chromium for the selected products. Two starts
paused. The PHerc0139 replay had zero maximum XYZ deviation. Physical
review remains unassessed. The isolated PostgreSQL upgrade and rollback
rehearsal passed with synthetic data.

The P0 branch starts at `c4335f5`. The [isolated CPU pilot](native-studio.md#isolated-linux-cpu-pilot)
requires a trusted HTTPS origin, two OIDC identities, a private project and
a verified backup from the running deployment. These inputs were unavailable.
Keep private access closed. The private matrix has 240 operation checks and
seven global checks open.

The [fibre CPU evidence](https://github.com/LimeGS/sprezzatura/blob/1f5d45c068a63b9c35d9c647d3f62f680c3aad5f/records/evidence/native-fibre-cpu.json)
records synthetic SDK-072 and SDK-082 checks on `15ab3f0`. The engine and
integration test sources match `020114d`. The contact check covers both
Z orientations. The adapter comparison uses synthetic weights only.

Run `make docs-audit` for the current guides and `make docs-site` for rendered
links. See [contributing](../../CONTRIBUTING.md) for isolated product checks.
The [qualification plan](qualification.md) separates pilot results from
installed products, hardware measurements and release approval.

Open work includes reviewing the [historical operation comparison](../../records/native-operations.csv),
testing the actual deployment and validating sheet identity against real scans.
Keep measured performance specific to the tested profile.

## Records

Use [machine-readable state](../../records/state.json) for individual results,
[December integration notes](december-2026.md) for dated investigations and
[the earlier archive](../../records/status-history.md) for the original handoffs.
The published site includes a navigable copy of the earlier archive.

### Training support scan across divisors

Testing `train(axis, mode, divisor)` for divisors 8, 4, 2 and 1
produced identical row and vertex counts in both modes (13,451 and
13,443 rows; 4,286,853 and 4,286,857 vertices). Unsupported held-out
samples remained 6,542/6,921 and 6,530/6,921. `train.bin` already
contains the frozen sample, so changing the divisor cannot expand
observable coefficient support with the local data. New independent
observations or a different support strategy are required.

### Dense local training export and support scan

Exporting every non-held parent crossing no protected reserve cell
from the already verified local AFV produced 106,522 training parents
(106,871/106,856 rows, 34,704,546/34,704,221 vertices) with the same
14,096 protected cells and 1,210 crossing exclusions. This reduced
unsupported held-out samples to 2,817/6,921 and 2,785/6,921, but no
reserved trace achieved full support (all nine still abstain). The
remaining unseen coefficients are protected by the reserve mask, so
all locally available non-overlapping training data are exhausted.
Additional independent observations or physical validation are needed.

Longest contiguous supported runs under the dense set range from
33 to 294 samples per trace; only one trace has a contiguous
supported window longer than 256 samples. The frozen field was not
trained on the dense set and still abstains on every held trace, so
this partial window does not constitute validation.

### Coarse-grid support of reserved traces

On the viable 614.4 µm grid (17×131×131, 291,737 control
coefficients), the frozen 1/8 sample left 2,134/2,162 of 6,921
held-out samples unsupported (seen 78,266/78,255). The dense
non-reserved export covered 80,290/80,263 coefficients and left
0/6,921 samples unsupported in both modes. Excluding all 36 dense
long arcs but keeping 106,835/106,820 short rows still left 0/6,921
unsupported with the same seen counts. Thus at this grid, short dense
training observations plus the original two long arcs make every
reserved trace fully observable; a scalable fit has not yet been run.

A deterministic first-touch cover of all 80,290/80,263 training
coefficients used only 4,736/4,739 short parents plus the two original
long H arcs. Filtering the dense export by the union of both modes
produced 4,812/4,814 rows and 3,480,024/3,480,801 vertices; the
coarse-grid support scan again left 0/6,921 reserved samples
unsupported. This reduced training set is small enough to attempt an
actual coarse-grid fit in the next activation.

### First coarse-grid fit attempt on the cover sample

The first direct coarse-grid fit on 4,812/4,814 cover rows did not
converge within 16,384 polish sweeps: range failures remained
120+840 and 116+849 (maximum residual 1.57 turns), with 442/518 new
nonpositive edges and within=0/2. Equality residuals after projection
stayed within 1e-10. The negative result applies to this initial
coarse-grid polish schedule and does not demonstrate infeasibility;
a more suitable solver/preconditioning is required.

### Coarse-grid polish without edge guards

Removing all edge guards from the coarse-grid polish still failed
ranges in both modes (116+876 and 117+902, maximum residual 1.63
turns) with within=0/2. The convergence failure is not caused by
edge guards; the iterative projection scheme is inadequate for this
coarse-grid constraint set.

### Coarse-grid minimal range convergence test

With all edge guards and drift cuts removed, the coarse-grid polish
still failed ranges (114+932 and 118+934, maximum residual 1.24
turns) and generated ~186k range cuts with within=0/2. The failure is
in the range/step/equality iterative projection or in the adequacy of
the coarse grid, not in edge guards or drift. Final equality errors
remained <=1e-15. A different solver or resolution strategy is needed.

Refreshing the active range set per scan reduced cached cuts to
~83k but still failed ranges (76+425 and 79+411, maximum residual
1.21 and 1.37 turns). Historical cut accumulation was not the sole
cause; the coarse-grid range projection still diverges.

### Support on the true fine grids (34.56 and 19.2 µm)

With the full dense non-reserved local export (106,871/106,856 rows,
34.7M vertices), every one of the 6,921 reserved samples remained
unsupported on the 34.56 µm grid (1,478,927,736 coefficients; seen
81,595,507/81,590,130) and on the 19.2 µm grid (8,581,515,300
coefficients; seen 152,391,209/152,387,340). Local fiber vertex
density cannot observe the fine grids; only 307.2/614.4 µm grids have
sufficient local support. More independent observations or a different
support representation are required for true fine-grid validation.

### Coarse-grid minimal range polish from eq.project(0)

Starting the minimal range/step/equality polish from the minimal-norm
field satisfying the 516 equalities also failed (118+935 and 118+960,
maximum residual 1.37 turns, within=0/2). The failure is not due to
the original solver field; the coarse-grid range projection scheme
itself is inadequate.

### Coarse-grid minimal range control on frozen sample

Running the same coarse-grid minimal range/step/equality polish on
the original frozen 1/8 training sample also failed: 902+953 and
945+935 range failures, maximum residuals 0.75 turns, within=0/2.
The divergence is therefore a property of the coarse-grid projection
scheme/resolution, not of the dense cover sample.

### Intermediate resolutions 409.6-563.2 um

Dense support scans gave unsupported reserved samples 457/460 at
409.6 um, 128/128 at 460.8 um, 113/115 at 512 um and 0/0 at 563.2 um.
At 512 um, traces 0-4 were fully supported while traces 5-8 had
14-47 unsupported samples. The minimal range polish on frozen sample
at 512 um still failed (134+201 and 172+248 range failures; maxima
0.262 turns; within=0/2), though much closer than at 614.4 um.

### Exact 34.56 um regularized solve on a local 5x5x0.28 mm crop

Solving the native angular consensus plus uniform 3D grid-edge
Laplacian (`lambda = 1e-4`) directly with CHOLMOD on an a-priori
5 x 5 x 0.28 mm papyrus-wall crop at 34.56 um (`9 x 150 x 151`,
203,850 nodes; 357/355 dense non-reserved H/V traces) eliminated the
layer-mixing collapse seen on coarser grids:

| L0 shift | Relative residual | Train H max range (turns) | Train V max range (turns) | Train H advance ratio min / med |
| --- | ---: | ---: | ---: | ---: |
| 1.5 | 4.07e-15 | 3.98e-5 (0/55 > 0.1) | 3.61e-6 (0/302 > 0.1) | 0.9993 / 0.9998 |
| 0 | 4.24e-15 | 4.16e-5 (0/54 > 0.1) | 3.42e-6 (0/301 > 0.1) | 0.9993 / 0.9998 |

Controls at 34.56 um passed (`dpos = dneg = 0.250093`, residual
`<= 5.9e-16`). No reserved `held.bin` segment fell inside this crop.
This is a local training fit only: because 77.7% of crop nodes are
unobserved and each fragment has a free offset, out-of-sample
withheld-fragment generalization and independent physical CT validation
remain required.

An 80/20 whole-parent holdout split (`mix(id) % 5 == 0`) on the same
5 x 5 x 0.28 mm 34.56 um crop solved to `3.51e-15 / 3.76e-15`:

| L0 shift | Val H max range (over 0.1) | Val V max range (over 0.1) | Val H nonpos steps | Val H advance ratio min / med / max | Strict support pts (H / V) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 0.01919 (0/11) | 0.00289 (0/62) | 0/475 | 0.687 / 0.945 / 0.947 | 19/1,002 / 33/1,766 |
| 0 | 0.01897 (0/12) | 0.00302 (0/62) | 0/307 | 0.684 / 0.813 / 0.943 | 31/960 / 40/1,766 |

Most withheld points rely on regularized fill (~97%), not strict
training support. The first-order Laplacian keeps withheld ranges low
with zero reversals, but attenuates the angular advance ratio in gaps
(`0.68-0.95` vs `1.0`). Testing second-order curvature regularization
is the next step; independent physical CT validation remains required.

A controlled ablation on the same 5 x 5 x 0.28 mm 34.56 um crop
compared first-order Dirichlet regularization (`order = 1`) against
second-order curvature regularization (`order = 2`, `lambda = 1e-4`,
with `1e-10 * lambda` first-order floor), using training-only grid
bounds, independent `long double` residual verification (`<= 4.93e-15`),
and strict stratification between `strict_sup` and `reg_fill`:

| Variant (m0 / m1) | Val H max range (turns) | Val V max range (turns) | Val H edge slope med (`reg_fill`, n=976/921) | Val H edge slope med (`strict_sup`, n=15/27) | Val H nonpos (all) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Order 1 (Dirichlet) | 0.01919 / 0.01897 | 0.00289 / 0.00302 | 0.8510 / 0.8404 | 0.9655 / 0.9817 | 0/991 · 0/948 |
| Order 2 (Curvature) | 0.000283 / 0.000289 | 0.000056 / 0.000052 | 1.00005 / 1.00006 | 1.00005 / 0.99997 | 0/991 · 0/948 |

Switching to second-order curvature reduced maximum withheld H range
67-fold and removed the gap-attenuation bias (`reg_fill` median edge
slope `0.85 -> 1.00005`, min `0.972`). This validates local 5 mm
generalization at 34.56 um only; full 3-turn winding separation and
independent physical CT validation remain pending.

### Full-360° 153.6 um CHOLMOD solve with second-order curvature

Testing the same exact CHOLMOD + second-order curvature formulation
(`order = 2`, `lambda = 1e-4`, independent `long double` residual
`<= 3.25e-15`) over a full-360° 3-plane central Z-slab at 153.6 um
(`3 x 296 x 349`, 309,912 nodes) failed out-of-sample orientation
and advance:

| L0 shift | Val H max range (over 0.1) | Val H nonpos (`strict_sup`) | Val H secant ratio med | Held segments nonpos (`reg_fill`) | Held secant ratio med |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 0.6058 (20/535) | 21,501 / 73,280 (29.3%) | 0.614 | 50 / 98 | -0.255 |
| 0 | 0.6102 (19/518) | 21,449 / 73,021 (29.4%) | 0.615 | 48 / 99 | -0.005 |

Because a 3x3 B-spline stencil at 153.6 um spans ~460 um, it still
mixes compressed 75-120 um sheets even with second-order curvature.
In direct contrast with the 34.56 um crop (0/991 reversals, max H
range 0.000289, slope 1.00005), this negative result confirms
quantitatively that ~34.56 um fine resolution is physically needed;
scaling 34.56 um to 360°-1080° requires a scalable solver (Schwarz/GPU).

### Expanded 10 x 10 x 0.14 mm crop at 34.56 um (order-2 curvature)

Expanding the 34.56 um CHOLMOD second-order curvature test 4x in area
(`5 x 296 x 295`, 436,600 nodes; `rel_ind <= 1.15e-14`) preserved
zero reversals and sub-milliturn drift on the 80/20 whole-parent
holdout in both modes:

| L0 shift | Val H max range (0 over 0.1) | Val V max range (0 over 0.1) | Val H nonpos (advancing) | Edge slope `reg_fill` med (min) | Secant ratio `reg_fill` med |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 0.000222 (16) | 0.000168 (207) | 0 / 2,056 | 0.99999 (0.9978) | 1.00006 (n=7) |
| 0 | 0.000199 (14) | 0.000132 (207) | 0 / 1,963 | 0.99998 (0.9980) | 1.00001 (n=6) |

No `held.bin` segment crossed this crop. Scaling to full 360°-1080°
at 34.56 um (Schwarz/GPU) and independent physical CT validation
remain pending.

### Full-360° 34.56 um two-level Schwarz solve (order-2 curvature)

A matrix-free Schur-complement PCG solver with a 1D Kronecker trilinear
coarse Galerkin space (`coarse_factor = 8`) and active-tile supernodal
CHOLMOD blocks (`halo = 16`, `chunk = 160` on the crop and `chunk = 224`
on the ring) reproduced the `fine34w` 10 x 10 x 0.14 mm mode-0 solution
within `3.61e-10` turns (`rel_ind = 6.04e-12`, 0 / 2,056 reversals) and
solved the full-360° 3-plane central Z-slab at 34.56 um (`3 x 1294 x 1521`,
5,904,522 nodes; 36/42 active tiles; peak RSS 16.1-16.5 GB during
resident tile solves, 0.72-0.78 GB after releasing factors; 8/8 sectors
in train and validation; `rel_ind <= 9.05e-12`):

| L0 shift | Val H `strict_sup` > 0.1 (max) | Val V all > 0.1 (max) | Val H nonpos `strict_sup` | Edge slope `strict_sup` med | Val H nonpos all | Edge slope `reg_fill` med |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 0 / 71 (0.0599) | 0 / 3,183 (0.0325) | 16 / 683 (2.3%) | 0.9989 | 9,302 / 20,143 (46.2%) | 0.0529 |
| 0 | 0 / 73 (0.0533) | 0 / 3,182 (0.0228) | 23 / 696 (3.3%) | 1.0004 | 9,326 / 20,192 (46.2%) | 0.0852 |

Compared with the 153.6 um 360° ring (`28.6%` `strict_sup` reversals,
20 and 19 H traces > 0.1), 34.56 um reduced `strict_sup` reversals
9-12x and restored unit median slope (`0.9989 / 1.0004`) where fibers
are observed. However, 90.2% of nodes in a 3-plane (69.12 um) slice are
unobserved (`reg_fill`). On a closed 360° loop any single-valued scalar
field satisfies zero closed circulation, so per-fragment free offsets
allow isotropic curvature regularization to relax back across unobserved
gaps (`46.2%` `reg_fill` reversals; one short `held.bin` crossing gave
`ABSTAIN_REG_FILL_ONLY`). Closing 360°-1080° without gap foldback
requires thicker 3D Z coupling and/or cross-gap normal-advance evidence
beyond disconnected per-fragment offsets, plus independent physical CT
validation.

### Ribbon-Schwarz memory reduction and uniform HV-frame prior negative at 34.56 um

Replacing the 36 resident tile factors with a 1-node dilated
fiber-ribbon CHOLMOD factor (`SeenSolver`, ~1.23M nodes) plus a
`coarse_factor = 4` trilinear Galerkin coarse factor (`CoarseSolver`)
reduced the 5,904,522-node 34.56 um 360° ring solve from 16.1-16.5 GB
peak RSS and ~535-588 s to **3.56-3.63 GB peak RSS** (~3.23-3.26 GB
live during PCG, 0.57 GB after releasing factors) and **131.6-142.4 s**
(`rel_ind <= 2.40e-11`).

Using this solver, an exploratory cylindrical HV sheet-frame prior
(`200 um` bins, `w_par = 2e-4`, `w_perp = 1e-4`) calibrated median
perpendicular 1-turn spacing strictly from the 31 `>= 1`-turn training H
fibers (`165.3 / 170.6 um`; synthetic 360° 88%-gap ring control passed
with `0 / 128` reversals and `0.977` turn radial jump). On real Paris4,
the prior separated ~106.9 / 103.7 radial turns across the cross-section
(`seen_W_span`), but imposing a spatially uniform median normal density
across an elliptical scroll whose layer spacing varies ~4x degraded
out-of-sample drift:

| L0 shift | Peak / PCG RSS (GB) | Total solve (s) | `seen_W_span` (turns) | Val H `strict_sup` > 0.1 (med) | Val H all > 0.1 (med) | Val V `strict_sup` > 0.1 (max) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 3.56 / 3.23 | 131.6 | 106.87 | 9 / 71 (0.0150) | 271 / 335 (0.249) | 0 / 88 (0.0727) |
| 0 | 3.63 / 3.26 | 142.4 | 103.74 | 9 / 73 (0.0143) | 275 / 340 (0.244) | 0 / 79 (0.0882) |

A spatially uniform normal-density prior is therefore rejected for
compressed/elliptical scrolls; the low-memory Ribbon-Schwarz solver
remains valid for exact fiber-only 3D multi-plane solves (`w_par =
w_perp = 0`).

### Full-360° 17-plane (0.55 mm) 3D Ribbon-Schwarz solve at 34.56 um

Comparing the archived `nz = 3` (`0.07 mm`, `0%` 360° components) and
`nz = 17` (`0.55 mm`, `17 x 1295 x 1553`, 34,189,295 nodes) B-spline
observation graphs showed 10,800 / 16,080 (`67.2%`) and 10,717 / 16,083
(`66.6%`) training traces joining a single 360°-spanning component at
`nz = 17` (a separate read-only Union-Find scan without solving gave
`0%` at `nz = 9`, `85.2%` at `nz = 25` and `96.3%` at `nz = 285`).

Using four overlapping 6-plane Z-slab fiber-ribbon CHOLMOD factors (2-plane
Z overlap, 5-point XY cross dilation) plus a `6 x 6 x 3` trilinear
Kronecker coarse space (peak RSS 13,140 and 13,134 MiB; `rel_ind =
5.18e-13` and `5.13e-13` on the unmodified order-2 objective with zero
artificial density priors; `crop` `val_H_all max` within `9.9e-11` turns
and `val_V_all max` within `8.1e-10` turns of `fine34w`), expanding from
`nz = 3` (`0.07 mm`) to `nz = 17` (`0.55 mm`) restored positive median
advance across unobserved `reg_fill` gaps in both conversions:

| L0 shift | 17-plane `val` H > 0.1 (`p95`) | `reg_fill` edge slope med (17p / `core3`) | `reg_fill` secant `du >= 0.02` pos (med) | `core3` advancing nonpos (vs `nz = 3`) | `seen_W_span` (turns) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 30 / 681 (0.0963) | 0.8701 / 0.8057 | 149 / 186 (0.6899) | 5,781 / 20,143 (28.7% vs 46.2%) | 0.7430 |
| 0 | 32 / 676 (0.0970) | 0.8781 / 0.8125 | 148 / 186 (0.6810) | 5,916 / 20,192 (29.3% vs 46.2%) | 0.7643 |

All `467 / 467` and `462 / 462` `strict_sup` V traces stayed within 0.10
turns (`max <= 0.0167`). Because a `0.55 mm` slab still truncates all H
traces before one full turn (`max` 0.544 turns; `seen_W_span` 0.74-0.76
turns; 2 and 3 short `held.bin` crossings gave `ABSTAIN_REG_FILL_ONLY`),
26.6-29.4% `reg_fill` step reversals remain. Reaching full 1-to-3-turn
returns without truncation requires extending Z thickness to 4.4-9.8 mm
(`nz = 129..285`) alongside independent physical CT validation.

### Full-360° 33-plane (1.11 mm) 3D Ribbon-Schwarz solve at 34.56 um

Doubling Z thickness from `nz = 17` (`0.55 mm`) to `nz = 33` (`1.11 mm`,
`33 x 1309 x 1539`, 66,480,183 nodes; Z-window selected strictly from
training H traces to maximize `>= 1`-turn returns: `train_max_H_turns =
1.8915 / 1.8924`) with merged vertex-edge `FastOperator`, in-place
`ap/z` PCG reuse, seven overlapping 7-plane undilated-`seen` ribbon
CHOLMOD slabs and an `8 x 8 x 4` Kronecker coarse space (peak RSS
11,624 / 11,568 MiB; `rel_ind = 2.00e-13 / 2.01e-13` in `long double`;
`crop` equivalence within `2.1e-10` turns of `fine34w`) produced:

| L0 shift | 360° B-spline giant comp. | `seen_W_span` (turns) | Val `reg_fill` edge slope med | `reg_fill` secant `du >= 0.02` positive (med) | Val H `strict_sup` > 0.1 (med) | Val H all > 0.1 (med, p95) | Held `reg_fill` slope med (secant med) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 90.3% (18,763/20,772) | 2.860 | 0.8170 | 306/367 (0.8161) | 28/1,023 (0.00038) | 113/1,538 (0.00814, 0.142) | 0.687 (0.409) |
| 0 | 90.4% (18,797/20,784) | 2.865 | 0.8170 | 303/367 (0.8168) | 27/1,026 (0.00036) | 113/1,523 (0.00814, 0.141) | 0.689 (0.401) |

Global radial separation nearly quadrupled (`seen_W_span` 0.74 -> 2.86
turns), interior-core `reg_fill` slope remained 0.749-0.752 (`val_core9`),
and `held_slab` slope jumped from 0.104-0.152 to 0.687-0.689 with 6/10
positive secants, while `strict_sup` V stayed at 0/253 and 0/242 > 0.1 in
the interior core. The single largest B-spline component held 90.3%/90.4%
of training traces, and components spanning all 8 azimuthal sectors held
18,855/20,772 (90.8%) and 18,873/20,784 (90.8%). However, pure L2 objective
with free per-fragment offsets now exhibits a sparse outlier tail (28/1,023 H `strict_sup` and
146/3,690 V over 0.1 turns, max 3.1 turns), pointing to false fibre
bridges and 3x3 quadratic XY B-spline stencils spanning neighbouring
compressed sheets; robust Huber weighting (`B3-R`), trilinear 2x2x2
support and independent physical CT validation remain required.

### Huber delta=0.1 and trilinear 2x2x2 support on the 33-plane 34.56 um ring

Two follow-up arms tested on the same 33-plane (`66,480,183` nodes) window
and split (`ring34rob.R8dzJCN1`):

1. **Huber IRLS (`delta = 0.1` turns, Core B3-R semantics):** after the
   initial weighted solve to `1e-7`, all `3,154,524` training vertex
   residuals relative to exact per-trace Huber centers and all edge-pair
   residuals satisfied `< 0.1` turns (`weight_change = 0`,
   `frac_v_down = frac_e_down = 0`, `mean_qv = 1`). Training rows are fitted
   in-sample below 0.1 turns; `delta = 0.1` Huber is inactive and cannot
   reduce the held-out outlier tail (mode-0 run stopped as redundant with
   the L2 solve; `ring33_bspline_huber_m0_early_stop.txt`).
2. **Trilinear 2x2x2 support (`69.12 um` XY footprint, both modes):**
   both modes completed with `rel_ind = 1.05e-11 / 1.02e-11`, lower peak
   RSS (`8,682 / 8,238 MiB` vs `11,624 / 11,568 MiB`) and larger radial
   span (`seen_W_span = 3.3469 / 3.3777` vs `2.8599 / 2.8654` turns), but
   did **not** cut the validation outlier tail:

| L0 shift | Val H >0.1 (vs B-spline) | `strict_sup` H >0.1 (med) | Val V >0.1 (vs B-spline) | `strict_sup` V >0.1 (max) | `reg_fill` slope med | Held secant med |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 111/1538 (113) | 26/1021 (0.000283) | 153/3690 (146) | 2/799 (0.788) | 0.8369 | 0.7140 |
| 0 | 117/1523 (113) | 25/1018 (0.000316) | 147/3690 (143) | 2/784 (0.809) | 0.8407 | 0.6864 |

`strict_sup` H median drift improved slightly (`0.000380/0.000356 ->
0.000283/0.000316`) and gap slopes/held secants improved, but the global
outlier tail was not reduced (mode-0 H count improved slightly `111` vs
`113` while mode-1 H worsened to `117`; V count and maximum worsened in
both modes, max `3.64-3.73` vs `3.08-3.13`). Both arms are retained as negatives:
the held-out outlier tail is not caused by 0.1-turn training residuals or
unaided 3x3 B-spline width; it likely reflects regularization-nullspace
(affine) excursions in unobserved gaps and requires physical CT validation.

### Paris4 branch consolidation and pure-fibres Ribbon-Schwarz solver

On branch `research/paris4-34um-report` (leaving `main` untouched at
`8085fe1db9d885276057d48507751a97ceefb9ea` and `origin/main` at
`457ca15041abd98e25c14312587749df28f77128`), `origin/main` was merged as
`4d06d8808be3cd615a90f0893337e3e72209a50b` with no PR opened against `main`.
All eight archived `benchmarks/paris4/*/` subdirectories remained unmodified
(`git diff d732a3a -- 'benchmarks/paris4/*/'` empty); all eight `SHA256-FINAL`
manifests passed (`137` checked, `9` intentionally omitted binaries skipped,
`0` errors). The frozen `ring34z33.cpp` solver compiled with
`-Wall -Wextra -Werror` and passed its synthetic controls
(`err_coarse = 1.05039e-11`, `err_slab = 7.63207e-14`,
`rel_ind = 7.43998e-13, 7.49694e-13, 7.43998e-13`).

A consolidated opt-in pure-fibres 34.56 um solver was added at
`benchmarks/paris4/ribbon_schwarz.cpp` (`paris4_ribbon_schwarz` in
`benchmarks/Makefile`), reusing `ring34z33.Ym2tf6G7/arc.hpp` with CLI flags
`--nz`, `--slab-z`, `--coarse-xy`, `--coarse-z`, `--gap-floor`,
`--huber-delta`, `--irls-steps`, `--rtol` and `--maxiter`, cached L2
Ribbon-Schwarz preconditioning, compact seen-node `long double` gradient
accumulation in `prepare_huber_newton`, strict `std::from_chars` /
`std::strtod` CLI parsing, and active-set Semismooth Newton continuation
Huber (Core B3-R half-increment edge residuals `0.5 * (d_v - d_{v-1})`).
Because `e_w / v_mass` is large at 20 um spacing and sub-`0.01` Huber can
exceed its local breakdown load when stacked false bridges outnumber clean
in-sheet traces on a plane, `--huber-delta` remains opt-in (default `0.0`).
Compiled with `-O2 -Wall -Wextra -Werror`, all synthetic controls and CLI
rejection checks passed (`controls=PASS`, `CLI_VALIDATION=PASS`):

| Synthetic control | Result | `rel_ind` (`long double`) |
| --- | --- | ---: |
| `galerkin_checks` | `err_coarse = 1.05039e-11`, `err_slab = 7.63207e-14` | — |
| `sign_control` | `dpos = 0.250648`, `dneg = 0.250648`, `dwrong = -0.250648` | `7.44e-13`–`7.50e-13` |
| `gap_floor_control` (`1e-2`) | `max_unseen`: `1.97071 -> 0.886249` (-55.0%) | `9.30685e-13` |
| `huber_control` (12 clean / 1 bridge) | `delta = 0.1`: `down = 0,0`, `drift = 0.147711`; `delta = 0.005`: `down = 0.654587,0.00344828`, `drift = 0.111294` (-24.7%, `outer_solves = 17`) | `4.54518e-14` |

Verified checks on the merged branch include `generate_commands.py --check`,
`make docs-check`, `make docs-audit`, Python SDK `unittest` (`47/47`),
`native_inference_chain` (`CHAIN=PASS`), `benchmarks/turns`, and targeted
Release CTests (`11/11`, including `workflow-sdk-inference`,
`workflow-fibre_stream`, `workflow-winding_stream`, `workflow-reconstruct`,
`workflow-reconstruct-nn`, `workflow-sdk`, `workflow-sdk-python`,
`workflow-sdk-package`, `workflow-volume`, `workflow-sheets`, and `nn`).
Pre-existing `clang-tidy` diagnostics inherited from `d732a3a` remain open
outside this change (`apps/native/workflow.cpp:147`,
`engine/src/workflow/read_pool.hpp:13`,
`engine/src/workflow/winding_pages.hpp:16`, and
`engine/src/workflow/winding_stream.cpp:530,586,899`);
`engine/src/workflow/reconstruct.cpp` and
`engine/src/workflow/fibre_stream.cpp` reported zero diagnostics. The
independent read-only review found zero blockers; its major memory finding
(full-grid `g_acc` and `Dense::Zero` in `prepare_huber_newton`) and CLI/README
minor findings were resolved and re-verified.

### Option A2 whole-scroll solver and EPYC 9654 verification

On `research/paris4-34um-report`, `benchmarks/paris4/ribbon_schwarz.cpp` was
upgraded with `HybridMGPrecond` (`--solver mg`, `--mg-l0-smooth 0`,
`--mg-first-stride 16`, `--unseen-smooth 0`), NUMA parallel first-touch
(`par_zero`/`par_zero_f32`), 64-bit packed `VertexStencil` / `uint64_t` node
indices (supporting `> 4.29B` nodes, tested at `10.65B`), single-pass
`build_l1_inv_diag_fine`, lock-free `compact_triplets`, quantized `uint8_t`
`SheetAggSolver` tie-breaker, and `--precision mixed|fp64` (`FP32` inner PCG +
`FP32` L0 MG + streaming zero-`r_d` `FP64` outer defect correction). All
synthetic controls passed on dual EPYC 9654 (`cloud-epyc9654`,
`-O2 -march=native -Wall -Wextra -Werror`, zero warnings, `controls=PASS`).
Real-data Paris4 verification (logs outside Git at
`<external-campaign>/epyc9654/`):

- `ring33_gf1e2_m0` (`fp64`, `66.48M` nodes): `iters=2499`,
  `rel_ind=1.02e-11`, `setup=23.63 s`, `pcg=783.20 s`, `peak_rss=3,827 MB` PCG
  (`3,765 MB` final); cut `val_V_all max` from `3.128 -> 1.154` and `over_0.1`
  from `146 -> 130`, `val_H_all max` from `1.129 -> 0.665` and `over_0.1`
  from `113 -> 109`, keeping `val_H_strict_sup=28/1023` (`med=0.000374`).
- `ring33_gf1e2_m0_mixed` (Option A2 `mixed`): `iters=2909`,
  `rel_ind=1.71e-12`, `setup=9.84 s` (**2.4x**), `pcg=688.34 s`
  (`l0_smooth=14.39` vs `28.91 ms/call`, **2.01x**), `peak_rss=3,336 MB` PCG
  (`3,302 MB` final, **3.5x** below baseline `11,624 MB`); matched `fp64` to
  10–11 digits on `seen_W_span` (`2.6334619231`) and all `val_H`/`val_V` stats.
- `ring285_gf1e2_m0_fp64_partial` (`582.5M` nodes, `9.82 mm`, `96.29%` in
  giant 360° component): built cleanly without overflow at `peak_rss=28,823 MB`
  (`iter=225`, `rel=0.00805`), stopped early because `cloud-epyc9654` had sparsely
  populated DDR5 (`58.6 GB/s` STREAM triad).

`cloud-epyc9654` is idle with all logs backed up and ready to release. Status
remains **NO-GO / BLOCKED** and `physical_registration = PENDING`: running
`ring33` mode 1, Huber `0.005`/`0.01`, `nz=65`, `nz=129`, and full `nz=285`
on a populated DDR5 `>= 512 GB` host, physical CT validation, CUDA
(`-DWF_CUDA=ON`), macOS arm64, and `make verify` remain open.

### Paris4 native CUDA verification, target inpainting, and `19.2 um` study (`cloud-epyc7662`)

On `research/paris4-34um-report` using cloud CPU host
(`2x EPYC 7662`, `1.45 TB` RAM, `2x A40`, CUDA 13.2; logs backed up outside
Git at `<external-campaign>/m150485/runs/`):

- Native CUDA BF16 `sprezzatura-nn selftest cuda:0 bf16 first` passed `33/33`.
- On Paris4 L2 crop `z=[8640,8832), y=[1152,6272), x=[1792,7680)` (`9.6 um`),
  `sprezzatura fibres` (`Qual V2 + ridge`, `147.25 s`, `8.89 GB` peak RSS)
  traced `59,609` H + `81,972` V fibres (`99.3%` block stitching, `645,643`
  pairs, `43/44` wraps on `cid=92` vs Sean AFV v2's `25/44`), and
  `sprezzatura winding` (`WSM v3`) completed `1,184` windows at both `38.4 um`
  (`5m45s`) and `19.2 um` (`11m43s`, `0` frustrated edges).
- Diagnosed two root causes in WSM + fibre field reconstruction:
  1. `target = 0` on the `~73%` unobserved air gaps attenuated observed WSM
     gradients by ~50% (`cid=92 = 0.579`, `cid=93 = 0.526`). Masked harmonic
     diffusion strictly on `observed == 0` (`inpaint_target_passes`) fixed this:
     at `38.4 um` (`inpaint=16`, `90.4M` nodes), `cid=92` jumped `0.579 -> 0.8684`,
     `cid=93` `0.526 -> 0.8649`, `SAME_WINDINGS max` `0.4376 -> 0.2100` (`0/24 > 0.25`);
     at `19.2 um` (`inpaint=32`, `331.6M` nodes), `SAME_WINDINGS` improved further to
     `med = 0.0677`, `p95 = 0.1143`, `max = 0.1733` (`0/23 > 0.25`, `3 > 0.10`),
     `cid=92 = 0.8833`, `cid=93 = 0.8950`, `adj_err med = 0.1534` (`4/90 > 0.50`,
     and `3/90 > 0.50` with `lag<=1` Huber `0.25` ridge pairs).
  2. `fibre_pairs.cpp` dropped `99.7%` of `pairs.bin` (`623,081 -> 2,094`) by
     requiring all 16 trilinear corners observed.
- Ported both opt-in controls into `engine/` preserving defaults
  (`fibres.require_support = true`, `inpaint_target_passes = 0` in `[0, 64]`
  for both resident `inpaint_target()` and 3-plane streaming `scroll prepare`),
  documented in `docs/guides/field/native-fibre-pairs.md` and
  `docs/guides/field/native-prepare-grid.md`, and verified `6/6` C++ workflow
  unit tests (`workflow_fibre_pairs_test`, `workflow_observations_test`,
  `workflow_prepare_grid_test`, `workflow_sweeps_test`,
  `workflow_reconstruct_test`, `workflow_winding_import_test`) on `cloud-epyc7662`.
- Decision remains **NO-GO / BLOCKED** and `physical_registration = PENDING`
  pending full-Z scaling, mesh extraction audit, and `make verify`.

### Paris4 azimuthal compression diagnosis and blind `ct_pitch` implementation

Follow-up diagnostics on `cloud-epyc7662` (prior to host teardown) showed that the
remaining ~`10-12%` radial slope deficit at `19.2 um` was **not** caused by
multi-tile vector shrinkage (`qcoh = mag/raw_mag` median `0.9970`, mean
`0.9853`) or by low weight on inpainted gaps (`p10_winp_ablation` at `38.4 um`
with `w_inpaint = 0.05 / 0.20` did not improve `cid=92` and degraded
`SAME_WINDINGS max 0.2100 -> 0.3603 / 0.4419`). Instead, WSM v3 `||T||`
underestimates sheet density specifically in compressed sectors:
`cid=93` (`286.1 um`) `1.090x`, `cid=92` (`247.2 um`) `1.031x`, `cid=94`
(`222.8 um`) `0.908x`, `cid=97` (`188.4 um`) `0.808x`, `cid=95` (`151.7 um`)
`0.782x`, `cid=96` (`89.4 um`) `0.708x`; 12 radial rays around 360° integrated
`71-114` turns (median `103.2`).

Implemented strictly opt-in blind CT-guided local pitch correction
(`ct_pitch`, `correct_target_pitch_from_ct` + streaming `scroll prepare`
path before `inpaint_target_passes`) in `engine/`, documented in
`docs/guides/field/native-prepare-grid.md`, with synthetic resident and
bit-for-bit streaming parity tests. Real Paris4 `19.2 um` evaluation with
`ct_pitch` awaits a new GPU server (`cloud-epyc7662` no longer exists).
Decision remains **NO-GO / BLOCKED** and `physical_registration = PENDING`.

### CUDA global 3D MG-PCG + Huber solver (`feat/paris4-cuda-mg-pcg`)

Added opt-in `benchmarks/paris4/wsm_ridge_common.hpp`, OpenMP CPU reference
`benchmarks/paris4/wsm_ridge_global.cpp`, and CUDA solver
`benchmarks/paris4/wsm_ridge_global_cuda.cu` (zero dependencies beyond
`libcudart`, no `--use_fast_math`, CPU-only builds and `engine/` unchanged),
wired into `benchmarks/Makefile`. Key implementation choices: mixed-precision
MG-PCG (`--precision mixed` default with exact `FP64` outer defect correction,
plus `--precision fp64`), on-the-fly nodal `W` at L0 when `huber_wsm == 0`,
`--coarsen arith` default (`harmonic` opt-in), atomic-free separable
shared-memory `residual_restrict_kernel` (`64` regs, `0 B` spill in `float`
and `double`), Schur-delta `rbgs_prolong_black_delta_kernel` with 3-slice
`s_xc` ring buffer (`64` regs, `0 B` spill in `float`), fused
`jacobi_post_kernel` (`64` regs, `0 B` spill in `float`), fused L0
`dot(r, z)` for both smoothers, GPU `inpaint_target`, GPU Huber reweighting,
single-block `FP64` Cholesky coarsest solve, and CUDA Graph capture.

Verified on local Intel i7-6700K (8 threads) and idle GTX 1660 (`sm_75`,
`162.9 GB/s` measured STREAM copy, CUDA 13.5, `-Wall -Wextra -Werror`):

- Multi-architecture compile (`sm_75`, `sm_86`, `sm_89`, `sm_120`, and
  `compute_120` PTX): pass with zero warnings.
- `--self-test`: `SELF_TEST=PASS` (8/8 operator and V-cycle symmetry/SPD with
  `sym_M = 2.65e-16..2.01e-15`, analytic recovery `mixed` `24` iters
  `max_err = 2.41e-12` and `fp64` `20` iters `6.16e-12`, `inpaint_32`
  `max_diff = 0`, Huber IRLS + CUDA Graph `rel_l2 = 6.27e-6`,
  `thin_z_44x256x288` `572` iters `true_rel = 4.17e-9` `pcg_s = 2.46 s`).
- Case 1 (`44x512x512`, `11.53M` nodes, `inpaint=32`, WSM-only, `rtol=1e-8`):
  CPU `346` iters `pcg_s = 227.06 s` (`wall_s = 245.95 s`); CUDA `mixed rbgs`
  `497` iters `pcg_s = 6.99 s` (`32.5x`), `wall_s = 7.73 s` (`31.8x`),
  `39.04 B/node` (`0.450 GB`), `rel_l2 = 1.14e-6` vs CPU (`2.28e-7` vs CUDA
  `fp64`); CUDA `mixed jacobi` `581` iters `pcg_s = 6.65 s` (`34.1x`),
  `wall_s = 7.43 s` (`33.1x`), `48.19 B/node`, `rel_l2 = 1.31e-6` vs CPU;
  CUDA `fp64 rbgs` `467` iters `pcg_s = 24.94 s` (`9.1x`), `rel_l2 = 1.34e-6`
  vs CPU.
- Case 2 (`44x512x512`, `40,000` `SPZPAIR1` pairs, `irls=3`, Huber `0.25`):
  CPU `elapsed_s = 284.64 s` (`down_pairs = 2/40000`, `span = 29.640029`);
  CUDA `mixed rbgs` `wall_s = 29.59 s` (`9.62x`, `solve_s = 28.89 s`,
  `down_pairs = 2/40000`, `span = 29.641596`, `rel_l2 = 6.70e-5` due to
  fixed `outer_budget=120` in `outer=0/1` stopping at different residuals
  before Huber reweighting). Pair-operator `irls=1` (`huber_pairs=0`) CUDA
  `mixed rbgs` vs `fp64 rbgs`: `rel_l2 = 6.46e-7`, `span = 29.6089`.
- Case 3 (`44x1024x1024`, `46.14M` nodes, `--profile`, `40` iters):
  `mixed rbgs` `2.112 s` (`52.80 ms/it`, `1.795 GB`, `38.91 B/node`,
  `est_eff_gbps = 122.34`, `75.1%` STREAM), `mixed jacobi` `1.724 s`
  (`43.10 ms/it`, `2.217 GB`, `48.05 B/node`, `est_eff_gbps = 141.32`,
  `86.7%` STREAM), `fp64 rbgs` `8.243 s` (`206.08 ms/it`, `3.90x` slower than
  `mixed rbgs`).

Roofline projections to `331.6M` nodes (`19.2 um` band; `~12.9 GB` VRAM in
`mixed rbgs`) suggest `~17–23 s` pure PCG on RTX 5090 (`1,455 GB/s`, `32 GB`)
or RTX PRO 6000 (`1,400 GB/s`, `96 GB`), but those target-GPU runs remain
**pending**. Decision remains **NO-GO / BLOCKED** and
`physical_registration = PENDING`.

#### Dynamic VRAM-aware band planner, pre-alloc guard, and multi-GPU runner

Added `benchmarks/paris4/wsm_ridge_bands.hpp` and wired pre-allocation
`cudaMemGetInfo` checking, `--plan-bands`, `--run-bands`, and `--self-test`
Control `[6]` into `wsm_ridge_global_cuda.cu`, `wsm_ridge_common.hpp`, and
`benchmarks/Makefile` (`sm_80` added to multi-arch verification).

Verified locally on dual GTX 1660 (`sm_75`):

- `--self-test`: `SELF_TEST=PASS` (all 6 controls, including `[6]`
  `vram_est_and_band_planner max_rel=0` across `mixed rbgs`, `mixed jacobi`,
  `fp64 rbgs`, explicit Huber, and pairs, plus JSON round-trip and oversized
  `--band-z` / `overlap_z` rejection).
- Pre-alloc VRAM guard rejected `--benchmark 400 1024 1024` cleanly
  (`est_gb=16.298 > free_gb=5.966`, reporting `Max feasible nz=143`).
- `--plan-bands` simulation on `4400 x 2560 x 2944` (`19.2 um`): `8x32 GB`
  WSM-only -> `band_z=80, num_bands=64 (23.43 GB)`; `8x32 GB` WSM+`80k` pairs
  -> `band_z=72, num_bands=72 (23.71 GB)`; `4x96 GB` WSM-only -> `band_z=232,
  num_bands=20 (67.94 GB)`. Live local query (`--devices 0,1`) planned
  `200x512x512` into `2 x 104`-plane bands (`1.06 GB`).
- End-to-end `--run-bands` smoke test on synthetic `2 x 16x64x64` bands ran
  both bands concurrently on GPU 0 and GPU 1 (`0.547 s`), emitted atomic
  `RECEIPT.json` and `RUN_SUMMARY.json`, and skipped `2/2` on resume.

Target-hardware RTX 5090 / RTX PRO 6000 runs remain pending. Decision remains
**NO-GO / BLOCKED** and `physical_registration = PENDING`.

#### Pillar A/B/C end-to-end optimizations (verified locally on GTX 1660 / CPU)

- **Pillar A (Inference & winding stream)**: linked zlib `::crc32()` +
  zero-copy reserved `Npz` buffer (`engine/src/nn/npz.{hpp,cpp}`), mutex-cached
  feather/air archives + async `std::async` archive overlap + resident `ct_dev`
  reuse + opt-in `SPREZZATURA_NN_GRAD_FP32=1` (`engine/src/nn/serve.cpp`),
  cached written SHA-256 + opt-in `fast_fsync`/`sparse_air`
  (`engine/src/workflow/winding_stream.cpp`), cuDNN 9 Conv3D+Bias graph API
  (`WF_NN_CUDNN9_GRAPH`), cuBLASLt epilogue, `project_gemm`, warp-cooperative
  norms, RoPE table cache, shared-memory separable 3D Gaussian blur, zero-sync
  `SurfaceNet` GPU ops, deterministic ascending-order 3-kernel GPU compaction
  (`compact_u8`), and GPU `winding_nodes_gpu` (`engine/src/nn/cuda.cu`). Fixed
  `std::isfinite` in `kernels_winding.hpp` and typed null/default `requires`
  probes in `engine_surface.hpp`, `engine_tokens.hpp`, and `engine_ridge.hpp`
  for `nvcc` 13.5.
  - `build/cuda-opt` (`WF_CUDA=ON WF_NN=ON WF_WORKFLOW=ON WF_WERROR=ON`,
    cuDNN 9.28.1 graph on, `WF_NN_SDPA` off without `cudnn_frontend.h`):
    335/335 targets built with 0 warnings.
  - `sprezzatura-nn selftest`: 33/33 ops PASS on `cpu fp32/bf16 first/last` and
    `cuda:0 fp32 first` (`862.9 ms`) / `last` (`790.1 ms`, `ridge nodes`
    max diff `1.91e-6`).
  - Targeted `ctest` (17 tests): 15 passed, 2 skipped on `sm_75`
    (`nn-cuda-bf16`, `nn-quant-cuda`), 0 failed.
  - Synthetic `134.2 MB` NPZ encode micro-benchmark: `1219.8 ms` (`0.11 GB/s`)
    scalar CRC32 + copy -> `157.5 ms` (`0.85 GB/s`, `7.74x`) zlib CRC32 +
    reserved buffer; `98.5 ms` (`1.02 GB/s`, `12.4x`, `-25%` size) with
    `grad_phi_xyz` FP32.
- **Pillar B (Prepare glue & zero-copy ingest)**: opt-in `fast_fsync` and
  bounded parallel alignment / `64^3` block waves in `prepare_grid.cpp`;
  zero-copy `MappedNpz` + OpenMP `ingest_winding_manifest_band` (`--from-winding`)
  and trilinear `--init-sol` in `benchmarks/paris4/wsm_ridge_ingest.hpp`.
  - `--from-winding` parity vs disk-prepared arrays (`16x64x64`, 2 signed tiles
    + 1 skipped `"air": true` tile): `max_abs = 3.08e-7`, `rel_l2 = 7.39e-8`.
- **Pillar C (Solver CSR pairs, 27-pt Galerkin MG, BF16 FPCG, FMG, persistent pool)**:
  added `benchmarks/paris4/wsm_ridge_ext_cuda.cuh` (`PairTransposedCsr`
  atomic-free kernels, exact 27-pt dyadic `P^T A P` Galerkin levels with `Real`
  compute and 8-color symmetric GS, BF16 V-cycle + Polak-Ribière FPCG, GPU
  `ct_pitch_scale_kernel`), FMG warm-start (`--fmg 1`), `--irls-rtol`/
  `--irls-maxiter`, double-buffered OpenMP pinned uploads, persistent
  thread-per-GPU `--run-bands` pool (`--fork-bands` retained), and fixed
  `wsm_ridge_bands.hpp` (`req.coarsen` passed to final VRAM estimate; forward
  clamp preserves `starts[K-1] = span`).
  - Builds & checks: `sm_75` (`-Wall -Wextra -Werror`, `0` spills across all
    kernels via `-Xptxas -v`), multi-arch (`sm_75`, `sm_80`, `sm_86`, `sm_89`,
    `sm_120`, `compute_120` PTX, no `--use_fast_math`) passed with 0 warnings.
  - `--self-test`: `SELF_TEST=PASS` (all 9 controls: `[7] galerkin_27pt`
    `sym_M = 1.28e-14`, `81` vs `146` iters; `[8] bf16_fpcg` `28` vs `18` iters,
    `rel = 1.71e-9`, `rel_diff = 3.53e-9`; `[9] fmg_galerkin_it = 10`,
    `rel = 2.33e-9`, `ct_pitch_tx = 0.08`).
  - Idle GTX 1660 `44x512x512` discontinuous spiral (`span=57.9`, `inpaint=32`,
    `rtol=1e-8`): `mixed rbgs arith` `570` iters `8.08 s` pcg (`8.86 s` wall,
    `14.2 ms/it`, matching `5a06ee1` `14.1 ms/it`); `mixed rbgs galerkin` `321`
    iters `7.32 s` pcg (`8.08 s` wall, `rel_l2 = 2.39e-7`);
    `mixed rbgs galerkin --fmg 1` `227` iters (`2.51x` fewer) `5.34 s` pcg
    (`6.10 s` wall, `1.51x` faster pcg / `1.45x` faster wall,
    `rel_l2 = 2.47e-6`); `mixed rbgs arith --fmg 1` `593` iters `8.39 s` pcg;
    `bf16 rbgs arith` hit `maxiter=600` at `3.53e-5` (`18.6 s`, `56.2 B/node`,
    software-emulated BF16 on `sm_75`).
  - Idle GTX 1660 `44x512x512` + `40k` synthetic `SPZPAIR1` (Huber `0.25`,
    `irls=3`, fresh fixture with `679` downweighted pairs): CSR default
    (`--irls-rtol 1e-5 --irls-maxiter 120`) `22.9 s` solve (`23.9 s` wall,
    `true_rel = 4.02e-9`); tuned (`--irls-rtol 1e-3 --irls-maxiter 40`)
    `20.1 s` solve (`20.8 s` wall, `true_rel = 2.42e-9`, `rel_l2 = 1.02e-2` vs
    default active set).
  - Idle GTX 1660 `--benchmark 44 1024 1024` (`40` iters, `163 GB/s` STREAM):
    `mixed rbgs arith` `2.12 s` (`50.9 ms/it`, `38.9 B/node`, `122 GB/s`,
    `true_rel = 3.33e-3`); `mixed rbgs galerkin` `3.49 s` (`87.3 ms/it`,
    `45.7 B/node`, `true_rel = 7.04e-4`, `4.73x` lower residual at 40 iters);
    `bf16 rbgs arith` `5.01 s` (`56.0 B/node`, `true_rel = 4.25e-3`).
  - `--plan-bands 4400 2560 2944 --sim-gpus 8:32 --coarsen galerkin`:
    `band_z=69, num_bands=72, est_vram_gb=23.58 <= 23.89, b_per_node=45.35`,
    final band `z=[4331,4400)`.
  - Persistent multi-GPU `--run-bands` smoke (`2 x 16x64x64`, GPU 0+1):
    `0.293 s` (vs `0.547 s` fork/exec), resume skipped `2/2` in `1.29 ms`.

Target-hardware RTX 5090 / RTX PRO 6000 runs (including native BF16 tensor/SDPA
paths and real `331.6M`-node Paris4 bands) remain pending. Decision remains
**NO-GO / BLOCKED** and `physical_registration = PENDING`.

#### Stage 1–3 integration, `cloud-2x4090` (`2x RTX 4090`) validation, and mesh audit

Consolidated on `feat/paris4-cuda-mg-pcg` (logs outside Git under
`<external-campaign>/m11695_prob_peaks/`
and `<external-campaign>/m11695_cuda_integrated/`):

- **Stage 1 fixes & benchmark parity:** fixed reduced-lattice overlap bbox /
  spatial hash and two `sparse_air` reopen/channel bugs in
  `winding_stream.cpp`, emitted contiguous `make_format_id(iz, iy, ix)` tile
  IDs, defaulted `ReconstructOptions::wsm_air_max` to `0.0` (negative
  disables), aligned `wsm_ridge_ingest.hpp` with `scroll prepare`
  (`--confidence-weights 1`, `--unobserved-weight 1e-4`), added `--prob-peaks` /
  `--prob-npy` (mutually exclusive with `--ct-pitch`) plus Control `[10]`, and
  guarded `gal_parent_1d(f, fn, cn)` identity semi-coarsening. Local `sm_75`
  `paris4_wsm_ridge_global_cuda --self-test` passed `10/10` controls.
- **Stage 2 (`cloud-2x4090`, `sm_89`, `331.6M` nodes at `19.2 um`):**
  - `p12_cuda` (`arith`, `fmg=1`, `rtol=1e-8`, `maxiter=800`, `12.9 GB` VRAM,
    `38.9 B/node`): `656` iters, `true_rel = 5.18e-9`, `pcg_s = 35.5 s`,
    `wall_s = 56.0 s` (`35.6x` faster wall than CPU `p12` `1,995.2 s`).
    Observed parity (`88,809,009` nodes): `rel_l2 = 7.859e-8`,
    `med_abs = 7.273e-7`, `p95_abs = 4.145e-6`, `max_abs = 2.660e-5`.
    `eval_npy_refs.py` matched `p12` CPU (`SAME med = 0.0699 max = 0.1617`,
    `REL med_slope = 0.9418`, `adj med = 0.1104`, `gt0.50 = 2`).
  - `p13` (Pillar A + default `wsm_air_max = 0`): skipped `376/1184` air
    windows, `infer = 236.3 s` (vs `429.7 s`, `1.82x` faster; `p13` wall
    `260.4 s`), frustrated edges fell in count by `75.6%` (`221` -> `54`) and
    in fraction by `64.5%` (`221/4405 = 5.02%` -> `54/3033 = 1.78%`). CUDA solve (`730` iters, `true_rel = 5.58e-9`,
    `pcg_s = 39.7 s`, `wall_s = 60.2 s`, `320.6 s` total end-to-end):
    `SAME med = 0.0635 max = 0.1576`, `REL med_slope = 0.9327`,
    `adj med = 0.1279`, `gt0.50 = 2`.
  - Limitation: `--coarsen galerkin --fmg 1` fails on `331.6M` nodes
    (`ERROR: 27pt coarsest matrix is not SPD in Cholesky`) even with the
    `gal_parent_1d` fix (`float32` `atomicAdd` rounding across 9 levels; no
    FP64 Galerkin control run at `331.6M` nodes yet);
    keep `arith` as default.
  - Stage 2C mesh audit (`p12_cuda_800`, `slab_cells: 16`, `lscm`): full-slab
    runs at `-62`, `-38`, `-18` failed with `nonmanifold vertex fan`. Cropped
    `44x64x64` runs succeeded at `lvl_62` (`1,892` verts, `109` comps,
    `trilinear med = 4.26e-5 / max = 0.01066` sheets; `audit-surface` failed:
    `covered pixel outside the triangulation`) and `lvl_38` (`8,500` verts,
    `25` comps, `trilinear med = 3.75e-4 / max = 0.01336` sheets;
    `audit-surface` failed: `surface distortion exceeds limit` at `1.5`,
    diagnostic `10.0`: `inconsistent normal or folded UV cell`); `18` cropped
    `lvl_18` attempts failed (`nonmanifold vertex fan` / nonlocal UV overlap).
- **Stage 3 (`engine/` production integration):** added `prob_peaks`
  (`observations.{hpp,cpp}`, `prepare_detail.hpp`, `prepare_grid.cpp`,
  `recipe.cpp`), `sparse_air` import (`pipeline.hpp`, `winding_import.cpp`,
  `recipe.cpp`, `prepare_grid.cpp`, `sweeps.cpp`), and matrix-free FP64
  `StructuredDeviceCycle` (`engine/backends/cuda/structured_mg.cuh`, `field.cu`,
  with free-even-knot injection `coarse_dim = (n + 1) / 2`, diagonal fallback,
  and `projected_groups = 1`).
  `build/release` (`63/63` targets, `-Werror -Wconversion -Wsign-conversion`)
  and `7/7` C++ workflow tests passed locally (including cropped and
  1-node-thick `sparse_air` parity). Remote 6-case `sm_89` parity
  (`STRUCTURED_MG_CUDA=PASS`, all `proj = 1`): `rel_err = 6.354e-14`
  (`tiny_1pt`, `1` vs `55`), `1.765e-13` (`tiny_6face`, `1` vs `19`),
  `7.103e-14` (`med_32x64x64_1pt`, `19` vs `670`), `5.964e-13`
  (`med_32x64x64_6face`, `16` vs `267`), `2.973e-13`
  (`odd_13x17x31_int_fixed`, `34` vs `136`), and `1.926e-16`
  (`even_fixed_16x16x16`, `61` vs `61`).
- **Stage 2D (`extract-sheet` merge `476a384` + manifold & flattening fixes):**
  merged `origin/main` (`55ade43`, `feat/sheet-locked-mesh-extraction`) into
  `feat/paris4-cuda-mg-pcg` and fixed saddle-face manifoldness, bowtie fan
  splitting (`split_bowtie_vertices`), topological face-normal frames,
  `kDirectSolveLimit` (`1,000,000`, `kMaxDirectEntries = 45,000,000`),
  centered convex-lens Tutte fallback + adaptive geodesic dual-BFS bisection,
  and relative diagonal damping + block-PCG retry in SLIM (`sheet_extract.cpp`,
  regression tests `control6`–`control7`). Real Paris4 `19.2 um` verification
  on `cloud-2x4090` (`wsm19_cuda_p12_800.npy`, `WF_MAX_ARRAY_VALUES=400000000`):
  - Manifold check (`/tmp/diag_sn`): `0` defects across `-62`, `-38`, `-18`
    (`~2.70M` triangles total; `degen=deg3=bad_wind=dup_tri=nm_fans=0`).
  - `lvl_-62` (`sheet_lock=true`, `117 s`): `COMPLETE`, `343,469` verts,
    `668,101` faces, `89` charts, `68x5640`, `234,781` covered px,
    `flipped_faces = 0`, mesh stretch `med = 0.0110 / p95 = 0.0595`, grid
    stretch `med = 0.0314 / p95 = 0.1591 / max = 4.71`, `ct_gain_mean = +30.41`,
    mesh `max_abs_delta_sheets = 0.3496` (Stage-2 `pixel_lock` compounded to
    `err_max = 0.581`), `VERIFIED.json = TIFXYZ_READBACK_VERIFIED`,
    `audit-surface (0.05, 1.5)` failed (`projection error`).
  - `lvl_-62` (`sheet_lock=false` control): `COMPLETE`, `343,106` verts, `84`
    charts, `65x5495`, `229,460` covered px, `flipped_faces = 0`, mesh stretch
    `med = 0.0070 / p95 = 0.0432`, grid stretch `med = 0.0067 / p95 = 0.0382 /
    max = 4.63`, `err_med = 0.00055 / err_p95 = 0.0052 / err_max = 0.106`
    sheets, `VERIFIED.json = TIFXYZ_READBACK_VERIFIED`,
    `audit-surface (0.05, 1.5)` failed (`surface distortion exceeds limit`).
  - `lvl_-38` (`sheet_lock=true`, `164 s`): `COMPLETE`, `504,070` verts,
    `964,128` faces, `807` charts, `85x12528`, `345,983` covered px,
    `flipped_faces = 0`, mesh stretch `med = 0.0113 / p95 = 0.1290`, grid
    stretch `med = 0.0332 / p95 = 0.1901 / max = 18.2`, `ct_gain_mean = +30.07`,
    mesh `max_abs_delta_sheets = 0.3471` (Stage-2 `err_max = 0.564`),
    `VERIFIED.json = TIFXYZ_READBACK_VERIFIED`, `audit-surface (0.05, 1.5)`
    failed (`projection error`).
  - `lvl_-18` with `sheet_lock=true` was skipped because `/workspace/paris4_ct/2`
    lacks air chunk `68/13/43`. Logs archived under
    `<external-campaign>/m11695_cuda_integrated/sheet_extract/`.
- **Stage 2E (whole-sheet continuous `extract-sheet` v2 on `feat/paris4-cuda-mg-pcg`):**
  added optional `guide_smooth_sigma`, `min_component_faces`, and
  `min_component_fraction` (`extract_surface_nets`), continuous bisection
  clamping (`clamp_shift_continuous`) and combined `target_level` bounding
  across Stage 1 and Stage 2, 24-pass anti-fold guards (`anti_fold_min_cos`,
  default `0.35`; `0.75` configured explicitly on Paris4 locked runs),
  component-consistent gradient sign voting (`compute_smooth_normals`),
  area-weighted incident-triangle grid normals with a single global sign vote
  (`refine_grid_to_sheet`), and a constant-curvature circular-arc lens Tutte
  fallback (`solve_convex_lens_tutte`, `alpha = pi/3`).
  Local `build/release` (`-Werror -Wpedantic`, 0 warnings) passed
  `workflow_sheet_extract_test` (`control1`–`control8`, including `control3`
  untouched and `control8c` Tier-2 Tutte fallback with `used_poisson = 0`,
  `charts = 1`, `stretch_p95 = 0.0021`), `workflow_reconstruct_test`, and
  `workflow_prepare_grid_test`; remote `build/cuda_nn` has `BUILD_TESTING=OFF`.
  Real Paris4 `19.2 um` v2 results on `cloud-2x4090` (`wsm19_cuda_p12_800.npy`):
  - All 5 runs reached **`components = 1`**, `converged = true`,
    `flipped_faces = 0` (`lvl_62_lock`: `89 -> 1`, `50` it, `ct_gain = +31.24`,
    `mesh_st max = 0.4260`, `|W-lvl| max = 0.3481`, `0% > 0.35`, `align neg = 0`,
    `grid_st > 1.5 = 59/450,360` [`0.0131%`], `diag035` failed distortion;
    `lvl_38_lock`: `807 -> 1`, `60` it, `ct_gain = +32.97`, `mesh_st max = 0.3590`,
    `|W-lvl| max = 0.3689`, `align pos/neg = 1,904,461/2` [`0.000105%`],
    `grid_st > 1.5 = 103/634,821` [`0.0162%`], `diag035` failed projection and
    `diag045` failed distortion).
  - Unlocked (`sheet_lock=false`, guide pre-smoothed `sigma=1.5/3.0`)
    whole-turn sheets passed diagnostic-only `audit-surface`
    (NOT formal release acceptance) with `0` nonlocal contacts and `align neg = 0`:
    `lvl_62_nolock` (`diag035`: `0.35`, `1.5`, `443,106` tris, `max_stretch = 1.2363`,
    `min_cos = +0.9512`, `NUMERICAL_CHECKS_PASSED`) and `lvl_38_nolock`
    (`diag045`: `0.45`, `1.5`, `627,969` tris, `max_stretch = 1.3052`,
    `min_cos = +0.9457`, `NUMERICAL_CHECKS_PASSED`); `lvl_18_nolock` (no CT)
    had `components = 1`, `align neg = 0`, `2` grid tris `> 1.5`.
  - Formal strict `audit-surface (0.05, 1.5)` failed (`projection error`) on
    all four CT-backed runs. Evidence summaries backed up outside Git at
    `<external-campaign>/m11695_cuda_integrated/sheet_extract_v2/`.
- **Milestones 1–3 (Stage-2 `pixel_max_stretch` guard, 3-turn CT validation, and
  2-Level Schwarz `3.686 mm` multi-band coupling):**
  - Milestone 1: added `pixel_max_stretch = 1.45` and trailing `pitch_um = 0.0`
    in `refine_grid_to_sheet()` with 48-pass discrete-maximum-principle
    diffusion and unit test `control8d`; achieved `align_neg = 0` across all 9
    `p12` sheets (~14M corners) and reduced `grid_st>1.5` to `6` (`0.0013%`) on
    `lvl_62_lock` and `30` (`0.0047%`) on `lvl_38_lock` (`0` on `-39/-37`).
  - Milestone 2: 3-turn CT check (`z_L2 = 8750`) showed `polar_cross = 0/720`
    on `-63/-62/-61` and `0/15,947` 3D negative sep on `-39/-38` hairpin fold;
    `<=20 um` ridge adherence rose `67.8% -> 83.7% -> 89.4%` (`-62`) and
    `77.4% -> 93.1%` (`-38`), confirmed visually in
    `paris4_ct_3turns_overlay.png` and `paris4_flattened_ct_compare.png`.
  - Milestone 3: added exact Dirichlet Z-face pinning (`--z-lo-pin`,
    `--z-hi-pin`), `W`-weighted `--downsample`, and Control 11 in
    `benchmarks/paris4/wsm_ridge_*.{hpp,cu,cpp}`, and fixed the
    `normalize_f64_to_f32_kernel` `d_r64`/`x_in` aliasing race (`SELF_TEST=PASS`
    11/11 on RTX 4090 `sm_89`). On `p14_z384` (`3.686 mm`, `192` planes),
    2-Level Schwarz (`9.35 s` global coarse `38.4 um` + Pass 1/2 `19.2 um`
    bands) collapsed raw `delta=0` seam `|res| p95` from `0.740..1.146` to
    `0.044..0.050` (`med = 0.0051..0.0059`), cross-seam `same_windings`
    (`n=23`, `468` pts) from `0.8124` to `0.1790` (`z=[8704,8792)`: `0.0675`
    vs `p12 0.0699`), and `relative_windings` `med_slope = 0.9073`. Tall
    whole-turn sheets (`lvl_88_eq_lock`: `2.15 mm`, all 3 seams;
    `lvl_62_eq_{nolock,lock}`: `1.61 mm`, seams `0-1` & `1-2`) reached
    `comps=1`, `conv=true`, `flips=0`, `align_neg=0`, and Z-seam step
    indistinguishable from interior (`3.46..5.87` vs `4.18..5.39 um`), with
    `col 21` `69.02 um` med perpendicular distance on `-92`. Full `192`-plane
    single-chart flattening hit the `kMaxDirectEntries = 45M` /
    `solve_block_pcg` serial fallback (`630 s` timeout). Evidence backed up at
    `<external-campaign>/m11695_cuda_integrated/sheet_extract_v3_z384/`.
  cloud GPU instance (`cloud-2x4090`) was destroyed (`0` active instances).
- **Whole-scroll fixes implemented & verified locally (CPU + `2x GTX 1660`
  `sm_75`; real Paris4 GPU re-run pending):**
  - Unbiased `prob_peaks` (`smooth_passes = 12`, `prior_weight = 0.0`,
    domain-clipped parabolic sub-sample adjacent-interval integration) and
    `downsample_band_inplace` `cW` preservation: CUDA `sm_75` Control `[10]`
    `165/165 p50=1.25 mean_scale=1.25 air_scale=1.24961 PASS` (eliminates
    `-5.6%` synthetic bias); `workflow_observations_test` and
    `workflow_prepare_grid_test` PASS.
  - Stage-1 `mesh_max_stretch = 1.45` (48-pass guard) and Stage-2 `Low #5`
    `pass >= 8` damping (`control3` untouched): `control8e PASS
    stage1=4.33369->1.30784 (dz=9.30794) convex_maj=1.71805->1.4372`.
  - Parallel Aggregation-MG PCG (`surface_amg.hpp`, `fibre_align.solver`),
    overlapping Z-band extraction/stitching (`z_range`, `z_band_planes`,
    `z_overlap_planes`), and streaming coarse + automated `--schwarz-bands`
    multi-GPU Red-Black 2-Level Schwarz: `control9a PASS`, `control9b PASS
    (bands=3 grid=56x31 seam_p95_um=3.68222e-11 max_st=1.00109)`, CPU
    `paris4_wsm_ridge_global` built (`-Werror`), CUDA `sm_75` **12/12
    `SELF_TEST=PASS`** (`[12] cW=0.8 ds_diff=0 seam_err=2.84346e-08
    mono_err=4.96746e-08 res_err=0`).
  - Blind 3-turn physical audit harness (standalone C++20
    `benchmarks/paris4/validate_scroll_physical.cpp`,
    `build/benchmarks/paris4_validate_scroll_physical`, `-Wall -Wextra -Werror`,
    strict `surface_audit.cpp` `(0.05, 1.5)` untouched): `SELF_TEST=PASS
    max_st=1.0001 le20=100.0% ref_max_um=0.0286 neg_cross=720 neg_spike_gt15=6`.
  - Independent read-only diff review (`Whole-Scroll Fixes Diff Reviewer`):
    `APPROVE_WITH_MINOR_NOTES` after resolving all 3 Medium and targeted Low
    findings and rechecking the C++20 audit harness port.
- **Sub-2 TB `SPZOBS1` compact storage, FP32 output, and optimized Colab
  whole-scroll notebook (verified locally on CPU + `GTX 1660 sm_75`; real
  `PHerc1447` / `Paris4` GPU run pending):**
  - Added `SPZOBS1` observed-only slabs (`12 B/obs`, IEEE-754 `f16` target &
    weight), `--pack-compact`, `--from-compact`, and `--out-dtype fp64|fp32`
    in `benchmarks/paris4/wsm_ridge_{common,ingest}.hpp` and
    `wsm_ridge_global_cuda.cu` (rejected in CPU `wsm_ridge_global.cpp`).
    CPU binary built cleanly (`-Wall -Wextra -Werror`); CUDA `sm_75` **13/13
    `SELF_TEST=PASS`** (`[13] compact_spzobs_and_fp32_out f32_err=0
    band_diff=0.000195324 ds_diff=0.000123739`).
  - Updated `notebooks/00_end_to_end/01_full_scroll_pipeline.ipynb` and
    `notebooks/common.sh` (`cudnn_frontend.h` auto-detect, `NDHWC`
    `INFERENCE_LAYOUT=last`, `GRAD_FP32=true`, `SPREZZATURA_NN_ALGORITHMS=shared`,
    `sparse_air`, `fast_fsync`, `robust_sync`, `prob_peaks`, `inpaint=32`,
    `require_support=false`, `surface-nets` + `fibre-slim` AMG + optional
    `SHEET_LOCK`), and resolved the `solve_schwarz` overload ambiguity in
    `notebooks/fixtures.cpp`. `notebooks_test.sh`: PASS; `colab_workflow.sh`:
    PASS (all 15 notebooks, `max_error_sheets = 4.87e-8`, `max_stretch =
    1.0000019`, `NUMERICAL_CHECKS_PASSED`). Independent diff review
    (`Compact Disk & Notebook Diff Reviewer`): `APPROVE_WITH_MINOR_NOTES`.
- **Real-GPU `main` (`504f941`) validation, bug fixes, and RTX 4090 smoke
  re-verification (see `PARIS4_REPORT.md` Section 6.7; cloud GPU instances
  `cloud-run-2`, `cloud-run-3a`, `cloud-run-3b` all destroyed, `0` active):**
  - Full `3.686 mm` (`192`-plane) Paris4 run on RTX 4090 (`cloud-rtx4090`, `cuDNN 9.1`,
    `WF_NN_CUDNN_FRONTEND=1`): `SPZOBS1` `4.75 GB` (`16.4x` compression),
    5-band Schwarz `fp32` seams `|res| p95 = 0.0388–0.0422`,
    `relative_windings med_slope = 0.9862` (`adj = 0.1274`,
    `pair = 0.2544 / 0.7580 / 1.4370`), `turn_mid_amg_L-100` (`253 s`,
    `st_gt15 = 0`, `align_neg = 0`, `ct le20um = 95.02%`, official `col 21`
    `abs_perp_med = 5.66 um`).
  - Fixed all 6 issues exposed: `NDHWC` `fine` FP32 `NCDHW` mismatch
    (`serve.cpp`, `engine.hpp`), `b <-> fine` cross-stream `wait()` handoffs
    (`surface.cpp`), `split_heads_bf16` missing `s.n` batch size (`cuda.cu`,
    `engine_tokens.hpp`), cuDNN `Find` OOM enum detection + `pool->release()` +
    heuristic/`DeviceExhausted` fallback (`cuda.cu`), `synchronise()`
    `100.6 GB` RAM spike (`winding_stream.cpp`), and `z_band_planes` 360° ring
    1D-along-`U` residual warp + chasm guards (`sheet_extract.cpp`).
  - Local `build/release` (`WF_WERROR=ON`): `workflow_winding_stream_test`,
    `workflow_sheet_extract_test` (`control9c`: `seam_p95=0.986 um`,
    `max_st=1.191`, `align_neg=0`), `workflow_observations_test`,
    `workflow_prepare_grid_test`, and `selftest cpu fp32 first/last` PASS.
  - Real RTX 4090 re-check: `nn_cuda_bf16_test` PASS (`first` & `last`,
    `batch=2` vs `batch=1` BF16 SDPA parity, FP32 `fine` interop),
    `selftest cuda:0 bf16 first` 33/33 PASS (`bf16 last` still fails on
    transposed conv `BAD_PARAM`, not used by WSM v3), and 32-window Paris4
    matrix all `rc=0` with `184` edges, `0` frustrated, `32/32` signs,
    `aff <= 0.008%`, `flux <= 0.32%`. Updated
    `notebooks/00_end_to_end/01_full_scroll_pipeline.ipynb` defaults to
    `INFERENCE_LAYOUT=first`, `SPREZZATURA_NN_ALGORITHMS=heuristic`, and
    `batch:2` (`first_heur_b1=3.78`, `first_heur_b2=3.72` vs
    `last_heur_b1=2.46 win/s`).
  - Archived outside Git at
    `<external-campaign>/main_504f941_gpu_val/`.
    Patched `z_band_planes` real-GPU re-run and full-3,552-window low-RAM
    `synchronise()` re-run remain pending.
- **Colab sub-2 TB `COMPACT_WHOLE_SCROLL` mode & auto `cudnn-frontend` setup
  (see `PARIS4_REPORT.md` Section 6.8; local CPU + `2x GTX 1660 sm_75`):**
  - Added streaming `--stitch-out`, `--stitch-mask` (`|b1`), and
    `--cleanup-bands` to `benchmarks/paris4/wsm_ridge_{common,ingest}.hpp` and
    `wsm_ridge_global_cuda.cu` (rejected in CPU `wsm_ridge_global.cpp`).
    CUDA `sm_75`: **13/13 `SELF_TEST=PASS`** (`st_err=9.15527e-07`).
  - Updated `notebooks/common.sh` to auto-clone `NVIDIA/cudnn-frontend` (`main`,
    `--depth 1`) on CUDA runtimes if absent and build/cache
    `paris4_wsm_ridge_global_cuda` alongside `libwf_cuda.so`.
  - Added opt-in `COMPACT_WHOLE_SCROLL`, `DELETE_RAW_NPZ`, `Z_BAND_PLANES`, and
    `Z_OVERLAP_PLANES` to `notebooks/00_end_to_end/01_full_scroll_pipeline.ipynb`
    (packing `SPZOBS1`, optional `.npz` deletion, `fp32` Schwarz stitch + mask,
    `extract-sheet`, `verify-tifxyz`, `audit-surface`).
  - `notebooks_test.sh`, `colab_workflow.sh` (all 15 notebooks + `cache_checks`),
    and synthetic 20x24x24 cylindrical `2x GTX 1660` E2E (`max_error_sheets =
    0.00776`, `max_stretch = 1.00164`, `NUMERICAL_CHECKS_PASSED`,
    `physical_acceptance = false`): PASS. Real `PHerc1447` GPU run pending.
- **Incremental `< 2 TB` super-band packing with sign alignment, Phase A/B
  split, and whole-scroll CLI runner (see `PARIS4_REPORT.md` Section 6.9;
  local CPU + `2x GTX 1660 sm_75`):**
  - Added `--compact-grid` and `--align-sign` to `--pack-compact` (XY-inset
    `dy_off/dx_off`, partial-slab overwrite guards, overlap sign correlation,
    observed-only percentiles in `SCHWARZ_SUMMARY.json`). CUDA `sm_75`:
    **13/13 `SELF_TEST=PASS`** (`sb_sign_cos=-1`, `sb_diff=2.93e-05`).
  - Added streaming `fixtures range` (`notebooks/fixtures.cpp`) and split
    `01_full_scroll_pipeline.ipynb` `COMPACT_WHOLE_SCROLL` into Phase A
    (Step 4: infer/pack/solve + `field_range.json`), Phase B (Step 5:
    `TARGET_LEVELS` multi-level + tiled `tifxyz` extraction), and Step 6
    (multi-sheet `verify-tifxyz` + `audit-surface`).
  - Added `benchmarks/paris4/run_whole_scroll.sh` (`solve` with
    `--superband-z`/`--align-sign`/`--delete-raw-npz`/`--resume` and paged
    manifest support; `extract` with CSV/`auto:N`, tiled `tifxyz`, strict
    `--audit`) and updated `benchmarks/paris4/README.md` (`first` + `heuristic`
    + `batch=2`).
  - `notebooks_test.sh`, `colab_workflow.sh`, and synthetic 20x24x24 `2x GTX
    1660` Phase A/B E2E (`run_whole_scroll.sh` + notebook 2-level
    `audit-summary.json`, `max_error_sheets <= 0.0308`, `max_stretch <=
    1.0059`, `NUMERICAL_CHECKS_PASSED`, `physical_acceptance = false`): PASS.
    Independent diff review (`Phase A/B & Superband Diff Reviewer`):
    `APPROVE_WITH_MINOR_NOTES`. Real `PHerc1447` GPU run pending.
  - Configured `notebooks/00_end_to_end/01_full_scroll_pipeline.ipynb`
    out-of-the-box for `PHerc1447` (`8.64 um` CT / `17.28 um` field,
    `CUDA_DEVICES=auto` respecting `CUDA_VISIBLE_DEVICES`,
    `COMPACT_WHOLE_SCROLL=true`, `SUPERBAND_Z=1024`, `SUPERBAND_HALO=96`,
    `DELETE_RAW_NPZ=true`, `Z_BAND_PLANES=72`, `Z_OVERLAP_PLANES=16`,
    `SHEET_LOCK=true`, `TARGET_LEVELS=auto:3`, pinned WSM v3 SHA-256,
    delegating Phase A to `run_whole_scroll.sh solve` and rendering per-sheet
    previews in Step 6). `notebooks_test.sh`, `colab_workflow.sh`, and 3-mesh
    `auto:3` `2x GTX 1660` E2E (`3/3 NUMERICAL_CHECKS_PASSED`,
    `max_error_sheets <= 0.0377`, `max_stretch <= 1.0070`): PASS. Independent
    diff review (`PHerc1447 Notebook Diff Reviewer`): `APPROVE`.
- **Native multi-stage CLI benchmark (`sprezzatura benchmark`, local CPU
  synthetic verification):**
  - Added `engine/include/wf/benchmark.hpp`, `engine/src/workflow/benchmark.cpp`,
    and CLI route `sprezzatura benchmark` (`apps/native/workflow.cpp`,
    `apps/native/catalogue.json`, regenerated `commands.py`/`_queue_catalogue.py`,
    added `"keep"` flag to `workflow.py:_FLAGS`, documented in
    `docs/guides/operations/benchmark.md`).
  - Measures all five compute-heavy stages (`winding`, `fibres`, `field`,
    `mesh` with optional `--sheet-lock`, `slim` with `fibre-slim`/`slim`/
    `cuda-slim`/`lscm`) for a configurable time budget (`--seconds`, default
    `120` s), writes atomic `BENCHMARK.json` (`schema:
    "sprezzatura-benchmark-v1"`, `scope: "performance_benchmark_only"`,
    `physical_review: "unassessed"`), prints a summary table to `stderr`, and
    extrapolates whole-scroll ETAs for the target `--scroll-shape` plus
    standard presets (`PHerc1447`, `PHerc0175A`, `Paris4_fibres`).
  - Verified locally with `workflow-benchmark`, `workflow-cli`, `workflow-sdk`
    (3/3 PASS), Python SDK unit suite (48/48 PASS), `docs-audit-test` (PASS),
    live 2 s CPU smoke, `make check-fast` (PASS on committed tree), and
    independent diff review (`Benchmark Diff Reviewer`: all High/Medium/Low
    findings + `STOPPED` fibres cancellation check fixed and rechecked). Real
    GPU `winding`/`fibres`/`cuda-solver` benchmark run pending.
- **Linux overlayfs / Colab `WF_CUDA_LIBRARY` mapping verification fix
  (`engine/src/workflow/cuda_field.hpp`):**
  - Updated `verify_mapping()` to compare the `dlopen` symbol's backing
    `(maj, min, inode)` in `/proc/self/maps` against a fresh read-only 1-byte
    `mmap` of `path` (`O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK`,
    `S_ISREG && st_size > 0`, nonzero inode), resolving false rejections on
    Docker / Google Colab `overlayfs` while preserving rejection of unlinked,
    replaced, symlink-swapped, or copied-up libraries.
  - Verified with `workflow-plugin-mapping`, `workflow-sweeps`, `workflow-cli`,
    `workflow-sdk`, independent security diff review (`Overlayfs Mapping Fix
    Reviewer`: `APPROVE`), and `make check-fast`.
- **Three-notebook Drive-backed WSM / Fibres / Field workflow (local CPU +
  GTX 1660 `sm_75` verification):**
  - Upgraded `notebooks/01_inference/02_winding_surface_scroll.ipynb` (`01-2`)
    for standalone WSM v3 inference to Drive (auto-generated field-lattice
    `PLAN.json`, `NCDHW` `bf16` + `heuristic` + `GRAD_FP32` + `sparse_air` +
    `robust_sync`, `winding-tiles-paged-v1` support, optional `SPZOBS1`
    packing with composite `compact_sha256`, and `winding_plan/handoff.json`).
  - Upgraded `notebooks/01_inference/01_fibres_ridge_and_qual.ipynb` (`01-1`)
    for standalone fibre presence inference and tracing to Drive (optional crop
    bounds, `auto` GPU device, pinned `fibre-unet.pt`, and `fibres/handoff.json`).
  - Added `notebooks/02_field/05_build_field_from_drive.ipynb` (`02-5`) to
    verify Drive handoffs (`RUN_ROOT` confinement, `ct_sha256`,
    `manifest_sha256`, `compact_sha256`, `pairs_sha256`, voxel pitch match),
    solve the global 3D winding field via multi-GPU compact Schwarz
    (`run_whole_scroll.sh --pairs --alpha-fib --src-origin`) or native
    `scroll solve`, and publish `field/solved/` (`field.npy`, `observed.npy`,
    `field_range.json`, `field_handoff.json`, `field.png`, `mask.png`) plus
    `field/calibration.json`.
  - Wired `--src-origin` (`wsm_ridge_common.hpp`), `--pairs-file` /
    `est_pairs_per_band` / `active_pairs` logging (`wsm_ridge_global_cuda.cu`),
    and `--compact-dir`/`--pairs`/`--alpha-fib`/`--huber-wsm`/`--irls-steps`
    (`run_whole_scroll.sh`).
  - Verified with `notebooks_test.sh` (all 16 notebooks + ASD-STE100),
    `colab_workflow.sh` (all 16 notebooks including `SPZPAIR1` ingestion and
    SHA-256 tamper rejections), `paris4_wsm_ridge_global_cuda --self-test`
    (13/13 PASS on GTX 1660), independent diff review (`3-Notebook Drive
    Pipeline Reviewer`: all 5 High + 5 Medium + `jq -nr` regression fixed and
    rechecked), and `make check-fast`.
- **Notebook collection consolidated from 16 to 6 Colab workflows:**
  - Kept `00_end_to_end/01_full_scroll_pipeline.ipynb`,
    `01_inference/01_fibres_ridge_and_qual.ipynb`,
    `01_inference/02_winding_surface_scroll.ipynb`,
    `02_field/04_spiral_calibration_and_field_correction.ipynb`, and
    `02_field/05_build_field_from_drive.ipynb`.
  - Added `notebooks/03_surfaces/01_extract_and_audit_from_drive.ipynb`
    (merging `03/01` + `04/01–03`: loads `field/solved/field_handoff.json` or
    `field/calibration.json`, runs `extract-sheet` with `Z_BAND_PLANES` /
    `SHEET_LOCK` / `TARGET_LEVELS`, `verify-tifxyz`, `audit-surface`, PNG
    previews, and optional `build-pyramid`).
  - Removed 11 redundant notebooks (`00/02`, `01/03`, `02/01–03`, `03/01–03`,
    `04/01–03`) and updated `notebooks/common.sh`, `notebooks/README.md`,
    `tests/unit/notebooks_test.sh`, and `tests/integration/colab_workflow.sh`.
  - Verified with `notebooks_test.sh` (6 Colab + 2 SDK examples PASS),
    `colab_workflow.sh` (6/6 PASS in 23 s, including `03_surfaces/01`
    `NUMERICAL_CHECKS_PASSED`), and `make check-fast`.
- **Optional per-stage `sprezzatura benchmark` step in all 5 pipeline
  notebooks:**
  - Added `BENCHMARK_SECONDS=0` and an optional `benchmark-stage` cell after
    `bootstrap` in `00_end_to_end/01_full_scroll_pipeline.ipynb` (all 5
    stages), `01_inference/01_fibres_ridge_and_qual.ipynb` (`fibres`),
    `01_inference/02_winding_surface_scroll.ipynb` (`winding`),
    `02_field/05_build_field_from_drive.ipynb` (`field`), and
    `03_surfaces/01_extract_and_audit_from_drive.ipynb` (`mesh,slim`).
  - Verified with `notebooks_test.sh` (6/6 PASS), `colab_workflow.sh`
    (including live `BENCHMARK_SECONDS=0.5` run on `03_surfaces/01` producing
    `BENCHMARK.json` with `mesh` and `slim` `OK`), and `make check-fast`.
- **RTX 5090 baseline & `sprezzatura benchmark` full audit/fixes:**
  - Measured 5-stage `sprezzatura benchmark` baseline on cloud GPU `1x RTX 5090`
    (`cloud-rtx5090`, `32607 MiB`, `sm_120`, EPYC 32T, instance destroyed cleanly):
    `winding` `5.45 win/s` (`PHerc1447` `3.01 h` mean), `fibres` `39.62 win/s`
    (`1.94 h` mean), `mesh+sheet-lock` `138.9 kface/s` (`16.1 min/turn`),
    `slim` `88.6 kface/s` (`25.3 min/turn`).
  - Audited why `field` reported `19.30 h` (`74.0 Mnode-it/s`, identical to
    `GTX 1660`) and fixed all identified benchmark issues across C++ engine,
    CLI/SDK, and all 5 notebooks:
    - Added `--cuda-solver` (auto-discovered sibling
      `paris4_wsm_ridge_global_cuda`, or `none` to force `libwf_cuda.so`) and
      `schwarz-cuda` backend (`64x512x512` default grid, `300` assumed 2-pass
      Schwarz iterations, `posix_spawn` + `poll` with `run.stop()` cancellation
      and locale-independent `std::from_chars` parsing).
    - Decoupled synthetic field fixture generation from the timed solve loop so
      CPU fixture synthesis is not extrapolated as whole-scroll prepare time;
      raised GPU fallback grid default (`128` on `libwf_cuda.so`); fixed
      `extrapolate_preset` to read `scroll_iterations_assumed` from
      `stages.field`; validated `solver_device` (`cpu` or `cuda:<ordinal>`
      without leading zeros); raised `passes` cap from `8` to `256` and added
      all-air warnings in `bench_winding`/`bench_fibres` and summary table.
    - Fixed all 5 notebook `benchmark-stage` cells to propagate production
      inference env vars (`SPREZZATURA_NN_PRECISION`, `SPREZZATURA_NN_LAYOUT`,
      `SPREZZATURA_NN_GRAD_FP32`, `SPREZZATURA_NN_ALGORITHMS=heuristic`),
      avoid duplicate `--provider`, respect `CUDA_VISIBLE_DEVICES` and
      `SOLVER_DEVICE`, force `fp32` on CPU, pass `--cuda-solver` and
      `--pitch-um`.
  - Verified locally on `GTX 1660` (`824.4 Mnode-it/s`, `164.3 GB/s` STREAM,
    `115.3 GB/s` effective = `70%` STREAM, `PHerc1447` `12.65 h` on 1660 ->
    `~1.4 h` bandwidth-scaled on RTX 5090), `workflow_benchmark_test` PASS,
    `notebooks_test.sh` (6/6 + 2 SDK PASS), `colab_workflow.sh` (6/6 PASS),
    `sdk-unit` (48/48 PASS), independent diff review (`Benchmark Fix Diff
    Reviewer`: `APPROVE_WITH_MINOR_NOTES`), and `make check-fast`.
- **High-throughput CT Zarr downloader (`fetch-zarr`, `engine/src/workflow/fetch.cpp`):**
  - Replaced sequential per-chunk `curl_easy_perform()` + per-chunk directory
    `fsync()` with concurrent `curl_multi` HTTP/2+TLS (`CURLMOPT_PIPELINING`,
    keep-alive connection pooling, `CURLOPT_TCP_NODELAY`, 512 KiB socket
    buffers, `Content-Length` pre-allocation + early oversize abort, up to 32
    concurrent transfers tunable via `WF_FETCH_CONCURRENCY` in `1..128`,
    min-heap exponential-backoff retries on transient curl/429/5xx errors).
  - Added `detail::stage_zarr_batch` with parallel local cache SHA-256
    verification (used by both resume and offline `fetch_zarr(..., false)`),
    bounded-queue pipelined SHA-256 + `publish(..., false)` worker pool,
    exception-safe RAII thread joiners, and batched directory `fsync` once
    before `FETCH.json` and atomic `renameat2`.
  - Preserved all `VOL-006`..`VOL-009` contracts; verified `workflow_fetch_test`
    on both `WF_CURL=OFF` and `WF_CURL=ON` (`libcurl 8.14.1`, `-Werror`),
    independent diff review (`Fetch Optimizer Diff Reviewer`: `APPROVE`), and
    `make check-fast`.
- **Whole-scroll `SPZOBS1` `PACK_COMPACT` CPU optimization & super-band overlap:**
  - Eliminated the per-super-band CPU `PACK_COMPACT` bottleneck in
    `benchmarks/paris4/wsm_ridge_ingest.hpp` via single manifest parsing
    (`parse_winding_manifest` with finite-origin and overflow-safe bounds
    checks), reusable parallel-zeroed double accumulators (`BandIngestWorkspace`
    with stale-copy-free growth), deterministic disjoint tile coloring with
    tile-level OpenMP parallelism (`schedule(dynamic, 1)` + single-tile `lz`
    fallback), `collapse(2)` on `(pz, py)` in `apply_prob_peaks_inplace`,
    parallel per-plane counting in `write_compact_slab_slice`, and workspace
    reuse in `ingest_winding_manifest_downsampled`.
  - Updated `benchmarks/paris4/run_whole_scroll.sh` with `--overlap-pack <0|1>`
    (default `1`, overlapping background CPU `--pack-compact` + raw `.npz`
    deletion of super-band `k` with GPU inference of `k+1`, snapshotting
    `--resume` coverage once before the loop so resume stays overlapped while
    `--align-sign` remains strictly sequential, and `EXIT`/`TERM`/`INT` cleanup
    traps) and lowered default `--superband-halo` from `96` to `64` (keeping the
    `ceil(500/sp) + 32` auto-floor; updated `01_full_scroll_pipeline.ipynb` and
    `benchmarks/paris4/README.md`).
  - Verified with `-Wall -Wextra -Werror -fopenmp` rebuild on GTX 1660
    (`13/13 SELF_TEST=PASS`), bit-exact `OMP_NUM_THREADS=1` vs `8` `SPZOBS1`
    parity (`BIT_EXACT_OMP_PARITY=PASS`), end-to-end `--overlap-pack 0` vs `1`
    parity (`OVERLAP_PACK_PARITY=PASS`, `field_max_diff=9.54e-7`),
    `RESUME_OVERLAP_TEST=PASS`, `SIGTERM_CLEANUP_TEST=PASS` (`rc=143`),
    `notebooks_test.sh`, `colab_workflow.sh` (`6/6 PASS`), independent diff
    review (`Pack-Compact Speedup Diff Reviewer`: `APPROVE`), and
    `make check-fast`.
- **Whole-scroll fibres streaming & `SPZPAIR1` multi-band Schwarz scaling fixes:**
  - Fixed whole-scroll `SPZPAIR1` VRAM planning and per-band I/O/RAM in
    `benchmarks/paris4/wsm_ridge_common.hpp` and
    `benchmarks/paris4/wsm_ridge_global_cuda.cu`: added streaming
    `load_pairs_bin_zrange`, `scan_pairs_bin_z_hist`, and
    `partition_pairs_bin_for_bands` (bounded 128 KiB flush chunks, at most 1
    open output FD at a time, RAII cleanup guard), replacing whole-scroll pair
    over-reservation with exact per-band Z-histogram planning (handling
    `--band-z`, `--num-bands`, and coupled monotonic binary search) and
    eliminating per-band full-file reloads; added self-test Control `[14]`.
  - Fixed whole-scroll bottlenecks in `engine/src/workflow/fibre_stream.cpp`:
    replaced $O(N^2)$ end-of-stream `std::find` over open fragments with
    deterministic $O(N)$ `std::unordered_set<const Fragment*>`, moved
    `publish()` outside the `join_guard` mutex, and raised bounded `jobs`
    (capped at 256 MiB) and `replies` (`16` in ridge mode, `4` in qual mode)
    channel capacities.
  - Verified with `paris4_wsm_ridge_global` (`-Wall -Wextra -Werror`),
    `paris4_wsm_ridge_global_cuda` (`14/14 SELF_TEST=PASS`),
    `SCHWARZ_PAIRS_E2E=PASS` (5,192 pairs -> 192 in-range partitioned across 4
    bands), `workflow_fibre_stream_test` PASS, independent diff review
    (`Fibres & Pairs Scaling Diff Reviewer`: `APPROVE`), and `make check-fast`.
- **CUDA `float4` odd-node alignment fix, thread-local Graph capture & direct sparse coarse ingest:**
  - Fixed `CUDA_ERROR_MISALIGNED_ADDRESS` on odd-node grids (`nodes % 4 != 0`,
    reproduced on `PHerc1447` `38x3931x4171` where `nodes % 4 == 2`) in
    `benchmarks/paris4/wsm_ridge_global_cuda.cu` by aligning `d_work` sub-slice
    stride to 128 B (`work_stride = (nodes + 31) & ~31`) and adding defensive
    `aligned16` runtime guards in `axpy_norm2_kernel` and `p_update_kernel`.
  - Switched `cudaStreamBeginCapture` from `cudaStreamCaptureModeGlobal` to
    `cudaStreamCaptureModeThreadLocal` for conflict-free multi-GPU Schwarz
    worker capture, and added an odd-node (`14x15x17`, `nodes % 4 == 2`)
    mixed-precision analytic solve regression test in Control `[14]`.
  - Replaced repeated 32-plane dense temporary fine slab allocations in
    `ingest_compact_manifest_downsampled`
    (`benchmarks/paris4/wsm_ridge_ingest.hpp`) with direct sparse `SPZOBS1` ->
    coarse chunked OpenMP accumulation (eliminating `3.4 TB` of single-thread
    page faults on `PHerc1447`).
  - Verified with `14/14 SELF_TEST=PASS` on GTX 1660 (`sm_75`) and RTX 5090
    (`sm_120`), independent diff review (`Alignment & Coarse-Ingest Diff
    Reviewer`: `APPROVE_WITH_MINOR_NOTES`), and `make check-fast`.
- **Streaming `--cleanup-bands` disk relief during whole-scroll Schwarz stitching:**
  - Updated `benchmarks/paris4/wsm_ridge_global_cuda.cu` so `--cleanup-bands`
    removes each band's transient Dirichlet pin files right after
    `solve_single_band_inproc`, removes `pins_dir` before stitching, and
    unmaps/removes each `band_npy[b]` in streaming as `stitch_schwarz_bands_npy`
    advances past `plan.bands[b].z1` (deleting tail bands only after `flush`,
    `close`, and atomic `rename`), keeping whole-scroll `PHerc1447` peak disk
    under `~1.65 TB` instead of `~2.75 TB`.
  - Verified with `14/14 SELF_TEST=PASS` (`sm_75`), remote `sm_120` build,
    independent diff review (`Streaming Band Cleanup Diff Reviewer`:
    `APPROVE_WITH_MINOR_NOTES`), and `make check-fast`.
- **Pass-1 physical coarse-to-band initialization & per-worker host scratch reuse:**
  - Fixed Pass-1 Schwarz initialization in
    `benchmarks/paris4/wsm_ridge_ingest.hpp`,
    `benchmarks/paris4/wsm_ridge_common.hpp`, and
    `benchmarks/paris4/wsm_ridge_global_cuda.cu` so `load_init_sol_into`
    trilinearly samples `coarse_npy` at each band's physical coordinates
    (`c_oz, c_oy, c_ox, c_sp -> cfg.oz, cfg.oy, cfg.ox, cfg.sp`) instead of
    index-stretching the entire scroll into a single band.
  - Added per-GPU-worker reusable `BandSolveScratch` (`ing` + `sol`), OpenMP
    parallelization of `save_npy_f32` and `ingest_compact_manifest_band_into`
    buffer initialization, worker-capped OpenMP thread count, skipped `wmin/wmax`
    scans under `quiet_logs`, per-band timing logs, and a physical-init +
    clamp/shrink regression check in Control `[14]`.
  - Verified with `14/14 SELF_TEST=PASS` (`sm_75`), remote `sm_120` build,
    independent diff review (`Phys-Init & Scratch Reuse Reviewer`:
    `APPROVE_WITH_MINOR_NOTES`, Medium + Low notes addressed and rechecked),
    and `make check-fast`.
- **R14/G14 streaming pair generator, WSM triple-shield filter & `--huber-pairs`:**
  - Added `benchmarks/paris4/fibres_to_r14_pairs.cpp` implementing streaming
    C++20 + OpenMP `SPZFIBR1 -> SPZPAIR1` pair generation with R14/G14 symmetric
    overlapping resampling (`250 µm` scale `1.0`, `500 µm` scale `0.5`, exact
    50/50 mass balance per `(family, lag)`), interpolated WSM support
    (`--min-obs-val`, `--min-chord-obs`), and Field A chord `path_cuts`
    (`0.25/0.45` turns, matching `winding_cut.hpp`).
  - Exposed `--huber-pairs` and `--max-lag` in
    `benchmarks/paris4/run_whole_scroll.sh` for robust Field B IRLS solves.
  - Verified with `FIBRES_R14_SELF_TEST=PASS` locally and on `cloud-run-4`,
    independent diff review (`R14 Pairs Filter Diff Reviewer`: `APPROVE` after
    resolving all 9 initial findings), and `make check-fast`.

Decision remains **NO-GO / BLOCKED** and `physical_registration = PENDING`.
