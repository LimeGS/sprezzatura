# Changelog

Notable changes to Sprezzatura. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions will follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html) once the first release is tagged.
No version has been released yet. The Python package reports `0.0.1.dev0`.

The imported components keep their own logs, for example the [Core changelog](components/core/CHANGELOG.md).

## [Unreleased]

- Prepare Sprezzatura for public MIT open-source release: extend the root [MIT License](LICENSE) across the entire repository (including `studio/`), add `CODE_OF_CONDUCT.md`, `CITATION.cff`, `SUPPORT.md`, GitHub issue forms, and Dependabot configuration, update `CONTRIBUTING.md`, `SECURITY.md`, and `README.md`, move CPU CI and GitHub Pages workflows to GitHub-hosted `ubuntu-latest` runners, record [ADR 13](https://limegs.github.io/sprezzatura/adr/0013-public-mit-release/), and sanitize internal host paths and identifiers.

- Move the guides to Fumadocs and React. Add [interactive examples](https://limegs.github.io/sprezzatura/pipeline/) for nine stages and a Three.js mesh viewer.

- Add a local [real CT replay](https://limegs.github.io/sprezzatura/notebooks/#replay-a-real-crop) with comparisons for all nine stages.

- Add diagrams for all nine pipeline stages. Preview and test the [notebooks](https://limegs.github.io/sprezzatura/notebooks/).

- Explain each reconstruction stage with one example from CT calibration to physical review.

- Add an Issue 9 dictionary and grammar review to the documentation checks.

- Correct the Python `logs` command. It now accepts the default options and the `json` and `heartbeats` flags.
- Separate independent requirements and link the benchmark records from the archive.

- Add operator manuals, nine reconstruction stages, a scientific handbook and developer examples.
  Generate CLI and Python references with the site. Check the synthetic workflow in four clients.

- Refine the final turn-slim grid by default and report principal stretch.
  Update fibre weighting and GPU convergence checks. Keep paired material
  fitting and recto edge fitting optional. Add offline full-turn UV fits,
  adaptive cuts and independent strip charts for the 1% maximum test.

- Add an optional hybrid raster that preserves paired samples and records connected CT additions.

- Add an experimental CT and H/V surface graph to the joint notebooks.
  Register its charts to the common raster after extraction.

- Add optional paired CT tracking to the joint notebooks. Check both
  surfaces against H/V fibre segments and report unresolved assignments.

- Recover supported CT samples in joint tracking with bounded transverse
  paths and H/V checks. Save the original rejection for each recovery.

- Add layer risk maps, bidirectional candidate matching and a
  confidence-weighted raster refinement to joint CT tracking.

- Optimize a common internal cut on the audited atlas in notebooks 00.1
  and 03.1. Compare support, bending, distortion and spacing against +X
  and reuse the same raster for either partition.

- Calibrate the continuous extraction guide from CT peaks and weight H/V
  alignment and shared turn boundaries locally. Preserve observation maps
  and rejected numerical results for review in joint mode.

- Extract consecutive turns together with H/V fibres in notebooks 00.1 and
  03.1. Audit turn crossings and distortion, then verify the placement of
  zero-offset CT pieces on the original raster.
- Expose project operations through Studio HTTP and MCP with revision
  bindings, product lists, attempt events and cooperative stop requests.
  Require explicit queue authorization for inference and online fetch.
- Support prepared AFV cuts from aligned predictions and winding manifests.
  Reject conflicting calibration and missing tile coverage.
- Add explicit solver profiles, relation iteration histories and Schwarz
  progress callbacks. Accept CSR constraint rows in native recipes.
- Decode supported Zarr v2 filters and padded edge chunks in Studio previews.
  Reject compact edges, truncated payloads and unsupported filters.
- Keep the prior verified publication available after a failed read-only
  verification when the original receipts and manifest still match.
- Reject embedded NULs in C++ workflow arguments before dispatch. Clarify
  the L2 units of coarse restriction and reduction in the C header.
- Reject native route comparisons and their rows as operation products
  during release qualification, including copies in restart history.
- Accept ctest JUnit reports, which omit the errors attribute, during
  verification without weakening test and failure counts.
- Verify the worker executable and SDK image libraries with a shell script.
  Check installed SDK import origins before running the CPU session.
- Limit fast CI to 15 minutes. Test the solver, CT and CPU inference on
  changes. Run full Release CTest, instrumented builds, static analysis
  and Studio and Lean suites nightly or on request.
- Remove historical Python Core restoration, reference packages, CLI
  comparison scripts and their checks. Qualification uses independent
  native oracles, SDK/Studio Python and Lean proof plus axiom audit only.
- Remove the remaining historical Python Core references from SDK checks,
  qualification branches and GPU automation. Active field SDK tests use
  independent NumPy/SciPy/Fraction references.

### Field construction

- Add `sprezzatura reconstruct` (and `sprezzatura.commands.reconstruct`) to run
  fibre tracing, WSM inference, field solving, spiral calibration, surface
  extraction, flattening, rendering, and audit from CLI flags without hand-written
  JSON recipes, using per-child checkpoint SHA-256 pinning for multi-model runs.
  See [native-reconstruct.md](https://limegs.github.io/sprezzatura/guides/field/native-reconstruct/).
- Accept explicitly pinned Qual V2 (`network_weights/`) checkpoints in
  `sprezzatura-nn` alongside `fibre_unet/` checkpoints. Reject archives that
  contain both tensor groups. WSM v1 and v2 remain retired. See
  [native-networks.md](https://limegs.github.io/sprezzatura/guides/field/native-networks/#qual-v2) and
  [native-fibres.md](https://limegs.github.io/sprezzatura/guides/field/native-fibres/).
- Support ScrollPrize WSM v3 in native winding inference and the winding
  notebooks. Use the [v3 pin](https://limegs.github.io/sprezzatura/guides/field/native-networks/#winding-surface-v3)
  and leave the input scale unset. The worker preserves zero padding.
- Reuse CT observations across small blocks and parallelize regular FP64 CPU grids.
- Add automatic preconditioner selection and geometric V-cycles to the native solver.
- Add optional CUDA Graphs for resident Jacobi and a field benchmark with CPU residual checks.

### Development

- Run the [native CPU oracles](tools/oracles/README.md) with `bash tools/oracles/run.sh`.
  Historical replay scripts were removed; keep archived evidence separate.
- Build the paired CPU and stage benchmarks with `make bench-build`.
  Freeze new locks with the native harness. Keep historical comparisons
  separate.
- Added eleven OpenCode commands, six scoped agents and templates for experiments, commit messages and session handoff.
- Updated native worker, SDK and installation guides. Added current Studio instructions, a decision index and checks for documentation drift and generated links.

### Studio and the native engine

- Resume interrupted uploads in the same browser tab. Studio limits each chunk to 8 MiB and verifies managed copies before consuming uploads.
- Preserve nested `cache` and `dev` directories in backups and show the actual scratch destination of restore rehearsals.
- Check available storage before staging native inputs, recover failed SQLite submissions, and reuse verified product checksums for range downloads.
- Page resource and native run listings and limit reservation cleanup to held reservations.
- Removed the bundled Python CLI and moved its C++ geometry, spline and CUDA sources into the engine with their notices.
- Connected Studio web and MCP to a private C++ queue with project revision checks, retry keys, checkpoint continuation, verification and product downloads.
- Added native mesh display, local installation and a worker image without a Docker socket.

### Native runtime profiles

- Fill direct SLIM rows in parallel on large charts, reuse compiled CUDA
  binaries in a loaded plugin and measure performance by phase.
- Assemble the cuDSS matrix by vertex, record the SLIM backend and verify
  both rendered sheets in the extended GPU check.
- Reject incomplete operation evidence and requested backend mismatches.
- Restore coarse CSR operators and solve with standard Python buffers.
- Read regular local Zarr v3 arrays and reject damaged chunk paths.
- Reject mismatched winding model weights and nonfinite embeddings.
- Recover paged scratch space on abrupt stops and preserve local UV spacing.
- Check SLIM transfer counts and distinguish operation observations from deliveries.
- Install the prepared solver, reconstruction CLI, model worker and optional GPU plugins separately.
  See the [package guide](https://limegs.github.io/sprezzatura/guides/operations/native-package/).
- Read Zarr v2 chunks with integer Delta, Shuffle and standalone LZ4.
  Preserve CT histogram precision when computing Otsu thresholds.
- Apply validated sweep retention before reserving restart space.
- Select a pinned cuDSS library for SLIM in a disk volume recipe.
  Direct GPU execution still needs qualification.

### Changed
- Consolidated POSIX file descriptor ownership (`wf::flow::UniqueFd`) into [unique_fd.hpp](engine/src/workflow/unique_fd.hpp) for [safe_io.hpp](engine/src/workflow/safe_io.hpp) and [stream_worker.hpp](engine/src/workflow/stream_worker.hpp) with lifecycle checks in [safe_io.cpp](engine/tests/safe_io.cpp); removed unreferenced `wf::flow::detail::validate_mesh_topology` ([mesh_detail.hpp](engine/src/workflow/mesh_detail.hpp), [mesh.cpp](engine/src/workflow/mesh.cpp)) and `_shift_events` ([sheet.py](https://github.com/LimeGS/sprezzatura/blob/9c377ce8c2f76e4fd915bd4b187b1cd35e3dc7b6/benchmarks/fibre_quality/sheet.py)); defined missing `next_run_dir` in [04_spiral_calibration_and_field_correction.ipynb](notebooks/02_field/04_spiral_calibration_and_field_correction.ipynb); removed unused imports in [01_fibres_ridge_and_qual.ipynb](notebooks/01_inference/01_fibres_ridge_and_qual.ipynb) and `notebooks/03_surfaces/01_mesh_and_slab_extraction.ipynb` (later consolidated); and added `symtable` global-name verification in the [historical tests](https://github.com/LimeGS/sprezzatura/blob/c5ec3d119280508e00774d982c7fabbbadad0b45/tests/unit/notebooks_test.py).
- Compare Winding CT scales at fixed BF16 and calibrate precision profiles
  separately. The [offline diagnostic](https://limegs.github.io/sprezzatura/guides/field/winding-input/)
  measures phase spacing and isolates UV failures. The default remains scaled.
- Accelerated native surface extraction, cell guards, OBJ I/O, LSCM/SLIM/ARAP/Tutte/MVC flattening, and cylindrical `spiral_grid` projection on the CPU with zero new dependencies across [CMakeLists.txt](engine/src/workflow/CMakeLists.txt), [surface_pool.hpp](engine/src/workflow/surface_pool.hpp), [surface_solver.hpp](engine/src/workflow/surface_solver.hpp), [surface_solver.cpp](engine/src/workflow/surface_solver.cpp), [slabs_detail.hpp](engine/src/workflow/slabs_detail.hpp), [mesh_detail.hpp](engine/src/workflow/mesh_detail.hpp), [turn.cpp](engine/src/workflow/turn.cpp), [mesh.cpp](engine/src/workflow/mesh.cpp), [slim_cpu.cpp](engine/src/workflow/slim_cpu.cpp), [disk.cpp](engine/src/workflow/disk.cpp), [pipeline.cpp](engine/src/workflow/pipeline.cpp), and [spiral.cpp](engine/src/workflow/spiral.cpp): added a self-contained Nested-Dissection + RCM supernodal direct sparse solver (`SymbolicCholesky`, `RealCholesky`, `HermitianCholesky`, `Block2x2Cholesky`) with `RLIMIT_AS <= 512 MiB` single-thread clamping, `TwoSum`/`std::fma` compensated refinement for `1e-12` LSCM convergence on ill-conditioned meshes, parallel 2-plane seam Freudenthal extraction preserving `0-ULP` equality between `extract_mesh` and `extract_slabs`, stride-fixed parallel `guard_surface_cells` and `derive`, chunked streaming `read_obj` (retaining `< 8192`-byte line enforcement) and `std::to_chars` `write_obj`, CSR disk graph solvers, in-process `CarriedMesh` reuse, and cached ray hits with `32x32` blocked transpose smoothing in `spiral_grid`.
- Verify paged Winding plans in both precision replays. Count packed buffers in
  the CUDA pool and preserve inference precision when retrying smaller batches.
- Tune native CUDA inference within the configured batch limit on automatic device selection. Process independent sheet levels concurrently and retain receipt order.
- Optimised the native BF16 kernels for Qual and Winding. The [paired benchmark](https://limegs.github.io/sprezzatura/guides/field/native-networks/#paired-bf16-benchmark) checks each output bit. The [precision study](https://limegs.github.io/sprezzatura/guides/field/native-precision/) adds optional layer profiles and geometry checks. Recalibrate Qual ridge thresholds with the updated tracer.
- Upgraded the ridge-graph fibre tracer (`engine/src/nn/`, [ridge.cpp](engine/src/workflow/ridge.cpp), [fibre_stream.cpp](engine/src/workflow/fibre_stream.cpp), `providers/pytorch/sprezzatura-ai`) and `benchmarks/fibre_quality` ([sheet.py](https://github.com/LimeGS/sprezzatura/blob/9c377ce8c2f76e4fd915bd4b187b1cd35e3dc7b6/benchmarks/fibre_quality/sheet.py), [reference.py](https://github.com/LimeGS/sprezzatura/blob/9c377ce8c2f76e4fd915bd4b187b1cd35e3dc7b6/benchmarks/fibre_quality/reference.py), [report.py](https://github.com/LimeGS/sprezzatura/blob/9c377ce8c2f76e4fd915bd4b187b1cd35e3dc7b6/benchmarks/fibre_quality/report.py)): added coarse 3D orientation-tensor weak-normal regularisation, Darboux curved-sheet bridge admission (`bridge_reach` 24 + `bridge_tail` 8 <= 32-sample block halo) and `trust` propagation into `pairs.bin`, canonical clamped Cubic Hermite bridge interpolation, anisotropic non-destructive dedup, 3D lexicographical position tie-breaking (`SDK-079`), `FlatGrid` spatial hashes, single-pass cross-sectional slab consensus cutting with parallel-transported 5-tap Gaussian smoothed normals and zero-drop segment splitting, plus jump-ramp drift masking, bidirectional consensus window symmetry, AABB duplicate-tree pruning, single-pass `matched_prefix`, `consensus_floor_on_reference` and safe empty/zero-coverage ranking.
- Completed Wave-2 mission-critical C++20 hardening across [CMakeLists.txt](CMakeLists.txt), [engine/cmake/upstream.cmake](engine/cmake/upstream.cmake), [engine/src/workflow/CMakeLists.txt](engine/src/workflow/CMakeLists.txt), [engine/src/nn/CMakeLists.txt](engine/src/nn/CMakeLists.txt), and CI workflows ([.github/workflows/ci-fast.yml](.github/workflows/ci-fast.yml), [.github/workflows/migration.yml](.github/workflows/migration.yml)): added `WF_TSAN` (`ThreadSanitizer`), `WF_COVERAGE` (`gcov`), `WF_FUZZ`, `WF_LIBFUZZER`, and `WF_STRICT_CONVERSIONS=ON`; eliminated global `std::cout.rdbuf()` capture and `SPREZZATURA_SDK` signal leakage in `apps/native/`; enforced descriptor-confined `openat`/`O_NOFOLLOW`/`O_NONBLOCK`/`fstat` checks via [engine/src/workflow/safe_io.hpp](engine/src/workflow/safe_io.hpp) across MCP/worker/queue; partitioned `wf_workflow` into 5 `OBJECT` sub-libraries preserving `libwf_workflow.a`/`Sprezzatura::workflow` ABI compatibility; resolved `-Wconversion -Wsign-conversion -Werror` with zero numerical changes; added `(void)`/rule-of-five/`clang-tidy` cleanups across `50` hardened TUs under [.clang-tidy](.clang-tidy); and hardened neural checkpoint/ZIP/CUDA/FP8 paths under `engine/src/nn/`.
- Show reconstruction outputs and measured comparisons in the [README](README.md). Move installation and the CPU demo to the [quick start](https://limegs.github.io/sprezzatura/tutorials/quick-start/).
- A resident FP64 CUDA field solve uses cell rows by default. `WF_CUDA_CELL_ROWS=0` selects CSR rows.
- The CUDA model worker runs layers with one tap as cuBLAS matrix products, joins the residual sum with the normalisation in one pass, and its element kernels divide indices in 32 bits when they fit. No production GPU has timed this change.
- Hardened the C++20 engine, C ABI boundaries, signal handling, and PR CI checks: guarded `sz_run_v1` and `sz_identity_v1` against uncaught exceptions and undersized digest buffers; made the crash signal handler async-signal-safe with previous handler restoration on `events::close()` and a `SPREZZATURA_SDK` opt-out restoring `C-SDK-022`; added `WF_WERROR`, `WF_HARDEN` (`-Wformat=2`, `-fstack-protector-strong`, `-D_GLIBCXX_ASSERTIONS`, Linux `_FORTIFY_SOURCE=3`, full RELRO `BIND_NOW`), and IEEE-754/little-endian `static_assert` checks; enabled `-DWF_WERROR=ON` and an ASan/UBSan gate in `ci-fast.yml`; completed RAII (`UniqueFd` with `SOCK_CLOEXEC`) and Rule of Five definitions on system handles; added `WF_NODISCARD`/`SZ_NODISCARD` across public C/C++ headers with unified `wf::detail::abi_guard`/`abi_call` translation; and enforced strict regular-file path validation for runtime `dlopen()` overrides alongside a LAPACK LP64/ILP64 ABI probe.

### Added
- Opt-in zero-sheet-contamination controls for the native field and surface stages (`feat/zero-sheet-contamination`): confidence-weighted fusion of fibre pairs and winding surfaces with Huber sweeps; path-integral fibre winding cuts (`fibres.path_cuts`); robust tile sign synchronization with a radial gauge (`winding_robust_sync`); quadratic-hinge sweep monotonicity (`solver.min_normal_rate`); an adjustable unobserved-node weight (`unobserved_weight`); a held-out sheet-dislocation audit (`dislocation_span_sheets`); cell jump and target-normal cosine guards (`guard_surface_cells`, `surface.jump_guard_turns`, `surface.min_target_cosine`, `surface.target`) across resident extraction, `SlabGuardOptions` Z-slab streaming, cut recovery, and `stitch`; resident and Z-slab render clearance (`surface.max_sheet_fraction`, `clear_render_offsets`, including stitched `sheets` outputs); and opt-in bridge-neck excision and component pruning (`max_stretch`, `min_chart_faces`, `lscm_face_stretch`). Defaults keep earlier outputs and receipts. See [native-sweeps.md](https://limegs.github.io/sprezzatura/guides/field/native-sweeps/), [native-mesh.md](https://limegs.github.io/sprezzatura/guides/surfaces/native-mesh/), [native-slabs.md](https://limegs.github.io/sprezzatura/guides/surfaces/native-slabs/), [native-sheets.md](https://limegs.github.io/sprezzatura/guides/surfaces/native-sheets/), [native-surface-charts.md](https://limegs.github.io/sprezzatura/guides/surfaces/native-surface-charts/), and [native-render.md](https://limegs.github.io/sprezzatura/ref/native-render/).
- Parser fuzzing harnesses (`fuzz_json`, `fuzz_wfrows`, `fuzz_arrays`, `fuzz_tifxyz`, `fuzz_spzpair`, `fuzz_pth`, `fuzz_npz_nn`) under `engine/fuzz/`, parallel static-analysis gate [tools/ci/run_clang_tidy.sh](tools/ci/run_clang_tidy.sh), `gcov` coverage aggregator [tools/ci/run_coverage.sh](tools/ci/run_coverage.sh) + `make coverage-native`, descriptor-confinement test [engine/tests/safe_io.cpp](engine/tests/safe_io.cpp), and MISRA C++ deviation profile [docs/ref/coding-standards.md](https://limegs.github.io/sprezzatura/ref/coding-standards/).
- Google Colab GPU notebook collection in [notebooks/README.md](notebooks/README.md) with ASD-STE100 Issue 9 documentation covering whole-scroll pipelines (`notebooks/00_end_to_end/`) and individual stage workflows (`notebooks/01_inference/`, `notebooks/02_field/`, `notebooks/03_surfaces/`, `notebooks/04_flattening_and_export/`), Drive persistence, cached C++20/CUDA builds, and `SYNTHETIC_SMOKE` toggles, verified by `tests/unit/notebooks_test.sh`.
- In-process workflow SDK: `libsprezzatura` runs every `sprezzatura` command through the C ABI
  `sz_*_v1` and exports the host C ABI `wf_*_v1`. The `cpp-sdk` install ships the CMake package
  `Sprezzatura`. Python gains `sprezzatura.workflow`, the generated `sprezzatura.commands`,
  `relations.robust_weights`, `field.cuda_identity` and cell solves. See
  [docs/ref/workflow-sdk.md](https://limegs.github.io/sprezzatura/ref/workflow-sdk/).
- Documentation map in [docs/README.md](https://limegs.github.io/sprezzatura/), sorted into tutorials, how-to guides,
  reference and explanation.
- Doxygen comments on every public engine header: the C SDK (`engine/include/wf/*.h`)
  and the C++ API (`*.hpp`). Adds a [Doxyfile](docs/Doxyfile), the [API reference page](https://limegs.github.io/sprezzatura/api/)
  and `make docs-check`, which fails on an undocumented public symbol.
  The fast CI checks run it on the configured CI runner.
- Public documentation site at <https://limegs.github.io/sprezzatura/>: MkDocs Material
  over `docs/` plus the API reference, built by `make docs-site` and deployed from main by
  the Pages workflow.
- Root [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [MIT LICENSE](LICENSE) and this changelog.
- CUDA field cell rows for fibre constraints (#39).
- Streamed field constraints, geometry and fibre sampling fixes, and scientific product checks (#41).
- Ported scientific input, geometry and exchange APIs with public migration coverage (#37, #38).

### Changed
- `sprezzatura fibres` and `sprezzatura winding` start the [native model worker](https://limegs.github.io/sprezzatura/guides/field/native-networks/) `sprezzatura-nn` when `--provider` is absent. `SPREZZATURA_PROVIDER` names another worker. The PyTorch worker stays available through `--provider`.
- Reorganize docs (`docs/{tutorials,guides,ref,explanation,adr}`), move generated/audit records to `records/`, group tooling into `tools/<domain>/`, split tests into `tests/{unit,integration,scripts,data,fixtures}`, and move C++ tests and modular CMake definitions under `engine/` and `apps/native/` ([ADR 0010](https://limegs.github.io/sprezzatura/adr/0010-repository-layout/)).
- The resident array limit follows usable memory (#44).
- Hard anchors are paged during spill session publication and replay (#47).
- Native scientific parity, paged verification and recovery evidence (#43).

### Fixed
- Preserve host signal handlers while SDK workers log direct assignments and queued jobs.
- Pass C++ flags to the host compiler when NVCC builds the model worker. Keep strict warnings and hardening.
- Use the configured CA file or directory for Studio worker HTTPS requests. Keep certificate and hostname checks active and ignore proxy settings from the environment.
- Validate winding inputs, provider profiles, window archives and signed publications before reuse or field assembly.
- Connect reduced winding grids and physical fibre pair pages to disk sweeps. Verify the actual converged sweep from its receipt.
- Keep WFROWS1 terminal signals and output out of the SDK host process. Return errors and cancellation status to the caller.
- Restore the installed Studio contract and keep the 59 original operations separate from the new scroll surface operation.
- Restore the standalone source build and package the complete [C++ SDK](https://limegs.github.io/sprezzatura/guides/operations/native-package/) with separate CLI and SDK archives.
- Keep paged AFV import within a limited address space, including long segments.
- The mesh database binding is validated before backup and after restore (#46).
- Artifact identities are compared across PostgreSQL and API recovery (#45).

Earlier work is recorded in the [migration status](https://limegs.github.io/sprezzatura/migration/STATUS/) and the Git history.
