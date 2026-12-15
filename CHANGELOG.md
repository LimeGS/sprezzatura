# Changelog

Notable changes to Sprezzatura. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions will follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html) once the first release is tagged.
No version has been released yet. The Python package reports `0.0.1.dev0`.

The imported components keep their own logs, for example the [Core changelog](components/core/CHANGELOG.md).

## [Unreleased]

### Changed
- Completed Wave-2 mission-critical C++20 hardening across [CMakeLists.txt](CMakeLists.txt), [engine/cmake/upstream.cmake](engine/cmake/upstream.cmake), [engine/src/workflow/CMakeLists.txt](engine/src/workflow/CMakeLists.txt), [engine/src/nn/CMakeLists.txt](engine/src/nn/CMakeLists.txt), and CI workflows ([.github/workflows/ci-fast.yml](.github/workflows/ci-fast.yml), [.github/workflows/migration.yml](.github/workflows/migration.yml)): added `WF_TSAN` (`ThreadSanitizer`), `WF_COVERAGE` (`gcov`), `WF_FUZZ`, `WF_LIBFUZZER`, and `WF_STRICT_CONVERSIONS=ON`; eliminated global `std::cout.rdbuf()` capture and `SPREZZATURA_SDK` signal leakage in `apps/native/`; enforced descriptor-confined `openat`/`O_NOFOLLOW`/`O_NONBLOCK`/`fstat` checks via [engine/src/workflow/safe_io.hpp](engine/src/workflow/safe_io.hpp) across MCP/worker/queue; partitioned `wf_workflow` into 5 `OBJECT` sub-libraries preserving `libwf_workflow.a`/`Sprezzatura::workflow` ABI compatibility; resolved `-Wconversion -Wsign-conversion -Werror` with zero numerical changes; cleared all `50/50` hardened TUs under [.clang-tidy](.clang-tidy); and hardened neural checkpoint/ZIP/CUDA/FP8 paths under `engine/src/nn/`.
- Hardened the C++20 engine, C ABI boundaries, signal handling, and PR CI checks: guarded `sz_run_v1` and `sz_identity_v1` against uncaught exceptions and undersized digest buffers; made the crash signal handler async-signal-safe with previous handler restoration on `events::close()` and a `SPREZZATURA_SDK` opt-out restoring `C-SDK-022`; added `WF_WERROR`, `WF_HARDEN` (`-Wformat=2`, `-fstack-protector-strong`, `-D_GLIBCXX_ASSERTIONS`, Linux `_FORTIFY_SOURCE=3`, full RELRO `BIND_NOW`), and IEEE-754/little-endian `static_assert` checks; enabled `-DWF_WERROR=ON` and an ASan/UBSan gate in `ci-fast.yml`; completed RAII (`UniqueFd` with `SOCK_CLOEXEC`) and Rule of Five definitions on system handles; added `WF_NODISCARD`/`SZ_NODISCARD` across public C/C++ headers with unified `wf::detail::abi_guard`/`abi_call` translation; and enforced strict regular-file path validation for runtime `dlopen()` overrides alongside a LAPACK LP64/ILP64 ABI probe.

### Added
- Parser fuzzing harnesses (`fuzz_json`, `fuzz_wfrows`, `fuzz_arrays`, `fuzz_tifxyz`, `fuzz_spzpair`, `fuzz_pth`, `fuzz_npz_nn`) under `engine/fuzz/`, parallel static-analysis gate [tools/ci/run_clang_tidy.py](tools/ci/run_clang_tidy.py), `gcov` coverage aggregator [tools/ci/run_coverage.py](tools/ci/run_coverage.py) + `make coverage-native`, descriptor-confinement test [engine/tests/safe_io.cpp](engine/tests/safe_io.cpp), and MISRA C++ deviation profile [docs/ref/coding-standards.md](docs/ref/coding-standards.md).
- Google Colab GPU notebook collection in [notebooks/README.md](notebooks/README.md) with ASD-STE100 Issue 9 documentation covering whole-scroll pipelines (`notebooks/00_end_to_end/`) and individual stage workflows (`notebooks/01_inference/`, `notebooks/02_field/`, `notebooks/03_surfaces/`, `notebooks/04_flattening_and_export/`), Drive persistence, cached C++20/CUDA builds, and `SYNTHETIC_SMOKE` toggles, verified by `tests/unit/notebooks_test.py`.
- In-process workflow SDK: `libsprezzatura` runs every `sprezzatura` command through the C ABI
  `sz_*_v1` and exports the host C ABI `wf_*_v1`. The `cpp-sdk` install ships the CMake package
  `Sprezzatura`. Python gains `sprezzatura.workflow`, the generated `sprezzatura.commands`,
  `relations.robust_weights`, `field.cuda_identity` and cell solves. See
  [docs/ref/workflow-sdk.md](docs/ref/workflow-sdk.md).
- Documentation map in [docs/README.md](docs/README.md), sorted into tutorials, how-to guides,
  reference and explanation.
- Doxygen comments on every public engine header: the C SDK (`engine/include/wf/*.h`)
  and the C++ API (`*.hpp`). Adds a [Doxyfile](docs/Doxyfile), the [API reference page](docs/api.md)
  and `make docs-check`, which fails on an undocumented public symbol.
  The fast CI checks run it on the gpu-1 runner.
- Public documentation site at <https://limegs.github.io/sprezzatura/>: MkDocs Material
  over `docs/` plus the API reference, built by `make docs-site` and deployed from main by
  the Pages workflow on gpu-1.
- Root [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [MIT LICENSE](LICENSE) and this changelog.
- CUDA field cell rows for fibre constraints (#39).
- Streamed field constraints, geometry and fibre sampling fixes, and scientific product checks (#41).
- Ported scientific input, geometry and exchange APIs with public migration coverage (#37, #38).

### Changed
- Reorganize docs (`docs/{tutorials,guides,ref,explanation,adr}`), move generated/audit records to `records/`, group tooling into `tools/<domain>/`, split tests into `tests/{unit,integration,scripts,data,fixtures}`, and move C++ tests and modular CMake definitions under `engine/` and `apps/native/` ([ADR 0010](docs/adr/0010-repository-layout.md)).
- The resident array limit follows usable memory (#44).
- Hard anchors are paged during spill session publication and replay (#47).
- Native scientific parity, paged verification and recovery evidence (#43).

### Fixed
- Keep paged AFV import within a limited address space, including long segments.
- The mesh database binding is validated before backup and after restore (#46).
- Artifact identities are compared across PostgreSQL and API recovery (#45).

Earlier work is recorded in the [migration status](docs/migration/STATUS.md) and the Git history.
