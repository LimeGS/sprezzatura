# Sprezzatura C++20 Engineering & Safety Standards

Sprezzatura implements deterministic, auditable 3D volumetric PDE solvers, surface extraction pipelines, and neural inference kernels. All audited production C++ under `engine/` and `apps/native/` follows a unified profile combining **C++ Core Guidelines**, **SEI CERT C++**, an explicit **MISRA C++** mission-critical deviation profile, and **ISO/IEC 25010** software quality controls.

## 1. Compiler & Static-Analysis Baseline

Every hardened target links or applies `wf_flags()` (`engine/cmake/upstream.cmake`) and `wf_strict_conversions()` (`CMakeLists.txt`):

| Gate | Mechanism | Scope |
| --- | --- | --- |
| Strict language warnings | `-std=c++20 -Wall -Wextra -Wpedantic -Wformat=2 -Werror` | All C++ targets |
| Narrowing & sign checks | `-Wconversion -Wsign-conversion` (`WF_STRICT_CONVERSIONS=ON`) | `wf_cpu`, `wf_ct`, `wf_solver`, `wf_wf_io`, `wf_nn`, `apps/native/`, `engine/fuzz/` |
| Static analysis | `.clang-tidy` + `tools/ci/run_clang_tidy.sh` (`bugprone-*`, `cert-*`, lifetime Core Guidelines) | Default `--scope hardened` (`apps/native/`, `solvers/`, `storage/`, `sampling/`, `nn/`, `wf_wf_io`), optional `--scope all`, `--warnings-as-errors='*'` |
| Memory & UB runtime | `-DWF_SANITIZE=ON` (ASan + UBSan) | Unit tests + parser fuzzers |
| Data-race & deadlock runtime | `-DWF_TSAN=ON` (ThreadSanitizer) | Concurrent solver, queue, worker, SDK, and NN tests |
| Parser robustness | `-DWF_FUZZ=ON` (7 deterministic + libFuzzer harnesses under `engine/fuzz/CMakeLists.txt`) | JSON, `WFROWS1`, NPY/NPZ/Zarr, TIFXYZ, `SPZPAIR1`, `.pth`, NN NPZ |
| Descriptor-confined I/O | `engine/src/workflow/safe_io.hpp` (`O_NOFOLLOW`, `openat`, `fstat`, bounded reads) | `apps/native/` MCP/worker/queue and neural checkpoint writers |
| Line coverage tracking | `-DWF_COVERAGE=ON` + `tools/ci/run_coverage.sh` (`make coverage-native`) | `engine/` and `apps/native/` |

## 2. MISRA C++ Formal Deviation Profile

Because Sprezzatura targets host Linux/macOS CPUs and GPUs rather than bare-metal microcontrollers without virtual memory, a bounded, auditable MISRA C++ subset is enforced with six documented project-wide deviations:

| ID | MISRA Principle | Approved Project Deviation & Compensating Control |
| --- | --- | --- |
| `DEV-MISRA-001` | Exception handling restrictions | Internal C++ layers validate invariants via `std::invalid_argument`, `std::runtime_error`, and `std::overflow_error`. Every `extern "C"` ABI entrypoint in `engine/src/solvers/` and `apps/native/` MUST catch all exceptions and report errors through C status codes / `sz_last_error()`. |
| `DEV-MISRA-002` | Dynamic heap allocation | Dynamically sized structures (`std::vector`, `std::unique_ptr`, `PagedVector`) are permitted at graph, grid, and tensor initialization. Inner numerical kernels, OpenMP hot loops, and signal handlers MUST NOT allocate or throw; signal handlers are async-signal-safe and omitted in `SPREZZATURA_SDK`. |
| `DEV-MISRA-003` | `<iostream>` & standard containers | Host CLI entrypoints in `apps/native/` accept explicit `std::ostream&` sinks. Embedded SDK builds (`SPREZZATURA_SDK`) MUST NOT alter process-global `std::cout` / `std::cerr` buffers (`Capture` removed) or install signal handlers. |
| `DEV-MISRA-004` | Low-level casts & binary serialization | `reinterpret_cast` / `std::bit_cast` are restricted to validated little-endian record decoders/encoders (`WFROWS1`, `WFSEED1`, `.npy`/`.npz`, `SPZPAIR1`, `.pth`, NN NPZ) guarded by `static_assert` IEEE-754 checks, bounds checks, and `O_NOFOLLOW` descriptor checks. |
| `DEV-MISRA-005` | Indirect calls / function pointers | Callback pointers crossing C ABI boundaries (`wf_plan_callback_v1`, `PatchKeySink`) must be checked non-null at boundary entry and wrapped against throwing across `extern "C"`. |
| `DEV-MISRA-006` | Floating-point precision & optimization | `-ffast-math`, `-Ofast`, and unsafe contraction flags are strictly prohibited. Energy/certificate reductions in `engine/src/solvers/` preserve exact deterministic ordering and outward interval rounding; `-Wconversion` cleanups MUST NOT alter floating-point values or evaluation order. |

## 3. Modular Engine Partitioning

The static `wf_workflow` archive (`engine/src/workflow/CMakeLists.txt`) preserves public ABI compatibility for `Sprezzatura::workflow` and `libsprezzatura.so` while internally isolating five cohesive `OBJECT` subsystems with explicit `POSITION_INDEPENDENT_CODE`:

1. `wf_wf_solvers` — Linear/nonlinear CPU solver scheduling and workflow dispatch
2. `wf_wf_io` — Strict-conversion-checked array, JSON, observation, retained curve, and patch-key codecs
3. `wf_wf_field` — Multi-tile field setup, coarse transfer, and verification orchestration
4. `wf_wf_surfaces` — Surface tracing, extraction, flattening, and TIFXYZ export
5. `wf_wf_orchestration` — Recipe graphs, workers, queues, and run manifests

## 4. External Infrastructure Checklist (Outside Repo)

Two repository operations reside in GitHub / runner administration rather than source files:

1. **Branch protection on `main`**: Require pull request reviews before merging, dismiss stale reviews on new pushes, require the `fast` check (Release build with strict conversions, seeded fuzz tests, `check-fast` and the oracle for native changes), and forbid force pushes. Review ASan+UBSan, TSan and `clang-tidy` results in the long Linux workflow before release.
2. **Runner capacity & scheduled suites**: Maintain a second CPU CI runner for redundancy and schedule non-CPU-VM suites (`-DWF_CUDA=ON`, `macOS arm64`, `WF_LIBFUZZER=ON` corpus campaigns, and `make docs-check` Doxygen verification).
