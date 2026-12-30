# Review C++20 changes

Use this project profile to examine the engine and native commands.
The controls draw on the C++ Core Guidelines and safety guidance.
They do not establish conformance with MISRA C++, SEI CERT C++ or ISO/IEC 25010.

## 1. Compiler & Static-Analysis Baseline

Compare each target with `wf_flags()` and `wf_strict_conversions()`.
The two functions are in [upstream.cmake](../../engine/cmake/upstream.cmake).
Examine the effective compile command before attributing a control to a build.

| Gate | Mechanism | Scope |
| --- | --- | --- |
| Strict language warnings | `-std=c++20 -Wall -Wextra -Wpedantic -Wformat=2 -Werror` | Targets that apply the warning profile |
| Narrowing & sign checks | `-Wconversion -Wsign-conversion` (`WF_STRICT_CONVERSIONS=ON`) | `wf_cpu`, `wf_ct`, `wf_solver`, `wf_wf_io`, `wf_nn`, `apps/native/`, `engine/fuzz/` |
| Static analysis | `.clang-tidy` + `tools/ci/run_clang_tidy.sh` (`bugprone-*`, `cert-*`, lifetime Core Guidelines) | Default `--scope hardened` (`apps/native/`, `solvers/`, `storage/`, `sampling/`, `nn/`, `wf_wf_io`), optional `--scope all`, `--warnings-as-errors='*'` |
| Memory & UB runtime | `-DWF_SANITIZE=ON` (ASan + UBSan) | Unit tests + parser fuzzers |
| Data-race & deadlock runtime | `-DWF_TSAN=ON` (ThreadSanitizer) | Concurrent solver, queue, worker, SDK, and NN tests |
| Parser robustness | `-DWF_FUZZ=ON` (7 deterministic + libFuzzer harnesses under `engine/fuzz/CMakeLists.txt`) | JSON, `WFROWS1`, NPY/NPZ/Zarr, TIFXYZ, `SPZPAIR1`, `.pth`, NN NPZ |
| Descriptor-confined I/O | `engine/src/workflow/safe_io.hpp` (`O_NOFOLLOW`, `openat`, `fstat`, bounded reads) | `apps/native/` MCP/worker/queue and neural checkpoint writers |
| Line coverage tracking | `-DWF_COVERAGE=ON` + `tools/ci/run_coverage.sh` (`make coverage-native`) | `engine/` and `apps/native/` |

## 2. MISRA C++ Formal Deviation Profile

The identifiers below refer to local review decisions. They do not identify external certification results.

| ID | Review area | Check |
| --- | --- | --- |
| `DEV-MISRA-001` | Exceptions | Keep exceptions inside C++. For `sz_run_v1`, examine the status and the result and error output slots. Use `wf_last_error_v1` for supported numerical calls. |
| `DEV-MISRA-002` | Allocation | Allocate dynamic storage during setup. Check numerical loops and signal handlers for allocation and exceptions. Use only signal-safe operations in handlers. |
| `DEV-MISRA-003` | Streams | Pass explicit output streams to command handlers. Make sure that the SDK keeps global stream buffers and host signal handlers. |
| `DEV-MISRA-004` | Binary input | Check byte order, scalar representation, bounds and descriptor handling before a low-level cast. Examine each binary reader independently. |
| `DEV-MISRA-005` | Callbacks | Validate the C callback `wf_plan_callback_v1` as specified by its [interface](../../engine/include/wf/plan.h). Keep exceptions inside C++. [PatchKeySink](../../engine/include/wf/patch_keys.hpp) is a C++ callable. |
| `DEV-MISRA-006` | Floating point | Reject `-ffast-math`, `-Ofast` and unsafe contraction. Keep the evaluation order and outward rounding of certified reductions. Check numerical results after conversion changes. |

## 3. Modular Engine Partitioning

The [workflow build](../../engine/src/workflow/CMakeLists.txt) combines five object libraries into `wf_workflow`.
The [native application build](../../apps/native/CMakeLists.txt) supplies the worker and queue.

1. `wf_wf_solvers` — Linear/nonlinear CPU solver scheduling and workflow dispatch
2. `wf_wf_io` — Strict-conversion-checked array, JSON, observation, retained curve, and patch-key codecs
3. `wf_wf_field` — Multi-tile field setup, coarse transfer, and verification orchestration
4. `wf_wf_surfaces` — Surface tracing, extraction, flattening, and TIFXYZ export
5. `wf_wf_orchestration` — Recipe graphs, pipelines, sheet batches, reconstruction and benchmarks

## 4. External Infrastructure Checklist (Outside Repo)

1. Examine branch protection for `main` in the repository settings.
2. Check review requirements, stale approvals, required jobs and force-push restrictions.
3. Examine the [fast checks](../../.github/workflows/ci-fast.yml) and [scheduled checks](../../.github/workflows/migration.yml).
4. Record actual sanitizer, coverage, static analysis and hardware results independently.
5. Confirm runner capacity before scheduling concurrent campaigns. A workflow definition does not establish a successful run.
