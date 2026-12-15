# Iterative C++ cuDSS comparison

The hardware experiment runs a complete FP64 symmetric Dirichlet SLIM loop
on the current CUDA device. It compares the experimental C++ loop with the
installed resident CuPy solver.
The production backend, dependencies and export recipes remain unchanged.

## Run the checks

Use the [GPU campaign environment](gpu-runner.md) at the reviewed revision.
Run from a clean checkout with matching installed wheels.
Set `SCIENCE_PYTHON` to the absolute interpreter path.
Keep the CUDA 12.8 and 12.9 profiles separate.
Select an executable temporary directory. Unset `WINDING_SLIM_BACKEND`
before checking the default backend. For a CPU rehearsal, run only the first command.

```bash
"$SCIENCE_PYTHON" -I tests/integration/cudss_direct.py
"$SCIENCE_PYTHON" -I tools/ci/check_cudss_direct.py
```

The first command also runs in the CPU science environment. It compiles
the [host test](../../tests/integration/cudss_host.cpp) with a C++20 compiler. The test
runs the real C++ topology and iteration code, evaluates the same scalar
kernel formulas on the CPU and injects a SciPy sparse solve. It exercises
all seven meshes, the dense oracle, ABI rejection and altered receipts.
The test executable contains no CUDA solver. Its timings and memory use
have no bearing on GPU performance.

The second command is the `cuda-cudss-direct` job in `make test-cuda`.
It builds a disposable shared library against the installed CUDA 12 and
cuDSS 1.0.0.35 wheel headers. NVRTC compiles the verified resident kernels
and the additional deterministic reduction for the visible device.
The command fails on missing native support.

## Cases and acceptance

| Fixture | Triangles | Required behavior |
|---|---:|---|
| Asymmetric chart | 2 | One full first step and a dense system check |
| Same chart | 2 | Convergence within 200 iterations at relative tolerance `1e-6` |
| Distorted seed | 2 | Five steps including a bound that prevents inversion |
| Skewed seed | 2 | Five steps including backtracking |
| Cylinder | 544 | Convergence within 200 iterations at relative tolerance `1e-6` |
| Curved strip with a hole | 762 | Twelve steps with early stopping disabled |
| Rolled, corrugated sheet | 18,432 | Twelve steps with early stopping disabled |

The [comparison driver](../../tools/ci/check_cudss_direct.py) requires identical
iteration counts, stopping decisions, sparse sizes and backtrack counts.
Each entry in the energy history must agree within relative error `1e-8`.
Both outputs must retain all vertices at FP64, keep every face oriented,
reduce the initial objective and agree with a separate decoded objective
within relative error `1e-10`. The maximum Euclidean UV error must stay
within `1e-8` times the larger of one and the reference chart's longest
axis span. A second direct run must reproduce all UV and energy bytes.

The one-step case also checks all 32 upper-triangle entries against
an independent dense SVD assembly. Matrix and RHS use relative and absolute
tolerances of `1e-11`. The original-system residual norm divided by
`||A||_F ||x||_2 + ||b||_2` must be at most `1e-10`. The translated UV
coordinates must agree with CuPy within absolute error `1e-8` per component.
The trial must equal the unclipped solution within `1e-12`.

Require exit code zero, JSON `status` equal to `PASS`, all cases and the
reviewed candidate revision. Keep the report with the runtime identity,
library hash and input hashes. A generated sheet with the same triangle
count as a scroll crop cannot establish real-scroll parity.

## Pinned real mesh

To append a private native OBJ replay, supply a trusted seed digest and an
approved absolute UV bound in micrometres. Set `SEED` to the OBJ path,
`SEED_SHA` to its trusted SHA-256 and `ATOL_UM` to that finite, nonnegative bound.
Use an OBJ with one texture
coordinate per vertex and the native face ordering. The check restores a
common origin by subtracting the seed's coordinate minima before both runs.
It uses 200 iterations and tolerance `1e-6`.

```bash
"$SCIENCE_PYTHON" -I tools/ci/check_cudss_direct.py \
  --seed "$SEED" --seed-sha256 "$SEED_SHA" --atol-um "$ATOL_UM"
```

This compares C++ and CuPy on the same mesh. The independent
[historical crop comparison](slim.md#replay-frozen-scroll-crops-without-the-historical-executable)
still needs the archived FP64 UV reference and its verified digest.

## What the counters measure

The [private C interface](../../engine/backends/cuda/slim/slim.h) takes
XYZ, indexed triangle and seed spans with bounded caller-owned outputs.
C++ builds gradients, incidence maps and the upper CSR graph once. It
runs one [cuDSS symbolic analysis](../../engine/backends/cuda/slim/factor.cpp)
per chart and one numerical factorization and solve per iteration.
The [device implementation](../../engine/backends/cuda/slim/step.cpp) keeps
these arrays and both UV buffers resident. Each iteration downloads a
scalar flip bound and a scalar energy per trial. Up to twelve trials can
halve the step. Failed searches preserve the last accepted chart. The
one-step oracle also downloads the diagnostic arrays.

The driver independently checks uploaded bytes, downloaded bytes and the
sum of explicit device buffers. These exclude the CUDA context, module
and cuDSS workspace. Both backends report sampled changes in device-wide
free memory. C++ samples after setup, analysis and solves. CuPy samples
at its progress callbacks and on return. Other processes, allocator caches
and allocations between samples affect these numbers. Use a dedicated
profiler to establish peak memory.

The C++ timers use synchronized wall time, including NVRTC compilation
in setup. CuPy reports its own setup and iteration wall times plus GPU
events for loop phases. Both include initial assembly in setup. Preserve
the separate timings and repeat measurement. The fixed order, different
sampling and compilation costs preclude a speedup claim from this check.
