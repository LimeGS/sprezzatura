# Iterative C++ cuDSS comparison

## Native checks for the direct ABI

From the repository root on Linux, run the following command with C++20,
LP64 `liblapack.so.3`, nlohmann/json and OpenSSL development files installed.

```bash
bash tools/ci/build_slim_checks.sh build/slim
```

The [CPU test](../../tests/unit/slim_cuda_check_test.cpp) uses the scalar
kernels, the native iteration loop and a LAPACK band solve on the seven
cases below. A separate dense SVD checks the first system and all nine
steps of the convergent two-triangle case. For that case every relative
energy error must be below `1e-10` and every Euclidean UV error below
`1e-9`. Each accepted step rejects up to eleven trials. Each other step
rejects twelve. Both diagnostic solves must take one full step. The dense
check compares each face energy and the total with the decoded UVs at a
relative tolerance of `1e-10`. The test checks
the pinned observations, malformed seeds, inverted faces, stop decisions,
trace mutations and timing calculations. CUDA remains `NOT_RUN`.

For a reviewed hardware campaign, start with a clean checkout. Reserve the
GPU and use the locked CUDA environment. Set `PLUGIN` to the absolute path
of the direct plugin built from this revision and `SHA` to its trusted digest.
Keep the build receipt: the kernel hashes identify the checkout and the
plugin digest identifies the binary. Unset `WINDING_SLIM_BACKEND`.

```bash
build/slim/slim-check planar --candidate "$PLUGIN" --candidate-sha256 "$SHA"
build/slim/slim-check direct --candidate "$PLUGIN" --candidate-sha256 "$SHA"
build/slim/slim-check profile --candidate "$PLUGIN" --candidate-sha256 "$SHA"
```

`planar` checks the known minimum. `direct` checks the seven cases twice,
including the dense diagnostic, decoded energies, decisions, transfers and
exact replay. `profile` accepts the optional baseline and seed pairs from
the [matched experiment](#matched-device-experiment). Check the three input
hashes per mesh before comparing runs. Library implementations of the
trigonometric functions can change the generated FP64 bytes.

For a [frozen crop](slim.md#replay-frozen-scroll-crops-without-the-historical-executable),
first check the original OBJ, NumPy FP64 UV array, observations and bound:

```bash
build/slim/slim-check crop --case "$CASE" --seed "$SEED" --seed-sha256 "$SEED_SHA" \
  --reference "$REFERENCE" --reference-sha256 "$REFERENCE_SHA" --atol-um "$ATOL_UM" --preflight
```

CPU preflight reports `NOT_RUN`. For two direct solves, replace `--preflight`
with `--candidate "$PLUGIN" --candidate-sha256 "$SHA"`. Require exit zero,
`PASS`, matching identities and both trial reports. This checks the direct
ABI only. Keep the installed selector, Python source comparison, CuPy solve,
memory admission, profiling and cross-backend comparisons separate.

## Pinned comparisons

The [replay script](../../tools/ci/replay_slim.sh) restores the requested
checks from `b2fd36dc8a1ecc0592647b7349c203a0ff1da8dd` in a disposable
directory below `build`. Use a full clone. The CLI checks also read five
comparison files from the pinned CLI tree `c03df1deaf3fe436728daadf190354bc36a50b81`.
Supply the matching installed wheel for `installed`, `cuda` and `direct`.
These commands never install the CLI. `unit` uses the Python standard library.

```bash
bash tools/ci/replay_slim.sh unit python3.12
bash tools/ci/replay_slim.sh installed "$SCIENCE_PYTHON"
```

Keep the existing Python profile until the native profile has paired device
evidence. The [profile hook](../../tools/ci/slim_profiles.sh) runs both
profilers in sequence with the same arguments. It writes two JSON lines,
native first. Both must succeed. It needs NumPy and the pinned plugin.

```bash
bash tools/ci/slim_profiles.sh build/slim/slim-check "$SCIENCE_PYTHON" \
  --candidate "$PLUGIN" --candidate-sha256 "$SHA"
```

### SciPy host comparison

The existing CPU test runs directly against the C++ geometry and scalar
kernels in this tree. It needs NumPy, SciPy and a C++20 compiler. From the
repository root, run `bash tools/ci/replay_slim.sh host "$SCIENCE_PYTHON"`.
This independent test still checks ABI rejection, shuffled topology and
rejected line searches against the current native sources.
Use the [native Studio checklist](native-studio.md) for current GPU checks.

## Historical comparison with the retired Python solver

The following instructions describe the archived experiment. Use the
historical wheel and the current native solver in a clean checkout.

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
bash tools/ci/replay_slim.sh host "$SCIENCE_PYTHON"
bash tools/ci/replay_slim.sh direct "$SCIENCE_PYTHON"
```

The first command also runs in the CPU science environment. It compiles
the [host test](../../tests/integration/cudss_host.cpp) with a C++20 compiler. The test
runs the real C++ topology and iteration code, evaluates the same scalar
kernel formulas on the CPU and injects a SciPy sparse solve. It exercises
all seven meshes, the dense oracle, ABI rejection and altered receipts.
The test executable contains no CUDA solver. Its timings and memory use
have no bearing on GPU performance.

The second command reproduces the historical `cuda-cudss-direct` comparison.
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

The [comparison driver](https://github.com/LimeGS/sprezzatura/blob/b2fd36dc8a1ecc0592647b7349c203a0ff1da8dd/tools/ci/check_cudss_direct.py) requires identical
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
bash tools/ci/replay_slim.sh direct "$SCIENCE_PYTHON" \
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

## Can direct SLIM run ten times faster?

The reference for a new speedup claim is the direct FP64 backend at
`b1e55e82b0ea4051abe654e6d5c24248601fd350` on the same GPU. No paired
device measurement is available for this change. The CPU experiment
below measures sparse topology construction. The earlier L4 experiment
measures another implementation. Neither establishes a tenfold gain or
a universal hardware limit.

### Conditional limits from the recorded L4 solves

Use the [original observations](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/tools/flatboi-recovery/slim-cuda-observations.json)
under `final.native_solve`. Each input has three warm CUDA runs on 18,432
faces with CuPy and cuDSS 1.0.0.35. Let T be wall time, S setup time and
I iteration time in the same run. If only phase P changes and takes
nonnegative time, the new time is at least T − P. Therefore the maximum
ratio of medians is median(T) / median(T − P). Compute the residual
within each run before taking medians. A tenfold gain requires removing
at least 90% of the original time.

| Input and seed | Steps | T (ms) | S (ms) | I (ms) | 10× budget (ms) | Only setup changes | Only loop changes |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1447 | 17 | 183.61 | 112.59 | 63.43 | 18.36 | 2.57× | 1.52× |
| 0306B | 162 | 744.90 | 106.66 | 628.69 | 74.49 | 1.17× | 6.49× |
| 1447-native | 31 | 230.60 | 107.55 | 114.89 | 23.06 | 1.88× | 2.00× |
| 0306B-native | 200 | 886.08 | 104.71 | 773.12 | 88.61 | 1.13× | 7.84× |

Both S and I individually exceed T/10 in all twelve observations.
For 0306B-native even free setup leaves about 80.5 ms for 200 iterations
after other costs, roughly 0.40 ms per step versus 3.87 ms observed.
This seed reached its iteration limit without convergence. Dropping
iterations changes the experiment. The recorded loop includes assembly,
factorization, solution and line search. It cannot isolate cuDSS time.

```python
import json
from pathlib import Path
from statistics import median

path = Path("components/cli/tools/flatboi-recovery/slim-cuda-observations.json")
for name, case in json.loads(path.read_text())["final"]["native_solve"].items():
    rows = [r for r in case["rows"] if r["backend"] == "cuda"]
    assert len(rows) == 3
    total = median(r["seconds"] for r in rows)
    for phase in ("setup_seconds", "iteration_seconds"):
        assert all(r["receipt"][phase] > r["seconds"] / 10 for r in rows)
        residual = [r["seconds"] - r["receipt"][phase] for r in rows]
        print(name, phase, total / median(residual))
```

The direct solver already performs one symbolic analysis. Its local
weights depend on the current UVs. Each accepted update can change matrix
values, so blindly reusing numerical factors changes the linear system.
The next step depends on the accepted trial, including the flip bound
and energy test. Parallel independent charts can improve throughput
without shortening this dependency chain. For the default ordering,
[cuDSS 1.0 phase semantics](https://docs.nvidia.com/cuda/cudss/1.0.0/types.html)
give refactorization the same behavior as factorization. Keep numerical
error checks after each phase.

### CPU topology experiment

The [raw measurements](../../records/evidence/slim-topology-host.json)
compare identical grid inputs with the reference above on a Xeon 8573C.
The implementation counts entries up front, sorts packed keys in the
original accumulation order and fills disjoint row ranges with up to
four workers. Times include host allocation and construction. Each
process also serializes seven arrays outside the timer. Their SHA-256
matched on all runs.

| Faces | Reference median | Candidate median | Ratio | Faster pairs |
|---|---:|---:|---:|---:|
| 18,432 | 3.97 ms | 2.82 ms | 1.41× | 10/12 |
| 524,288 | 106.71 ms | 65.78 ms | 1.62× | 12/12 |
| 2,097,152 | 491.08 ms | 324.80 ms | 1.51× | 11/12 |

On the largest grid median peak process RSS rose from 432,168 to
435,968 KiB. Timing varies across processes. These grids do not
establish performance on irregular scrolls. To repeat on Linux x86-64,
set BASE to the reference checkout. Swap executable order on alternate
pairs, discard the first pair and retain 12 pairs for each side length.

```bash
set -euo pipefail
for root in "$BASE" "$PWD"; do
    c++ -std=c++20 -O2 -fno-fast-math -ffp-contract=off -pthread \
        -I"$root/engine/backends/cuda/slim" tests/integration/slim_topology_bench.cpp \
        -o "$root/topology-bench"
done
for side in 96 512 1024; do
    for pair in {0..12}; do
        order=("$PWD" "$BASE")
        if ((pair % 2)); then order=("$BASE" "$PWD"); fi
        for root in "${order[@]}"; do
            "$root/topology-bench" "$side" | sha256sum
        done
    done
done
```

### Matched device experiment

The plugin caches only the immutable NVRTC binary per SM architecture
while loaded. A fresh module resolves all seven functions for its current
CUDA context before the iteration loop. Unloading the library can evict
the cache. The ABI field `compile_s` includes cache lookup, compilation
on a miss, module load and function resolution. It overlaps `setup_s`.
The first assembly and symbolic analysis belong to setup. Subsequent
assembly, factor and solve, and search are subintervals of the loop.

The extended job retains the candidate profile in `slim-profile.log`.
For comparison build both plugins with the same compiler, flags and
pinned libraries. Select one idle GPU. Use trusted absolute plugin
paths and independently recorded SHA-256 values. Pass the same frozen
OBJ as in the real mesh check above.

```bash
bash tools/ci/slim_profiles.sh build/slim/slim-check "$SCIENCE_PYTHON" \
    --baseline "$OLD_PLUGIN" --baseline-sha256 "$OLD_SHA" \
    --candidate "$NEW_PLUGIN" --candidate-sha256 "$NEW_SHA" \
    --seed "$SEED" --seed-sha256 "$SEED_SHA"
```

The [benchmark](https://github.com/LimeGS/sprezzatura/blob/b2fd36dc8a1ecc0592647b7349c203a0ff1da8dd/tools/ci/bench_slim_direct.py) records one initial
call per case and library separately. It then alternates order over 12
pairs. The elapsed field covers the native solve through final validation,
excluding Python allocation, OBJ loading and rendering. It requires
byte-identical FP64 UVs and energy histories, unchanged counters and
inputs, and independently decoded endpoint energies and orientation.
Compare paired ratios and the ratio of medians per input. The candidate
profile alone reports conditional bounds and cannot establish improvement.
Retain the separate dense oracle, CuPy and product checks before claiming
equivalence. Report any regression, including the first call, separately.
