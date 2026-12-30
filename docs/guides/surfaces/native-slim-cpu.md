# Native SLIM refinement

See [chart preparation](native-disk.md) for the optional `surface.seed` setting.

The [C++20 entry points](../../../engine/include/wf/slim_cpu.hpp) refine UVs on
an oriented triangle mesh. Supply one UV per vertex. If the mesh lacks
UVs, run `seed_lscm` from the [native mesh API](native-mesh.md) first.
Seed and result must pass
the topology, orientation and overlap checks. An exception leaves the input
unchanged. Successful refinement translates each UV axis to start at zero.

## CPU solver

`refine_slim(mesh, iterations, rtol)` uses the symmetric Dirichlet energy.
For each triangle `f`, let `A_f` denote its XYZ area. Let `s1` and `s2`
denote the singular values of its local map. The energy is
`sum_f(2 * A_f * (s1² + s2² + 1/s1² + 1/s2²)) / sum_f(A_f)`.
The minimum for an isometry is 8, matching the resident solver's convention.

The local step computes rotations and squared weights from the two singular
values and left singular vectors. The global step solves for the vertex
displacements with a proximal term of 1e-4. A matrix-free conjugate gradient
iteration uses one 2 by 2 Jacobi block per vertex. It checks a recomputed
relative residual of 1e-11 within four iterations per vertex plus 32,
capped at 8192. A singular block, a nonpositive search curvature or an
exhausted solve raises an error. The iterative solve and floating-point
order can give different last digits from a sparse direct factorization.

The initial trial step is at most one and at most 80 percent of the first
positive area collapse time across all triangles. Up to 12 trials halve the
step after each rejection. If all trials fail, the solver keeps the last
accepted chart.

Every accepted trial strictly decreases energy. The iteration budget is
1 to 10,000. From iteration two onward, the loop stops when
`(previous_energy - energy) / previous_energy < rtol`.

Use finite
`rtol` in [0, 1). Zero requests a fixed
iteration count. The shared driver checks a one-hour limit between iterations
and trials. It cannot interrupt an individual solve.

`SlimReport` includes the initial energy, each subsequent energy, convergence,
accepted steps, flip bounds and backtracks. A stationary chart or an exhausted
line search can trigger the relative stopping rule. Examine `metric_pass`
separately. It signals the 95th percentile distortion gate.

A failed metric
check still allows further refinement and diagnostic OBJ export. The raster
API refuses those charts. Intrinsic curvature can prevent a chart from ever
meeting the gate.

## Optional direct CUDA solver

`refine_cudss` requires the absolute path to a trusted `libwf_cudss.so` built
from this tree. Use the full CUDA 12.8 or 12.9 Toolkit.
Configure CMake with `-DWF_CUDSS=ON` and `-DWF_CUDSS_ROOT=/path/to/cudss`.

Use the cuDSS 1.0.0.35 CUDA 12 prefix that contains the headers and libraries. Build target `wf_cudss`. The
[build fragment](../../../engine/backends/cuda/slim/standalone.cmake) verifies and
embeds the pinned CUDA sources. NVRTC compiles them on the selected device.

Ensure the dynamic loader can resolve cuDSS and CUDA runtime libraries.
Install the standalone plugin with
`cmake --install build --prefix /path/to/prefix --component cpp-cudss`.
It supplies `lib/libwf_cudss.so`. The plugin needs no CuPy, Python,
external kernel source files or CUDA field plugin. For recipe selection,
see [GPU flattening](../../tutorials/native-volume.md#optional-gpu-flattening).

The host opens the library locally and calls `wf_slim_solve_v1`.
It uses the seed topology to check the upper sparse matrix. Each vertex
contributes three entries and each distinct edge contributes four.

The [host check](../../../engine/src/workflow/slim_cpu.cpp) verifies the
resident array sizes, exact transfer counts, timings and trial counts.
The host requests no diagnostic trace. It expects one scalar for the initial
energy, one bound per step, one energy per trial and the final UV array.
Each rejected step exhausts all 12 trials.

The assembler reuses the incident face lists to build the upper block
rows one vertex at a time. It orders contributions by column, local
pair and face to keep the accumulation order. Each vertex retains
its proximal diagonal even when it has no incident faces.

The host checks the stopping history and recomputes both endpoint energies.
It requires `abs(recomputed - recorded) <= 1e-10 * recorded` at both endpoints.
Both returned UV axes must have a minimum of zero. Translation leaves energy
unchanged, so the host checks these minima separately.

Missing libraries, device errors and inconsistent reports stop refinement.
This route does not switch to the CPU. Building the CPU path requires
neither CUDA nor Python. The host links the platform dynamic loader.

## Verification

The flatten receipt records `slim_backend`, `metric_pass`, `accepted`,
`clipped` and `backtracks`. A direct run also records `cudss_sha256`.
The CLI checks the plugin digest before and after refinement. The extended
GPU check reuses that plugin for the two-sheet replay and prints the
flatten receipts and the results of both TIFXYZ checks.

The [C++ tests](../../../engine/tests/slim_cpu.cpp) compare nine iterations and
sample UVs to a separate dense SVD calculation. They also exercise the flip
bound, backtracking, a stationary chart, a cylinder, a perforated curved
sheet, gate failures and invalid arguments. Host tests check resident report
values against hand-counted buffers and reject inconsistent counts, invalid
timings and translated UVs. Invoke the test executable with
`--rolled` for a 9,409-vertex sheet.

Twelve CPU iterations give energy
8.000512779846906 against the historical value 8.00051277984696. Invoke it
with `--cudss /absolute/path/to/libwf_cudss.so` to require the real device
on seven cases. These cover one step, convergence, flip prevention,
backtracking, a cylinder, a perforated strip and the rolled sheet.

The native test compares all decisions, energies and UVs against CPU
SLIM and requires byte-identical coordinates and energies from a second
device solve. This complements the separate [CuPy comparison](../../migration/slim-direct.md).
CPU results provide no device evidence.
Device correctness and performance still require a compatible GPU run.

On a GPU host, select a new output directory.
Test a trusted installed CLI and plugin independently of the CUDA field solver.

```sh
bash tests/scripts/native-slim-volume.sh /path/to/sprezzatura /path/to/libwf_cudss.so new-output
```

The [volume test](../../../tests/scripts/native-slim-volume.sh) resumes a paused solve and requires lower energy from both MVC seeds.
It checks the selected projection in each receipt, verifies both TIFXYZ products and rechecks the sealed workspace.
It also runs from scratch and compares all flatten and
render data files byte for byte. Passing `--cpu-only` in place of the library runs the
same fixture with CPU SLIM. This fixture checks integration. It cannot
establish GPU equivalence on real scans.
