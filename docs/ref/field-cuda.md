# Native CUDA field solver

The optional `wf_cuda` target builds `libwf_cuda.so` for the
[field ABI](../../engine/include/wf/field.h). One call solves one
resident grid on one explicit CUDA device. This target is independent
of the sheet flattening library. The [CUDA contract](../specs/science.md#c-num-004-cuda-field-solve-and-worker-replay)
separates single-device and two-device evidence.

## Build and run

Use a Linux CUDA development environment with a C++20-capable NVCC,
its supported host compiler and the [native dependencies](../../README.md).
Select the CUDA architecture for your hardware. This example targets
compute capability 8.9.

```sh
cmake -S . -B build/cuda -DWF_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/cuda --target wf_solver wf_cuda --parallel 2
export WF_SOLVER_LIBRARY="$PWD/build/cuda/libwf_solver.so"
export WF_CUDA_LIBRARY="$PWD/build/cuda/libwf_cuda.so"
```

The [scientific block engine](field-dispatch.md) requires the two libraries.
`wf_solver` schedules the sweep, prepares the constraints and coarse
correction, checks energy and commits checkpoints on the host. The
`wf_cuda` library runs local PCG. For a standalone CUDA call with plain
arrays, `wf_cuda` suffices. The SDK also uses `wf_solver` when it restricts
stencils or determines a gauge from constraints.

Install the matching Python SDK, NumPy, SciPy and the two native libraries.
From the repository root, run the [hardware check](../../python/sprezzatura/tests/cuda_field.py).

```sh
python -I python/sprezzatura/tests/cuda_field.py "$WF_CUDA_LIBRARY" --device 0
```

The check requires a working GPU and driver. It verifies the SDK backend,
precision, device and library digest. It exercises zero, one-step and
500-step budgets in the two precisions. It also tests invalid devices and
arithmetic failures. The FP32 cases cover a lost absolute constraint and
a rounded right-hand side that would give false convergence.

On the dense fixture, the check compares the free field with an independent
solution. The absolute limits are 1e-9 for FP64 and 1.58e-4 for FP32,
with zero relative tolerance. The FP32 limit uses this fixture's eigenvalue
and right-hand side bounds. For repeated calls with budget 500 on the
same setup, the test requires equal arrays, iteration counts, residual
norms and scales.
Compilation alone provides no hardware evidence.

In Python, call `sprezzatura.field.solve_field` with `device="cuda:0"`.
Use `dtype="float32"` for FP32 Jacobi iterations or keep the FP64 default.
Examine `info["dtype"]` to identify the selected arithmetic. Each precision
has its own device probe. An older library without the FP32 entry point
fails an explicit FP32 request.

## Cell rows

A fibre row is the difference of two interpolation stencils. Each stencil
has eight coefficients on one grid cell. The CSR form stores each row twice
with 64-bit indices and binary64 coefficients. On the device, one such row
needs 24 bytes and 32 bytes per nonzero entry. The
[cell row entry points](../../engine/include/wf/field_cells.h) accept a second
description of these rows.

A point holds one cell and its eight
coefficients. A row names its two points. Consecutive rows of one fibre
share a point.

The CSR arrays define each row. The solver compares each
described row with its CSR row on the host and rejects any difference.
The device evaluates search products from the points in the iteration
precision. The host evaluates each recomputed binary64 residual from the CSR
rows.

The stopping decision therefore uses the initial system. Each
residual check transfers the iterate and one product. Rows without a
description stay in CSR form on the device.

Let N be the node count, P the point count and R the described row count.
Device storage for nodes and cell rows is as follows.

| Precision | Bytes per node | Bytes per point | Bytes per row |
| --- | --- | --- | --- |
| FP32 | 45 | 44 | 16 |
| FP64 | 61 | 76 | 24 |

A reference penalty adds 8 bytes per node. Pair constraints and CSR rows
keep their previous cost. These values follow from the array sizes. They
are not device measurements. Node, point and row counts each stay below
2^32 - 1 in a description.

The transpose gathers in a fixed order without
atomic updates. Results can be different in rounding from the CSR entry points.
In FP32 the device rounds each point coefficient independently. The CSR form
rounds the difference of two coefficients on a shared node once.

The C++ workflow uses cell rows for a resident FP64 CUDA solve. Rows of two
eight-slot stencils without a group qualify. `WF_CUDA_CELL_ROWS=0` selects
CSR rows. `WF_CUDA_CELL_ROWS=1` requests cell rows, also in FP32, and a
library without the entry points fails that request. Without the variable,
such a library solves the CSR rows. Schwarz blocks and the Python SDK use
CSR rows.

The PHerc0483A coarse field slab had 38.9 million nodes and 2.3 million rows.
On a GTX 1660, peak memory reached 2578 MiB with cell rows and 3146 MiB with CSR rows. The iteration counts matched on a smaller slab.
A production device has not run this comparison.

Run the [cell row check](../../engine/tests/field_cells.cpp) on the host
without arguments. Add the library and a device ordinal for the hardware
check.

```sh
build/cuda/field_cells_test
build/cuda/field_cells_test "$WF_CUDA_LIBRARY" 0
```

The ordinal is relative to the visible devices in the current process.
The SDK returns a host NumPy array and a report.
Check `info["converged"]` before using the field. A completed iteration
budget can return an unconverged iterate. Failure to load, select,
allocate or run on CUDA raises an error. There is no CPU fallback.

## Paged Schwarz rows

For [disk sweeps](../guides/field/native-sweeps.md#page-the-local-rows) with a CUDA
device and `solver.spill_rows` enabled, use a matching library with
`wf_field_solve_replay_v1`. This private FP64 entry point accepts a
synchronous host callback for the row operator. The host computes the
weighted row means, diagonal, right-hand side and sparse products from
disk pages. The GPU computes the grid stencil, sums the row contribution,
applies the fixed mask and updates the Krylov vectors. The grid and
vectors must fit on the selected device. Each product adds one binary64
vector on the device and transfers two crop vectors across the host link.

The sparse matrix stays on disk. Throughput depends on scratch I/O and
transfer bandwidth. A callback failure aborts the local solve.

Run `workflow_sweeps_test --devices 1` with the selected plugin to compare
a restarted grouped run with a continuous run, CPU and resident CUDA.
Use `--devices 2` on two matching devices to check the two schedules.
These checks require actual GPUs. The CPU-only tests exercise the callback
and its failure propagation.

## Arithmetic and scope

The common C++ field system checks the inputs and removes fixed columns.
It assembles the reduced right hand side and Jacobi inverse on the host. The grid uses flat ZYX node order and interleaved XYZ
gradients. Repeated pairs keep their multiplicity.

For each group
of sparse rows the device subtracts the weighted mean contribution
before the transpose. Empty rows still affect a group's fitted offset.
Absolute rows use group `-1`. Dense nodal reference weights are supported.

For resident rows the device holds the iterative vectors and operator inputs throughout
PCG. A matrix-free six-neighbor stencil, pair lists and a sparse transpose
gather contributions in fixed order. A thread processes each group
in row order. Two-stage reductions use fixed 256-thread trees without
floating-point atomics.

The host receives scalar sums to select steps
and test convergence, then downloads the final field. Repeatability
is scoped to the same inputs, binary, device and runtime. The sequential
CPU and CUDA reduction orders differ.

The true residual is `b - A x` on the free equations. Convergence requires
a Euclidean norm at most `rtol * ||b||`, using scale one for a zero b.
When the recurrence meets the threshold, the solver recomputes the
matrix product. If the recomputed residual fails, the solver restarts. A recomputed residual also determines the report
on budget exhaustion. Hard anchors are restored exactly.

The separate `wf_field_solve_fp32_v1` entry point narrows the initial
iterate, inverse diagonal, directions, recurrence and search products to
FP32. The initial coefficients stay resident in FP64 for the true
residual. Dot products and norms use FP64 reductions in the two modes.
A restart rounds the recomputed residual only for the next step.

An unrepresentable step fails. The initial FP64 criterion can exhaust
the budget if no FP32 iterate meets it. The two entry points return FP64
arrays to keep hard anchors exact, even during FP32 iteration.

Allow device memory for the full grid and all sparse work arrays.
The backend rejects nonfinite,
subnormal or underflowed arithmetic, including unrepresentable dot
products, and nonpositive curvature. Extreme inputs can require
rescaling. The solver does not distribute one grid across devices or
provide disk-backed iteration state.

## Two-device sweeps

The native workflow accepts `solver.device` as a list such as
`["cuda:0","cuda:1"]` for disk sweeps. A resident `field` solve takes a
single device string such as `"cuda:0"`. The GPU campaign
runs `workflow_sweeps_test --devices 2`, which compares one-device and
two-device replays and requires identical fields and replay receipts. See
[parallel windows and CUDA](../guides/field/native-sweeps.md#parallel-windows-and-cuda)
and [the GPU runner guide](../migration/gpu-runner.md).

## Optional resident solvers

Set `WF_CUDA_PCG_GRAPH=1` to capture one Jacobi recurrence in a CUDA Graph.
The default is 0. FP32 and FP64 keep scalar updates and the fused operator
and curvature reduction on the device. The host reads progress at most
eight iterations apart.

The device stops advancing the iterate at the
first candidate for convergence. The host checks the FP64 residual of the original system before it accepts the result or restarts. Paged host callbacks use ordinary
launches. A private stream-ordered pool can reuse scratch across solves on
the same thread and device when the driver supports memory pools. Its
release threshold is 64 MiB per calling thread.

Select `preconditioner="geometric"` for resident FP64 CUDA PCG with CSR
rows. The host constructs the Galerkin hierarchy once. Restriction,
prolongation, smoothing and the terminal solve run on the GPU. This path
uses ordinary launches. It also supports disk sweeps with resident local
rows and explicit device lists.

Packed cell rows and row replay require
Jacobi. Allocation errors and missing entry points fail the request.

The [device test](../../python/sprezzatura/tests/cuda_field.py) compares graph
and ordinary launches at budgets 0, 1, 7, 8, 9 and 500 in the two precisions.
It also checks a restart and a geometric solve with varying weights.
Run this test on a physical GPU and run the native
[two-device replay](../guides/field/native-sweeps.md#parallel-windows-and-cuda) independently.
Compilation alone supplies no evidence of convergence or throughput.
