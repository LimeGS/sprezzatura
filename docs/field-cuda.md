# Native CUDA field solver

The optional `wf_cuda` target builds `libwf_cuda.so` for the
[FP64 field ABI](../engine/include/wf/field.h). One call solves one
resident grid on one explicit CUDA device. This target is independent
of the sheet flattening library.

## Build and run

Use a Linux CUDA development environment with a C++20-capable NVCC,
its supported host compiler and the [native dependencies](../README.md).
Choose the CUDA architecture for your hardware. This example targets
compute capability 8.9.

```sh
cmake -S . -B build/cuda -DWF_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/cuda --target wf_solver wf_cuda --parallel 2
export WF_SOLVER_LIBRARY="$PWD/build/cuda/libwf_solver.so"
export WF_CUDA_LIBRARY="$PWD/build/cuda/libwf_cuda.so"
```

The [scientific block engine](field-dispatch.md) requires both libraries.
`wf_solver` schedules the sweep, prepares the constraints and coarse
correction, checks energy and commits checkpoints on the host. The
`wf_cuda` library runs local PCG. For a standalone CUDA call with plain
arrays, `wf_cuda` suffices. The SDK also uses `wf_solver` when it restricts
stencils or determines a gauge from constraints.

With the matching Python SDK, NumPy and SciPy installed, run the
[hardware check](../tests/cuda_field.py) from the repository root.

```sh
python -I tests/cuda_field.py "$WF_CUDA_LIBRARY" --device 0
```

The check requires a working GPU and driver. It verifies the SDK's
backend name and binary digest, compares a multiblock solve and its
reported residual with a dense independent system, checks zero and
one-step budgets, repeats the solve and exercises invalid device and
arithmetic failures. Compilation alone provides no hardware evidence.

In Python, call `sprezzatura.field.solve_field` with `device="cuda:0"`.
The ordinal is relative to the visible devices in the current process.
The SDK returns a host NumPy array and a report. Require
`info["converged"]` before using the field. A completed iteration
budget can return an unconverged iterate. Failure to load, select,
allocate or run on CUDA raises an error. There is no CPU fallback.

## Arithmetic and scope

The common C++ field system validates the inputs, eliminates fixed
columns and assembles the reduced right hand side and Jacobi inverse
on the host. The grid uses flat ZYX node order and interleaved XYZ
gradients. Repeated pairs retain their multiplicity. For each group
of sparse rows the device subtracts the weighted mean contribution
before the transpose. Empty rows still affect a group's fitted offset.
Absolute rows use group `-1`. Dense nodal reference weights are supported.

The device holds the iterative vectors and operator inputs throughout
PCG. A matrix-free six-neighbor stencil, pair lists and a sparse transpose
gather contributions in fixed order. A thread processes each group
in row order. Two-stage reductions use fixed 256-thread trees without
floating-point atomics. The host receives scalar sums to choose steps
and test convergence, then downloads the final field. Repeatability
is scoped to the same inputs, binary, device and runtime. The sequential
CPU and CUDA reduction orders differ.

The true residual is `b - A x` on the free equations. Its Euclidean
norm must be at most `rtol * ||b||`, using scale one when `b` is zero.
A recurrence crossing that threshold triggers a fresh matrix product
and a restart if necessary. A fresh residual also determines the report
on budget exhaustion. Hard anchors are restored exactly.

The entire grid and sparse work arrays must fit on the selected device.
This backend implements FP64 Jacobi PCG only. It refuses nonfinite,
subnormal or underflowed arithmetic, including unrepresentable dot
products, and nonpositive curvature. Extreme inputs may require
rescaling. The solver does not distribute one grid across devices or
provide disk-backed iteration state.

## Two-device block and restart check

The host engine distributes independent blocks of the same color across
CUDA workers. Each worker runs one complete local solve on its assigned
device. The scheduler orders the commits and the host writer publishes
the checkpoint after the sweep. Keep the primary `device`, both binaries
and the matching Core and SDK adapters fixed when changing
`local_workers` and `local_devices` on resume.

Use Python 3.12 with the matching Core and SDK wheels installed and
two visible, compatible GPUs. The test addresses logical devices
`cuda:0` and `cuda:1`. Select the physical devices before launching
Python if necessary.

```sh
python -I tests/cuda_multi_field.py "$WF_CUDA_LIBRARY"
```

The test runs two sweeps over 16 blocks with `kernel="native"`. It
compares uninterrupted runs on one and two devices, then resumes after
the first sweep in both directions. It checks the replayed checkpoint
hash, decoded fields, support, chunk hashes, source receipts and sweep
history. Use matching devices for this exact comparison.

A Python monitoring callback records the SDK's returned metadata without
replacing the solver. Every selected device must complete local solves
with positive iteration counts. The command exits nonzero if either
device is unavailable or goes unused. On success it prints one JSON
record with per-device solve counts and SHA-256 hashes of the field,
library and SDK adapter. The local convergence checks cover the block
equations before checkpoint encoding. Reaching the two-sweep budget
does not establish convergence of the global field.
