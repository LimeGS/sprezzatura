# Native field solves from Python

`sprezzatura.field.solve_field` runs the [field ABI](../../engine/include/wf/field.h)
in the current process. The caller supplies an full grid or an already
restricted block. Each successful call returns a new NumPy field and a JSON-compatible
solver receipt. The caller owns the two outputs. The solver writes no
checkpoints. For durable WFROWS1 sessions see
[the prepared SDK](sdk.md).

For restartable scientific checkpoints, use the
[native block workflow](../guides/field/native-sweeps.md). For a resident
field, select the linear solve below or the
[Schwarz and nonlinear solvers](#other-in-memory-cpu-solvers).

## CPU example

Use a matching SDK and trusted native library from one revision. The solver
loads NumPy on first use. Importing the module and probing a library require
only the standard library. The commands below assume the SDK and NumPy are
installed in the active environment. Use `libwf_solver.dylib` on macOS.

```sh
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpu --target wf_solver --parallel 2
export WF_SOLVER_LIBRARY="$PWD/build/cpu/libwf_solver.so"
```

```python
import numpy as np
from sprezzatura.field import library_digest, solve_field

shape = (1, 1, 4)
target = np.zeros((*shape, 3))
target[..., 0] = 2.0
fixed = np.full(shape, np.nan)
fixed.flat[0] = 7.0

field, info = solve_field(
    target, np.ones(shape), (0.5, 1, 1),
    fixed=fixed, device="cpu", dtype="float64", rtol=1e-12, field_atol=1e-9,
)
if not info["converged"]:
    raise RuntimeError(info["reason"])
np.testing.assert_allclose(field, [[[7, 8, 9, 10]]], rtol=0, atol=1e-12)
assert info["field_error_bound"] <= info["field_atol"]
assert info["library_sha256"] == library_digest("cpu")
```

## Inputs and numerical contract

The positional parameters follow the historical Core field API. The
[SDK entry point](../specs/sdk.md) defaults to `dtype="float64"` and
`preconditioner="jacobi"`.
Jacobi accepts `dtype="float32"` on CPU and CUDA. The SDK returns an FP64
array in the two modes to keep the initial hard values.

In FP32 mode
the free values are exact widenings of FP32 iterates. The receipt's `dtype`
identifies iteration precision. The solver checks the initial system's
residual in FP64, including at zero budget. See [FP32 Jacobi](field-cpu.md#fp32-jacobi).
FP64 CPU solves also support [AMG, spectral, geometric and automatic selection](../explanation/field-preconditioners.md).
CUDA accepts Jacobi and resident FP64 geometric solves.

The SDK rejects other precisions, a prepared
workspace, `return_tensor=True` and kernel overrides. It keeps the requested
device and propagates failures. The former Core Python wrapper is not part of
this checkout.

`workflow.catalogue()["python_compatibility_only"]` lists the only
accepted values for compatibility arguments. Both `field.solve_field`
and `relations.solve_with_relations` accept `prepared=None` and
`return_tensor=False`. The field solver also accepts `kernel=None`.

- `target_xyz` has shape `(Z, Y, X, 3)`. The last axis gives the X, Y and Z
  components of a physical gradient. Use the same length unit for spacing
  and the gradient denominator. For calibrated CT, use raw field units per
  micrometre and XYZ spacing in micrometres.
- `weights` has shape `(Z, Y, X)`.
  Weights and the three XYZ spacings must be strictly positive. Spacing
  defaults to `(1, 1, 1)`.
- Optional `pairs` is an integer array of shape `(M, 2)` in flat C-order
  ZYX indices. Each pair penalizes a difference with nonnegative weight
  `lam`, default 3. Repeats count repeatedly. Self-pairs contribute zero.
- `constraints` accepts `sprezzatura.restrict.StencilConstraints(nodes, coefficients, shape_zyx, weights=1, targets=0, groups=None)`.
  Supply integer node indices and real coefficients in matching row-by-slot arrays.
  The host library folds repeated nodes into the first occupied slot. It rejects
  a sum that cannot be represented exactly in binary64. The host library also accepts historical `QuadraticConstraints` and `StencilConstraints` objects.
- Stencils must match the whole input grid. The host engine restricts them
  to that grid and produces a sparse CSR matrix. A group
  label of -1 keeps the absolute row target. Every other group eliminates
  its own weighted mean, including members with no local coefficients.
  Pass complete groups when preparing local rows.
- Resident solver inputs follow these dependencies:

  | Method | `pairs` and `lam` (`pair_weight` in recipes) | `reference` and `reference_weight` |
  | --- | --- | --- |
  | PCG | Optional pairs, default weight 3 | Both or neither |
  | Relations | Optional pairs, default weight 3 | Both or neither |
  | Schwarz | Optional pairs, default weight 3 | Unsupported |

  Python and recipe callers MUST supply `pairs` when setting a weight,
  including zero. An empty pair array represents zero rows. In the C ABI
  `pair_count` is explicit and the scalar weight applies to each row.
  A count of zero gives no penalty. The same rule applies to an empty C++
  pair array.
- Python treats `None` as omitted. Supply a finite ZYX reference
  even for zero penalty. Python expands a scalar penalty to the nodal shape.
- `fixed` is a ZYX array with finite values at hard anchors and NaN at
  free nodes. `reference_weight` can be a nonnegative scalar or a ZYX array.
  Hard anchors take precedence in the gauge receipt, then a positive
  reference penalty, then absolute constraints. All active terms stay
  in the objective. If none fixes the constant mode, flat node 0 is fixed
  to zero. A finite ZYX `initial` supplies the free starting values.
- Integer and floating-point values in NumPy arrays, nested sequences and
  tensors must be exactly representable in FP64. Sequences containing
  `Decimal` or `Fraction` values are rejected. Inputs are read-only during
  a solve. Leave their buffers unchanged until the call returns.
  The ABI uses contiguous host storage, so noncontiguous data and
  device tensors require staging.
  Budget memory for the full local problem and the solver workspace.

The solver compares the recomputed free residual norm with
`rtol * residual_scale`. The scale equals the reduced right-hand-side norm
or 1 for a zero right-hand side. The defaults are `rtol=1e-5` and
`maxiter=4000`. A zero budget checks the initial solution.

| Condition | Result |
| --- | --- |
| The iteration budget expires before convergence | The solver returns the current field with `converged=False` and `reason="maxiter"`. |
| The caller supplies invalid arguments | The SDK raises `ValueError`. |
| The library, device, arithmetic or response check fails | The SDK raises `sprezzatura.EngineError`. |

Check convergence before publishing.
A residual check alone does not certify physical reconstruction accuracy.
Consult the [CPU arithmetic limits](field-cpu.md) and [CUDA arithmetic
limits](field-cuda.md) for the checked ranges. Native arithmetic can
reject subnormal values and extreme intermediate results. Reduction order
can change low bits and the number of iterations relative to Core.

## Request an absolute error bound

On an FP64 CPU, `solve_field` accepts a [bound on the maximum algebraic error](field-cpu.md#optional-absolute-field-error-bound) in field units.
To require this bound, pass a finite positive `field_atol`. The SDK reports convergence only when the returned field
meets both the residual criterion and this bound. If the residual test
passes but the bound fails, `info["reason"]` is `"field_accuracy"`.
`info["field_error_bound"]` is `None` when no finite bound is available.

`FieldInfo` has 16 required keys, including `convergence_criterion`.
Without `field_atol`, the receipt omits all five certificate keys:
`field_atol`, `field_error_bound`, `max_anchor_error`, the nominal
`field_residual_norm` and its outward bound `field_residual_upper`.
With `field_atol`, all five keys are present. These quantities concern the supplied
discrete system. Physical accuracy still depends on the observations and
calibration.

## Other in-memory CPU solvers

The two entry points use `WF_SOLVER_LIBRARY` and return a NumPy field and
receipt. Budget for the whole field in memory. Each entry point accepts `field_atol`.
All three solvers accept `[]` or an empty integer array of shape `(0,)`
or `(0, 2)` for `pairs`. Floating-point and boolean arrays are invalid
even with zero rows or zero weight.

- `sprezzatura.schwarz.solve_schwarz` runs flexible CG with one eight-color
  Schwarz sweep per outer step. Set `chunk` and `halo` explicitly. A
  multi-block field needs a positive halo. Local solves default to AMG.
  You can also select `local_preconditioner="auto"`, `"geometric"` or `"jacobi"`.
- For Schwarz, the optional coarse space uses trilinear interpolation
  or aggregation. Set `coarse_factor=None` to disable it. This solver
  accepts discrete pairs and fixed values.
- For Schwarz, the host returns the
  full residual history in one call by default. If you request a Python progress
  callback, allow space for a snapshot of the target, weights and pins.
  Reusing input buffers in a callback cannot change the certified objective.
  Use `solve_field` for continuous
  constraint rows or a reference penalty.
- `sprezzatura.relations.solve_with_relations` accepts CSR constraints,
  a positive `robust_delta` for Huber loss and ungrouped `separation` rows
  for soft lower bounds. C++ updates the weights and active set, then checks
  stationarity of the initial objective. Even if `info["inner_converged"]` is true,
  examine `info["converged"]`. The error bound needs a persistent
  quadratic anchor or a translation-invariant objective.

The former Core Python wrappers are not part of this checkout. These SDK
entry points use the native host engine directly.

## Optional CUDA backend

Build for the installed device architecture. This Linux example uses
compute capability 8.9.

```sh
cmake -S . -B build/cuda -DWF_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/cuda --target wf_solver wf_cuda --parallel 2
export WF_SOLVER_LIBRARY="$PWD/build/cuda/libwf_solver.so"
export WF_CUDA_LIBRARY="$PWD/build/cuda/libwf_cuda.so"
```

To adapt the CPU example, omit `field_atol` and the bound assertion,
keep Jacobi and use `device="cuda:0"` or another visible ordinal.
`"cuda"` means `"cuda:0"`. The receipt records `backend="native"`, the
resolved device, `kernel` (`native-cpu-v1` or `native-cuda-v1`) and
`library_sha256`. CUDA block workflows require the two library paths.

Standalone CUDA solves use the host library for stencil restriction and
constraint gauge checks. Plain CUDA array solves can run with the device
library alone. Do not change loaded files. After you replace a build,
restart the process.

Before reserving a GPU, `library_digest("cuda:0", probe=False)` hashes the
configured file without loading the library. It cannot verify device
availability. After admission, `library_digest("cuda:0")` exercises a
two-node solve on that device. The first solve also performs this probe.

Use `library_digest("cuda:0", dtype="float32")` to exercise the FP32
entry point. Missing symbols fail the request. The process caches a
successful probe per loaded library, device and precision.

## Verification

In the installed science environment with SciPy and Torch available,
set `WF_SOLVER_LIBRARY` as above and run

```sh
OMP_NUM_THREADS=1 python -I python/sprezzatura/tests/native_field.py
OMP_NUM_THREADS=1 python -I python/sprezzatura/tests/native_preconditioners.py
OMP_NUM_THREADS=1 python -I python/sprezzatura/tests/native_schwarz.py
OMP_NUM_THREADS=1 python -I python/sprezzatura/tests/native_relations.py
```

The checks compare CPU results against independent dense and exact rational
calculations. They cover policy selection, rejected inputs, budget exhaustion,
gauge handling, spectral masks, coarse spaces and nonlinear stationarity.
See the [CUDA checks](field-cuda.md) for hardware qualification.
