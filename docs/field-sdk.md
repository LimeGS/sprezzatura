# Native field solves from Python

`sprezzatura.field.solve_field` runs the [field ABI](../engine/include/wf/field.h)
in the current process. The caller supplies an entire grid or an already
restricted block. Each call returns a new NumPy field and a JSON-compatible
solver receipt. It writes no checkpoints. For durable WFROWS1 sessions see
[the prepared SDK](sdk.md).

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
    fixed=fixed, device="cpu", dtype="float64", rtol=1e-12,
)
if not info["converged"]:
    raise RuntimeError(info["reason"])
np.testing.assert_allclose(field, [[[7, 8, 9, 10]]], rtol=0, atol=1e-12)
assert info["library_sha256"] == library_digest("cpu")
```

## Inputs and numerical contract

The positional parameters follow Core's `field_solver.solve_field`. This
entry point defaults to `dtype="float64"` and `preconditioner="jacobi"`.
It rejects any other precision or preconditioner, a prepared workspace,
`return_tensor=True`, kernel overrides and `field_atol`. It never changes
device or calls a Python solver to recover from failure.

- `target_xyz` has shape `(Z, Y, X, 3)`. The last axis gives the X, Y and Z
  components of a physical gradient. `weights` has shape `(Z, Y, X)`.
  Weights and the three XYZ spacings must be strictly positive. Spacing
  defaults to `(1, 1, 1)`.
- Optional `pairs` is an integer array of shape `(M, 2)` in flat C-order
  ZYX indices. Each pair penalizes a difference with nonnegative weight
  `lam`, default 3. Repeats count repeatedly. Self-pairs contribute zero.
- `constraints` accepts Core's `QuadraticConstraints` and `StencilConstraints`.
  Stencils must match the whole input grid. The adapter restricts them to
  that grid and passes sparse CSR arrays to the native solver. A group
  label of -1 keeps the absolute row target. Every other group eliminates
  its own weighted mean, including members with no local coefficients.
  Pass complete groups when preparing local rows.
- `fixed` is a ZYX array with finite values at hard anchors and NaN at
  free nodes. A finite ZYX `reference` is required for positive
  `reference_weight`, which can be a nonnegative scalar or a ZYX array.
  Hard anchors take precedence in the gauge receipt, then a positive
  reference penalty, then absolute constraints. All active terms remain
  in the objective. If none fixes the constant mode, flat node 0 is fixed
  to zero. A finite ZYX `initial` supplies the free starting values.
- Integer and floating-point values in NumPy arrays, nested sequences and
  tensors must be exactly representable in FP64. Sequences containing
  `Decimal` or `Fraction` values are rejected. Inputs are read-only during
  a solve. Leave their buffers unchanged until the call returns.
  The ABI uses contiguous host storage, so noncontiguous data and
  device tensors require staging.
  Budget memory for the entire local problem and the solver workspace.

The stopping test compares the recomputed free residual norm with
`rtol * residual_scale`, where the scale is the reduced right-hand-side norm
or 1 for a zero right-hand side. The defaults are `rtol=1e-5` and
`maxiter=4000`. Zero iterations checks the initial solution. Exhausting the
budget returns the current field with `converged=False` and `reason="maxiter"`.
Check convergence before publishing. Invalid arguments raise `ValueError`.
Library, device, numerical and response failures raise `sprezzatura.EngineError`.
A residual check alone does not certify physical reconstruction accuracy.
Consult the [CPU arithmetic limits](field-cpu.md) and [CUDA arithmetic
limits](field-cuda.md) for the checked ranges. Native arithmetic can
reject subnormal values and extreme intermediate results. Reduction order
can change low bits and the number of iterations relative to Core.

## Optional CUDA backend

Build for the installed device architecture. This Linux example uses
compute capability 8.9.

```sh
cmake -S . -B build/cuda -DWF_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/cuda --target wf_cuda --parallel 2
export WF_CUDA_LIBRARY="$PWD/build/cuda/libwf_cuda.so"
```

Use `device="cuda:0"` or another visible ordinal in the same Python call.
`"cuda"` means `"cuda:0"`. The receipt records `backend="native"`, the
resolved device, `kernel` (`native-cpu-v1` or `native-cuda-v1`) and
`library_sha256`. Both libraries require explicit paths. Keep their files
immutable during a run and restart the process when replacing a build.

Before reserving a GPU, `library_digest("cuda:0", probe=False)` hashes the
configured file without loading the library. It cannot verify device
availability. After admission, `library_digest("cuda:0")` exercises a
two-node solve on that device. The first solve also performs this probe.
A successful probe is cached per loaded library and device in the process.

## Verification

In the installed science environment with Core, SciPy and Torch available,
run `OMP_NUM_THREADS=1 python -I tests/native_field.py` with
`WF_SOLVER_LIBRARY` set as above. It compares CPU results against Core
and a dense normal-equation solve and checks rejected inputs, device
selection, budget exhaustion and gauge handling. CPU parity supplies
no evidence of GPU execution.
