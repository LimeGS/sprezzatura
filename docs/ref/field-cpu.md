# In-memory CPU field solve

The [CPU field ABI](../../engine/include/wf/field.h) solves one nonperiodic
grid by preconditioned conjugate gradients (PCG). See the
[CPU contract](../specs/science.md#c-num-003-resident-cpu-field-solve).
`wf_field_solve_v1` uses FP64 Jacobi.
`wf_field_solve_preconditioned_v1` also accepts AMG, spectral, geometric and automatic
[preconditioners](../explanation/field-preconditioners.md). Each call owns its workspace
and returns an in-memory field. For durable sweeps over many grids see the
[block engine](field-dispatch.md).

The operator applies the [weighted grid](grid-operators.md) and
[grouped observations](consensus.md) directly. Jacobi storage scales with
nodes, edges, pairs, sparse rows and nonzeros. AMG additionally builds a
sparse matrix and hierarchy on the free nodes. The spectral policy needs
transform buffers and a compatible fixed mask.

## Input and gauge

Use `device = -1` with `libwf_solver`. Supply contiguous buffers in C order.
Keep the caller-owned buffers valid until return. Keep outputs disjoint
from each other and from inputs. Specify output capacity in doubles.

A node at `(z, y, x)` has index `(z * Y + y) * X + x`. Each node needs one
strictly positive weight, three XYZ gradient components and one fixed value.
Use NaN for free nodes. Spacing is positive and in XYZ order. A null
`initial` starts the free nodes at zero.

Each discrete pair adds the common nonnegative weight times the squared
difference. Duplicate pairs count independently and self-pairs vanish. Supply
the two reference arrays for a nodal penalty. For a uniform penalty, repeat
the scalar weight at each node. Omit the two arrays to disable this penalty.

Constraint rows use zero-based compressed sparse row (CSR) storage.
Order each row by strictly increasing column index.
Each observation has a target, nonnegative weight and signed 64-bit group.
Group -1 means an absolute row. Each nonnegative group fits one offset.

For a restricted block, shift the targets by the exterior field and keep
rows with zero local columns. They still affect group means.

The caller declares the gauge. The field ABI adds no implicit anchor.
Supply at least one hard value, positive reference weight or absolute
constraint witness. For a translation-invariant
problem following Core's zero-gauge convention, explicitly set `fixed[0] = 0`.

A constraint-only gauge requires a row sum distinguishable from zero or two distinguishable sums in a positive-mass group.
For the second case, the two rows must have positive weights. Gauge validation requires a detectable response to a
constant in the normal equations. An unresolved gauge fails the call.

For FP32 block solves, `wf_constraint_gauge_fp32_v1` checks the initial
coefficients against FP32 summation error and the curvature floor before
restriction. For example, the row `[1, -1 + 2^-30]` fixes the global offset
in FP64 and loses it in FP32. Artificial Dirichlet values on block borders
can hide this loss. Examine the complete archive first with
`sprezzatura.restrict.constant_gauge(rows, np.float32)`. The same check
covers groups whose distinct sums coincide after rounding.

## Stopping and output

[FieldSystem](../../engine/include/wf/field.hpp) eliminates hard columns from the
right-hand side, masks their equations and zeros their initial values.
The Jacobi inverse includes the grid, pair, reference and centered sparse
diagonals. Hard values are copied exactly into the returned field.

Let A and b denote the reduced operator and right-hand side. The ordinary
PCG test uses the Euclidean norm on free nodes.

```text
residual_scale = ||b||₂ if b ≠ 0, otherwise 1
residual_norm  = ||b − A x||₂
converged      = residual_norm ≤ rtol × residual_scale
```

If only the recurrence passes this threshold, PCG restarts with a recomputed residual. A zero budget checks the initial iterate.

Examine the return code before reading any output. A nonzero return indicates
invalid input, allocation failure or numerical breakdown. An optional
256-byte error buffer receives a diagnostic. A zero return includes budget
exhaustion. Gate publication on `report.converged` and compute relative
residual as `report.residual_norm / report.residual_scale`.

The native arithmetic checks reject nonfinite and subnormal operands or
operator results. CPU reductions rescale extreme norms and scalar products.
Reduction order can affect low bits and iteration counts relative to Core.
The ordinary stopping rule measures the algebraic residual.

## FP32 Jacobi

Request `wf_field_solve_fp32_v1` for mixed-precision Jacobi. Supply the same
double-precision input and output buffers. The CPU builds the reduced system
and inverse diagonal in FP64. It converts the operator weights, sparse
coefficients, Jacobi inverse and free initial values to FP32. The Krylov
vectors, matrix-free operator applications, step coefficients and vector
updates use FP32. Dot products and norms accumulate in FP64.

Each convergence decision uses a recomputed FP64 residual on the original system.
This includes the initial check after rounding the free iterate and the
last check on budget exhaustion. If only the FP32 recurrence meets the
target, the solver restarts from the recomputed residual. Free output values
are widened from FP32 and the initial FP64 anchors are restored exactly.

Use a tolerance attainable by the rounded field. A tighter target can consume
the full budget. The solve rejects an unrepresentable coefficient, loss of
the absolute constraint gauge, nonpositive curvature or subnormal arithmetic.
Use round-to-nearest with gradual underflow. Include both the FP64 validation
operator and the FP32 working set in memory estimates.

## Optional absolute field-error bound

In FP64, call `wf_field_solve_certified_v1` with a finite, positive
`field_atol` and a `wf_field_accuracy_v1` output. The solver uses the grid
and an anchor witness to bound the maximum algebraic error in field units.
It tightens the iteration threshold when needed, then encloses the physical
flux residual at the returned field with outward rounding.

Check `accuracy.accepted` before using a certified result. Acceptance
requires `report.converged` at `accuracy.threshold` and
`accuracy.error_upper <= field_atol`. A reported PCG residual of zero can
coexist with a nonzero physical flux residual after rounding.
An infinite bound supplies no finite guarantee. The bound covers this grid
and its declared objective. A checkpointed sweep needs its own verification
after storage encoding.

## Native check

```sh
cmake -S . -B build/field -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/field --target field_test --parallel 2
ctest --test-dir build/field --output-on-failure --no-tests=error -R '^field-solver$'
```

The [native tests](../../engine/tests/field.cpp) check a hand-reduced coupled
system at three budgets. Other cases cover anisotropic ramps, hard and soft
anchors, grouped exterior rows, invalid buffers and extreme FP64 scales.
One case checks a restart after rounding hides the true residual.

## Measure field construction

Use the matching native C SDK libraries and a private CT source recipe for
`scroll prepare`. Compare separate processes for the two builds. Use the
same input files, host, precision, solver settings and thread budget.

```sh
make bench-build BUILD=build/cpp
WF_FIELD_THREADS=4 build/benchmarks/fields --build build/cpp \
  --source /private/cpu-source.json --chunk 40 --local auto --repeats 3
```

The workflow timers cover the native prepare, solve and verify commands,
including process startup, hashes and publication. Each repetition has a new
temporary workspace. The total is the median of complete runs after one
warmup. The recipe controls this workflow, including devices and constraints.

The separate SDK measurements use only the prepared targets and weights,
one implicit zero anchor and no extra rows. The coarse sample takes every
second node on each axis and doubles the spacing. It measures a smaller
problem and does not replace the production coarse recipe. The optional
CPU Schwarz run uses the full grid with halo two and trilinear factor four.

After each grid solve, including warmup, the harness checks each output
and the anchor. The SDK recomputes the free residual at zero iteration
budget on the CPU. These checks run outside the grid timer.
`cpu_relative_residual` reports the final repetition.
Use `--policy geometric` to measure a V-cycle or `--device cuda:0` for
resident GPU timing with a matching CUDA build.

## Regular CPU grids

On supported x86-64 CPUs, FP64 Jacobi can evaluate the weighted seven-point
stencil in parallel. The fast path needs 4,096 or more nodes and an X extent of eight or more. It reads the validated edge weights. Reference terms,
pairs, sparse rows and paged operators keep the general path. Fixed nodes
are excluded from updates.

The solver folds fixed-size partial sums in
index order. A detected floating-point range exception restarts the checked
solver from its initial input. Each stopping decision uses a recomputed binary64 residual from the full operator.

`WF_FIELD_THREADS` sets a per-solve or per-CT-tile ceiling from 1 to 16.
The automatic ceiling is the smaller of four and the host thread count.
Small jobs can use fewer threads. Multiple CPU windows each have their own
ceiling. Large interior CT blocks still receive their full real halo.
