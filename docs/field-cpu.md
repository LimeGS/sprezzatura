# In-memory FP64 field solve

The [CPU field ABI](../engine/include/wf/field.h) solves one nonperiodic
grid by preconditioned conjugate gradients. `wf_field_solve_v1` uses Jacobi.
`wf_field_solve_preconditioned_v1` also accepts AMG and spectral
[preconditioners](field-preconditioners.md). Each call owns its workspace
and returns an in-memory field. For durable sweeps over many grids see the
[block engine](field-dispatch.md).

The operator applies the [weighted grid](grid-operators.md) and
[grouped observations](consensus.md) directly. Jacobi storage scales with
nodes, edges, pairs, sparse rows and nonzeros. AMG additionally builds a
sparse matrix and hierarchy on the free nodes. The spectral policy needs
transform buffers and a compatible fixed mask.

## Input and gauge

Use `device = -1` with `libwf_solver`. Supply contiguous buffers in C order.
A node at `(z, y, x)` has index `(z * Y + y) * X + x`. Every node needs one
strictly positive weight, three XYZ gradient components and one fixed value.
Use NaN for free nodes. Spacing is positive and in XYZ order. A null
`initial` starts the free nodes at zero.

Each discrete pair adds the common nonnegative weight times the squared
difference. Duplicate pairs count separately and self-pairs vanish. Supply
both reference arrays for a nodal penalty, repeating a scalar weight at
every node if needed. Omit both arrays to disable this penalty.

Constraint rows use zero-based CSR with strictly increasing columns per row.
Each observation has a target, nonnegative weight and signed 64-bit group.
Group -1 means an absolute row. Each nonnegative group fits one offset.
For a restricted block, shift the targets by the exterior field and retain
rows with zero local columns. They still affect group means.

The caller declares the gauge. Supply at least one hard value, positive
reference weight or absolute constraint witness. For a translation-invariant
problem following Core's zero-gauge convention, explicitly set `fixed[0] = 0`.
A constraint-only gauge requires a row sum distinguishable from zero or two
distinguishable sums within a positive-mass group, with positive weights
on both rows. The response to a constant must survive the normal equations.
An unresolved gauge fails the call.

## Stopping and output

[FieldSystem](../engine/include/wf/field.hpp) eliminates hard columns from the
right hand side, masks their equations and zeros their initial values.
The Jacobi inverse includes the grid, pair, reference and centered sparse
diagonals. Hard values are copied exactly into the returned field.

The scale is the Euclidean norm of the reduced right hand side, or one for
a zero right hand side. The solve accepts a field only if the recomputed
free residual norm is at most `rtol * residual_scale`. If the recurrence
passes this threshold but a fresh residual fails, PCG restarts with the
fresh residual. A zero budget checks the initial iterate.

Check the return code before reading any output. A nonzero return indicates
invalid input, allocation failure or numerical breakdown. An optional
256-byte error buffer receives a diagnostic. A zero return includes budget
exhaustion. Gate publication on `report.converged` and compute relative
residual as `report.residual_norm / report.residual_scale`.

The native arithmetic checks reject nonfinite and subnormal operands or
operator results. CPU reductions rescale extreme norms and scalar products.
Reduction order can affect low bits and iteration counts relative to Core.
The ordinary stopping rule measures the algebraic residual.

## Optional absolute field-error bound

On CPU, call `wf_field_solve_certified_v1` with a finite, positive
`field_atol` and a `wf_field_accuracy_v1` output. The solver uses the grid
and an anchor witness to bound the maximum algebraic error in field units.
It tightens the iteration threshold when needed, then encloses the physical
flux residual at the returned field with outward rounding.

Require `accuracy.accepted` before using a certified result. The residual
test must pass and `accuracy.error_upper` must be at most `field_atol`.
An infinite bound supplies no finite guarantee. The bound covers this grid
and its declared objective. A checkpointed sweep needs its own verification
after storage encoding.

## Native check

```sh
cmake -S . -B build/field -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/field --target field_test --parallel 2
ctest --test-dir build/field --output-on-failure --no-tests=error -R '^field-solver$'
```

The [native tests](../tests/native/field.cpp) check a hand-reduced coupled
system at three budgets, anisotropic ramps, hard and soft anchors, grouped
exterior rows, invalid buffers, extreme FP64 scales and a restart caused by
rounding away the true residual.
