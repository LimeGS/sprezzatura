# 3 · Winding field equations and solvers

Understand the quadratic model, its gauge and the difference between a local update and global convergence.

## Why solve one system?

Consider two paths through a grid that start and end at the same nodes.
Noisy gradient measurements can give different sums along the paths.
For a scalar field, the terms at the intermediate nodes cancel.
Thus the two paths give the same net change.
The solver balances the conflicting measurements across the grid.

## From gradients to increments

Take a forward edge from node `i` to node `j` on axis `a`.
Let `sₐ` be the positive spacing on this axis in micrometres.
Let `g` be the raw gradient target and `u` the positive nodal weight.
The [grid operator](../ref/grid-operators.md) uses

```text
(DW)ₑ = Wⱼ − Wᵢ
tₑ    = sₐ · (gᵢₐ + gⱼₐ) / 2
vₑ    = (uᵢ + uⱼ) / 2
```

The quantities `tₑ` and `(DW)ₑ` are in raw field units.
The grid has no periodic boundary. An axis of length one contributes no edges.

For the quadratic model with simple equal-value node pairs, let `P` compute pair differences.
Let `λ` be their shared nonnegative penalty and `V = diag(v)`.
Before hard-value elimination, the objective and its normal equations are

```text
E(W) = Σₑ vₑ ((DW)ₑ − tₑ)² + λ ‖PW‖²
A    = Dᵀ V D + λ Pᵀ P
b    = Dᵀ V t
A W  = b
```

A positive reference weight penalizes deviations from the specified value at that node.
A [grouped observation](../ref/consensus.md) can instead share an unknown offset with other rows.

For a positive-mass group, calculate the weighted mean of the row errors.
Subtract this mean from each row error. Then square each difference.
Multiply each square by its row weight. Add these terms to get the group energy.
If you restrict the problem to one block, include the exterior contributions to this mean.

## Fix the gauge

Differences alone cannot distinguish `W` from `W + c` for any constant `c`.
An exact anchor can fix this freedom.
For the [resident CPU ABI](../ref/field-cpu.md), the caller must supply a valid gauge.
For a translation-invariant quadratic problem, the [native workflow](../ref/native-solve.md) supplies a zero reference at the first node.

As an illustration, use three nodes at X positions 0, 0.5 and 1 µm.
A target of 2 raw units per micrometre gives unit increments.
A hard value of 7 at the first node selects `[7, 8, 9]`.
A zero anchor selects `[0, 1, 2]`.
The two solutions fit the same edge data. To select the same location, use a different raw level for each solution.

## Choose the solver

**Preconditioned conjugate gradients (PCG).** First fix the gauge. Then eliminate hard values.
If the reduced quadratic system is positive definite, you can use PCG.

A [preconditioner](../explanation/field-preconditioners.md) changes how the iteration approaches its solution.
Jacobi uses a diagonal approximation. Multigrid methods also represent error on coarser scales.
Compare the results with the initial equations.

**Multiplicative Schwarz.** A [global disk sweep](../guides/field/native-sweeps.md) solves smaller systems with the latest exterior values held fixed.
Each window writes only its core.
A later window changes the exterior seen by an earlier window.
Thus a zero residual in each local solve does not guarantee a zero global residual.

**Nonquadratic relations.** A profiled Huber loss reduces the influence of large errors.
A squared lower hinge penalizes a violated lower bound.
For the resident relations solver, use the selected method to evaluate the original score.
One frozen linear system cannot replace that check.

**Unsigned arrival.** The [arrival solver](../guides/models/native-arrival.md) estimates travel cost from seeds across supported nodes.
If you reverse a director, the estimate stays the same.
Before you interpret the result, examine the seed assumptions and reachability.
Its stopping rule measures change between updates. The PCG criteria below apply only to the corresponding linear systems.

## Interpret the stopping decision

Let `r = b − A x` on the free nodes of the reduced quadratic system.
On each path the fixed values must agree exactly with the prescribed values.

| Path | Residual criterion |
| --- | --- |
| Ordinary resident PCG | `‖r‖₂ ≤ rtol · ‖b‖₂` for nonzero `b`. Use a scale of one for zero `b`. |
| Global disk sweeps | `‖r‖₂ ≤ rtol · ‖b‖₂`. For a zero right-hand side, the residual must be zero. |

If an eigenvalue is small, a small residual can occur with a large field error.
The optional certified resident path also compares a uniform algebraic error bound with `field_atol`.
This bound applies to the assembled problem.
An accurate solution can have a physically incorrect target.

Refer to the [solver code](../../engine/src/workflow/solve.cpp), [resident tests](../../engine/tests/solve.cpp),
[sweep tests](../../engine/tests/sweeps.cpp) and [exact pilot](../explanation/oracle.md).

Go to [field operation](../pipeline/field.md) or continue to [surfaces](surfaces.md).
