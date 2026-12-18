# FP64 CPU field preconditioners

Use the [field SDK](../ref/field-sdk.md) with the matching host library. The
[CPU ABI](../../engine/include/wf/field.h) offers five policies through
`wf_field_solve_preconditioned_v1`. Existing callers of `wf_field_solve_v1`
keep the Jacobi policy. The native CUDA library supports Jacobi and FP64 geometric. An explicit request for
an unsupported policy or mask fails.

| SDK policy | Effective fixed nodes | Setup | Native block workflows |
| --- | --- | --- | --- |
| `jacobi` | Any valid gauge | Inverse free diagonal | CPU and CUDA |
| `auto` | Any valid gauge | Spectral on a constant grid with one anchor and no extra terms, otherwise Jacobi | Native CPU |
| `geometric` | Any valid gauge | Trilinear Galerkin V-cycle on free nodes | Native CPU and FP64 CUDA |
| `amg` | Any valid gauge | FP64 smoothed aggregation on free nodes | CPU |
| `spectral` | One node, exactly all six faces, or every node | Separable constant-weight Laplacian | Unavailable |

The [block engine](../ref/field-dispatch.md) accepts partial fixed faces and
rebuilds the local preconditioner for each solve. Select its local policy
with `preconditioner` in Core or `--preconditioner` in the CLI. The
optional coarse correction has a separate solver on the host.

Each policy changes the PCG iteration and preserves the original field
equation. The [resident CPU contract](../specs/science.md#c-num-003-resident-cpu-field-solve)
uses the same [true residual test](../ref/field-cpu.md) for all three policies.
Inspect `info["preconditioner"]`, `info["preconditioner_metadata"]` and
`info["converged"]` after every solve. A hard anchor retains its declared
value even if the iteration budget expires.

## Select a policy

This example uses one anchor. The unit-weight grid has a linear solution.

```python
import numpy as np
from sprezzatura.field import solve_field

shape = (3, 4, 7)
target = np.zeros((*shape, 3))
target[..., 0] = 1
fixed = np.full(shape, np.nan)
fixed.flat[0] = 2
for policy in ("spectral", "amg"):
    saved, info = solve_field(
        target, np.ones(shape), fixed=fixed, device="cpu",
        preconditioner=policy, rtol=1e-12,
    )
    assert info["converged"]
    np.testing.assert_allclose(
        saved, np.broadcast_to(np.arange(7) + 2, shape), atol=1e-9, rtol=0,
    )
```

## Spectral setup

For a point gauge, the solver balances the right-hand side at the anchor,
applies an orthonormal DCT-II and its transpose, and subtracts the anchor
value. Six prescribed faces use an orthonormal DST-I on the interior.
The eigenvalue denominator uses the mean nodal weight `alpha`. The receipt
reports `point`, `faces` or `all_fixed`. The native transforms use radix-2 FFTs
and Bluestein convolution for arbitrary lengths. The transform workspace
scales with the axis lengths. If the mask contains a partial face and matches none of the supported
cases, use Jacobi or AMG.

## AMG setup

Algebraic multigrid (AMG) builds a hierarchy on the free equations.

The solver removes fixed rows and columns, retains their diagonal edge
contributions and assembles pair, reference and sparse row terms. It
applies one symmetric V-cycle per iteration. When a signed Galerkin
operator has too few negative neighbours for another level, a positive
diagonal map terminates the cycle. The native hierarchy uses FP64.
Core's Torch hierarchy uses float32 during an FP64 solve. Compare fields
and recomputed residuals across implementations. Iteration counts can differ.

AMG setup bounds the sum of squared free row widths at 50 million
potential row-product entries. Setup fails above that limit. Weighted group
means include exterior-only rows. When group projections exceed 50 million potential
entries, the hierarchy uses the unprojected Gram matrix and reports
`projected_groups=False`. The residual always includes the full group
projection. Budget for the sparse matrix and hierarchy in addition to the
field buffers.

Run `python -I python/sprezzatura/tests/native_preconditioners.py` with the installed SDK,
Core and `WF_SOLVER_LIBRARY` set to the matching host build. The checks
include non-power-of-two transforms, grouped constraints, broad group
projection, prescribed masks, pair penalties and invalid device requests.

## Choosing a hierarchy

Use `auto` to avoid building a sparse hierarchy for a local window. One fixed
value, constant nodal weights and no pairs, reference or observation rows
permit the spectral inverse. Other systems use Jacobi. Explicit policies
remain available. A Schwarz coarse correction is independent of this choice.

The geometric cycle samples even nodes, omits fixed knots, restricts with
the transpose of trilinear interpolation and builds the Galerkin operator
at each level. The final unmatched sample extends the last knot. Each
retained coarse column has an injection row. A level that cannot reduce
uses a diagonal terminal solve. Up to 64 free nodes use Cholesky.
CPU levels use symmetric Chebyshev smoothing. CUDA levels use damped
Jacobi with the same spectral bound. The hierarchy is reused within the
solve. With local reuse enabled a Schwarz tile retains it across sweeps.

Assembly and sparse fill can dominate a small problem. Measure setup,
iterations and wall time on representative constraints before changing
a production recipe. A residual check cannot establish physical sheet quality.
