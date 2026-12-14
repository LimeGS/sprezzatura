# C++20 field solves

Include `wf/solve.hpp` and link `wf_workflow`. The entry points are in
`wf::flow`. All input arrays are caller-owned. A successful return from
`solve` can still report `converged == false`, for example after exhausting
the iteration budget. Check that flag and verify the saved field against
the same observations, geometry, options and constraints before reuse.

```cpp
using namespace wf::flow;
Observations input{
    {{1, 1, 3, 3}, {2,0,0, 2,0,0, 2,0,0}},
    {{1, 1, 3}, {1,1,1}},
    {{1, 1, 3}, {1,1,1}}
};
Geometry geometry{{0,0,0}, {0.5,1,1}};
SolveOptions options{.rtol = 1e-10, .field_atol = 1e-7};
auto result = solve_certified(input, geometry, options);
auto checked = verify_field(input, geometry, result.field, options);
// The zero gauge gives [0,1,2]. Both convergence flags should be true.
```

## Inputs

The shape is ZYX in contiguous C order. The last target axis stores XYZ
physical gradients. Geometry uses XYZ. Edges use the average of the two
gradients times the physical spacing and the average of the two positive
nodal weights. The binary support mask describes observed samples. Low
confidence and missing-data weights must already be encoded in the
positive weights. Every grid node participates in the equations.

Leave an optional array empty to omit it. A scalar has empty shape and
one value. The following fields belong to `Constraints`.

| Members | Meaning |
| --- | --- |
| `fixed` | Nodal hard values, NaN for free nodes |
| `initial` | Finite nodal warm start |
| `pairs`, `pair_weight` | Two flat node indices per row and one shared nonnegative weight for equalities |
| `reference`, `reference_weight` | Nodal targets with scalar or nodal nonnegative penalties |
| `nodes`, `coefficients` | Matching matrices of flat node indices and stencil coefficients |
| `indptr`, `lower_indptr` | Optional CSR offsets for flat node and coefficient vectors. Columns must be sorted and distinct within each row |
| `weights`, `targets` | Scalars or one value per stencil row, defaulting to 1 and 0 |
| `groups` | One integer per row. The default -1 is absolute. Nonnegative IDs fit one shared offset per group |
| `lower_nodes`, `lower_coefficients`, `lower_weights`, `lower_targets` | Ungrouped lower stencils. Penalize the squared positive part of target minus stencil value |

Duplicate slots on a row coalesce only when their sum is exactly
representable. Zero penalties are inactive. The quadratic gauge is a
hard zero at node 0 when no hard value, reference, or absolute stencil
contrast fixes the constant mode. The relations solver chooses the gauge
of each frozen system separately. Independent verification uses the gauge
of the original objective.

## Profiles

| `SolveOptions.method` | Supported settings |
| --- | --- |
| `pcg` | CPU float64 with Jacobi, AMG or spectral. CPU float32 and CUDA float32 or float64 use Jacobi. |
| `schwarz` | Resident CPU float64 with grid, pairs and hard anchors. Local Jacobi or AMG. Optional trilinear or aggregation coarse space. |
| `relations` | Resident CPU float64. Positive `robust_delta` selects profiled Huber loss on stencil observations. Lower stencils add squared hinges. |

`solve_schwarz` and `solve_relations` select the corresponding method.
Pass the selected method to `verify_field` as well. Schwarz uses `chunk`,
`halo`, `local_rtol`, `local_maxiter`, `restricted` and `reuse_local`.
Multiple tiles require a positive halo. Set `coarse_factor` to 0 to
disable the coarse space or at least 2 to enable it. `coarse_kind` and
`direct_coarse_limit` control the coarse solve. Spectral PCG needs a
supported hard-value mask. For relations, `iterations` counts outer
iterations and `maxiter` limits each inner solve. `outer_iterations`
sets the outer budget.

Use `cpu`, `cuda` or `cuda:N` as the SDK device. Recipes require an explicit
CUDA ordinal. Set `WF_CUDA_LIBRARY` to the native CUDA field library. The loader tests
one free equation on that device at the selected precision. Failures propagate
to the caller. A CPU-only build can verify CUDA results from host arrays.

## Checking a field

`verify_field` evaluates the original gradient in extended precision,
including group offsets, Huber scores and active lower bounds. It also
evaluates the gradient at zero free values with prescribed anchors to
obtain the residual scale. A zero scale becomes 1. Acceptance requires
exact hard values and a free gradient norm at most `rtol * scale`.
The overload taking only `rtol` checks the ordinary quadratic system.

A positive `field_atol` on a CPU float64 profile also requires an
outward-rounded uniform field-error bound at or below that tolerance.
`solve_certified` requires this setting. The optional `field_error_bound`
is NaN when disabled. A nonfinite bound cannot certify accuracy. The
persistent quadratic part must control the field, so an absolute Huber
observation or hinge alone cannot supply the required bound. Verification
does not advance the iterate.

## Prepared sessions

`prepare_rows(path, observations, geometry, constraints, spill)` writes a new
canonical WFROWS1 input. Existing paths are preserved. Positive group
members expand into weighted pairwise contrasts with a quadratic row
budget. A nonzero constant row, an embedded initial iterate or a lower
bound cannot be represented. Keep the mask and geometry with the run and
use a separate WFSEED1 for a warm start. This is a quadratic interchange
format. The spill flag raises the parser limits for paged sessions. The
source observation arrays still reside in memory during preparation.

The `workflow-solve` CTest exercises analytic fields, convergence failures,
modified saved fields, nonlinear objectives, certificates, prepared
round trips with both storage modes and rejection of unavailable CUDA.
It also runs 150 deterministic mixed grids through both the quadratic and
Huber plus hinge solvers and verifies each resulting field independently.
It does not establish CUDA numerical parity on real hardware.
