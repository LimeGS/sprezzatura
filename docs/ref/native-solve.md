# C++20 field solves

Include `wf/solve.hpp` and link `wf_workflow`. The entry points are in
`wf::flow`. The caller owns all input arrays. Keep them valid until return.

If the iteration budget expires, `solve` can return `converged == false`.
Examine that flag. Before reuse, verify the saved field against the same
observations, geometry, options and constraints. Invalid input, unsupported
profiles and backend errors raise exceptions.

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
physical gradients. Geometry uses XYZ. Each edge target equals the average
endpoint gradient component times the positive physical step along that axis.

Each edge weight equals the mean of the two positive endpoint weights.
The binary support mask describes observed samples. Encode low confidence
and missing data in the positive weights. Each grid node participates in
the equations.

Leave an optional array empty to omit it. A scalar has empty shape and
one value. The following fields belong to `Constraints`.

| Members | Meaning |
| --- | --- |
| `fixed` | Nodal hard values, NaN for free nodes |
| `initial` | Finite nodal warm start |
| `pairs`, `pair_weight` | Two flat node indices per row and one shared nonnegative weight for equalities. The weight defaults to 3 |
| `reference`, `reference_weight` | Nodal targets with scalar or nodal nonnegative penalties |
| `nodes`, `coefficients` | Matching matrices of flat node indices and stencil coefficients |
| `indptr`, `lower_indptr` | Optional compressed sparse row (CSR) offsets for flat node and coefficient vectors. Each row uses sorted, distinct columns |
| `weights`, `targets` | Scalars or one value per stencil row, defaulting to 1 and 0 |
| `groups` | One integer per row. The default -1 is absolute. Nonnegative IDs fit one shared offset per group |
| `lower_nodes`, `lower_coefficients`, `lower_weights`, `lower_targets` | Ungrouped lower stencils. Penalize the squared positive part of target minus stencil value |

Only fixed-width stencils permit duplicate slots. The workflow coalesces
them only when their sum is exactly representable. Zero penalties are inactive.
If no hard value, reference or absolute stencil contrast fixes the constant
mode, the quadratic workflow fixes node 0 at zero. The relations solver chooses the gauge
of each frozen system independently. Independent verification uses the gauge
of the initial objective.

For a native recipe, add `indptr_v1` to a `constraints` or `lower` NPZ
archive to select CSR. Supply integer vectors `nodes` and `indptr_v1` and
a matching flat vector of `coefficients`. Offsets MUST start at zero,
increase or stay equal and end at the length of `nodes`. Each row MUST
contain at most 65,536 strictly increasing flat node indices. Empty rows
are valid.

The two archives require `weights` and `targets`. Only `constraints`
requires `shape_zyx` and `groups`. Omit `indptr_v1` for rectangular slots.
Lower bounds require the relations solver.
Group labels in these archives MUST be signed 64-bit values from `-1`
through `2^63-1` that convert to binary64 exactly.

For example, `2^54`
is valid. The reader rejects `2^54+1` before two labels can merge.

## Profiles

For resident solves, select `native-v1` or `python-v1` through
`wf_solver_profile_v1`, `SolveOptions::profile`, Python `field.solver_profile`
or `solver.profile` in a recipe. Set explicit overrides after loading
the profile. Omitting the profile keeps each interface's legacy defaults.
Persistent sessions reject resident profiles.

A returned field can be an
approximation. Examine `converged` before accepting it. For relations,
`outer_iterations` counts outer updates and `inner_iterations` counts the
last inner solve. `iterations` keeps its initial unit in each adapter.
Python uses `last_inner_solve`. The recipe and C++ use outer updates.

The C function `wf_relations_solve_history_v1` can fill one count per
outer update. C++ returns the counts in `Solution::inner_history`.
Python exposes `outer_history[i]["inner_iterations"]`. Python and the
recipe report their sum as `total_inner_iterations`. The recipe includes
`inner_history` through 4096 updates. A longer successful solve writes
the counts to `field/data/inner_history.npy` as signed 64-bit integers.

The defaults in `wf/workflow.hpp` select CPU `float64` Jacobi PCG,
`rtol=1e-8` and `maxiter=4000`. The relative tolerance is positive.
By default, `field_atol=0` disables the extra accuracy test and
`robust_delta=0` selects quadratic observations.

| `SolveOptions.method` | Supported settings |
| --- | --- |
| `pcg` | CPU float64 with Jacobi, AMG, spectral, geometric or auto. CUDA float64 with Jacobi or geometric. Float32 uses Jacobi. |
| `schwarz` | Resident CPU float64 with grid, pairs and hard anchors. Local Jacobi, AMG, geometric or auto. Optional trilinear or aggregation coarse space. |
| `relations` | Resident CPU float64. Positive `robust_delta` selects profiled Huber loss on stencil observations. Lower stencils add squared hinges. |

`solve_schwarz` and `solve_relations` select the corresponding method.
Pass the selected method to `verify_field` as well. Schwarz uses `chunk`,
`halo`, `local_rtol`, `local_maxiter`, `restricted` and `reuse_local`.
Multiple tiles require a positive halo.

Set `coarse_factor` to 0 to
disable the coarse space. To enable it, use a value of 2 or more. `coarse_kind` and
`direct_coarse_limit` control the coarse solve. Spectral PCG needs a
supported hard-value mask.

For relations, `iterations` counts outer
iterations and `maxiter` limits each inner solve. `outer_iterations`
sets the outer budget from 1 through 1,000,000. The default is 20.

The five-argument C++ `solve_schwarz` overload reports the iteration
and relative residual from iteration zero. Returning a nonzero integer
stops the solve and returns `std::nullopt`. Exceptions propagate to the
caller. A resident workflow that observes a stop during Schwarz keeps
the `prepare` stage. Resume restarts the field solve from its input.

The default Schwarz settings use `chunk=32`, `halo=4`,
`local_rtol=1e-3`, `local_maxiter=4000`, `restricted=false` and
`reuse_local=true`. The coarse settings default to `coarse_factor=0`,
`coarse_kind="trilinear"` and `direct_coarse_limit=200000`.

Use `cpu`, `cuda` or `cuda:N` as the SDK device. In the C++ API, `cuda`
selects ordinal zero. Recipes require an explicit CUDA ordinal. Use a
nonnegative decimal ordinal without leading zeros.

For CUDA solves, set
`WF_CUDA_LIBRARY` to the native CUDA field library. The loader tests one
free equation on that device at the selected precision. Failures propagate
to the caller. A CPU-only build can verify CUDA results from host arrays.

## Checking a field

`verify_field` evaluates the gradient of the original objective in extended precision,
including group offsets, Huber scores and active lower bounds. It also
evaluates the gradient at zero free values with prescribed anchors to
obtain `rhs_norm`. The `scale` equals `rhs_norm` when positive and 1 otherwise.
Acceptance requires exact hard values and a free gradient norm at most
`rtol * scale`.
The overload taking only `rtol` checks the ordinary quadratic system.

A positive `field_atol` on a CPU float64 profile also requires an
outward-rounded uniform field-error bound at or below that tolerance.
`solve_certified` requires this setting. The optional `field_error_bound`
is NaN when disabled. A nonfinite bound cannot certify accuracy. The
bound requires the persistent quadratic part to control the field.

An absolute Huber observation or hinge alone cannot supply this bound. Verification
does not advance the iterate.

## Prepared sessions

`prepare_rows(path, observations, geometry, constraints, spill)` writes a new
canonical WFROWS1 input. Existing paths are preserved. Positive group
members expand into weighted pairwise contrasts with a quadratic row
budget. A nonzero constant row, an embedded initial iterate or a lower
bound cannot be represented.

Keep the mask and geometry with the run and
use a separate WFSEED1 for a warm start. This is a quadratic interchange
format. The spill flag raises the parser limits for paged sessions. The
source observation arrays still reside in memory during preparation.

The `workflow-solve` CTest exercises analytic fields, convergence failures,
modified saved fields, nonlinear objectives and certificates. It checks
prepared round trips with the two storage modes and rejection of unavailable CUDA.
It also runs 150 deterministic mixed grids through both the quadratic and
Huber plus hinge solvers and verifies each resulting field independently.
It does not establish CUDA numerical parity on real hardware.
