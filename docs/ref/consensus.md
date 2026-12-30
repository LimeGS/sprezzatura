# Weighted sparse constraints on CPU

[ConsensusOperator](../../engine/include/wf/consensus.hpp) implements the
quadratic consensus objective. It owns the input rows. A row describes a sparse linear observation, its
nonnegative weight and a target. Supply a signed 64-bit group per row.
A nonnegative identifier shares a fitted offset with all rows of that group.
An omitted group vector or a group of -1 fixes the corresponding offset at zero.

```cpp
#include "wf/consensus.hpp"

const std::vector<wf::Row> samples{
    {2, 0, {{0, 1}}},
    {1, 0, {{1, 1}}},
    {3, 1, {{0, 1}}},
};
const std::vector<std::int64_t> groups{7, 7, -1};
const wf::ConsensusOperator op(2, samples, groups);
const wf::Vector field{1, 4};
auto r = op.residual(field);   // {-1, 2, 0}
auto value = op.energy(field); // 6
auto b = op.rhs();             // {3, 0}
const std::vector<std::size_t> block{0};
auto local = op.restrict(block, field);
auto local_b = local.rhs();    // {3 + 8/3}, including the observation at node 1
```

## Group projection

Let A denote the observation matrix, w the row weights and t the targets.
For row values v, define m(v) per group as `sum(w v) / sum(w)`.
Absolute rows and zero-mass groups use zero. The following identities
define the [quadratic consensus contract](../specs/science.md#c-num-002-quadratic-consensus-and-restriction).

| Operation | Mathematical result |
| --- | --- |
| `apply(x)`, `adjoint(v)` | A x, Aᵀ v |
| `center_weight(v)` | C v = w (v − m(v)), with elementwise multiplication |
| `matvec(x)`, `rhs()` | Aᵀ C A x, Aᵀ C t |
| `residual(x)` | r = (A x − t) − m(A x − t) |
| `energy(x)` | sum(w r²), without a factor of one half |

The diagonal includes the contribution of shared nodes after grouping.
The CPU adjoint uses compensated FP64 summation in row order. The paged
solver carries the correction for each node across page boundaries.
This requires one additional FP64 value per node in the active window.

The C++ and Python call `residual(x, center_weights)` and the C function
`wf_consensus_residual_v1` replace the weights
in the mean for one evaluation. Pass one finite nonnegative value
per row. A zero sum leaves the group residuals uncentered. The call
leaves the stored weights and subsequent energy evaluations unchanged.

## Evaluate a saved field

Use `sprezzatura consensus --config sample.json --output new-result` or
`commands.consensus(config="sample.json", output="new-result")`.
The C and C++ SDKs accept the same command words. Studio accepts
`operation: "consensus"` in `start_engine_run`. Bind each file name to
one revision of the project. The recipe has this form:

```json
{"schema":"consensus-v1","field":"field.npy","constraints":"rows.npz","center_weights":"center.npy"}
```

Supply a numeric ZYX field and the [stencil archive](native-solve.md).
The optional `center_weights` array has shape `[rows]`. The native worker
writes the FP64 vector `residual.npy` in row order.

The result reports
`rows`, `residual_sha256` and the energy with the stored weights.
Invalid inputs fail before publication. This evaluation has no continuation.
The [installed fibre comparison](../guides/field/native-field-inputs.md#compare-with-the-installed-sdk) checks the two
residual forms against Core at the same field.

Restriction uses the supplied local node order. Exterior contributions from
the previous global field shift targets by `−A_exterior x_previous`. An entirely exterior row still
participates in the mean. This makes a block update depend on all observations
in a group, even when they share no interpolation nodes. Rebuild the restriction
when the exterior field changes.

The operator handles sparse group identifiers without expanding groups into
pairs. Matrix products use storage proportional to the input rows and terms,
the output and the row values. Restriction requires an addressable global
field. The operator follows the native checked FP64 arithmetic policy and
rejects nonfinite or subnormal arithmetic and inexact duplicate coefficients.
This API covers in-memory quadratic constraints. The persisted WFROWS1 format,
solver selection and historical robust objectives remain unchanged.

## Python and C interfaces

Use the matching solver library from the [SDK build](sdk.md#in-process-cpu-solve).
The Python constructor takes a node count, compressed sparse row (CSR)
offsets, column indices, coefficients and one weight and target per row.
Omit groups for absolute observations.

```python
import os
from sprezzatura.consensus import ConsensusOperator

op = ConsensusOperator(
    2, [0, 1, 2, 3], [0, 1, 0], [1, 1, 1],
    weights=[2, 1, 3], targets=[0, 0, 1], groups=[7, 7, -1],
    library=os.environ["WF_SOLVER_LIBRARY"],
)
field = [1, 4]
residual = op.residual(field)
block = op.restrict([0], field)
block_energy = block.energy([1])
```

To reuse validated constraint rows, pass an object with a CSR matrix to
`ConsensusOperator.from_constraints(constraints, library=path)`. The SDK copies the
CSR inputs once into an immutable native operator. Each product converts its
own vector.

A restricted operator owns its rows independently. The
[C interface](../../engine/include/wf/consensus.h) uses caller-owned buffers
and one release per successful creation or restriction. Supply one group
per row in C. Only empty data buffers can be null. Provide a 256-byte
error buffer. A failed constructor or restriction returns a null handle.

After a failed evaluation, read only the error buffer.
Do not free a handle while another thread uses it.

## Installed CPU comparison

Build both `grid_test` and `wf_solver` in the same directory. Use the scientific
environment with the matching SDK installed.

```sh
cmake -S . -B build/grid -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/grid --target grid_test wf_solver --parallel 2
"$SCIENCE_PYTHON" -I python/sprezzatura/tests/native_grid.py build/grid/grid_test
```

The fixture uses an independent dense calculation in FP64 for comparison.
It compares sparse products, centered weights, the normal matrix, the diagonal, the right hand side and residuals. The dense calculation expands each group into weighted pair differences. It checks
the energy, each matrix column and the right hand side before and after
restriction. Two exterior fields exercise a group member with no local nodes.

A zero-mass group, a singleton and an absolute observation share the same
fixture. All comparisons use exact equality on small dyadic inputs. This covers
the quadratic CPU operator only.
