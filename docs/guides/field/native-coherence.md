# Compile fibre and separation constraints in C++

Use the C++ API in `wf/coherence.hpp` to turn observed polylines into
sparse constraints. The API accepts physical coordinates. It does not
infer sheet order from geometry.

## Compile observations

Use the same geometry for compilation and the field solve. The shape has
Z, Y, X order. Points, origin and spacing have X, Y, Z order. The example
uses micrometres. Set `voxel_mm` to the number of millimetres per coordinate
unit. Use 0.001 for micrometres.

```cpp
#include "wf/coherence.hpp"
#include <array>

using namespace wf::flow;

Constraints example() {
    CoherenceGrid grid{{{4, 4, 4}, {0, 0, 0}, {1000, 1000, 1000}}};
    std::array fibres{
        FibreTrace{1, {{100, 1000, 1000}, {2100, 1000, 1000}}}
    };
    auto fit = compile_fibres(fibres, grid, 0.001);
    return coherence_constraints(fit.consensus);
}
```

The optional `support` and `charts` spans borrow contiguous flat arrays.
Keep both available for the duration of the call. A positive interpolation
weight requires support at that corner. All such corners must have the
same nonnegative chart label. Use `break_before[i]` to start a new segment
at point `i`. Leave the vector empty if there are no explicit breaks.

The compiler checks cell boundaries and midpoints on each edge when
support or charts are present. It repeats this check after resampling.
A segment needs at least two points and positive length. The default
sampling pitch is 0.15 mm. Compilation fails if no usable pairs remain.

Select one of the two results.

- `fit.consensus` contains an observation for each sample. Trapezoidal
  weights measure length in millimetres. The solver fits one common
  offset per segment.
- `fit.pair` contains up to eight pairs per segment. The minimum distance
  along the segment is the smaller of 0.3 mm and the segment length.
  The fibre ID seeds PCG64. Selection uses linear auxiliary space.

    The initial pair weight is 0.1. If both traces are positive, the compiler
    scales the weights to match the trace of the nearest-node pairs.
    Otherwise it keeps the original weights.

Examine `fit.audit` for retained IDs, unsupported points, unusable fibres,
pair endpoints, segment counts and the measured trace scale. These values
describe the supplied observations. They cannot establish that the samples
belong to one physical turn.

## Add directed separation

Each `SeparationRelation` declares a positive minimum difference in sheets.
The solver penalizes a shortfall of `field(b) - field(a)` below
`min_difference_sheets * sheet_step`. Supply a positive `sheet_step` in
field units per sheet. Directed cycles fail compilation.

| Field | Accepted declarations |
| --- | --- |
| `authority` | `prediction_geometry_not_physical_truth` or `controlled_synthetic_truth` |
| `order_authority` | `declared_reference_prior_not_truth` or `controlled_synthetic_truth` |

Call `compile_separation(relations, grid, sheet_step)` and pass its result
as the second argument of `coherence_constraints`. The resulting object
owns the sparse arrays. Use `SolveOptions::method = "relations"` for
lower bounds. Examine convergence with `verify_field`.

Run `ctest --test-dir build -R '^workflow-coherence$' --output-on-failure`
to check pair selection, interpolation, support boundaries, trace matching,
provenance checks, cycle detection and the field solve.
