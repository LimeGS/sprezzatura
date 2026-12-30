# Native FP64 grids

Use the matching installed SDK and a trusted shared library from the same
build as [the CPU solver](sdk.md#in-process-cpu-solve). The binding uses
standard-library `ctypes` and releases the Python global interpreter lock
for native calls. It copies
Python inputs to private native buffers and returns immutable tuples.

```python
import os
from sprezzatura.grid import GridOperator, PhysicalGrid

library = os.environ["WF_SOLVER_LIBRARY"]
shape = (2, 2, 2)
field = tuple(range(8))
spacing = (1.0, 2.0, 3.0)
op = GridOperator(shape, [1.0] * 8, pairs=[(0, 7)], pair_weight=0.25, library=library)
gradient = op.gradient(field)
transpose = op.adjoint(gradient)
diagonal = op.diagonal()
weighted = op.matvec(field)
rhs = op.rhs([(1.0, 0.0, 0.0)] * 8, spacing)

grid = PhysicalGrid(shape, (0.0, 0.0, 0.0), spacing, library=library)
samples = grid.sample(field, [(0.5, 1.0, 1.5), (2.0, 0.0, 0.0)])  # (3.5, None)
```

The [operator definitions](grid-operators.md) specify the difference
operator, edge weights, right-hand side and physical coordinates.
Shapes use ZYX order. Fields, positive nodal weights and optional boolean
support are flat with X fastest. Pair endpoints are zero-based flat node
indices and share a nonnegative weight.

The unanchored operator caches its
edge weights and pairs in native memory. Gradient and adjoint use unweighted
differences with edges ordered by Z, Y, X then increasing low index. The
`edge_weights` property uses that order. Matvec and diagonal include the
weighted edge and pair contributions. RHS takes one physical XYZ gradient
triple per node and the corresponding positive XYZ spacing.

Physical grids require a minimum of two nodes per axis. Coordinates and origin
use the same units as spacing. Both `point_stencil` and `constraint_stencil`
return eight (index, coefficient) pairs in native corner order, including
zero weights. Z is the fastest corner bit.

The constraint version normalizes the coefficients to exact
unit sum on a binary lattice. Outside points and missing positive-weight
corners yield `None`. Interpolation also yields `None` if a contributing
field value is nonfinite. Prefer `sample` over repeated `interpolate` calls to
copy the field only once per batch.

The [v1 C interface](../../engine/include/wf/grid.h) takes explicit counts and
caller-owned outputs. Destroy an operator once after all readers finish.
The C stencil call returns 2 for an uncovered point.

The batch sample call
sets `valid=0` and `value=0` for that point. Check validity before interpreting
a zero. Status 1 indicates a native error. Discard the outputs on error.
Native validation errors raise `EngineError` in Python. The operators use
no solver workspace and make no files.
