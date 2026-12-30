# Native field operators

Link the C++20 CMake target `wf_cpu` and include `wf/grid.hpp`. The API
uses binary64 with round-to-nearest, ties-to-even. Shapes use ZYX order.
Index `(z*Y + y)*X + x` addresses the scalar field and the nodal weights.
Coordinates, spacing and physical gradient targets use XYZ order.

See the [grid contract](../specs/science.md#c-num-001-grid-operators-and-physical-sampling) for acceptance cases.

## Weighted field

`wf::GridOperator(shape, weights, pairs, lambda)` builds the unanchored
operator from the historical Core field implementation. It keeps edge
weights and nontrivial pairs. It borrows inputs for the duration of each call.
Output vectors are independent. The span returned by `edge_weights()`
belongs to the operator. The working set is resident.

Let D map nodes to forward differences. Let P map each pair to its endpoint
difference. Let w contain edge weights and t contain the target increments.
The mathematical operator and right-hand side are

```text
A = Dᵀ diag(w) D + lambda Pᵀ P
b = Dᵀ diag(w) t
```

Use one physical length unit for coordinates and spacing. Supply gradient
components in field units per unit length. Multiplication by the step
converts gradients into increments in field units.

- `gradient(x)` returns forward index differences on nonperiodic edges. The
  order is Z, Y, X, with ascending lower-node indices in each axis.
  Singleton axes have no edges. `adjoint(flux)` applies the transpose.
- Edge weights are the arithmetic means of positive endpoint weights.
  `matvec(x)` applies the positive semidefinite weighted Laplacian and
  the pair penalty. An undirected pair contributes lambda times the
  endpoint difference with opposite signs. Duplicates count individually.
  Self-pairs vanish. `diagonal()` includes the two terms.
- `rhs(target_xyz, spacing_xyz)` averages the two physical gradient
  targets along each edge. It multiplies the mean by the positive spacing on that axis and the edge weight.
  Then it applies the adjoint.

The graph has no gauge or reference term. A constant field lies in its null
space. Supply a [gauge](field-cpu.md#input-and-gauge) to solve the system.
The existing WFROWS1 solver and its persisted state are unchanged.
Invalid shapes, indices and signs raise `std::invalid_argument`. Arithmetic
uses the native solver's overflow and underflow checks.

## Physical interpolation

`wf::PhysicalGrid{shape, origin, spacing}` implements the historical
point and constraint stencils one XYZ point at a time. Each axis requires a minimum of two nodes and a final index at most
`2^53`. A point outside the physical domain, a nonfinite point, or missing
support for a nonzero corner gives `std::nullopt`. The optional boolean
mask is flat ZYX. The last grid node uses the preceding cell. A physical
point one representable step outside the boundary stays invalid.

`point_stencil` returns eight flat indices and coefficients, with Z as
the fastest corner bit. `interpolate` uses these coefficients and returns
`std::nullopt` for a nonfinite contributing field value or result.
`constraint_stencil` uses the binary64 `2^-53` lattice.
It keeps at least one unit per positive coefficient and assigns the remainder to the first largest corner. This gives an exact unit sum for observation rows.

## Reproduction

Run from the repository root. The CTest suite requires no Python. The
last command needs the SDK test environment with NumPy and SciPy.

```sh
cmake -S . -B build/grid -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/grid --target grid_test wf_solver --parallel 2
ctest --test-dir build/grid --output-on-failure --no-tests=error -R '^grid-operators$'
"$SCIENCE_PYTHON" -I python/sprezzatura/tests/native_grid.py build/grid/grid_test
```

The C++ tests cover the adjoint identity, hand-calculated pair and edge
contributions, singleton dimensions, malformed inputs, mask support,
translated boundaries and normalization. The differential test checks exact
array equality against the independent dense oracle on a nonuniform
anisotropic fixture. It also compares
[consensus and two block restrictions](consensus.md) against the dense
oracle and pair formulation. These checks do not certify a full solver,
mixed precision or a hardware backend.
