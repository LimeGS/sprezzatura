# Register and weld UV patches

Use [patches.hpp](../../../engine/include/wf/patches.hpp) to combine charts
from one source mesh. The C++ API accepts UV coordinates that you
already computed. It does not run a flattening executable or open a
historical checkpoint.

Use `sprezzatura assemble-patches --config charts.json --output result`,
`commands.assemble_patches` or the Studio operation `assemble-patches`.
Supply up to 256 triangular OBJ files with one UV per vertex. In Studio,
bind each mesh name to a revision. Supply one original vertex ID per local
vertex in file order. For example:

```json
{"schema":"patch-assembly-v1","world_unit_um":1,"charts":[
  {"mesh":"left.obj","source_ids":[0,1,3,4]},
  {"mesh":"right.obj","source_ids":[1,2,4,5]}
]}
```

Read `chart-0.obj`, `chart-1.obj` and `assembly.json`. The JSON file
lists seam links, pose fits and translations. The result reports the
component count and shared, unmatched and ambiguous edge counts.

## Prepare the charts

Create one `wf::flow::PatchChart` for each chart. Supply a triangular
mesh with one UV pair per vertex. In `source_ids`, give the original
vertex index for every local vertex. Keep the same XYZ values at all
copies of a source vertex. Use matching units for XYZ and UV.

```cpp
#include "wf/patches.hpp"
#include "wf/mesh.hpp"

void prepare(std::vector<wf::flow::PatchChart>& charts) {
    auto result = wf::flow::assemble_patches(charts);
    auto candidate = charts;
    for (std::size_t i = 0; i < candidate.size(); ++i) {
        candidate[i].mesh.uv = result.uv.at(i);
        wf::flow::check_chart(candidate[i].mesh);
    }
    charts.swap(candidate);
}
```

The default is one micrometre per unit. Pass `9.6` as the second
argument for historical L2 coordinates. The scale controls the seam
regularization. It does not convert your coordinates.

## Inspect the fit

Use the stages below to check one component or diagnose a rejected weld.

1. Call `seam_links(charts)`. A pair of boundary edges must have the
   same original IDs in reverse order and matching XYZ. Coincident
   positions alone cannot join charts. Inspect the counts of shared,
   unmatched and ambiguous edges.
2. Call `fit_poses(charts, links.links, component)` with the chart
   indices of one connected component. The chart with the lowest index
   stays fixed. A spanning tree favours the longest seams. A weighted
   Gauss–Newton refinement uses up to 48 samples per link and a line
   search. Check `initial_cost`, `cost`, `iterations` and `converged`.
3. Call `seam_targets(charts, links.links, fit)`. This operation groups
   linked vertices at junctions. It adjusts their average positions to
   retain the edge vectors of the charts. The result maps chart indices
   to local vertex indices and target UV pairs.
4. Call `weld_chart(mesh, pose, targets)` for each chart. The pose stores
   the rotation in radians followed by the U and V translations. The
   function keeps seam targets fixed. A cotangent Laplacian extends
   the displacement into the interior. Faces with zero UV area do not
   contribute to the solve. An unanchored active component fails when
   another component has fixed targets.

The combined call runs these steps on each connected component. It rejects
a registration that fails to converge in 200 iterations. It places separate
components side by side in input order. The returned `translations` are
the additional placement offsets. The returned `uv` already includes them.
The inputs stay unchanged.

The native implementation uses Cholesky factorization for up to 192
unknowns. Larger systems use sparse conjugate gradients with a diagonal
preconditioner. A failed solve stops the operation. Floating-point results
can differ from historical sparse direct solves.

Inspect the layout before rendering. A per-chart check cannot detect
overlap between charts. A low seam cost cannot establish physical sheet
continuity. Keep the original vertex and face identifiers for later review.

See the [native tests](../../../engine/tests/patches.cpp) for a four-chart junction,
unit scaling, sparse solves and rejection cases.
