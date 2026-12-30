# Bounded extraction along Z

Add `"slab_cells": 16` to the `surface` object in a
[native workflow](../../tutorials/native-workflow.md) with at least 17 Z planes.
The recipe accepts integers from 1 through `Z - 1`. The optional
[turn](native-turn.md) settings use the same depth as ordinary level
extraction. A count of one is useful when a slice has many XY samples.

The C++20 entry point in [wf/slabs.hpp](../../../engine/include/wf/slabs.hpp)
also accepts scalar [NPY or Zarr v2 volumes](../../ref/native-arrays.md) directly.
For a positive depth, the current [C++ loop](../../../engine/src/workflow/slabs.cpp)
limits the last slab to the remaining cells. A caller can read
a [saved sweep](../field/native-sweeps.md) with the original observed mask.
The example assumes the matching field, mask and calibration are available.

```cpp
#include "wf/slabs.hpp"
#include "wf/mesh.hpp"

void export_plane(const wf::flow::Path& field, const wf::flow::Path& observed,
                  const wf::flow::Geometry& calibration, double level) {
    auto mesh = wf::flow::extract_slabs(field, observed, calibration, level, 16);
    wf::flow::write_obj("sheet.obj", mesh);
}
```

For full support, pass an empty mask path. Otherwise, supply a binary
mask with the same ZYX shape as the field. For turns, pass
the sheet step in field units and `TurnOptions` after the slab depth. The level
argument then specifies the signed integer turn. Direct callers own source
immutability, receipt validation and publication.

## Welding and support

A slab owns each cell whose lower Z plane falls in its half-open
interval. It reads one extra plane for the top of the last cell. Each
crossing carries a pair of global lattice node IDs. An exact hit on
a node uses that ID twice.

The next slab reuses all keys on its first
plane. No distance threshold can merge nearby sheets. A cell is eligible
only when all eight corners have support. Slabs with no crossings are
valid when some other slab contributes faces.

Global Z indices determine interpolation coordinates, umbilicus
positions, signed angles and branch cuts. The resident and file-backed
paths visit the same tetrahedra in the same order. They apply the same
orientation and topology checks to the completed indexed mesh.

The optional signed cut recovery and [turn stitching](native-stitch.md)
read one original Z plane per requested projection row and check the
support of that plane. Pass an optional `SlabGuardOptions` to `extract_slabs`,
`recover_turn_cut`, `recover_turn_neighbors` and `stitch_turns` to apply
`guard_surface_cells` across slab Z boundaries. Each slab checks one adjacent
plane above and below its boundary so excised nodes match resident extraction
exactly. Adjacent signed charts must meet the same monotonicity and normal
tests as the resident path.

## Resource limits and verification

The field working set per scalar input is at most
`(slab_cells + 1) × Y × X` decoded values, subject to the
[resident array limit](../../ref/native-arrays.md). Each value
uses eight bytes. When `min_target_cosine` is set, the `[Z, Y, X, 3]` target
crop reads `3 × (slab_cells + 1) × Y × X` values under the same limit. Budget
also for mask, Zarr chunk decoding, per-slab intersection keys and mesh
construction. The mesh, topology checks, projection grids and final rendered
product still have resident limits.

The extractor supports up to 1,000,000 vertices and 2,000,000 triangles.
The [native algorithm](native-mesh.md) uses conforming tetrahedra.
Equality to the resident implementation does not imply a Lewiner
triangulation.

The [native tests](../../../engine/tests/slabs.cpp) use oblique planes, integer levels and tilted spirals in both winding directions.
They compare vertices, face indices, masks, guarded boundaries, seam recovery and orientation.
They also check unsupported regions, malformed late inputs and truncated Zarr chunks. The fixtures compare vertex values and ordered face indices
exactly. They do not establish file-byte equivalence for other inputs.

A separate Release probe streams 16,385 × 64 × 64 Zarr nodes
under a 128 MiB address-space limit on Linux. It reuses a zero chunk
by hard link and checks a single planar surface on the last interval.

```sh
(ulimit -Sv 131072 && build/engine/tests/workflow_slabs_test --capacity)
```

The probe measures the working-set boundary with synthetic data. It
does not establish full-scroll topology or throughput.
