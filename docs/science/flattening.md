# 5 · From a curved mesh to a CT image

Follow a point from the surface through a flat map and back into the acquisition volume.

## Assign plane coordinates

A chart gives each mesh vertex two plane coordinates, U and V.
For a curved patch to fit the plane, a stretch or a cut can be necessary.
A cut can give one XYZ point more than one UV position.
If a seam duplicates vertices, keep the [parent vertex mapping](../guides/surfaces/native-disk.md).

**Least squares conformal mapping (LSCM)** fits a map that favors local angles.
The regular CPU implementation fixes two boundary vertices for each open component.
It restores the total unique edge length with a scale for each chart.
This global scale does not guarantee local lengths.

**Scalable locally injective mappings (SLIM)** can refine a seed.
For the [native symmetric Dirichlet profile](../guides/surfaces/native-slim-cpu.md),
let `A` denote each triangle's XYZ area and `s₁, s₂` its positive local singular values.
The area-weighted energy uses

```text
E = Σ 2A (s₁² + s₂² + 1/s₁² + 1/s₂²) / Σ A
```

An isometry keeps the lengths in the two principal directions and gives energy 8.
Large stretch and severe compression each increase the energy.
The solver limits the step to avoid face collapse and checks trial energies.
A small improvement can stop the solver before the chart satisfies the distortion limit.

**Fibre-aligned flattening** uses local fibre frames to add a directional objective.
Examine the [orientation and stretch measures](../guides/surfaces/native-sheet-extract.md) together.
A low orientation error alone can coexist with high stretch.

## Read the geometry checks

For the ordinary CPU chart, the singular values of the UV-to-world Jacobian express principal length ratios.
The per-face distortion is `max(abs(s₁ − 1), abs(s₂ − 1))`.
The [chart validator](../guides/surfaces/native-mesh.md) uses a nominal 2% limit at the 95th percentile.
It also checks orientation and overlap.
Local distortion can exceed this limit. Examine the area of interest.

An [exported surface audit](../guides/surfaces/native-surface-audit.md) measures stretch with `max(s_max, 1/s_min)` on reconstructed raster triangles.
It uses different triangles and a different metric.
Do not transfer the chart threshold directly to this check.

## Locate a pixel in three dimensions

For a covered UV point, let `α, β, γ` be its barycentric weights in a mesh triangle.
The weights sum to one.
The regular raster interpolates positions and normalizes the interpolated normal.
For XYZ vertices `p₁, p₂, p₃` the surface point is

```text
p = α p₁ + β p₂ + γ p₃
```

An uncovered pixel has no surface position.
Cylindrical projection instead selects a surface hit for each angular column and height row.
Each method can produce a supported XYZ grid for sampling.

## Locate a CT sample

Native TIFXYZ stores XYZ coordinates `q` in output voxels.
Let `o_out` be the output origin and `v_out` the scalar voxel size.
Use micrometres for these quantities.
Use these equations for the surface position and the offset sample.

```text
surface position in µm       p = o_out + v_out q
sample position in µm        u = p + d n
fractional CT index in XYZ   i = (u − o_CT) / s_CT
```

Here `n` is the unit normal and `d` is the signed offset in micrometres.
The division by CT spacing acts component by component.
The sampler indexes the CT in ZYX order and uses trilinear interpolation.

For example, take a surface point at `(12, 8, 9)` µm and a normal of `(0, 0, 1)`.
A positive offset of 1.5 µm moves the sample to `(12, 8, 10.5)` µm.
With zero CT origin and spacing `(2, 2, 3)` µm, the fractional array index is `[3.5, 4, 6]`.
Two supported planes contribute equally.
If you reverse the normal, the two signed depth directions change places.

For a locally linear field with a nonzero gradient, `sheet_step / ‖∇W‖` estimates the spacing along its gradient in micrometres.
The optional [clearance check](../ref/native-render.md) compares the largest requested absolute offset with a fraction of this estimate.
It can remove an entire pixel from geometric support. A faulty local gradient can also bias the estimate.

The exporter samples from the decoded output representation.
A valid geometric pixel can lack a valid CT value at a specific depth.
Use the geometry mask and the layer mask for the selected depth.

Refer to [TIFXYZ storage](../ref/native-render.md), [sampling code](../../engine/src/sampling/ct.cpp),
[render tests](../../engine/tests/render.cpp) and [SLIM checks](../../engine/tests/slim_cpu.cpp).

Go to [flattening](../pipeline/flattening.md) or [rendering](../pipeline/rendering.md).
Continue to [validation](validation.md).
