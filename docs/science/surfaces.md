# 4 · Isosurfaces, turns and continuity

Decide whether the desired material follows a local field level or a path around the roll.

## From samples to triangles

For a raw field W and a chosen level L, an isosurface contains points where `W(p) = L`.
The ordinary [CPU extractor](../guides/surfaces/native-mesh.md) splits each fully supported cell into six tetrahedra.
The field varies linearly inside each tetrahedron. On an edge from `p₀` to `p₁` with `W₀ ≤ L < W₁`, the crossing is

```text
a = (L − W₀) / (W₁ − W₀)
p = p₀ + a (p₁ − p₀)
```

For example, a level of 2.25 crosses one quarter of the distance from a value of 2 to a value of 3.
A node exactly on the level belongs to the low side.
Crossings at that endpoint share a vertex.
The triangles point toward increasing W.

[Slab extraction](../guides/surfaces/native-slabs.md) uses global lattice identifiers to share the boundary vertices of consecutive slabs.
Thus two surfaces can stay distinct when the physical gap between them is small.
An unsupported corner excludes its cell.
Missing observations, an applied guard or absent crossings can cause a large hole.

## Follow a turn around the axis

A sheet in a roll can reach the same angular direction at a different radius after one revolution.
A constant raw level cannot encode this connection by itself.
For a calibrated spiral, let `θ` be the angle about the local axis measured from +X toward +Y.
Use `0 ≤ θ < 2π`, signed handedness `h` of +1 or −1 and integer turn index `k`.

```text
w = W / sheet_step
s = w − h θ / (2π)
extract where s = k + phase + side_offset
```

The local axis can vary with height.
The phase selects a fractional location in a turn.
A side offset can select a different position relative to the middle surface.
The index `k` has a different interpretation from a raw isovalue.

For `h = +1`, `k = 2`, phase 0.5 and zero side offset, the ideal values along the turn are

| Angle | Target w in turns |
| --- | --- |
| 0 | 2.5 |
| π | 3.0 |
| Approaching 2π | Approaches 3.5 |

At the positive X cut, the next head thus belongs to index 3.
In general the tail of turn `k` continues into the head of `k + h`.
If you join the two ends of each turn, you can connect different layers.

## Distinguish extraction from projection

[Open turn extraction](../guides/surfaces/native-turn.md) excludes the core and a region around the cut.
[Cylindrical projection](../guides/surfaces/native-spiral.md) then selects hits at sampled angles and heights.
More than one surface can intersect a single ray.
The selected radius band and the shared axis affect the result.

[Stitching](../guides/surfaces/native-stitch.md) includes a check of the internal cuts of consecutive projected turns.
Where turns overlap, the connections must have observation support and the signed radial gaps must be consistent.
The exterior edges remain open. Missing rows can leave holes.
The joined mesh represents the projected grid and can have different connectivity from the source triangles.

## Interpret alternative extraction methods

The optional [Surface Nets and sheet-locking path](../guides/surfaces/native-sheet-extract.md) constructs dual vertices and can bridge gaps in support.
Bounded adjustments along normals can use CT, probability or fibre evidence.
An adjusted surface can depart from the initial constant level.
Compare the movement with the maximum permitted shift.
Examine the evidence independently.
The amount of newly covered area alone cannot distinguish recovered material from an incorrect bridge.

Refer to [turn implementation](../../engine/src/workflow/turn.cpp), [slab tests](../../engine/tests/slabs.cpp),
[stitching tests](../../engine/tests/stitch.cpp) and [joint interval tests](../../engine/tests/multi_turn.cpp).

Go to [extraction](../pipeline/extraction.md) or continue to [flattening and rendering](flattening.md).
