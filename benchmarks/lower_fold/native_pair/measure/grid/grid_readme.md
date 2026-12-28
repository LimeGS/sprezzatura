# Two-pass full-grid reference

Run `python measure_grid.py DIR OUTPUT_STEM [UV_NPY]` with Python, NumPy,
Pillow and g++ C++20. Run `python -m unittest test_measure_grid` to check
the singular values and weighted order statistics against an independent
dense pseudoinverse and SVD. The second test moves an anchor on a strip
boundary and verifies ownership of all six incident faces.

DIR contains C-order mask.npy (uint8 or bool H×W), pts.npy (float32
3×H×W or H×W×3) and gray.npy (uint8 H×W). XYZ lengths and UV lengths
are in native voxel units. The area conversion assumes 8.64 µm per voxel.
Use regular unit UV by default or pass an H×W×2 or 2×H×W array. The PNG is
an 8×8 mean of the supplied gray image in grid order with zero padding
and nearest-even rounding. It does not rerasterize custom UV. Supply a
separate CT renderer for custom UV or altered 3D positions.

Import `evaluate(folder, preview=None, uv_path=None, patch=None, side=64)`
to skip the PNG or apply a sparse geometry substitution with NPZ fields
row, col and new_xyz. The caller must verify the patch against the exact
source grid and use unique valid coordinates. The original float32 storage
precision is retained. The benchmark streams strips with one-row halos,
using a second read for quantile refinement.

A complete UV cell has four masked-in corners. Use two triangles along
the upper-right to lower-left diagonal. Count each cell and incident grid
vertex once even across strip boundaries. Unique cells are grid cells,
not deduplicated XYZ locations. A degenerate XYZ triangle stops the run.
Flips and collapsed UV triangles remain in the distribution.

Each error is the maximum absolute deviation from unity of either
principal stretch for the forward XYZ-to-UV map. JSON values are
fractions, so 0.01 equals one percent. Weight by the actual 3D area of
each triangle. Select the smallest error whose cumulative area reaches
the requested fraction. Histograms only identify refinement intervals.
The final quantiles use sorted double values from a second pass, without
bin-center approximation. A safeguard fails closed above 600,000 distinct
values in the selected bins rather than releasing a coarser result.

The archived all90 and all91 measurements are immutable unit-UV references.
Neither baseline is a previous E23 rectification. Both previews match the
archived plate8 grayscale values exactly. All face ownership counts and
fractions above threshold use full-resolution arrays.
