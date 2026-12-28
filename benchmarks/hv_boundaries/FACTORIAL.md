# E6 paired correction protocol

Use the eight previous PHerc1447 evaluation patches at 8.64 µm and the
frozen half-height reference in the original normal frame. Refit the
open-only E6 forest on the ten pilot crops. Never select a new reference
after displacement. This is a repeat on a known evaluation set.

1. Use the original native recto lock as control. Check it against the
   previous paired depths. Check mesh-only results against open_only.
2. Test correct-mesh on the native patch. Predict the recto depth and
   retain the E6 pitch, winding, stretch and inversion checks.
3. For correct-field, center the original isosurface on the predicted
   material midpoint (R+B)/2. Clip level residuals to 0.12 turns and
   spread them within five field cells (Gaussian sigma 2.5, gain 0.75,
   unit support floor). Extract and lock again at the same level.
4. Run correct-mesh from scratch on that new extraction for the combined arm.
5. Intersect the original normal with each new triangulation within 12
   CT voxels. Reject missing or multiple distinct intersections. Test
   single, absent, coincident and multiple hits. Report coverage, common
   paired errors and full errors with native fallback. Report MAE,
   median, P95, fraction within a voxel, per-crop effects and sensitivity
   to the threshold-80 edge. Lower common MAE is the primary criterion.
   Flag losses of coverage and increases in P95 separately.

Reject invalid forests, unknown keys and stale destinations. Preserve the
chain correction path. A CT edge is a proxy. This test cannot establish
physical recto identity, correct sheet assignment or whole-scroll safety.

## Follow-up checks after the first run

The first run exposed multiple ray hits and grid gradient reversals.
Repeat with identical intersection rules on all four triangulations.
Keep the original analysis. In a second run, halve corrections at finite
difference stencil nodes if the original and proposed gradients have
nonpositive dot product and the original gradient is nonzero. Iterate
until no conflicts remain or reject the output. Verify independently
with NumPy. Compare the protected and original proposals separately.
These checks use the same crops and are exploratory.
