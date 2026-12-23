# Full-360° 153.6 um CHOLMOD solve with second-order curvature

Test whether exact CHOLMOD with second-order curvature regularization
(`order = 2`, `lambda = 1e-4`, floor `1e-10 * lambda`) preserves
angular advance (`dW/du ~ 1.0`) and low residual drift (`<= 0.10` turns)
across a FULL 360° ring of Paris4 at 153.6 um spacing, using ONLY dense
non-reserved H/V training fibres and the ESRF umbilicus axis.

Domain (frozen a priori from band midpoint, no peeking at held.bin):
- Z-slab: z_mid = 0.5*(8064+9088)*9.6 = 82,329.6 um; 3 Z-planes at
  d = 153.6 um: z in [82,176.0, 82,483.2] um (307.2 um thick).
- Full 360° XY bounding box derived strictly from the 80% training
  traces inside the slab (~3 x 295 x 348 = ~308k nodes).

Controls and verification:
- Partition of unity, affine reproduction, sign-flip invariance
  (`h = +1` vs `h = -1`), and independent `long double` normal-equation
  residual `<= 1e-10` on both `order = 1` and `order = 2` at 153.6 um.
- Stratified evaluation on BOTH the 20% withheld whole-parent fragments
  (`mix(parent_id) % 5 == 0`) AND read-only `held.bin` segments inside
  the slab, strictly separating `strict_sup` (all 18 B-spline coeffs
  touched by training) from `reg_fill`. No reserves used in fitting;
  no physical CT acceptance claimed.
