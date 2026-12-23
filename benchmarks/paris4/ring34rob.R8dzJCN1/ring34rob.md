# Robust Huber IRLS and Trilinear 2x2x2 Support at 34.56 um (`ring34rob`)

## Objective & Frozen Hypotheses (before measurement)
Following `ring34z33.Ym2tf6G7` (33-plane = 1.11 mm, 66,480,183 nodes, peak
11.6 GiB, `rel_ind <= 2.01e-13`), the L2 objective with free per-fragment
offsets showed a sparse outlier tail (`val_H_strict_sup > 0.1`: 28/1023 and
27/1026; `val_V_all > 0.1`: 146/3690 and 143/3690; max 3.1 turns) while
median drift remained `0.00036-0.00038` turns. Test two principled fixes
using ONLY non-reserved H/V fibers and `umbilicus.json` (zero WSM, Lasagna,
CT, masks or prior fields):

1. **Arm A - Huber IRLS (`huber_delta = 0.1` turns):**
   Apply profiled Huber IRLS weights `q = delta / max(|r|, delta)` with
   exact per-group Huber location centers to every original `angular(...)`
   row (vertex rows per trace and the two equal-weight rows of every edge
   pair, matching Core's `robust_delta` semantics). Threshold `delta = 0.1`
   turns equals this project's established 0.1-turn drift tolerance and is
   frozen before measurement. Keep the exact order-2 curvature regularizer
   (`lambda = 1e-4`, floor `1e-10*lambda`) and the base L2 CHOLMOD
   coarse/slab preconditioner (exact inner weighted solves, warm-started
   across outer IRLS iterations). Independent `long double` certification
   evaluates the exact Huber gradient directly from traces (`clamp(r,
   -delta, delta)`), requiring `||grad(x)|| / max(1, ||grad(0)||) <= 1e-10`.
2. **Arm B - Trilinear 2x2x2 observation support at 34.56 um:**
   Replace the 3x3 quadratic XY x 2 linear Z B-spline stencil (103.68 um XY
   footprint) by a 2x2x2 trilinear stencil (69.12 um footprint, exact
   partition of unity in `2^-53` units) to stop mixing 75-120 um compressed
   sheets, tested both with quadratic loss and with Huber IRLS.

## Frozen Controls & Gates
1. **`./ring34rob` controls:** affine partition-of-unity check for both
   bases (`<= 1e-12`), Schur diagonal & Coarse/Slab Galerkin checks for both
   bases (`<= 1e-10`), synthetic sign controls (`h=+1,-1,wrong`, `<= 1e-10`),
   and a synthetic Huber outlier control (clean spiral + inconsistent radial
   outlier traces) verifying `q < 1` activation, outlier downweighting,
   reduced clean-trace residual vs L2, and Huber stationarity `<= 1e-10`.
2. **`./ring34rob <axis> 0 crop [basis]`:** `5 x 296 x 295 = 436,600` nodes;
   B-spline arm reproduces `fine34w` within `1e-7` turns (`0/2056`
   reversals); trilinear arm verified for `rel <= 1e-10`, sign and
   curvature behavior.
3. **`./ring34rob <axis> {0,1} ring33 [basis]`:** identical 33-plane window,
   split and geometry as `ring34z33`; report Huber weight activation stats,
   weighted PCG residual, independent `long double` Huber stationarity,
   stratified `strict_sup` vs `reg_fill` metrics, `val_core9`, and read-only
   `held.bin` slab diagnostic. Success requires cutting the `> 0.1` outlier
   counts vs `ring34z33` while preserving `strict_sup` medians (`<= 0.001`),
   `reg_fill` interior slope (`>= 0.7`), and non-worsening `held_slab`.

## Outcomes (mode 0 measured; mode 1 in progress)

### Arm A - Huber IRLS delta = 0.1 turns (negative / inactive)
After the initial weighted solve (706 PCG iterations to inner `1e-7`), all
`3,154,524` training vertex residuals relative to their exact per-trace
Huber centers satisfied `|r| < 0.1` and all edge pair residuals satisfied
`|Delta|/2 < 0.1`: `weight_change = 0`, `frac_v_down = 0`,
`frac_v_strong = 0`, `frac_e_down = 0`, `qmin_v = qmin_e = 1`, `mean_qv = 1`.
Training rows are fitted in-sample below 0.1 turns, so robustifying them at
`delta = 0.1` leaves the objective unchanged (`L2` solution). The run was
stopped to avoid duplicating `ring34z33` (`ring33_bspline_huber_m0_early_stop.txt`).

### Arm B - Trilinear 2x2x2 support (mode 0 completed, negative for outlier tail)
- Network/conditioning: `seen_coeffs = 4,378,331` (6.59% vs 11.51% B-spline),
  largest component 13,001/20,772 (62.6% vs 90.3%), 360-degree components
  13,100/20,772 (63.1% vs 90.8%); peak RSS 8,682 MiB (vs 11,624 MiB);
  `rel_ind = 1.05e-11` (mode 0, `iters = 1410`; target threshold 1e-10).
- `seen_W_span` rose to `3.3469` turns (vs `2.8599` B-spline mode 0).
- Validation outlier tail did **not** improve: val H > 0.1 = 111/1538
  (vs 113/1538 B-spline), `strict_sup` H > 0.1 = 26/1021 (vs 28/1023,
  median 0.000283 vs 0.000380, max 0.602 vs 0.611); val V > 0.1 = 153/3690
  (vs 146/3690, max 3.73 vs 3.13; `strict_sup` V 2/799 max 0.788 vs
  2/852 max 0.289). Core9 H > 0.1 = 33/633 (same); core9 V > 0.1 = 23/3261
  (vs 21/3261); core9 V `strict_sup` 0/234 max 0.025.
- `reg_fill` median edge slope rose slightly: 0.8369 (core9 0.7623) vs
  0.8170 (core9 0.7488); secant `du>=0.02` positive 308/367 (median 0.8443)
  vs 306/367 (median 0.8161); held_slab `strict_sup=0` `ABSTAIN_REG_FILL_ONLY`,
  slope median 0.698 (vs 0.687), secant median 0.714 (vs 0.409), nonpos 3/10
  vs 4/10.
Trilinear support does not cut the sparse validation outlier tail; the tail
is therefore not caused solely by 3x3 quadratic XY stencil width.

### Mode 1 trilinear confirmation (completed)
Mode 1 selected the same Z-window (`train_max_H = 1.8924` turns), `seen_coeffs =
4,378,187` (6.59%), largest component 13,239/20,784 (63.7%), 360-degree
components 13,395/20,784 (64.4%), peak RSS 8,238 MiB, `iters = 1416`,
`rel_ind = 1.02e-11`. Outlier tail again not reduced: val H > 0.1 = 117/1523
(vs 113/1523 B-spline mode 1), `strict_sup` H 25/1018 (vs 27/1026, median
0.000316 vs 0.000356, max 0.599 vs 0.603); val V > 0.1 = 147/3690 (vs
143/3690, max 3.64 vs 3.08; `strict_sup` V 2/784 max 0.809 vs 1/856 max
0.288); core9 H > 0.1 = 33/641 (same), core9 V > 0.1 = 20/3260 (vs 19/3260);
`reg_fill` slope median 0.8407 (core9 0.7825) vs 0.8170 (core9 0.7519);
held_slab `strict_sup=0` `ABSTAIN_REG_FILL_ONLY`, slope median 0.6868 (vs
0.6890), secant median 0.6864 (vs 0.4006), nonpos 3/10 vs 4/10.
