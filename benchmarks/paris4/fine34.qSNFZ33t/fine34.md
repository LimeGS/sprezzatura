# Exact 34.56 um CHOLMOD solve and order-1 vs order-2 CV ablation

Test whether solving W at 34.56 um isotropic spacing (finer than the
75-120 um compressed sheet spacing) from ONLY dense non-reserved H/V
training fibres and the ESRF umbilicus axis eliminates layer-mixing
collapse, and compare first-order Dirichlet regularization against
second-order curvature regularization on an 80/20 whole-parent holdout.

Domain (frozen a priori from umbilicus, without inspecting held.bin):
- Local papyrus-wall crop: x in [50,000, 55,000] um, y in [30,000, 35,000] um,
  z in [82,191.36, 82,467.84] um (9 Z-planes at 34.56 um, ~204k nodes).
- In `fine34_cv.cpp`, the grid bounding box is derived strictly from the
  80% training traces only; withheld validation segments are clipped to
  the interior of that training-defined grid.

Formulation:
- Native angular consensus `angular(grid, axis, traces, h=+1, step=1.0)`
  with quadratic-XY / linear-Z B-splines and free per-fragment offsets.
- Solved directly in FP64 with CHOLMOD (`CholmodSupernodalLLT`) on the
  augmented sparse normal equations (`nodes + traces`), verified by BOTH
  the assembled matrix residual and an independent `long double` residual
  recomputed directly from `CoherenceRows` and the regularizer (`<= 1e-10`).
- Regularizer ablation (`lambda = 1e-4`):
  - `order = 1`: first-order 3D grid-edge Dirichlet energy `lambda * (W_i - W_j)^2`.
  - `order = 2`: second-order 3D curvature `(W_{i-s} - 2 W_i + W_{i+s})^2`
    with weight `lambda`, plus a `1e-10 * lambda` first-order floor for
    nonsingularity on disconnected air corners.
- No WSM, no Lasagna, no CT, no prior field, no `held.bin` in fitting.

Controls before measuring:
- Partition of unity and affine reproduction on a 34.56 um grid.
- Sign-flip invariance (`h = +1` vs `h = -1`) and independent residual
  `<= 1e-10` for both `order = 1` and `order = 2` (`cv_controls.txt`).

Stratified evaluation (`fine34_cv.cpp`):
- Whole-parent holdout split: `mix(parent_id) % 5 == 0` (20% withheld).
- Report point counts, nonpositive H steps (across ALL withheld H traces),
  residual ranges, secant advance ratio (`|du| >= 0.02` turns) and local
  edge slopes `dW/du` stratified strictly between `strict_sup` (all 18
  B-spline coefficients touched by training) and `reg_fill` (regularized
  fill). Regularized-fill metrics are diagnostic only and do not
  establish observed support or physical sheet identity.
