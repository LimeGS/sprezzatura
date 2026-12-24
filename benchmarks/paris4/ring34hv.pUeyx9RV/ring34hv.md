# Ribbon-Schwarz + Coarse Galerkin + Cylindrical HV Sheet-Frame Prior at 34.56 um (`ring34hv`)

## Objective & Falsifiable Hypothesis
Evaluate on the full 360-degree `34.56 um` Paris4 ring (`3 x 1294 x 1521`, 5,904,522 nodes) using **ONLY** non-reserved H/V fiber polylines and `umbilicus.json` (zero WSM, Lasagna, CT, masks, prior fields or human labels):

1. **Memory & Runtime Optimization (`SeenSolver` + `CoarseSolver`):**
   Replace the 36 resident supernodal CHOLMOD tile factors (~16.5 GB peak RSS) with two compact exact Galerkin CHOLMOD factors:
   - `SeenSolver`: 1-node XY dilated fiber-ribbon subgraph (`R_S^T M_W R_S`), capturing 100% of stiff B-spline rows without tile cuts.
   - `CoarseSolver`: `coarse_factor = 4` trilinear Galerkin coarse grid (`P_0^T M_W P_0`) + exact Schur diagonal Jacobi on remaining gap/air nodes.
2. **Cylindrical HV Sheet-Frame Prior (`200 um` lattice, `w_par = 2e-4`, `w_perp = 1e-4`):**
   From the **80% training split ONLY** (across the 3D band before Z-slicing, zero validation or `held.bin` access):
   - Smooth local fiber tangents in cylindrical coordinates `(e_r, e_theta, e_z)` around `umbilicus(z)` (eliminating Cartesian rotation error across azimuthal gaps), forming `t_H(x)`, `t_V(x)`, and outward 3D sheet normal `n_HV(x) = normalize(t_H x t_V)`.
   - Calibrate median perpendicular 1-turn wrap spacing `d_perp_um = median(n_HV . dx_1turn)` directly from `>= 1`-turn training H fibers (`~165 um`, `rho ~ 6.0 turns/mm`).
   - Add soft 4-node cell directional priors `(t_H . grad W = h * t_H . grad theta, t_V . grad W = h * t_V . grad theta, n_HV . grad W = h / d_perp_um)` with `w_par = 2e-4, w_perp = 1e-4` alongside 100% of exact `angular(...)` B-spline fiber rows and order-2 curvature (`lambda = 1e-4`, floor `1e-10 * lambda`).

## Frozen Pre-Measurement Controls & Gates
1. **Stage A (`./ring34hv`):**
   - 34.56 um B-spline partition of unity & affine check (`<= 1e-12`), exact Schur diagonal check (`<= 1e-13`), and Coarse Galerkin Schur check (`err_coarse <= 5e-12`).
   - Sign controls (`h = +1`, `h = -1`, `h_wrong = -1`) and **360-degree broken-fiber multi-wrap ring control** (`88%` `reg_fill` gaps): baseline `42/128` reversals (`jump = 0.287`) vs cylindrical HV prior `0/128` reversals (`jump = 0.977 ~ 1.00` turn; `rel_ind <= 1e-10`).
2. **Stage B (`./ring34hv <axis> 0 crop`):**
   - `10 x 10 x 0.14 mm` crop (`436,600` nodes), certified `rel_ind <= 1e-10`.
3. **Stage C (`./ring34hv <axis> {0,1} ring`):**
   - Full 360-degree `34.56 um` 3-plane ring (`5,904,522` nodes, modes 0 and 1), certified by independent `long double` normal-equation residual `rel_ind <= 1e-10`, reporting live/peak RSS, runtime, `seen_W_span` (radial wrap separation), stratified 80/20 whole-parent CV (`strict_sup` vs `reg_fill`), macroscopic secant advance (`du >= 0.02`), and read-only `held.bin` slab diagnostic.
