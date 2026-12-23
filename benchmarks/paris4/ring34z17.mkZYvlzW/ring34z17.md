# 3D Percolating 17-Plane (0.55 mm) Full-360° Solve at 34.56 um (`ring34z17`)

## Objective & Falsifiable Hypothesis
A Union-Find B-spline graph percolation scan across the 34.56 um Paris4 Z-stack revealed a sharp 3D connectivity phase transition:
- At `nz = 3` (`0.07 mm`, `ring34.LvJwCWtK`, 5.90M nodes): largest connected B-spline component contains only `23 / 13,770` training traces (`0.17%`), with `0` components spanning 360° (`8/8` sectors).
- At `nz = 9` (`0.28 mm`, 17.79M nodes): largest component is `362 / 14,714` (`2.46%`), still `0` components spanning 360°.
- At **`nz = 17` (`0.55 mm`, 34.19M nodes)**: **`10,800 / 16,080` training traces (`67.16%`) percolate into a single giant 360°-wrapping (`8/8` sectors) 3D H+V B-spline component** (with H spans up to `0.544` turns and V coupling across `0.55 mm`).

Test whether crossing this 3D B-spline percolation threshold (`nz = 17`, `z in [z_mid - 8*34.56, z_mid + 8*34.56] um`, ~34.2M nodes) with the **exact unchanged PDE** (`angular` B-spline H/V fiber rows + order-2 3D curvature `lambda = 1e-4`, floor `1e-10 * lambda`, **zero artificial density priors**, ONLY H/V fibers + `umbilicus.json`) lifts radial winding separation (`seen_W_span`) and reduces `reg_fill` reversals compared with subcritical `nz = 3` (`ring34`, `46.2%` reversals).

## Z-Slabbed Ribbon-Schwarz Solver Architecture (<10 GB RAM on 34.2M Nodes)
1. **Matrix-free global Schur operator `M_W`** on `34.2M` FP64 grid unknowns (`W[0] = 0`), freeing `CoherenceRows` during PCG and reconstructing `CoherenceRows` fresh from `slab_traces` after freeing CHOLMOD factors for the independent `long double` normal-equation audit (`rel_ind <= 1e-10`).
2. **Global Kronecker Trilinear Coarse Space (`factor_xy = 6, factor_z = 3` on ring17; `4, 1` on crop):** `7 x ~217 x ~260` coarse grid + trace Schur variables (single CHOLMOD factor), cutting 4th-order biharmonic gap conditioning by >3x vs `factor_xy = 8, factor_z = 4` while staying within ~2.4 GB RAM.
3. **Overlapping 6-Plane Z-Slabbed Ribbon-Schwarz (`[0..6), [4..10), [8..14), [12..17)`, 2-plane Z overlap):** Four exact Galerkin CHOLMOD factors restricted to 5-point XY-cross dilated `seen` fiber-ribbon nodes within each 6-plane Z-window (solved in parallel across 4 threads with deterministic slab-ordered reduction) + exact Schur diagonal Jacobi on remaining gap/air nodes.

## Frozen Controls & Gates
1. **Stage A (`./ring34z17`):** 34.56 um affine check, exact Schur diagonal check (`<= 1e-13`), Coarse + Z-Slab Ribbon Galerkin Schur checks (`<= 1e-10`), and synthetic 34.56 um multi-plane spiral controls (`h = +1`, `h = -1`, `h_wrong = -1`, `rel_ind <= 1e-10`).
2. **Stage B (`./ring34z17 <axis> 0 crop`):** Equivalence gate against `fine34w` (`10 x 10 x 0.14 mm`, `5 x 296 x 295 = 436,600` nodes, `0/2056` reversals, `val_H_all max` within `1e-7` of `0.000221828`, `rel_ind <= 1e-10`).
3. **Stage C (`./ring34z17 <axis> {0,1} ring17`):** Full 360-degree 17-plane 3D band (~34.2M nodes, modes 0 and 1), certified by `rel_ind <= 1e-10`, reporting percolation stats, `seen_W_span`, stratified 80/20 whole-parent CV (`strict_sup` vs `reg_fill`, including central interior Z-planes vs full 17-plane slab), macroscopic secant advance (`du >= 0.02`), and read-only `held.bin` diagnostic.
