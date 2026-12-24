# Optimized Matrix-Free Two-Level Schwarz + Active-Tile CHOLMOD Solver at 34.56 um (`ring34`)

## Objective & Hypothesis
Scale the verified `34.56 um` + order-2 curvature (`lambda = 1e-4`, floor `1e-10 * lambda`) formulation from the `10 x 10 x 0.14 mm` local crop (`fine34w`, 436,600 nodes) to the **full 360-degree Paris4 ring** (`nz = 3`, `z in [z_mid - 34.56, z_mid + 34.56] um`, 5,904,522 nodes) on local CPU within local host memory (~16.1-16.5 GB peak RSS while 36 supernodal CHOLMOD tile factors are resident, dropping to ~717-781 MB live RSS once factors are released), using ONLY H/V fibers and `umbilicus.json`.

## Five Memory & Performance Optimizations Applied
1. **Matrix-free global Schur operator `M_W`:** 13-point 3D order-2 curvature + floor evaluated on-the-fly in parallel OpenMP gather loops (`0` matrix bytes for regularization) + 2-pass exact analytical elimination of per-trace offsets `c_g` (`0` global trace unknowns during PCG, exact recovery of `c_g` after convergence).
2. **Flat CSR `FastData` + COO->CSC `setFromTriplets`:** Eliminates `std::vector<std::map<size_t, double>>` (`system.hpp`), cutting matrix assembly memory ~5x and assembly time >10x, and immediately frees `Matrix A` after `llt.compute(A)`.
3. **Separable 1D Kronecker Coarse Galerkin Space (`coarse_factor = 8`) with Streaming Triplet Flush:** Exact trilinear Galerkin coarse regularizer `P_0^T M_reg P_0 = M_z x M_y x K_x + M_z x K_y x M_x + K_z x M_y x M_x` + sparse SPD Schur augmentation `[P_0^T A P_0, P_0^T C; C^T P_0, D]`, flushing triplets every 4M entries (`96 MB` buffer instead of >12 GB) and releasing `A` + `malloc_trim(0)` immediately after factorization.
4. **Active-Tile Pruning + Supernodal CHOLMOD + Exact FP64 PCG:** Overlapping XY tiles (`chunk = 224`, `halo = 16` on ring; `chunk = 160`, `halo = 16` on crop; full `Z`) are factored with supernodal CHOLMOD only when intersecting fiber stencils, preconditioning outer FP64 PCG (`beta = rz_new / rz`) and certified in `long double` (`rel_ind <= 1e-10`).
5. **Multicore OpenMP Parallelism (`OMP_NUM_THREADS=8`, `OPENBLAS_NUM_THREADS=1`):** Parallel tile CHOLMOD factorization, parallel tile back-solves per PCG iteration with deterministic tile-ordered reduction, and parallel matrix-free `matvec`.

## Frozen Gates & Evaluation Protocol (Before Measurement)
1. **Stage A — Controls & Algebraic Self-Checks (`./ring34`):**
   - 34.56 um B-spline partition of unity and affine reproduction (`<= 1e-12`).
   - Exact algebraic equivalence between matrix-free `M_W x` + recovered `c_g` and `long double` `independent_residual` (`<= 1e-14`), coarse Galerkin Schur solve (`<= 1e-12`), and tile Galerkin Schur solve (`<= 1e-12`).
   - Synthetic 34.56 um spiral controls (`h = +1`, `h = -1`, `h_wrong = -1`) solved via Two-Level Schwarz PCG (`rel_ind <= 1e-10`, `|dpos - 0.25| < 0.02`, `|dneg - 0.25| < 0.02`, `|dwrong + 0.25| < 0.02`).
2. **Stage B — `fine34w` Equivalence Gate (`./ring34 <axis> 0 crop`):**
   - Reproduce `fine34w` mode-0 (`10 x 10 x 0.14 mm`, `5 x 296 x 295 = 436,600` nodes) with `2 x 2` Schwarz tiles (`chunk = 160`, `halo = 16`, `coarse_factor = 8`): `rel_ind <= 1e-10`, `0/2056` advancing H reversals, `val_H_all max` within `1e-7` of `0.000221828`, `reg_fill` median edge slope within `1e-6` of `0.9999899`.
3. **Stage C — Full 360-Degree Ring at 34.56 um (`./ring34 <axis> {0,1} ring`):**
   - Both conversions (`mode = 0` `(L0-1.5)/4` and `mode = 1` `L0/4`), 80/20 whole-parent holdout (`mix(parent_id) % 5 == 0`), bounding box strictly from training traces, independent `long double` normal-equation residual `rel_ind <= 1e-10`, stratified `strict_sup` vs `reg_fill` metrics (directly comparable to `ring153`), 8-sector azimuthal coverage, and read-only `held.bin` slab diagnostic (`ABSTAIN_EMPTY` / `ABSTAIN_REG_FILL_ONLY` / `MIXED`).
