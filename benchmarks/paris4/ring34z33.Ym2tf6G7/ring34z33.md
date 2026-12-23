# 3D 33-Plane (1.11 mm, ~66.4M Nodes) Full-360° Solve with Full-Turn Training Returns at 34.56 um (`ring34z33`)

## Objective & Falsifiable Hypothesis
Extend the pure 3D `34.56 um` order-2 curvature solve (`lambda = 1e-4`, floor `1e-10 * lambda`, zero artificial density priors, ONLY H/V fibers + `umbilicus.json`) 2x in Z thickness from `nz = 17` (`0.55 mm`, 34.19M nodes, 67.2% 360° percolation, 0 full-turn H traces) to **`nz = 33` (`1.11 mm`, ~66.4M nodes)** on a Z-window `[zlo, zhi]` selected algorithmically **strictly from the 80% training split** to maximize training `>= 1.0`-turn H returns (capturing ~90% 360° B-spline percolation and continuous training H fibers up to ~1.89 turns = 681°).

Test whether doubling 3D Z thickness to `1.11 mm` (including genuine `>= 1.0`-turn H returns) increases radial winding separation (`seen_W_span`), further lifts `reg_fill` median advance slope and macroscopic secant positivity (`du >= 0.02`), and reduces gap reversals on both the full 33-plane volume and its interior 9-plane core (`val_core9`, insulated from top/bottom Z boundary truncation).

## Three Exact Memory Optimizations (~12-14 GiB Peak RSS on ~66.4M Nodes)
1. **Merged Vertex-Edge `FastOperator` (zero `CoherenceRows` setup peak, -55% operator RAM, 2x faster `matvec`):** Evaluates `s_v = B_v^T x` once per vertex (`18` terms) and computes both trace-centered forces and consecutive-vertex edge fluxes `w_e (s_v - s_{v-1})` in `O(V)` without storing `B_v - B_{v-1}` stencils.
2. **In-Place `ap/z` Vector Reuse + FP32 Unseen Diagonal Scaling in PCG:** Eliminates the separate 66.4M-double `z` vector (`-531 MB`) and stores `inv_diag` in `float` (`-266 MB`) while keeping all Krylov vectors (`x, r, p, ap`), `matvec`, and `independent_residual` in FP64 / `long double`.
3. **Seven Overlapping 7-Plane Undilated Ribbon-Schwarz Slabs (`[0..7), [5..12), [10..17), [15..22), [20..27), [25..32), [30..33)`, 2-plane Z overlap) + `8 x 8 x 4` Kronecker Coarse Space:** Exact Galerkin CHOLMOD factors restricted to `raw_seen` B-spline support nodes per Z-window.

## Frozen Controls & Gates
1. **Stage A (`./ring34z33`):** 34.56 um affine check, exact Schur diagonal check (`<= 1e-13`), Coarse + Z-Slab Ribbon Galerkin Schur checks (`<= 1e-10`), and synthetic 34.56 um multi-slab spiral controls (`h = +1`, `h = -1`, `h_wrong = -1`, `rel_ind <= 1e-10`).
2. **Stage B (`./ring34z33 <axis> 0 crop`):** Equivalence gate against `fine34w` (`5 x 296 x 295 = 436,600` nodes, `0/2056` reversals, `val_H_all max` within `1e-7` of `0.0002218276`, `rel_ind <= 1e-10`) + `./ring34z33 <axis> 0 scan` deterministic percolation table archived in `SHA256-FINAL`.
3. **Stage C (`./ring34z33 <axis> {0,1} ring33`):** Full 360° 33-plane 3D solve (~66.4M nodes, modes 0 and 1), certified by unmodified `long double` normal-equation residual `rel_ind <= 1e-10` on reconstructed `CoherenceRows`.
