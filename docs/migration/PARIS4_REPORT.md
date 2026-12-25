# Paris4 34.56 um winding-field scientific campaign report

Date: 21-23 December 2026. Repository: `LimeGS/sprezzatura`.
Baseline: `195176c687c3d6e45f92d9943adb70adb5268b0f` on
`integration/parity-b16108f`. This report summarizes the local scientific
records; it does not grant release qualification or physical acceptance.

## 1. Executive status

- **Scientific GO for engineering: `PENDING`.**
- **Engineering / whole-scroll decision: `NO_GO / BLOCKED`.**
- `field_solved = true` for the local regularized fields; **`blind_field_solved = false`**
  and **`whole_turns_measured = false`**.
- `physical_registration = PENDING`.
- No CT, WSM, Lasagna, prior fields, masks or human labels were used in any
  fit. Fits used only non-reserved H/V fibre polylines (`train.bin`) and the
  verified axis `umbilicus.json` (SHA-256
  `c5f30b0d135c1d333f8170e592079a3d5a636e0071c0dcce560eecebb0ee2602`).
  The nine reserved H traces in `held.bin` were read only after solving and
  only for diagnostic evaluation.
- All numerical milestones below were archived with a SHA-256 manifest under
  `build/evidence/` and independently reviewed statically.

## 2. Resolution and input-support observations (antecedents)

Coarser grids mixed compressed sheets (75-120 um separation):

| Grid / sample | Observation |
| --- | --- |
| 307.2 um, all-edge training witness | Persistent range-to-edge conflict: 680/646 non-positive edges over 10,108; held.bin 9/9 abstained (`638-750/769` samples unsupported). Dense export gave 2,817/2,785 of 6,921 unsupported. |
| Support scan 409.6 / 460.8 / 512 / 563.2 um | Reserved unsupported samples 457/460, 128/128, 113/115, 0/0. |
| 614.4 um coarse subset (4,800 parents) | 0/6,921 unsupported, but all range-fit variants failed convergence/drift checks. |
| True fine support 34.56 / 19.2 um | 6,921/6,921 reserved samples unsupported with local fibre density alone (1.48B / 8.58B total coefficients; 81.6M / 152.4M seen). |

The pivot to **34.56 um** was required because in compressed zones the
sheet spacing is 75-120 um; a 3x3 XY quadratic B-spline footprint spans
103.68 um and mixes adjacent sheets at 153.6 um, whereas 34.56 um resolves
them where fibre support exists.

## 3. Frozen formulation and solver architecture

For all 34.56 um experiments:

- Regularized objective: angular fibre consensus rows from
  `angular(grid, axis, traces, h=+1, step=1.0)` plus uniform 3D
  second-order curvature `lambda = 1e-4` along X, Y and Z, with a tiny
  first-order floor `1e-10 * lambda` for nonsingularity, gauge `W[0] = 0`.
  No preferred sheet pitch or artificial density prior is supplied.
- Each fibre fragment has a free offset `c_g`; offsets are eliminated
  analytically (Schur complement) before the linear solve.
- Observation basis: quadratic cardinal B-spline in XY and linear in Z
  (18 coefficients), with exact partition of unity in `2^-53` units; a
  trilinear 2x2x2 (8 coefficients) alternative was tested in the final arm.
- The optimized C++20 solver (`FastOperator`) merges vertex and edge rows
  without storing duplicate edge stencils, evaluates the 3D curvature
  regularizer matrix-free, and uses:
  - a separable 1D Kronecker trilinear coarse Galerkin space solved by
    CHOLMOD (`CoarseSolver`), and
  - overlapping Z-slab exact Galerkin CHOLMOD factors restricted to the
    `raw_seen` observation ribbon (`SeenSlabSolver`), plus Jacobi on
    uncovered gap nodes.
- Every final field was audited independently in `long double` on the full
  normal equations / Huber stationary gradient, requiring relative residual
  `<= 1e-10`. All reported final runs achieved `1e-14` to `1e-11`.

## 4. Controlled local experiments

### 4.1 5 x 5 x 0.28 mm crop (`fine34`): order-1 vs order-2 ablation

Exact CHOLMOD, 203,850 nodes, 80/20 whole-parent holdout, independent
`long double` residual `<= 4.93e-15`:

| Variant (mode 0 / mode 1) | Val H max range | Val V max range | Val H edge slope med (`reg_fill`) | Val H nonpos |
| --- | ---: | ---: | ---: | ---: |
| Order 1 (Dirichlet) | 0.01919 / 0.01897 | 0.00289 / 0.00302 | 0.8510 / 0.8404 | 0 / 991 · 0 / 948 |
| Order 2 (curvature) | 0.000283 / 0.000289 | 0.000056 / 0.000052 | 1.00005 / 1.00006 | 0 / 991 · 0 / 948 |

Second-order curvature cut maximum withheld H range 67-fold and removed
gap-advance attenuation (`0.85 -> 1.00005`). Manifest
`a4679416ed12224821dcdd8f05d45a7837672a3f106d308198d3ff29370a2d34`.

### 4.2 10 x 10 x 0.14 mm crop (`fine34w`, 436,600 nodes)

CHOLMOD exact, `rel_ind <= 1.15e-14`:

| L0 shift | Val H max range (0 over 0.1) | Val V max range (0 over 0.1) | Val H nonpos advancing | `reg_fill` slope med (min) | Secant ratio med |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 0.000222 (16) | 0.000168 (207) | 0 / 2,056 | 0.99999 (0.9978) | 1.00006 (n=7) |
| 0 | 0.000199 (14) | 0.000132 (207) | 0 / 1,963 | 0.99998 (0.9980) | 1.00001 (n=6) |

No `held.bin` segment crossed this crop. Manifest
`01b13718c819fe1dd76c88c0006800ba96f612a2e3d997d0fcd295248777b018`.

### 4.3 Full-360° 153.6 um negative (`ring153`, 309,912 nodes)

CHOLMOD exact, `rel_ind <= 3.25e-15`, but with 3x3 B-spline support at
153.6 um (~460 um total stencil width) compressed sheets mixed:
`val_H_nonpos_on_advancing` in `strict_sup` = 21,501/73,280 and
21,449/73,021 (~29%), Val H max range 0.606/0.610, and held.bin inverted
(secant ratio -0.255 / -0.005). This quantitatively established that
153.6 um is physically too coarse. Manifest
`6ec87c75bd72d8193471e8bd865ad45ba778968fca60ae9a1fa197d825aebacb`.

### 4.4 Full-360° 34.56 um 3-plane ring (`ring34`, 5,904,522 nodes)

Shape `3 x 1294 x 1521`, independent residual `<= 9.05e-12`, 8/8 azimuthal
sectors:

| L0 shift | Val H `strict_sup` > 0.1 (max) | Val V all > 0.1 (max) | Val H nonpos `strict_sup` | Edge slope `strict_sup` med | Val H nonpos all | Edge slope `reg_fill` med |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 0 / 71 (0.0599) | 0 / 3,183 (0.0325) | 16 / 683 (2.3%) | 0.9989 | 9,302 / 20,143 (46.2%) | 0.0529 |
| 0 | 0 / 73 (0.0533) | 0 / 3,182 (0.0228) | 23 / 696 (3.3%) | 1.0004 | 9,326 / 20,192 (46.2%) | 0.0852 |

Where fibres are observed, 34.56 um reduced `strict_sup` reversals 9-12x
vs 153.6 um and restored unit slope. In unobserved gaps (90.2% of the
69.12 um slice) closed-loop zero circulation plus free per-fragment
offsets allows fold-back (`46.2%` `reg_fill` reversals); `held_slab`
reported `ABSTAIN_REG_FILL_ONLY`. Peak RSS was 16.1-16.5 GB (36 resident
tile CHOLMOD factors) and solve time 536-588 s. Manifest
`0aedf3fb7492e374964b65e5987173f979146aaa71e53a7524268fc0de4397ad`.

### 4.5 Memory optimization and uniform HV-frame prior negative (`ring34hv`)

Ribbon-Schwarz (`SeenSolver` 1-node dilated seen ribbon + coarse factor 4)
cut the 5.90M-node ring from 16.5 GB peak to **3.56/3.63 GB peak**
(3.23/3.26 GB live PCG, 0.57 GB after release) and from ~536-588 s to
**131.6 / 142.4 s** (`rel_ind <= 2.40e-11`).

A cylindrical HV sheet-frame prior calibrated only on 31 training H traces
with >=1 turn (median perpendicular spacing 165.3/170.6 um) raised radial
separation to `seen_W_span = 106.87 / 103.74` turns, but degraded drift on
the elliptical scroll whose spacing varies ~4x: `val_H_strict_sup > 0.1`
9/71 and 9/73 (median 0.0150/0.0143), `val_H_all` median 0.249/0.244.
Negative retained. Manifest
`8a0f0776b2d8cc06b5059dfaf9bd5be83f968b515002aac0357584bb2a6d27b4`.

### 4.6 3D B-spline percolation transition

Union-Find over the B-spline observation graph (training splits) showed:

| `nz` planes at 34.56 um | Z thickness | Nodes | Largest component | Traces in 360° components |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 0.07 mm | 5.90M | 0.17% | 0% |
| 9 | 0.28 mm | 17.79M | 2.46% | 0% |
| 17 | 0.55 mm | 34.19M | 67.16% | 67.16% |
| 25 | 0.83 mm | 50.28M | 84.72% | 85.16% |
| 33 | 1.11 mm | 66.52M | 90.32% | 91.05% |
| 65 | 2.21 mm | 131.03M | 93.77% | 94.59% |
| 129 | 4.42 mm | 262.24M | 95.06% | 96.03% |
| 285 | 9.82 mm | 582.50M | 96.32% | 96.34% |

### 4.7 17-plane (0.55 mm) full-360° solve (`ring34z17`, 34,189,295 nodes)

Shape `17 x 1295 x 1553`; 4 overlapping 6-plane Z-slabs (2-plane overlap)
+ `6 x 6 x 3` coarse Galerkin; peak RSS 13,140/13,134 MiB; `rel_ind =
5.18e-13 / 5.13e-13`; `crop` equivalence within `2.1e-10` turns.

| L0 shift | Val H > 0.1 | `reg_fill` slope med (17p / core3) | `reg_fill` secant positive (med) | core3 nonpos advancing | `seen_W_span` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 30 / 681 | 0.8701 / 0.8057 | 149 / 186 (0.6899) | 28.7% (vs 46.2% at nz=3) | 0.7430 |
| 0 | 32 / 676 | 0.8781 / 0.8125 | 148 / 186 (0.6810) | 29.3% (vs 46.2%) | 0.7643 |

`strict_sup` V stayed 0/467 and 0/462 > 0.1 (`max <= 0.0167`); 0.55 mm
still truncates H before one full turn. Manifest
`de67e6bb3ce7b18bb5dadc8a15c171c0f2f5ea02a3806b667ee43184e6c12279`.

### 4.8 33-plane (1.11 mm) full-360° solve (`ring34z33`, 66,480,183 nodes)

Shape `33 x 1309 x 1539`; merged vertex-edge operator, `ap/z` reuse,
7 overlapping 7-plane Z-slabs + `8 x 8 x 4` coarse; Z-window selected
strictly from training H traces (max training H span 1.8915/1.8924 turns);
peak RSS 11,624/11,568 MiB; `rel_ind = 2.00e-13 / 2.01e-13`;
90.3%/90.4% 360-degree percolation.

| L0 shift | `seen_W_span` | `reg_fill` slope med (core9) | `reg_fill` secant positive (med) | H `strict_sup` > 0.1 (med) | H all > 0.1 (med, p95) | V all > 0.1 (max) | Held `strict_sup=0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1.5 | 2.860 | 0.8170 (0.7488) | 306/367 (0.8161) | 28/1,023 (0.00038) | 113/1,538 (0.00814, 0.142) | 146/3,690 (3.13) | ABSTAIN, slope 0.687, secant 0.409 |
| 0 | 2.865 | 0.8170 (0.7519) | 303/367 (0.8168) | 27/1,026 (0.00036) | 113/1,523 (0.00814, 0.141) | 143/3,690 (3.08) | ABSTAIN, slope 0.689, secant 0.401 |

Core9 V `strict_sup` was 0/253 and 0/242 > 0.1 (`max <= 0.0233`).
The global radial span nearly quadrupled, but a sparse outlier tail remains
(28/1,023 H `strict_sup`; 146/3,690 V > 0.1; max 3.1 turns). Manifest
`9eb462d5791abf76aecdb6aee7ac4d753383aaa35f3b2d778fea68ce3a48e822`.

### 4.9 Huber delta=0.1 and trilinear 2x2x2 follow-ups (`ring34rob`)

Controlled tests:

- Identical 34.56 um affine, Schur diagonal and coarse/slab Galerkin checks
  for B-spline and trilinear bases (`err_coarse <= 7.7e-12`,
  `err_slab <= 1.3e-13`); sign controls for both bases (`dpos ~ 0.2506`,
  `dwrong ~ -0.2506`, `rel_ind <= 9.1e-13`).
- Synthetic Huber outlier control (clean spirals plus 360-degree full-turn
  loops) passed for both bases, with independent `long double` stationary
  gradient `<= 9.7e-13` and reduced clean-trace distortion vs L2.

Results on the 33-plane 34.56 um ring:

1. **Huber IRLS `delta = 0.1` turns:** after the initial solve to `1e-7`,
   all 3,154,524 training vertices and all edge rows had residuals `< 0.1`
   relative to exact per-trace Huber centers (`weight_change = 0`,
   `frac_v_down = frac_e_down = 0`, `mean_qv = 1`). The robust loss is
   inactive on in-sample training rows and cannot change the L2 solution;
   the redundant mode-0 run was stopped and retained as partial negative
   (`ring33_bspline_huber_m0_early_stop.txt`).
2. **Trilinear 2x2x2 support (69.12 um XY footprint, both modes):**
   `rel_ind = 1.05e-11 / 1.02e-11`, `iters = 1410 / 1416`, peak RSS
   `8,682 / 8,238 MiB`, `seen_coeffs = 4,378,331 / 4,378,187` (6.59%),
   360-degree percolation 63.1% / 64.4%, `seen_W_span = 3.347 / 3.378`
   turns. Validation outlier tail not cut:

| L0 shift | H > 0.1 (vs B-spline) | `strict_sup` H > 0.1 (med) | V > 0.1 (vs B-spline) | `strict_sup` V max | `reg_fill` slope med | Held secant med |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 111/1538 (113) | 26/1021 (0.000283) | 153/3690 (146) | 0.788 | 0.8369 | 0.7140 |
| 0 | 117/1523 (113) | 25/1018 (0.000316) | 147/3690 (143) | 0.809 | 0.8407 | 0.6864 |

`strict_sup` H median improved slightly (`0.000380/0.000356 ->
0.000283/0.000316`) and gap slopes/held secants improved, but global tail
counts and maximum V worsened. Negative retained. Manifest
`9a367318ab1a766151f13f92a86f72b390296291c59e9480942bb743334caed7`.

## 5. Interpretation and remaining limitations

- At 34.56 um with real 3D thickness (0.55-1.11 mm), the pure H/V + axis
  objective recovers unit angular advance and small median drift where
  fibre support exists (`strict_sup` H median ~0.0003 turns; V
  `strict_sup` almost entirely <=0.1).
- `reg_fill` validation points are 95.7% of withheld H points. In these
  gaps, curvature order-2 nullspace modes (affine ramps) and predicted AFV
  outlier traces still produce ~7% H traces and ~4% V traces over 0.1 turns,
  with maximum 3.1 turns at 33 planes. Neither Huber `delta=0.1` nor
  trilinear 2x2x2 support fixed this.
- Every local/band result is **numerical consistency**, not physical sheet
  identity. `held.bin` has zero strict-supported samples in all fine
  slabs and reports `ABSTAIN_REG_FILL_ONLY`.
- Independent blind physical validation on three consecutive real turns
  in CT is still missing because `physical_registration = PENDING` and the
  authorised CT budget of 300 blocks / 600 MiB is exhausted (0 complete
  pairs of 153; hundreds/thousands of positions missing per conversion).

## 6. Measured compute and scaling estimates

Local host: 8 CPU threads, 24 GB RAM.

| Run | Nodes | Peak RSS | PCG iterations | Solve time |
| --- | ---: | ---: | ---: | ---: |
| 5x5x0.28 mm crop CHOLMOD | 203,850 | ~3.5 GB | direct | ~1 min |
| 10x10x0.14 mm crop CHOLMOD | 436,600 | ~3 GB | direct | ~1 min |
| ring153 360° 3 planes | 309,912 | <3 GB | direct | <1 min |
| ring34 360° 3 planes (36 tiles) | 5,904,522 | 16.1-16.5 GB | 286 / 303 | 536-588 s |
| ring34hv (Ribbon-Schwarz) | 5,904,522 | 3.56-3.63 GB | 179 / 194 | 132-142 s |
| ring34z17 360° 17 planes | 34,189,295 | 13.1 GB | 993 / 1001 | ~50 min each |
| ring34z33 360° 33 planes | 66,480,183 | 11.6 GB | 1373 / 1394 | ~85-90 min each |
| ring34rob trilinear | 66,480,183 | 8.68 / 8.24 GB | 1410 / 1416 | ~67-70 min each |

Planning estimates (not measurements) for larger volumes:

- Full 9.83 mm band at 34.56 um: ~396M active / ~582.5M box nodes.
  Measured partial FP64 `ring285_gf1e2_m0` startup on dual EPYC 9654
  (see Section 6.1 below) reached `28.8 GB` peak RSS with zero overflow.
- Existing 9.6 cm AFV: ~3.9B active / ~5.8B box nodes; with Option A2
  (`29 B/node` dense fine arrays + trace/MG/agg overhead), fits in
  `~210-240 GB` RAM on a populated DDR5 CPU host.
- Whole ~18 cm scroll: ~7B active / ~10.5B box nodes (`~84 GB` final FP64
  field); with Option A2 (`--precision mixed --mg-l0-smooth 0`), dense
  fine arrays require `~305 GB` plus `~70-90 GB` trace/MG/agg overhead
  (`~375-395 GB` planning estimate on a `>= 512 GB` populated DDR5 host;
  `~23-45 min` at `rtol = 1e-7` or `~46-90 min` at `rtol = 1e-11` for
  260-500 GB/s effective DRAM bandwidth). CT fibre tracing is additionally
  required for unscanned ends.

### 6.1 Option A2 (`HybridMGPrecond` + mixed precision) verification on dual EPYC 9654

Rented Vast.ai host `m:146109` (`2x AMD EPYC 9654`, 192 physical Zen 4 cores,
AVX-512, 768 MiB L3, 125 GiB RAM; STREAM triad measured **`24.3 GB/s`**
single-socket/single-thread first-touch and **`58.6 GB/s`** dual-socket with
parallel first-touch — indicating sparsely populated DDR5 channels with 128 GB
across 24 slots). Logs are archived outside Git at
`/mnt/fast4/vesuvius-org/experiments/sprezzatura-ribbon34-campaign/epyc9654/`.

Verified synthetic controls (`-O2 -march=native -Wall -Wextra -Werror`, zero
warnings, `controls=PASS`): `vertex_stencil_64bit` (`base=10644987597`,
`max_idx=10644990719`), `mg_checks` (`err_galerkin=3.53481e-16`,
`err_agg=1.34701e-13`, `err_sym_add=4.31169e-14`), `mixed_equiv_control`
(`rel_ind=1.9343e-13`, `sol_diff=6.1211e-10`), and `mixed_huber_control`
(`gap_floor=1e-2`, `rel_ind=4.06166e-14`, `drift=0.111326` vs ref `0.111294`).

Real-data Paris4 `34.56 um` comparisons (mode 0, `--solver mg --mg-l0-smooth 0
--mg-first-stride 16 --unseen-smooth 0 --gap-floor 1e-2`, `OMP_NUM_THREADS=32
OMP_PROC_BIND=spread OMP_PLACES=cores` for `ring`, `16`/`close` for `crop`):

| Run | Nodes | Precision | `iters` | `rel_ind` (`long double`) | `setup_sec` | `pcg_sec` | `l0_smooth` ms/call | `mg` total ms/call | `peak_rss_mb` | `seen_W_span` | `H strict_sup >0.1` (med) | `H all >0.1` (max) | `V all >0.1` (max) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Baseline `ring33_m0` (`gpu-1`, `gf=0`) | 66.48M | fp64 | 1373 | `2.00e-13` | 321.9 | 4714.4 | — | — | 11,624 | 2.860 | 28/1023 (`0.000380`) | 113/1538 (`1.129`) | 146/3690 (`3.128`) |
| `crop_fp64` | 0.44M | fp64 | 2323 | `9.96e-12` | 0.45 | 20.49 | 0.161 | 4.08 | 1,347 | 0.2806683396 | 0/4 (`7.55e-7`) | 0/16 (`0.00361`) | 0/207 (`0.00173`) |
| `crop_mix` | 0.44M | mixed | 2500 | `1.19e-11` | 0.20 | 21.60 | 0.055* | 1.97* | 1,347 | 0.2806683391 | 0/4 (`7.55e-7`) | 0/16 (`0.00361`) | 0/207 (`0.00173`) |
| `ring33_gf1e2_m0` | 66.48M | fp64 | 2499 | `1.02e-11` | 23.63 | 783.20 | 28.91 | 110.10 | 3,765 (3,827 PCG) | 2.6334619231 | 28/1023 (`0.000374`) | 109/1538 (`0.665`) | 130/3690 (`1.154`) |
| `ring33_gf1e2_m0_mixed` | 66.48M | mixed | 2909 | `1.71e-12` | **9.84** | **688.34** | **14.39** | **82.27** | **3,302 (3,336 PCG)** | 2.6334619231 | 28/1023 (`0.000374`) | 109/1538 (`0.665`) | 130/3690 (`1.154`) |

*\*`crop_mix` `l0_smooth` / `mg` total shown at `calls=25` (L3-resident); `ring33` rows show `mg_timing_final`.*

Key verified findings:
- **`--gap-floor 1e-2` alone** (no Huber) cut `val_V_all max` from `3.128 -> 1.154`
  and `over_0.1` from `146 -> 130`, `val_H_all max` from `1.129 -> 0.665` and
  `over_0.1` from `113 -> 109`, while preserving `val_H_strict_sup = 28/1023`
  (`med = 0.000374` vs `0.000380`). `seen_W_span` moved from `2.860 -> 2.633`
  (reduced empty-gap excursion).
- **Option A2 (`--precision mixed`)** matched FP64 to 10–11 significant digits
  on `seen_W_span`, `val_H` and `val_V`, reached tighter `rel_ind`
  (`1.71e-12` vs `1.02e-11`), cut `setup_sec` by `2.4x` (`23.63 -> 9.84 s`),
  cut pure L0 `l0_smooth` DRAM time by `2.01x` (`28.91 -> 14.39 ms/call`),
  cut `pcg_sec` (`783.2 -> 688.3 s`) despite `+16.4%` iterations (`2499 -> 2909`),
  and cut PCG `peak_rss_mb` by `491 MB` (`3,827 -> 3,336 MB`, **`3.5x` below
  baseline `11,624 MB`**).
- **`ring285_gf1e2_m0_fp64_partial`** (`285x1311x1559 = 582,496,965` nodes,
  `66,617,382` seen, `85,453` traces, `96.29%` in giant 360° component,
  `n_agg=530,173` at `radius=14.90`): built cleanly with zero overflow,
  `peak_rss_mb=28,823 MB`, `mg_timing` `1,852 ms/call` (`l0_smooth=269 ms`,
  `l1_cycle=974 ms`, `agg=609 ms`, `coarsest=41 ms`), reached `iter=225`
  (`rel=0.00805`) before stopping intentionally to migrate to a populated
  DDR5 host.
- **Not yet run (deferred to populated DDR5 Option A2 host):** `ring33` mode 1,
  sub-`0.01` Huber (`0.005`/`0.01`), `nz=65`, `nz=129`, and full converged
  `nz=285`. Status remains **`NO_GO / BLOCKED`** and
  `physical_registration = PENDING`.

### 6.2 Native `sprezzatura` CUDA reconstruction, target-inpainting root cause, and `19.2 um` verification (`m:150485`)

On rented Vast.ai host `m:150485` (`2x AMD EPYC 7662`, 122.4 effective cores,
1.45 TB RAM, `2x NVIDIA A40` 46 GB VRAM, CUDA 13.2), logs and receipts
archived outside Git at
`/mnt/fast4/vesuvius-org/experiments/sprezzatura-ribbon34-campaign/m150485/runs/`:

1. **Pure-fibres `n_HV` normal prior + Huber on Sean AFV v2 (`p4_hv`, `p5_hv_huber`):**
   Adding the 3D `n_HV` normal prior (`hv1e4` / `hv1e3`, `fp64`, `rel_ind <= 5.12e-11`,
   `controls=PASS`) lifted `seen_W_span` to `60.41 / 68.02` turns, but hit a
   structural ceiling against official Paris4 references (`same_windings med = 0.183 / 0.196`,
   `rel dW/dwa = 0.474 / 0.522`). Sub-0.05 Huber Semismooth Newton (`delta = 0.05 / 0.02`,
   `rel_ind <= 5.61e-12`, `frac_v_down = 0.37% / 4.20%`) did not move `dW/dwa` (`0.521 / 0.520`).
2. **Native `sprezzatura` CUDA BF16 inference & ridge tracing (`p6_reconstruct`, `p6_ridge_vs_sean`):**
   All `33/33` `sprezzatura-nn selftest cuda:0 bf16 first` checks passed.
   On full-XY Paris4 L2 crop `z=[8640,8832), y=[1152,6272), x=[1792,7680)` (`9.6 um`):
   - `sprezzatura fibres` (`Qual V2 + ridge + sheet_lock`, `2x A40`): `147.25 s`,
     `4,339` windows, `8.89 GB` peak RSS; traced `59,609` H (`60.3 m`) + `81,972` V
     (`61.3 m`), `11.54M` pts, `99.3%` block stitching (`21,468` joined / `150` open),
     `645,643` same-fibre pairs (`pairs.bin`). On `cid=92`, native `ridge` covered
     `43/44` wraps (`97.7%` within `<= 25 um`) vs Sean AFV v2's `25/44` (`56.8% <= 40 um`).
   - `ribbon_schwarz` on native `ridge` (`ring33`, `mode=1`, `fp64`, `20.4%` seen):
     `ridge33_gf1e2_m1` (`rel_ind=1.02e-11`) cut `val_H_strict_sup > 0.1` to `16/2198`
     (`0.73%`, 3.8x cleaner than Sean's `2.74%`), and `ridge33_hv1e3_m1` (`rel_ind=7.00e-11`)
     nearly halved `same_windings` (`0.196 -> 0.102`), though pure-fibre `max_H_turns = 0.934 < 1.0`
     still collapsed radially without WSM.
   - `sprezzatura winding` (`WSM v3`, `2x A40`): `ratio=4` (`38.4 um`, `5m45s`, `1,184` windows,
     `0` frustrated edges, `24.7M / 90.4M = 27.3%` observed) and `ratio=2` (`19.2 um`, `11m43s`,
     `1,184` windows, `88.7M / 331.6M = 26.75%` observed on `44x2560x2944` centered at `z_L2=8750`).
3. **Root cause of the historical ~50% WSM winding deficit & `99.7%` pair drop (`p7`, `p8`, `p9`):**
   - `observed == 1` covers only `~27%` of voxels; `target = 0` on the `~73%` inter-sheet air gaps.
     Because edge targets average `0.5 * (T_lo + T_hi) * h`, `obs-gap` edges attenuate `T_obs` by 50%
     and `gap-gap` edges act as a zero-gradient sink (`cid=92` `dW/dwa = 0.579`, `cid=93 = 0.526`).
   - Masked 6-neighbour harmonic target diffusion strictly into `observed == 0` gaps (`inpaint_target_passes`,
     leaving `observed == 1` bit-for-bit unchanged) solved this deficit.
   - Separately, `fibre_pairs.cpp` previously required all `16/16` trilinear corners observed, dropping
     `623,081 -> 2,094` (`99.7%`) pairs at `38.4 um`. Opt-in `fibres.require_support: false` retains
     gap-bridging pairs while preserving default `true`.

Global 3D Multigrid PCG + IRLS verification against official Paris4 references (non-fitting evaluation only):

| Run | Spacing | Grid nodes | `inpaint` | `true_rel` | `SAME` med / p95 / max (`>0.25`) | `cid=92` (44) | `cid=93` (31) | `adj_err` med (`>0.50`) | `pair_err` med / max |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |
| `wsm_only` (baseline bug) | 38.4 um | 90.4M | 0 | `9.24e-9` | `0.1006 / — / 0.4376` (`3/24`) | `0.579` | `0.526` | `0.454` (`38/96`) | `4.84 / 18.17` |
| `wsm_inp16_only` | 38.4 um | 90.4M | 16 | `8.65e-9` | `0.1018 / 0.2019 / 0.2100` (`0/24`) | `0.8684` | `0.8649` | `0.1798` (`8/96`) | `1.471 / 5.548` |
| `wsm_inp16_cut_lag01_w2_hp025` | 38.4 um | 90.4M | 16 | `9.58e-9` | `0.1097 / 0.1997 / 0.2095` (`0/24`) | `0.8518` | `0.8574` | `0.1883` (`8/96`) | — |
| `wsm19_inp32_only` | **19.2 um** | **331.6M** | **32** | `9.76e-9` | **`0.0677 / 0.1143 / 0.1733`** (**`0/23`**) | **`0.8833`** | **`0.8950`** | **`0.1534`** (`4/90`) | **`1.268 / 5.417`** |
| `wsm19_inp32_cut_lag01_w2_hp025` | **19.2 um** | **331.6M** | **32** | `9.92e-9` | `0.0707 / 0.1174 / 0.1726` (`0/23`) | `0.8744` | `0.8880` | `0.1547` (**`3/90`**) | `1.343 / 5.828` |

Both opt-in controls (`fibres.require_support` default `true`, and `inpaint_target_passes` in `[0, 64]`
default `0`, implemented in both resident `inpaint_target()` and 3-plane streaming `scroll prepare`)
were ported into `engine/` and passed `6/6` C++ workflow unit tests on `m:150485` (`workflow_fibre_pairs_test`,
`workflow_observations_test`, `workflow_prepare_grid_test`, `workflow_sweeps_test`,
`workflow_reconstruct_test`, `workflow_winding_import_test`, including bit-for-bit streaming parity).
Status remains **`NO_GO / BLOCKED`** and `physical_registration = PENDING` pending full-Z scaling,
mesh extraction audit, and release qualification.

### 6.3 Azimuthal compression root cause & blind `ct_pitch` correction (`p10_winp_ablation`, local implementation)

Follow-up diagnostics on `m:150485` (before teardown; logs outside Git at
`/mnt/fast4/vesuvius-org/experiments/sprezzatura-ribbon34-campaign/m150485/runs/`)
isolated the remaining ~`10-12%` radial slope deficit at `19.2 um`:

- **Single-tile `g·n` projection + multi-tile blending (`qcoh = mag/raw_mag`):**
  median `0.9970` (`mean = 0.9853`, single-tile `0.9977`, multi-tile `0.9957`) —
  only `~1.5%` shrinkage.
- **Line integral of `inpaint=32` `target.npy` at `19.2 um`:**
  `cid=92 = 42.76/43.0` (`0.9945`, `med_wrap = 0.9502`, `1/43 > 0.50`),
  `cid=93 = 32.17/30.0` (`1.0723`, `med_wrap = 0.9772`, `3/30 > 0.50`).
- **Negative control `p10_winp_ablation` (`38.4 um`, raising weight of inpainted
  unobserved nodes from `1e-4` to `0.05` / `0.20`):** converged in `30 / 34` iters
  (`55.7 / 148.6 s`), but did not raise `cid=92` (`0.8631 / 0.8711` vs `0.8684`),
  lowered `cid=93` (`0.8121 / 0.8258` vs `0.8649`), and worsened `SAME_WINDINGS`
  (`max 0.2100 -> 0.3603 / 0.4419`, `6/24 > 0.25`).
- **Actual root cause (compression-dependent WSM `||T||` bias across 360°):**
  comparing true inter-sheet pitch against observed WSM `1 / ||T||` at `19.2 um`:

| Sector | True pitch med | WSM `1 / ||T||` med | Ratio (`true / WSM`) |
| --- | ---: | ---: | ---: |
| `cid=93` (open) | `286.1 um` | `262.5 um` | `1.090` |
| `cid=92` (open) | `247.2 um` | `239.8 um` | `1.031` |
| `cid=94` (medium) | `222.8 um` | `245.5 um` | `0.908` |
| `cid=97` (compressed) | `188.4 um` | `233.3 um` | `0.808` |
| `cid=95` (compressed) | `151.7 um` | `194.0 um` | `0.782` |
| `cid=96` (heavily compressed) | `89.4 um` | `126.4 um` | `0.708` |

  Across 12 radial rays at 360° from the umbilicus (`z=22`), open rays integrated
  `107-114` turns while compressed rays (`30°`, `210°`, `300°`) integrated `71-85`
  turns (median `103.2`, std `13.5`). Because a scalar field enforces zero curl
  around 360°, the global solve compromises near `~0.88-0.90`.

- **Implemented opt-in blind fix (`ct_pitch`):** added
  `correct_target_pitch_from_ct` (`engine/include/wf/observations.hpp`,
  `engine/src/workflow/observations.cpp`) and recipe/streaming support in
  `recipe.cpp` and `prepare_grid.cpp` (strictly before `inpaint_target_passes`,
  disabled when omitted, pinned in `PREPARE.json`). It measures local 1D CT
  autocorrelation along observed WSM normals on a coarse probe lattice (skipping
  empty air blocks), applies a 3×3×3 median filter and damped log-scale
  diffusion, and rescales observed target magnitudes while preserving unit
  direction, mask and weights. Synthetic resident and streaming tests run locally
  on `gpu-1`; **real Paris4 `19.2 um` evaluation with `ct_pitch` awaits a new GPU
  instance** (`m:150485` is no longer available). Status remains **`NO_GO / BLOCKED`**
  and `physical_registration = PENDING`.

### 6.4 Integrated `prob_peaks`, `sparse_air`, default `wsm_air_max=0`, CUDA solver and mesh audit (`m:11695`, `2x RTX 4090`)

The remaining Stage 1–3 integration work landed on `feat/paris4-cuda-mg-pcg`
and was validated on `m:11695` (`2x RTX 4090`, `sm_89`; logs outside Git at
`/mnt/fast4/vesuvius-org/experiments/sprezzatura-ribbon34-campaign/m11695_prob_peaks/`
and `/mnt/fast4/vesuvius-org/experiments/sprezzatura-ribbon34-campaign/m11695_cuda_integrated/`).
Stage 1 fixed the `overlap_edges = 0` reduced-lattice bbox/spatial-hash bug
and two `sparse_air` reopen/channel bugs in `winding_stream.cpp`, emitted
contiguous `make_format_id(iz, iy, ix)` tile IDs, defaulted
`ReconstructOptions::wsm_air_max` to `0.0` (negative disables), aligned
`wsm_ridge_ingest.hpp` with `scroll prepare` (`--confidence-weights 1`,
`--unobserved-weight 1e-4`), added `--prob-peaks` / `--prob-npy` (plus Control
`[10]` in `--self-test`), and guarded `gal_parent_1d(f, fn, cn)` identity
semi-coarsening. Local `sm_75` verification passed `10/10` controls
(`SELF_TEST=PASS`, `[10] prob_peaks probes=60/165 p50=1.21429 mean_scale=1.18013`).

Real Paris4 `19.2 um` (`44x2560x2944`, `331.6M` nodes, crop `8640:8832,1152:6272,1792:7680`,
Z nodes `[32, 76)`, `inpaint=32`, `prob_peaks` 1D peak-density scaling) results:

| Run | Air skipped / Sync frustrated | `n_obs` / `mean_scale` | Solver / wall | `true_rel` | `SAME` (n=23) med / max (`>0.25`) | `RELATIVE` med slope (`92/93/94/95/96/97`) | `adj_err` (n=90) med (`>0.50`) | `pair_err` (n=1462) med / max |
| --- | --- | --- | --- | ---: | --- | --- | --- | --- |
| `p11` (`guards=off`, CPU) | `0/1184` (no robust sync) | `88.81M` / `1.06727` | `400` it / `2,004.8 s` | `1.07e-8` | `0.0699 / 0.1615` (`0`) | `0.8210` (`0.936/0.956/0.730/0.125/0.912/0.469`) | `0.1429` (`8`) | `0.5535 / 3.8516` |
| `p12` (`guards=safe`, CPU) | `0/1184`, `221/4405` (`5.02%`) | `88.81M` / `1.06694` | `400` it / `1,995.2 s` | `1.10e-8` | `0.0699 / 0.1617` (`0`) | `0.9418` (`0.932/0.952/0.774/1.064/0.900/0.988`) | `0.1104` (`2`) | `0.6578 / 3.0346` |
| `p12_cuda` (`arith`, `maxiter=400`) | reused `p12` | `88.81M` / `1.06694` | `21.6 s` pcg / `42.1 s` wall | `1.44e-5` | — | — | — | — |
| `p12_cuda` (`arith`, `maxiter=800`) | reused `p12` | `88.81M` / `1.06694` | `656` it / `35.5 s` pcg (`56.0 s` wall) | `5.18e-9` | `0.0699 / 0.1617` (`0`) | `0.9418` (`0.932/0.952/0.774/1.064/0.900/0.988`) | `0.1104` (`2`) | `0.6578 / 3.0346` |
| `p13` (Pillar A + `air_max=0`, CUDA) | `376/1184`, `54/3033` (`1.78%`) | `88.70M` / `1.07975` | `730` it / `39.7 s` pcg (`60.2 s` wall) | `5.58e-9` | `0.0635 / 0.1576` (`0`) | `0.9327` (`0.930/0.953/0.801/1.080/0.890/0.936`) | `0.1279` (`2`) | `0.6528 / 3.0146` |

Key findings from `m:11695`:

- **CUDA speedup & parity (`p12_cuda` vs `p12` CPU):** `p12_cuda` (`12.9 GB`
  VRAM, `38.9 B/node`, `--coarsen arith --fmg 1 --rtol 1e-8 --maxiter 800`)
  reached `true_rel = 5.18e-9` in `35.5 s` pcg / `56.0 s` wall (`35.6x` faster
  wall than CPU `1,995.2 s`). Across all `88,809,009` observed nodes:
  `rel_l2 = 7.859e-8`, `med_abs = 7.273e-7`, `p95_abs = 4.145e-6`,
  `max_abs = 2.660e-5`, `gpu_span = 124.263855` vs `cpu_span = 124.263861`.
- **Pillar A + default `wsm_air_max=0` (`p13` vs `p12`):** `PLAN.json`
  automatically set `air_max: 0`, skipping `376/1184` air windows. Inference
  time dropped from `429.7 s` to `236.3 s` (`1.82x` faster; `p13` reconstruct
  wall `260.4 s`, total end-to-end with CUDA solve `320.6 s` / `5.3 min`).
  Frustrated overlap edges fell in count by `75.6%` (`221` -> `54`) and in
  fraction by `64.5%` (`221/4405 = 5.02%` -> `54/3033 = 1.78%`; satisfied
  affinity weight `99.9693%` -> `99.9668%`).
- **`galerkin` limitation at `331.6M` nodes:** `--coarsen galerkin --fmg 1`
  failed both before and after the `gal_parent_1d` identity fix with
  `ERROR: 27pt coarsest matrix is not SPD in Cholesky` (attributed to `float32`
  `atomicAdd` rounding across 9 dyadic levels; an FP64 Galerkin control run at
  `331.6M` nodes has not yet been performed). Keep `--coarsen arith` as
  default; no artificial diagonal shift was added.
- **Production `engine/` Stage 3 integration:** ported `prob_peaks`
  (`observations.hpp/.cpp`, `prepare_detail.hpp`, `prepare_grid.cpp`,
  `recipe.cpp`), `sparse_air` import (`pipeline.hpp`, `winding_import.cpp`,
  `recipe.cpp`, `prepare_grid.cpp`, `sweeps.cpp`), and matrix-free FP64
  `StructuredDeviceCycle` (`engine/backends/cuda/structured_mg.cuh`, wired in
  `field.cu` for `WF_FIELD_GEOMETRIC` without extra rows or reference
  weights; free-even-knot injection with `coarse_dim = (n + 1) / 2`, diagonal
  fallback for pathological masks, `projected_groups = 1`).
  All `63/63` `build/release` targets and `7/7` local C++ workflow tests
  passed (including cropped and 1-node-thick `sparse_air` parity).
  Standalone 6-case `sm_89` parity on `m:11695` (`STRUCTURED_MG_CUDA=PASS`,
  all `proj = 1`): `tiny_4x5x6_1pt` (`1` vs `55` Jacobi iters,
  `rel_err = 6.354e-14`), `tiny_4x5x6_6face` (`1` vs `19`,
  `rel_err = 1.765e-13`), `med_32x64x64_1pt` (`19` vs `670`,
  `rel_err = 7.103e-14`), `med_32x64x64_6face` (`16` vs `267`,
  `rel_err = 5.964e-13`), `odd_13x17x31_int_fixed` (`34` vs `136`,
  `rel_err = 2.973e-13`), and `even_fixed_16x16x16` (`61` vs `61`,
  `rel_err = 1.926e-16`).
- **Stage 2C mesh extraction & audit (`p12_cuda_800`, `slab_cells: 16`, `lscm`):**
  - Full-slab crossing stats at levels `-62`, `-38`, `-18`: `339,858`
    (`22.4%` 8/8 obs, `73.2%` >=1 obs, `~79.8 mm^2`), `487,074` (`26.5%` /
    `81.3%`, `~113.8 mm^2`), and `541,432` (`21.6%` / `71.9%`, `~138.3 mm^2`).
    Full-slab `sprezzatura run` failed on all three levels with
    `nonmanifold vertex fan`.
  - Cropped `44x64x64` runs: `lvl_62_s64_516_1007` (`obs_frac = 0.622`,
    `run_rc = 0`) produced `1,892` vertices, `2,178` faces, `109` components
    (`largest = 325`), `0.0737 mm^2`, trilinear field residual
    `med = 4.26e-5 / p95 = 0.00320 / max = 0.01066` sheets (`max_edge = 27.98 um`,
    `obs8 = 66.0%`), but `audit-surface` failed with
    `covered pixel outside the triangulation`. `lvl_38_s64_1566_2493`
    (`obs_frac = 0.698`, `run_rc = 0`) produced `8,500` vertices, `15,290`
    faces, `25` components (`largest = 4,718`), `0.5936 mm^2`, trilinear residual
    `med = 0.000375 / p95 = 0.00489 / max = 0.01336` sheets (`max_edge = 31.98 um`,
    `obs8 = 91.6%`), but `audit-surface` failed with
    `surface distortion exceeds limit` at `max_stretch = 1.5` (diagnostic
    `max_stretch = 10.0` reported `inconsistent normal or folded UV cell`).
    All `18` cropped `lvl_18` candidates failed with
    `overlapping or touching nonlocal UV triangles` or `nonmanifold vertex fan`.
- **Stage 2D merged `extract-sheet` fixes and real Paris4 `19.2 um` verification (`476a384` + follow-up):**
  Merged `origin/main` (`55ade43`, `feat/sheet-locked-mesh-extraction`) into
  `feat/paris4-cuda-mg-pcg` (`476a384`) and resolved three real-data defects
  in `engine/src/workflow/sheet_extract.cpp` (with regression tests
  `control6_saddle_manifold` and `control7_high_aspect_and_stiff_slim` in
  `engine/tests/sheet_extract.cpp`):
  1. **Saddle-face manifoldness & bowtie vertex fans (`extract_surface_nets`):**
     subdivided colliding parallel dual edges across saddle faces by
     `(edge_key, arc_id)`, guarded quad diagonal collisions via `used_edges`
     with a center-vertex fan fallback, extracted `split_bowtie_vertices()`,
     and hardened `is_topological_disk()`. Across all three full-band Paris4
     levels (`wsm19_cuda_p12_800.npy`, ~2.70M triangles total), `/tmp/diag_sn`
     dropped to `0` defects (`degen=0`, `deg3_edges=0`, `bad_wind=0`,
     `dup_tri=0`, `nm_fans=0`): `lvl_-62` (`340,548` verts / `668,101` faces),
     `lvl_-38` (`492,139` / `964,128`), `lvl_-18` (`543,736` / `1,064,675`).
  2. **High-aspect-ratio flattening & face-normal consistency (`flatten_fibre_aligned`):**
     raised `kDirectSolveLimit` to `1,000,000` (guarded by
     `kMaxDirectEntries = 45,000,000`), preserved topological `n_raw` face
     normals in local `(tH, tV)` frame construction, replaced fixed-circle MVC
     fallback with centered convex-lens Tutte (bit-exact `ldexp` power-of-2
     scaling, flip-checked Kabsch, `min_s2` conditioning threshold), and added
     adaptive geodesic dual-BFS bisection with `split_bowtie_vertices()`.
  3. **Stiff closed-bubble SLIM Cholesky stability:** raised `sd_weight` clamp
     to `1e14`, precomputed 6 triangle Cholesky slots (`TriSlots`), added
     per-vertex relative diagonal damping (`kProx + mult * vdiag[i]`, retrying
     `mult` in `{1e-8, 1e-6, 1e-4, 1e-2}` after clean re-assembly), and fell
     back cleanly to Jacobi-preconditioned 2x2 block PCG if all retries fail.

  Full-band `sprezzatura extract-sheet` results on `m:11695`
  (`WF_MAX_ARRAY_VALUES=400000000`, `pitch_um = 19.2`, `offsets_um = [0.0]`,
  `require_mask = false`; note `/workspace/paris4_ct/2` lacks air chunk
  `68/13/43`, so `sheet_lock: true` was run on `-62` and `-38`, not `-18`):

| Run | Wall | Raw / out verts | Faces | Charts | Grid (`HxW`) | Covered px | `flipped_faces` | Mesh stretch med / p95 / max | Grid stretch med / p95 / max | `ct_gain_mean` | Field `|W-level|` med / p95 / rms / max (sheets) | `VERIFIED.json` | `audit-surface` (`0.05`, `1.5`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `lvl_-62` (`sheet_lock=true`) | 117 s | 340,548 / 343,469 | 668,101 | 89 | 68x5640 | 234,781 | **0** | 0.0110 / 0.0595 / 110.2 | 0.0314 / 0.1591 / 4.71 | +30.41 | 0.157 / 0.370 / 0.205 / 0.581 | PASS | FAIL (`projection error`) |
| `lvl_-62` (`sheet_lock=false`) | — | 340,548 / 343,106 | 668,101 | 84 | 65x5495 | 229,460 | **0** | 0.0070 / 0.0432 / 283.0 | 0.0067 / 0.0382 / 4.63 | 0.00 | 0.00055 / 0.0052 / 0.0031 / 0.106 | PASS | FAIL (`distortion > 1.5`) |
| `lvl_-38` (`sheet_lock=true`) | 164 s | 492,139 / 504,070 | 964,128 | 807 | 85x12528 | 345,983 | **0** | 0.0113 / 0.1290 / 165.6 | 0.0332 / 0.1901 / 18.2 | +30.07 | 0.138 / 0.342 / 0.185 / 0.564 | PASS | FAIL (`projection error`) |

  Follow-up observation: mesh-level `sheet_lock` strictly respected
  `max_abs_delta_sheets <= 0.35` (`0.3496` on `-62`, `0.3471` on `-38`), while
  Stage-2 `pixel_lock` (`refine_grid_to_sheet`) scanned from the already-shifted
  `grid.xyz` instead of the original `W = level` surface, reaching
  `err_max = 0.581` (`-62`) and `0.564` (`-38`) sheets. Also `converged = false`
  at the 80-iteration SLIM cap (energies dropped `2.14e13 -> 7.00e8` on `-62`
  and `1.76e14 -> 1.10e9` on `-38`), and `0.0065%-0.18%` of grid triangles
  exceeded `1.5` distortion on small pinched bubbles/creases.

- **Stage 2E whole-sheet continuous `extract-sheet` v2 (`3ef6d5e` + v2):**
  To obtain one continuous flattened chart per whole turn without microscopic
  1-voxel handles, noise bubbles, cliff snaps, or per-vertex normal inversions,
  the following scoped changes were added to `engine/include/wf/sheet_extract.hpp`,
  `engine/src/workflow/sheet_extract.cpp`, `engine/src/workflow/pipeline.cpp`,
  `engine/src/workflow/recipe.cpp`, and `docs/guides/surfaces/native-sheet-extract.md`
  (with regression tests `control8a`/`8b`/`8c` in `engine/tests/sheet_extract.cpp`):
  1. **Guide pre-smoothing and speck filtering (`extract_surface_nets`):**
     optional cache-friendly parallel separable 3D Gaussian blur
     (`guide_smooth_sigma`, default `0`) used only for extraction while keeping
     locking strictly against the unsmoothed field, plus connected-component
     filtering (`min_component_faces`, `min_component_fraction`; always keeps
     the largest component).
  2. **Continuous sheet-lock bounds and anti-fold guards (`lock_mesh_to_sheet`,
     `refine_grid_to_sheet`):** replaced the snap-to-zero cliff with 10-step
     bisection (`clamp_shift_continuous`), bounded Stage 1 and Stage 2
     combined deviation against `target_level` when `multi_turn` is `false`,
     and added 24-pass anti-fold normal guards (`anti_fold_min_cos`, default
     `0.35`; `0.75` configured explicitly in the Paris4 locked runs).
  3. **Consistent normals and circular-arc lens Tutte fallback:** replaced
     per-vertex gradient sign flips in `compute_smooth_normals()` with
     per-component majority votes, switched `refine_grid_to_sheet()` to
     area-weighted incident-triangle normals matching `surface_audit.cpp` with
     one global majority sign vote, and replaced the pinched `sin(pi*t)` Tutte
     boundary in `solve_convex_lens_tutte()` with a constant-curvature
     circular-arc lens (`alpha = pi/3`, nearest power-of-2 scaling, `1e-6`
     floor for `nf > 64`).

  Local `build/release` (`-Werror -Wpedantic`, 0 warnings) passed
  `workflow_sheet_extract_test` (`control1`–`control8`, including `control3`
  untouched and `control8c` verifying Tier-2 circular-arc Tutte fallback with
  `used_poisson = 0`, `charts = 1`, `flipped_faces = 0`, `stretch_p95 = 0.0021`),
  `workflow_reconstruct_test`, and `workflow_prepare_grid_test`. Remote
  `m:11695` `build/cuda_nn` has `BUILD_TESTING=OFF`.

  Full-band real Paris4 `19.2 um` v2 verification on `m:11695`
  (`wsm19_cuda_p12_800.npy`, `WF_MAX_ARRAY_VALUES=400000000`, `pitch_um = 19.2`,
  `require_mask = false`, `min_component_fraction = 0.01`,
  `guide_smooth_sigma = 1.5` at `-62` and `3.0` at `-38`/`-18`; locked runs
  used `smoothness = 8.0`, `anti_fold_min_cos = 0.75`; `/workspace/paris4_ct/2`
  lacks air chunk `68/13/43` for locked `-18`):

| Run (v2 vs v1 `d51a493`) | Wall | Verts / Faces | Charts (v1 -> v2) | Seed (`pois`) | `conv` (`it`) | `flips` | Grid (`HxW`, px) | Mesh stretch med / p95 / max | Grid stretch med / p95 / max (`>1.5`) | `ct_gain` | Unsmoothed `|W-lvl|` med / p95 / max (`>0.35`) | Normal align pos / neg (`min_al`) | `audit-surface` strict (`0.05`, `1.5`) | `audit-surface` diagnostic-only |
| --- | ---: | ---: | ---: | :---: | :---: | ---: | --- | --- | --- | ---: | --- | --- | --- | --- |
| `lvl_62_nolock` (`sigma=1.5`) | 53 s | 334,560 / 656,220 | 84 -> **1** | `true` | `true` (15) | **0** | 64x5064 (226,656) | 0.0059 / 0.0328 / 0.2018 | 1.0057 / 1.0319 / 1.2364 (`0`, `0.0000%`) | 0.00 | 0.0179 / 0.0848 / 0.2545 (`0`, `0.0000%`) | 1,329,318 / **0** (`+0.9512`) | FAIL (`projection error`) | `diag035` (`0.35`, `1.5`): **`NUMERICAL_CHECKS_PASSED`** (`443,106` tris, `108,454` overlaps separated) |
| `lvl_62_lock` (`sigma=1.5`, `cos=0.75`) | 88 s | 334,560 / 656,220 | 89 -> **1** | `false` | `true` (50) | **0** | 69x5108 (230,326) | 0.0087 / 0.0485 / 0.4260 | 1.0255 / 1.1340 / 1.9261 (`59`, `0.0131%`) | +31.24 | 0.1336 / 0.2987 / 0.3481 (`0`, `0.0000%`) | 1,351,080 / **0** (`+0.2985`) | FAIL (`projection error`) | `diag035` (`0.35`, `1.5`): FAIL (`surface distortion exceeds limit`) |
| `lvl_38_nolock` (`sigma=3.0`) | 62 s | 453,441 / 889,076 | — -> **1** | `true` | `true` (16) | **0** | 81x7169 (321,191) | 0.0046 / 0.0304 / 0.3473 | 1.0043 / 1.0288 / 1.3051 (`0`, `0.0000%`) | 0.00 | 0.0502 / 0.1574 / 0.4194 (`27`, `0.0084%`) | 1,883,907 / **0** (`+0.9457`) | FAIL (`projection error`) | `diag045` (`0.45`, `1.5`): **`NUMERICAL_CHECKS_PASSED`** (`627,969` tris, `152,108` overlaps separated) |
| `lvl_38_lock` (`sigma=3.0`, `cos=0.75`) | 114 s | 453,441 / 889,076 | 807 -> **1** | `false` | `true` (60) | **0** | 98x7213 (324,663) | 0.0073 / 0.0451 / 0.3590 | 1.0264 / 1.1309 / 2.9058 (`103`, `0.0162%`) | +32.97 | 0.1222 / 0.2885 / 0.3689 (`4`, `0.0012%`) | 1,904,461 / **2** (`-0.1062`) | FAIL (`projection error`) | `diag035`: FAIL (`projection error`); `diag045`: FAIL (`distortion > 1.5`) |
| `lvl_18_nolock` (`sigma=3.0`, no CT) | 61 s | 512,042 / 1,002,744 | — -> **1** | `true` | `true` (18) | **0** | 81x8353 (359,549) | 0.0031 / 0.0335 / 0.7465 | 1.0029 / 1.0307 / 1.5046 (`2`, `0.0003%`) | 0.00 | 0.0371 / 0.1384 / 0.5397 (`704`, `0.1958%`) | 2,106,948 / **0** (`+0.9418`) | N/A (no CT) | N/A (no CT) |

  Key note: diagnostic `audit-surface` thresholds (`0.35` / `0.45`) are NOT
  formal release acceptance; formal strict `audit-surface (0.05, 1.5)` failed
  on every CT-backed run, and `physical_acceptance` remains `false`.
  In `lvl_38_lock`, `2 / 1,904,463` (`0.000105%`) triangle corners retained
  negative normal alignment and `103 / 634,821` (`0.0162%`) exceeded `1.5`
  distortion (in `lvl_62_lock`, `0` negative corners and `59 / 450,360 = 0.0131%`
  exceeded `1.5`). Evidence summaries (JSON configs, receipts, audit logs,
  `summary_metrics.txt`, no binaries) are backed up outside Git at
  `/mnt/fast4/vesuvius-org/experiments/sprezzatura-ribbon34-campaign/m11695_cuda_integrated/sheet_extract_v2/`.
  After the `m:11695` runs, independent read-only diff review
  (`Whole Sheet Extract Diff Reviewer`, `PASS_WITH_NOTES`, `0` High; `/mnt` was
  absent in the reviewer's sandbox, so archived receipt verification remained
  with the parent session) flagged two defensive edge cases, both resolved and
  re-verified locally: precomputing `turn_level(*target_level, *turn)` outside
  `noexcept` helpers, preserving non-finite (`NaN`) voxels across
  `gaussian_blur_3d()`, bounding `guide_smooth_sigma` to `[0, 16]`, validating
  `anti_fold_min_cos` in `refine_grid_to_sheet()`, and guarding `sc_arg`
  before `ilogb`.

Status remains **`NO_GO / BLOCKED`** and `physical_registration = PENDING`
pending full-Z scaling, manifold single-sheet surface extraction/audit passing
`AUDIT.json`, independent physical registration, and release qualification.

### Milestones 1–3: Stage-2 `pixel_max_stretch` guard, 3-turn CT validation, and 2-Level Schwarz `3.686 mm` scaling

- **Milestone 1 (Stage-2 `pixel_max_stretch` guard, frozen in `engine/`):**
  added `SheetLockOptions::pixel_max_stretch = 1.45` and trailing
  `pitch_um = 0.0` in `refine_grid_to_sheet()` with a 48-pass
  1-pixel-dilated discrete-maximum-principle diffusion guard checking
  `anti_fold_min_cos`, triangle stretch (`s_maj` / `s_min_inv`), corner normal
  alignment (`>= 0.05`), and triangle-center `target_sheet_deviation`.
  Added unit test `control8d` (sharp `+28 um` Stage-2 spike with
  `anti_fold_min_cos = 0.35` and opposite initial normals:
  `unbounded_st = 1.57269` -> `capped_st = 1.17358 <= 1.45`,
  `spike_dz = 7.4515`). On real Paris4 `p12` (`m:11695`, ~14M corners across 9
  sheets), **`align_neg` dropped to `0` on every sheet**:
  - `lvl_62_lock` (Stage-1+2): `grid_st>1.5 = 6 (0.0013%, max=1.740)` (down
    from `59`), `align_neg = 0 (min=+0.259)`, `ct_gain = +31.24`.
  - `lvl_62_lock_nopx` (Stage-1 only control): `grid_st>1.5 = 4 (0.0009%,
    max=1.619)`, `align_neg = 0 (min=+0.394)`.
  - `lvl_38_lock` (Stage-1+2): `grid_st>1.5 = 30 (0.0047%, max=2.162)` (down
    from `103`), `align_neg = 0 (min=+0.133)`, `ct_gain = +32.97`.
  - `lvl_39_lock` and `lvl_37_lock`: `grid_st>1.5 = 0 (0.0000%, max=1.448)`,
    `align_neg = 0`.
  - Residual Stage-1 stretch accounts for `4/6` triangles on `lvl_62_lock`;
    code was frozen after confirming Stage-2 raises `-62` `<=20 um` CT ridge
    adherence from `83.7%` (Stage-1 only) to `89.4%` (`nolock`: `67.8%`).

- **Milestone 2 (Real CT & 3-turn physical validation on `p12`, `z_L2 = 8750`):**
  all six locked consecutive turns (`-63/-62/-61`, `-39/-38/-37`) reached
  `components = 1`, `converged = true`, `flipped_faces = 0`, `align_neg = 0`,
  and `ct_gain = +25.50..+32.97`:
  - `triplet_63_62_61`: `polar_cross = 0/720` both pairs (spacing
    `26.8/137.7/368.1` and `26.6/131.7/373.1 um`); 3D signed separation
    `neg = 3/11,371` and `13/11,517`.
  - `triplet_39_38_37`: `polar_cross = 2/720` at `34.0-35.0 deg` (real
    non-star-shaped hairpin fold confirmed visually); 3D signed separation
    `neg = 0/15,947 (min=+1.0, med=97.0 um)` and `1/16,234 (med=97.2 um)`.
  - 360° CT ridge adherence (`s_near`, `z_L2 = 8750`): `-62` improved
    `nolock -> lock_nopx -> lock` (`ct0`: `79.8 -> 96.5 -> 103.9`, contrast:
    `39.7 -> 56.4 -> 63.7`, `<=20 um`: `67.8% -> 83.7% -> 89.4%`, jumps:
    `108 -> 66 -> 47`); `-38` improved `nolock -> lock` (`ct0`: `98.4 -> 120.9`,
    contrast: `49.9 -> 72.7`, `<=20 um`: `77.4% -> 93.1%`, jumps: `106 -> 38`).
  - Visual inspection of `paris4_ct_3turns_overlay.png` and
    `paris4_flattened_ct_compare.png` confirmed clean hairpin tracking on
    `-39/-38/-37`, a localized delamination/drift cross on `-63/-62/-61` in
    Zoom W, and continuous orthogonal H/V papyrus fibre recovery under locking.
  - Official `same_windings.json` (`W = -106.5..-73.9`) and
    `relative_windings.json` (`cid=92, 93, 96`) lie outside `-63..-37`,
    motivating `-92` extraction in Milestone 3.

- **Milestone 3 (2-Level Schwarz `3.686 mm` coupled solve & tall sheets):**
  - WSM v3 inference (`p14_z384_wsm`, `z_L2 = [8576, 8960)`, `192` planes at
    `19.2 um` = `3.686 mm`): `3,552` windows (`1,110` air skipped), `761 s`.
  - Naive independent Neumann bands (`[0,60)`, `[44,104)`, `[88,148)`,
    `[132,192)`) produced `+/-0.4`-sheet XY dipoles at every seam (`|res| p95 =
    0.740..1.146`), driving cross-seam `same_windings` (`n=23`, `468` pts) to
    `med = 0.8124 (21/23 > 0.50)`.
  - Implemented exact Dirichlet Z-face pinning (`--z-lo-pin`, `--z-hi-pin`) and
    `W`-weighted `--downsample` in `benchmarks/paris4/wsm_ridge_*.{hpp,cu,cpp}`,
    fixed a pre-existing `normalize_f64_to_f32_kernel` aliasing race between
    `d_r64` and `x_in` inside `d_work[0..2N)` (cutting Control 5
    `thin_z_44x256x288` iterations `744 -> 571`), and passed all `11/11` CUDA
    self-test controls on RTX 4090 `sm_89` (`[11] dirichlet_schwarz`:
    `symA = 9.76e-15`, `symM = 1.53e-14`, `sub_err = 1.86e-10`,
    `seam_err = 3.60e-07`, `mono_err = 3.34e-07`).
  - Global coarse `38.4 um` solve (`96 x 1280 x 1472`, `7.03 GB` VRAM,
    `--fmg 1`): **`9.35 s` GPU solve** (`wall = 125 s`, `true_rel = 2.49e-9`),
    dropping cross-seam `same_windings` to `med = 0.2026 (1/23 > 0.50)`.
  - Coupled 2-Level Schwarz Pass 1 (`22-25 s` GPU/band) + Pass 2 Red-Black
    warm-started fine exchange (`15-19 s` GPU/band, `17.6 GB` VRAM) +
    zero-shift cosine stitch (`wsm19_z384_stitched.npy`, `span = 129.38`):

| Seam / Ref (3.686 mm `p14_z384`) | Naive uncoupled | Global coarse `38.4 um` | 2-Level Schwarz Pass 2 (raw `delta=0`) |
| --- | --- | --- | --- |
| `seam 0-1` `z=[46,58)` `\|res\|` med / p95 | `0.3328 / 1.1461` | — | **`0.0057 / 0.0499`** (center `+0.00029`) |
| `seam 1-2` `z=[90,102)` `\|res\|` med / p95 | `0.3049 / 0.7396` | — | **`0.0051 / 0.0440`** (center `-0.00094`) |
| `seam 2-3` `z=[134,146)` `\|res\|` med / p95 | `0.2466 / 0.9780` | — | **`0.0059 / 0.0468`** (center `+0.00241`) |
| `same_windings` cross-seam (`n=23`, `468` pts) | `0.8124` (`21/23 > 0.50`) | `0.2026` (`1/23 > 0.50`) | **`0.1790`** (`p95=0.3434`, `1/23 > 0.50`) |
| `same_windings` inside `z=[8704,8792)` (`n=23`) | — (`p12`: `0.0699`) | — | **`0.0675`** |
| `relative_windings` (`n=21` cols, `z=8621/8750/8879`) | `med_slope=0.9381`, `adj=0.1254` | `med_slope=0.9101`, `adj=0.1500` | `med_slope=0.9073` (`cid=92: 0.9073` vs `p12 0.9320`), `adj=0.1548` |

  - Single-chart flattening scaling limit observed: on full `192` planes
    (`3.69 mm`), active Surface Nets vertices (`~848k` at `-92`, `~1.52M` at
    `-65`, `~2.06M` at `-40`) exceed `Block2x2Cholesky` caps
    (`kDirectSolveLimit = 1M`, `kMaxDirectEntries = 45M`) and fall back to
    single-threaded `solve_block_pcg` (timed out at `630 s` for `-92` on `192`
    planes and `450 s` for `-65` on `112` planes). Extracting continuous
    `2.15 mm` (`112` planes, all 3 seams) at `-92` and `1.61 mm` (`84` planes,
    seams `0-1` + `1-2`) at `-65` stayed inside the direct Cholesky budget:

| Tall sheet (`19.2 um`, papyrus-ring matched `lvl`) | Height (seams) | Wall | Verts / Grid | `comps/conv/flips` | `st>1.5` (max) | `align_neg` (`min`) | Z-seam step med/p95 vs interior (um) | CT `z=8750` `<=20 um` / `ctr` / jumps | `audit-surface` strict / diag |
| --- | --- | ---: | --- | :---: | --- | --- | --- | --- | --- |
| `lvl_88_eq_lock` (`-92`) | `2.15 mm` (`0-1, 1-2, 2-3`) | 234 s | 490,403 / `136x2960` | `1 / true / 0` | `7` (`0.0010%`, `1.799`) | **`0`** (`+0.448`) | `4.96/18.16`, `3.46/15.77`, `4.02/17.36` vs `4.18/17.66` | `80.7%` / `60.2` / `108` (`z=8860`: `85.7%`) | strict FAIL (proj); diag035/045 FAIL (dist) |
| `lvl_62_eq_nolock` (`-65`) | `1.61 mm` (`0-1, 1-2`) | 215 s | 654,772 / `134x5091` | `1 / true / 0` | `7` (`0.0008%`, `1.596`) | **`0`** (`+0.556`) | `5.04/31.61`, `4.00/24.42` vs `4.57/26.75` | `70.8%` / `41.2` / `138` | strict FAIL (proj); diag035/045 FAIL (dist) |
| `lvl_62_eq_lock` (`-65`) | `1.61 mm` (`0-1, 1-2`) | 265 s | 654,772 / `139x5124` | `1 / true / 0` | `16` (`0.0018%`, `3.898`) | **`0`** (`+0.035`) | `5.87/32.56`, `5.24/27.16` vs `5.39/27.29` | **`88.4%`** / **`69.8`** / **`67`** | strict/diag035 FAIL (proj); diag045 FAIL (dist) |

  - Direct official `same_windings` surface check on `lvl_88_eq_lock` (`-92`):
    `col 21` (`n=13`, `med_W = -91.675`, `0.325` sheets away) gave
    `abs_perp_dist = 69.02 um` med / `85.35 um` p95 / `93.89 um` max (no
    vertical drift across all 3 seams); `col 22` (`med_W = -90.754`, `1.246`
    sheets away) gave `300.53 um` med.
  - Visual inspection of `paris4_z384_tall_sheet_ct.png` confirmed continuous
    full-height `3.69 mm` coupled-field isocontours (`-92/-65/-40`) and
    extracted sheet curves with zero visible seam kinks across all 3 cyan
    dashed overlap bands, sharp continuous orthogonal H/V papyrus fibres on
    `lvl_62_eq_lock` and `lvl_88_eq_lock` across the seam lines, localized
    delamination on the far right (`X ~ 58-64k um`, `-40`), and a localized
    dark void/crack patch at the top-left of `lvl_88_eq_lock` (`U ~ 0-480 px`).
  - Backed up outside Git (JSON/logs/scripts/PNGs only, no `.npy`/`.bin`/`.obj`/`.tif`)
    at `/mnt/fast4/vesuvius-org/experiments/sprezzatura-ribbon34-campaign/m11695_cuda_integrated/sheet_extract_v3_z384/`.

Status remains **`NO_GO / BLOCKED`** and `physical_registration = PENDING`
pending real Paris4 GPU verification of the whole-scroll fixes below,
formal strict `audit-surface (0.05, 1.5)` passage, independent 3-turn physical
registration, and release qualification.

### 6.5 Whole-scroll fixes: unbiased `prob_peaks`, Stage-1+2 stretch guard, AMG/Z-band flattening, and automated Schwarz (local synthetic & `sm_75`)

Vast.ai instance `m:11695` (`67714404`) was destroyed (`0` active instances)
after archiving Milestone 1–3 evidence outside Git. The following three
whole-scroll fixes were implemented on `feat/paris4-cuda-mg-pcg` and verified
locally on CPU (`build/release`, 115/115 targets, 0 warnings) and local
`2x GTX 1660` (`sm_75`):

1. **Unbiased `prob_peaks` & coarse `cW` preservation (`#2`):**
   `observations.{hpp,cpp}` and `benchmarks/paris4/wsm_ridge_ingest.hpp` now
   default to `smooth_passes = 12` and `prior_weight = 0.0`, replacing
   fixed-ray peak division with domain-clipped parabolic sub-sample
   adjacent-interval integration (`valid_sheets / valid_wsm_turns`,
   `kMaxSheetGapUm = 600.0`). `downsample_band_inplace` sets
   `cO[ci] = (obs_cnt > 0 && w_obs > 0)` and preserves `cW[ci] = w_obs / obs_cnt`
   on observed coarse cells.
   - Local `workflow_observations_test` and `workflow_prepare_grid_test`: PASS
     (including `180 um`, `89.4 um`, and half-air + `750 um` cavity cases).
   - Local CUDA `sm_75` Control `[10]`: `probes=165/165 p50=1.25 mean_scale=1.25
     air_scale=1.24961 PASS` (eliminating the `-5.6%` synthetic bias from
     `60/165`, `p50=1.21429`, `mean_scale=1.18013`).
2. **Stage-1+2 stretch guards (`#3B`):**
   added `SheetLockOptions::mesh_max_stretch = 1.45` (48-pass 1-ring dilated
   Stage-1 guard shrinking when `s_min_inv > mesh_max_stretch || pass >= 8`,
   re-clamping against `target_base`), added `pass >= 8` to Stage-2 `Low #5`
   shrink logic, and validated `mesh_max_stretch` in `recipe.cpp` and
   `sheet_extract.cpp`. `control3` remains untouched (`p95_err=0.596613 um`).
   - Local `control8e`: `PASS: stage1=4.33369->1.30784 (dz=9.30794)
     convex_maj=1.71805->1.4372`.
3. **Whole-scroll scaling (`#1`):**
   added header-only parallel Aggregation-MG PCG (`engine/src/workflow/surface_amg.hpp`)
   replacing serial `solve_block_pcg` / `pcg_csr_scalar` via `fibre_align.solver`
   (`"auto"`, `"direct"`, `"amg"`); added `z_range`, `z_band_planes`, and
   `z_overlap_planes` in `extract-sheet` using actual covered Z intersection,
   local `(U, V)` tangent projection, 2-pass trimmed Kabsch, edge-safe bilinear
   resampling, exact integer-offset copying, and cosine overlap blending; added
   streaming coarse ingest (`ingest_winding_manifest_downsampled`) and automated
   `--schwarz-bands` / `--schwarz-sweeps` / `--coarse-ds` multi-GPU Red-Black
   2-Level Schwarz in `wsm_ridge_global_cuda.cu`.
   - Local `control9a`: `PASS: levels=4 sym_s=2.61116e-15 s_it=11
     sym_b=1.08319e-15 b_it=10 amg_st95=2.59415e-13 dir_st95=2.57572e-13`.
   - Local `control9b`: `PASS: bands=3 grid=56x31 seam_p95_um=3.68222e-11
     max_st=1.00109`.
   - Local CUDA `sm_75` `--self-test`: **12/12 `SELF_TEST=PASS`** (`[12]
     streaming_coarse_3band_schwarz cW=0.8 ds_diff=0 seam_err=2.84346e-08
     mono_err=4.96746e-08 res_err=0 PASS` at 20 sweeps, including cell-centered
     `ds=2,4` non-divisible `9x11x13` resampling).
   - CPU `paris4_wsm_ridge_global` (`-Wall -Wextra -Werror`): built cleanly.
4. **Blind 3-turn physical audit harness (`#3A`/`#3C` readiness):**
   added standalone C++20 `benchmarks/paris4/validate_scroll_physical.cpp`
   (built via `benchmarks/Makefile`, keeping tracked Python strictly inside
   `python/sprezzatura/` and `studio/`) without modifying
   `engine/src/workflow/surface_audit.cpp` `(0.05, 1.5)` or promoting
   `NO_GO / BLOCKED` / `physical_registration = PENDING` /
   `physical_acceptance = false`.
   - Local `build/benchmarks/paris4_validate_scroll_physical --self-test`
     (`-Wall -Wextra -Werror`, 0 warnings): `SELF_TEST=PASS max_st=1.0001
     le20=100.0% ref_max_um=0.0286 neg_cross=720 neg_spike_gt15=6`.

All results in Section 6.5 are local synthetic / `sm_75` verifications only.
Real Paris4 `19.2 um` re-evaluation (radial slope, zero-stretch Stage-1+2,
whole-scroll Schwarz bands, Z-band extraction, and blind 3-turn physical
registration) awaits a new rented GPU host.

### 6.6 Sub-2 TB `SPZOBS1` compact storage, FP32 output, and optimized Colab pipeline (local synthetic & `sm_75`)

To keep full-scroll runs (such as `PHerc1447`, `21 cm`, `17.28 um`) below `2 TB`
NVMe peak disk without keeping all raw uncompressed `96^3` NPZ tiles
(`42.47 MB` default / `31.85 MB` `GRAD_FP32=1`, `5.0-8.9 TB` across `158k-210k`
live windows):

1. **`SPZOBS1` observed-only slabs & `--out-dtype fp32` (`benchmarks/paris4/`):**
   added IEEE-754 `f32 <-> f16` helpers, `SPZOBS1` (`80`-byte header, per-plane
   offsets, `12 B/obs` records), `--pack-compact <dir>`,
   `--from-compact <dir> <Z0> <Z1>`, `--out-dtype fp64|fp32`, and
   `save_npy_f32` in `wsm_ridge_{common,ingest}.hpp` and
   `wsm_ridge_global_cuda.cu` (rejected cleanly in `wsm_ridge_global.cpp`).
   - Local CPU `paris4_wsm_ridge_global` (`-Wall -Wextra -Werror`): 0 warnings.
   - Local CUDA `sm_75` `--self-test`: **13/13 `SELF_TEST=PASS`** (`[13]
     compact_spzobs_and_fp32_out f32_err=0 band_diff=0.000195324
     ds_diff=0.000123739 PASS`).
   - Planning budget for XY-cropped `PHerc1447` (`~26.75%` obs): `~420-450 GB`
     `SPZOBS1` + `~550-560 GB` `fp32` field = **`~1.05 TB` peak** with CT
     streaming (`~1.6-1.8 TB` with local masked Zarr).
2. **Colab whole-scroll notebook (`notebooks/00_end_to_end/01_full_scroll_pipeline.ipynb` & `notebooks/common.sh`):**
   wired `cudnn_frontend.h` auto-detection (`-DWF_NN_CUDNN_FRONTEND`),
   `INFERENCE_LAYOUT=last` (`NDHWC`), `GRAD_FP32=true`,
   `SPREZZATURA_NN_ALGORITHMS=shared`, `sparse_air`, `fast_fsync`,
   `robust_sync`, `USE_PROB_PEAKS=true`, `INPAINT_PASSES=32`,
   `require_support: false`, and `SURFACE_EXTRACTOR=surface-nets` with
   `fibre-slim` / `fibre_align.solver="auto"` and optional `SHEET_LOCK`
   (`mesh_max_stretch=1.45`, `pixel_max_stretch=1.45`), plus fixed the
   pre-existing `solve_schwarz` overload ambiguity in `notebooks/fixtures.cpp`.
   - `notebooks_test.sh` (Python 3.12): PASS (all 15 notebooks + ASD-STE100).
   - `colab_workflow.sh` (all 15 notebooks, including `01_full_scroll_pipeline`
     `SYNTHETIC_SMOKE`, `ct`, `winding-import`, `USE_FIBRES` pause/resume and
     tamper checks): PASS (`max_error_sheets = 4.87e-8`, `max_stretch =
     1.0000019`, `NUMERICAL_CHECKS_PASSED`, `physical_acceptance = false`).

All Section 6.6 checks are local synthetic / `sm_75` verifications only; real
`PHerc1447` / `Paris4` GPU runs remain pending. Status remains
**`NO_GO / BLOCKED`**, `physical_registration = PENDING`, and
`physical_acceptance = false`.

### 6.7 Real-GPU `main` (`504f941`) validation, production bug fixes, and RTX 4090 re-verification

Merged `feat/paris4-cuda-mg-pcg` (`60027d2`) into `main` at **`504f941`** and
validated the full `3.686 mm` (`192`-plane, `19.2 um`) Paris4 pipeline on a
rented Vast.ai RTX 4090 (`67878517`, `m=130949`, `cuDNN 9.1`, `WF_NN_CUDNN_FRONTEND=1`,
now destroyed; logs archived outside Git at
`/mnt/fast4/vesuvius-org/experiments/sprezzatura-ribbon34-campaign/main_504f941_gpu_val/out_logs/`):

- **End-to-end `504f941` pipeline results (vs `m:11695` baseline):**
  - Build & self-tests: `13/13` `paris4_wsm_ridge_global_cuda --self-test` PASS,
    `paris4_validate_scroll_physical --self-test` PASS.
  - WSM v3 (`3,552` windows, `1,110` air, `first + heuristic + batch=1`, `bf16`,
    `GRAD_FP32=1`, `sparse_air`, `fast_fsync`, `robust_sync`): **`579.4 s`**
    (`4.21` non-air win/s on 1× 4090), `77.78 GB` raw `.npz`.
  - Sign sync (with temporary low-RAM patch on remote scratch copy): `148.3 s`,
    `overlap_edges = 22,927`, `frustrated_edges = 474` (`2.07%`),
    `99.990%` affinity weight satisfied (`61,778,729.75 / 61,785,046.42`).
  - `SPZOBS1` (`--pack-compact --prob-peaks`): **`4.75 GB`**
    (`4,749,050,679 B`, `208 s`, **`16.4x` compression** vs raw `.npz`).
  - Automated 5-band Schwarz (`--from-compact --schwarz-bands --out-dtype fp32`,
    `coarse_ds = 2`, `16.4 GB` VRAM, `5.79 GB` stitched `<f4`): raw `delta=0`
    seams `|res| med = 0.0050–0.0054`, `p95 = 0.0388–0.0422` (tighter than
    `m:11695` `0.044–0.050`).
  - Official ground-truth evaluation (non-fitting):
    - **`relative_windings` (`n=21` cols) `med_slope`:** `0.9073` -> **`0.9862`**
      (`cid=92: 0.9862`, `93: 1.0015`, `5: 1.0090`, `180: 1.0339`,
      `97: 0.9769`, `95: 0.9338`, `96: 0.9226`, `94: 0.9103`).
    - **`relative_windings` `adj_abs_err` (`n=194`):** `med = 0.1274`
      (`-17.7%` vs `0.1548`), `p95 = 0.4326`, `gt0.50 = 7`.
    - **`relative_windings` `pair_abs_err` (`n=2456`):** `med = 0.2544`,
      `p95 = 0.7580`, `max = 1.4370` (`3.1x–3.5x` lower than `0.7830 / 2.6675 / 3.9138`).
    - **`same_windings` (`n=25`, `468` pts):** cross-seam `med = 0.1971`,
      `p95 = 0.3818`, `gt0.50 = 1` (intra `z=[8704,8792)`: `med = 0.0942`).
  - Full `192`-plane (`3.686 mm`) `extract-sheet` + physical audit:
    - **`turn_mid_amg_L-100` (parallel AMG, no `z_band_planes`):** **`253 s`**,
      `1,158,914` tris, **`st_gt15_count = 0` (`max = 1.481`)**,
      **`align_neg = 0` (`min = +0.506`)**, `degenerate_tris = 0`,
      `ct_ridge le20um = 95.02%` (`|s_near| med = 4 um`), Z seams
      `19.30–19.41 um` vs interior `19.34 um`, and official `same_windings col 21`
      (`n=19`) **`abs_perp_med = 5.66 um` (`p95 = 25.62 um`, `max = 27.26 um`)**.
    - Unpatched `z_band_planes = 72, z_overlap_planes = 16` (`L=-101/-100/-99`,
      `L=-71`): CT `95.27–96.61%`, `col 21: 5.43 um`, `neg_count = 2/4005` and
      `1/4012`, **but** branch-cut / drift stitching caused `st>1.5 = 1.33–7.05%`,
      `align_neg = 168–36,040`, and `max_grid_stretch = 19.2–2143.4`.

- **Production bugs found on `504f941` and fixed in this patch:**
  1. **`INFERENCE_LAYOUT=last` (`NDHWC`) crash (`serve.cpp`, `engine.hpp`):**
     `fine` backend was created with `layout()` (`last=true`) while
     `refinement_input_gpu` / `refine_knots_gpu` / `project` emit FP32 `NCDHW`.
     Fixed by creating `fine = make_backend(device, "fp32", "first")` whenever
     `precision == "bf16" || layout() == "last"`, and asserting `a.last == b.last`
     in `Engine::add()`.
  2. **Cross-stream data race between `b` and `fine` (`surface.cpp`):**
     added `wait()` handoffs before `fine` consumes `refined_in`, before `b`
     consumes `delta`, and before `delta` returns to `fine`'s pool when `&fine != &b`.
  3. **`batch > 1` silent corruption (`cuda.cu`, `engine_tokens.hpp`):**
     `CudaExec::split_heads_bf16` dropped `s.n` (computing `rows = map.v * heads`),
     leaving samples `n >= 1` uninitialized in VRAM under BF16 SDPA (5×–33×
     divergence). Fixed by passing `rows = s.n * heads * tokens` explicitly.
  4. **cuDNN `Find` OOM recovery (`cuda.cu`):**
     added `is_oom()` detection (checking `CUDNN_STATUS_ALLOC_FAILED` and
     `ALLOCATION_FAILED`/`ALLOC_FAILED` error text rather than `#ifdef` on a C
     `enum`), `wait(); workspace.reset(); workspace_bytes = 0; pool->release();
     cudaGetLastError();` retry once, heuristic fallback, and `DeviceExhausted`
     fallback across `plan.others`.
  5. **`winding_stream.cpp:synchronise()` `100.6 GB` RAM spike:**
     early-returned `0` for `is_air` in `coupling()`, dropped the 5 zero-filled
     sparse-air vector allocations, and cleared/shrank `gradient` right after
     `outward_sums()`.
  6. **`z_band_planes` 360° ring stitching (`sheet_extract.cpp`):**
     added fold-free 1D-along-`U` binned median residual warp (Lipschitz clamped
     `0.15 * step_u`, binary-search inverse) and branch-cut chasm guards
     (`2.5 * pitch_um` / `n_cos < 0` overlap guard, `2.5 * pitch_um` 8-neighbor
     fill guard) plus `seam_outliers` and `seam_chasm_skipped` fields.
     `seam_err_um_med`/`p95`/`max` now report post-warp residuals on rigid
     inliers (with excluded outliers counted separately in `seam_outliers`).

- **Local & real RTX 4090 re-verification of the fixes:**
  - Local `build/release` (`WF_WERROR=ON`, `WF_STRICT_CONVERSIONS=ON`, 0 warnings):
    `workflow_winding_stream_test` (with `sparse_air` + `robust_sync` exact
    parity vs dense), `workflow_sheet_extract_test` (`control9b`:
    `seam_p95_um=2.959e-11 max_st=1.00109`; new `control9c` closed 360° wavy
    ring: `bands=3 grid=58x120 covered=6226 outliers=3 chasm_skip=0
    seam_p95_um=0.985501 max_st=1.19115 align_neg=0`),
    `workflow_observations_test`, `workflow_prepare_grid_test`,
    `sprezzatura-nn selftest cpu fp32 first/last` (33/33), and
    `notebooks_test.sh`: all PASS.
  - Real RTX 4090 (`67899901` + `67901852`, `m=138228`, `cuDNN 9.1`,
    `WF_NN_CUDNN_FRONTEND=1`, both destroyed, `0` active instances; logs at
    `post_fix_smoke_matrix.log` and `post_fix_smoke_v2.log`):
    - **`nn_cuda_bf16_test`**: **PASS** (both `first` and `last`, `batch=2` vs
      `batch=1` BF16 SDPA parity, cross-backend FP32 `fine` -> BF16 `base` `add`).
    - **`sprezzatura-nn selftest cuda:0 bf16 first`**: `33/33` PASS.
      *(Note: `selftest cuda:0 bf16 last` still fails on `transposed` conv
      `CUDNN_STATUS_BAD_PARAM`; WSM v3 has no transposed convolutions, whereas
      `QualNet` / `fibres` uses `first` layout by default.)*
    - **32 real Paris4 windows (`320x576x576`, `nonzero=100%`, `bf16`,
      `GRAD_FP32=1`, `sparse_air=true`, `robust_sync=true`, `184` edges):**

| Cell | `rc` | `frust` | `aff` (`diff` vs `first_heur_b1`) | `flux_xy` (`diff`) | `signs` | `load_s` | `net_infer_s` | `win/s` |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `first_heur_b1` | 0 | 0 | `957,784.33` (`+0.000%`) | `-12,680,757.4` (`+0.000%`) | `32/32` | `5.24 s` | **`8.48 s`** | **`3.78`** |
| `first_heur_b2` | 0 | 0 | `957,765.81` (`-0.002%`) | `-12,720,979.5` (`-0.317%`) | `32/32` | `5.30 s` | **`8.60 s`** | **`3.72`** |
| `first_heur_b4` | 0 | 0 | `957,765.81` (`-0.002%`) | `-12,720,979.5` (`-0.317%`) | `32/32` | `5.35 s` | `10.41 s` | `3.07` |
| `first_shar_b4` | 0 | 0 | `957,765.92` (`-0.002%`) | `-12,720,970.9` (`-0.317%`) | `32/32` | `5.33 s` | `12.94 s`* | `2.47`* |
| `last_heur_b1` | 0 | 0 | `957,860.88` (`+0.008%`) | `-12,671,398.5` (`+0.074%`) | `32/32` | `5.51 s` | `13.02 s` | `2.46` |
| `last_heur_b2` | 0 | 0 | `957,851.57` (`+0.007%`) | `-12,671,454.4` (`+0.073%`) | `32/32` | `5.45 s` | `13.04 s` | `2.45` |
| `last_heur_b4` | 0 | 0 | `957,850.83` (`+0.007%`) | `-12,671,474.1` (`+0.073%`) | `32/32` | `5.39 s` | `13.77 s` | `2.32` |
| `last_shar_b2` | 0 | 0 | `957,851.57` (`+0.007%`) | `-12,671,452.3` (`+0.073%`) | `32/32` | `5.33 s` | `14.03 s`* | `2.28`* |
| `last_shar_b4` | 0 | 0 | `957,850.83` (`+0.007%`) | `-12,671,473.8` (`+0.073%`) | `32/32` | `5.53 s` | `14.56 s`* | `2.20`* |

  *\*`shared` cells include one-time `cudnnFind` search cost; retry after
  `pool->release(); cudaGetLastError();` let both `first_shar_b4` and
  `last_shar_b4` finish `cudnnFind` without falling back to heuristic.
  The 9 rows show unique `(layout, algo, batch)` configs across the 11 total
  passing invocations (`5/5` in `post_fix_smoke_v2` plus `6/6` steady-state
  `heuristic` repeats, repeating `first_heur_b1` and `last_heur_b2`).*
  Because `first + heuristic` (`NCDHW`) was **`1.54x` faster** than `last`
  (`NDHWC`) on RTX 4090 cuDNN 9.1 (and avoids the `bf16 last` transposed-conv
  issue), `notebooks/00_end_to_end/01_full_scroll_pipeline.ipynb` defaults were
  updated to `INFERENCE_LAYOUT=first`, `SPREZZATURA_NN_ALGORITHMS=heuristic`,
  and `batch:2`.

- **Remaining gates:** real-GPU re-run of patched `z_band_planes` on Paris4
  `L=-101/-100/-99/-71` and low-RAM `synchronise()` on full `3,552`-window
  `p14_z384` remain unexecuted (covered locally by `control9c` and
  `workflow_winding_stream_test`). Strict `audit-surface (0.05, 1.5)` still
  fails (`projection error`), so status remains **`NO_GO / BLOCKED`**,
  `physical_registration = PENDING`, and `physical_acceptance = false`.

### 6.8 Automatic `cudnn-frontend` setup and sub-2 TB `COMPACT_WHOLE_SCROLL` Colab mode (local `sm_75`)

To align `notebooks/00_end_to_end/01_full_scroll_pipeline.ipynb` and
`notebooks/common.sh` with the full sub-2 TB whole-scroll path:

1. **Streaming C++20 band stitching & mask export (`benchmarks/paris4/`):**
   added `--stitch-out <path.npy>`, `--stitch-mask <path.npy>`, and
   `--cleanup-bands` to `wsm_ridge_common.hpp`, `wsm_ridge_ingest.hpp`
   (`write_compact_mask_npy` streaming `1 B/voxel` `|b1`), and
   `wsm_ridge_global_cuda.cu` (`stitch_schwarz_bands_npy` cosine-blending
   plane-by-plane into `<f4` or `<f8`, keeping at most two mapped bands open).
   Rejected cleanly in CPU `wsm_ridge_global.cpp` (`-Wall -Wextra -Werror`).
2. **Automatic `cudnn-frontend` & CUDA solver cache (`notebooks/common.sh`):**
   when `cuda == ON`, searches standard paths and shallow-clones
   `NVIDIA/cudnn-frontend` (`main`, `--depth 1`) into `build/cudnn-frontend`
   if absent (`-DWF_NN_CUDNN_FRONTEND`, logging a warning on offline fallback;
   note `main` is unpinned and excluded from cache `key` for Drive builds, so
   pin a commit if strict cross-date rebuild reproducibility is required),
   includes GPU `sm_XX` in the CUDA cache `key`, hashes
   `paris4_wsm_ridge_global_cuda` in `runtime_pin()`, and builds/caches
   `paris4_wsm_ridge_global_cuda` alongside the CUDA runtime.
3. **Opt-in `COMPACT_WHOLE_SCROLL=true` mode (`01_full_scroll_pipeline.ipynb`):**
   added `COMPACT_WHOLE_SCROLL`, `DELETE_RAW_NPZ`, `Z_BAND_PLANES`, and
   `Z_OVERLAP_PLANES` (registered in `common.sh`) to pack `SPZOBS1`, optionally
   delete raw `.npz` tiles, run `--schwarz-bands --out-dtype fp32 --stitch-out
   --stitch-mask --cleanup-bands`, extract sheets with `spz extract-sheet`
   (including `z_band_planes`/`z_overlap_planes`), and feed Step 5 `verify-tifxyz`
   + `audit-surface`.
4. **Local verification (`GTX 1660 sm_75`, synthetic only):**
   - `paris4_wsm_ridge_global` (`-Wall -Wextra -Werror`) and
     `paris4_wsm_ridge_global_cuda` (`sm_75`): built with 0 warnings.
   - `paris4_wsm_ridge_global_cuda --self-test`: **13/13 `SELF_TEST=PASS`**
     (`[13] compact_spzobs_and_fp32_out f32_err=0 band_diff=0.000195324
     ds_diff=0.000123739 st_err=9.15527e-07 PASS`).
   - `bash -n notebooks/common.sh` + `tests/unit/notebooks_test.sh`: PASS
     (all 15 notebooks + ASD-STE100).
   - `tests/integration/colab_workflow.sh build/release/sprezzatura`: PASS
     (all 15 notebooks + `cache_checks`).
   - Synthetic 20x24x24 cylindrical `COMPACT_WHOLE_SCROLL` E2E on `2x GTX 1660`:
     `SPZOBS1` -> 3-band 2-GPU Schwarz `fp32` (`0.445 s`) -> streaming
     `field.npy`/`observed.npy` + `--cleanup-bands` -> `extract-sheet`
     (`z_band_planes=10`, `z_overlap_planes=4`, `seam_p95 <= 1.46e-7 um`,
     `flipped_faces=0`) -> `verify-tifxyz PASS` -> `audit-surface`
     `NUMERICAL_CHECKS_PASSED` (`max_error_sheets=0.00776`,
     `max_stretch=1.00164`, `physical_acceptance=false`).

Status remains **`NO_GO / BLOCKED`**, `physical_registration = PENDING`, and
`physical_acceptance = false`; real `PHerc1447` Colab/GPU run remains pending.

### 6.9 Incremental `< 2 TB` super-band packing with sign alignment, Phase A/B split, and CLI runner (local `sm_75`)

To enable true `< 2 TB` peak disk across a whole 21 cm scroll (avoiding a
monolithic `~5–7 TB` raw `.npz` inference peak) and separate field solving from
multi-level sheet extraction once the Schwarz additive constant is observed:

1. **Incremental super-band `SPZOBS1` packing & global sign alignment (`benchmarks/paris4/`):**
   added `--compact-grid <NZ> <NY> <NX> <OX> <OY> <OZ>` and `--align-sign` to
   `--pack-compact` (`wsm_ridge_{common,ingest}.hpp`, `wsm_ridge_global_cuda.cu`;
   rejected in CPU `wsm_ridge_global.cpp`). Supports XY-inset super-bands
   (`dy_off, dx_off`), partial-slab overwrite guards, overlap correlation across
   up to 32 interior planes (flipping `(-Tx,-Ty,-Tz)` when `dot < 0`, rejecting
   `|cos| < 0.2`), and observed-only range percentiles (`observed_min/p05/p50/p95/max/span`)
   in `SCHWARZ_SUMMARY.json`.
2. **Phase A/B notebook split & streaming field range (`notebooks/`):**
   added streaming O(1-plane) `fixtures range <field.npy> [mask.npy]` in
   `notebooks/fixtures.cpp`, added `TARGET_LEVELS` to `notebooks/common.sh` and
   `notebooks/00_end_to_end/01_full_scroll_pipeline.ipynb`, split
   `COMPACT_WHOLE_SCROLL=true` into Step 4 (Phase A: infer/pack/solve +
   `field_range.json` + `compact_solved.json`), Step 5 (Phase B: inspect range
   + extract one or more levels + tiled `tiles/*/tifxyz` support +
   `sheets_manifest.json`), and Step 6 (multi-sheet/tiled `verify-tifxyz` +
   `audit-surface` + `audit-summary.json`).
3. **Linux/Vast.ai whole-scroll CLI runner & docs (`benchmarks/paris4/`):**
   added `benchmarks/paris4/run_whole_scroll.sh` (`solve` with `--superband-z`,
   `--align-sign`, `--delete-raw-npz`, `--resume`, `winding-tiles-paged-v1`
   support, explicit `--ct-voxel-um`/`--ct-origin-xyz` for imported manifests,
   and `PHASE_A_RECEIPT.json`; `extract` with CSV or interior `auto:N`, tiled
   `tifxyz`, and strict `--audit` exit status) and updated
   `benchmarks/paris4/README.md` (`SPREZZATURA_NN_LAYOUT=first` + `heuristic` +
   `batch=2`).
4. **Local verification (`2x GTX 1660 sm_75`, synthetic only):**
   - `paris4_wsm_ridge_global` (`-Wall -Wextra -Werror`) and
     `paris4_wsm_ridge_global_cuda` (`sm_75`): 0 warnings.
   - `paris4_wsm_ridge_global_cuda --self-test`: **13/13 `SELF_TEST=PASS`**
     (Control `[13]` verified XY-inset sign-inverted super-band alignment:
     `sb_sign_cos=-1`, `sb_diff=2.93e-05`, `st_err=9.16e-07`).
   - `notebooks_test.sh` and `colab_workflow.sh build/release/sprezzatura`
     (all 15 notebooks + Phase B `extract-sheets` + `fixtures range` +
     `cache_checks`): PASS.
   - Synthetic 20x24x24 `2x GTX 1660` Phase A/B E2E (`run_whole_scroll.sh`
     `solve` + `extract --levels auto:2 --audit` and notebook
     `COMPACT_WHOLE_SCROLL=true` Phase A -> 2-level Phase B -> Step 6):
     **PASS** (`audit_failures=0`, `max_error_sheets <= 0.0308`,
     `max_stretch <= 1.0059`, `flipped_faces=0`, `NUMERICAL_CHECKS_PASSED`,
     `physical_acceptance=false`).
   - Independent diff review (`Phase A/B & Superband Diff Reviewer`):
     `APPROVE_WITH_MINOR_NOTES` after fixing all 2 High, 3 Medium, and 2 Low
     findings (plus final `jq -ner/-nec` hardening).

Status remains **`NO_GO / BLOCKED`**, `physical_registration = PENDING`, and
`physical_acceptance = false`; real `PHerc1447` GPU run remains pending.

## 7. Evidence registry

| Evidence directory | Key result | Manifest SHA-256 | Independent review |
| --- | --- | --- | --- |
| `build/evidence/fine34.qSNFZ33t` | Order-1 vs order-2 ablation | `a4679416ed12224821dcdd8f05d45a7837672a3f106d308198d3ff29370a2d34` | PASS |
| `build/evidence/fine34w.XmuFIzJW` | 10x10x0.14 mm crop CHOLMOD | `01b13718c819fe1dd76c88c0006800ba96f612a2e3d997d0fcd295248777b018` | PASS |
| `build/evidence/ring153.Fc1vdhhv` | 153.6 um 360° negative | `6ec87c75bd72d8193471e8bd865ad45ba778968fca60ae9a1fa197d825aebacb` | PASS |
| `build/evidence/ring34.LvJwCWtK` | 34.56 um 360° 3-plane solve | `0aedf3fb7492e374964b65e5987173f979146aaa71e53a7524268fc0de4397ad` | PASS |
| `build/evidence/ring34hv.pUeyx9RV` | Ribbon-Schwarz + uniform HV prior negative | `8a0f0776b2d8cc06b5059dfaf9bd5be83f968b515002aac0357584bb2a6d27b4` | PASS |
| `build/evidence/ring34z17.mkZYvlzW` | 17-plane 34.56 um 3D solve | `de67e6bb3ce7b18bb5dadc8a15c171c0f2f5ea02a3806b667ee43184e6c12279` | PASS |
| `build/evidence/ring34z33.Ym2tf6G7` | 33-plane 34.56 um 3D solve | `9eb462d5791abf76aecdb6aee7ac4d753383aaa35f3b2d778fea68ce3a48e822` | PASS |
| `build/evidence/ring34rob.R8dzJCN1` | Huber delta=0.1 inactive + trilinear negative | `9a367318ab1a766151f13f92a86f72b390296291c59e9480942bb743334caed7` | PASS |
| `m11695_prob_peaks/` (outside Git) | `p11` (`guards=off`) & `p12` (`guards=safe`) CPU `19.2 um` `prob_peaks` | Logs archived under `/mnt/fast4/vesuvius-org/experiments/sprezzatura-ribbon34-campaign/m11695_prob_peaks/` | — |
| `m11695_cuda_integrated/` (outside Git) | `p12_cuda` (`35.6x`), `p13` (`air_max=0`, `1.82x` infer), `StructuredDeviceCycle` `sm_89`, Stage 2C mesh audit | Logs archived under `/mnt/fast4/vesuvius-org/experiments/sprezzatura-ribbon34-campaign/m11695_cuda_integrated/` | `PASS_WITH_NOTES` (`Scientific Diff Reviewer`) |
| `m11695_cuda_integrated/sheet_extract_v2/` (outside Git) | Stage 2E whole-turn v2 `extract-sheet` (5/5 `components=1`, `diag035`/`diag045` `NUMERICAL_CHECKS_PASSED` on `nolock`) | JSON/log summaries archived under `/mnt/fast4/vesuvius-org/experiments/sprezzatura-ribbon34-campaign/m11695_cuda_integrated/sheet_extract_v2/` | `PASS_WITH_NOTES` (`Whole Sheet Extract Diff Reviewer`; `/mnt` checked by parent) |
| `m11695_cuda_integrated/sheet_extract_v3_z384/` (outside Git) | Milestones 1–3: Stage-2 `pixel_max_stretch` guard (`align_neg=0` on all 9 `p12` sheets), 3-turn CT validation, 2-Level Schwarz `3.686 mm` solve (`seams p95=0.044..0.050`, `same_windings 0.8124->0.1790`), `2.15 mm` all-3-seams & `1.61 mm` tall sheets + 3 PNG artifacts | JSON/logs/scripts/PNGs archived under `/mnt/fast4/vesuvius-org/experiments/sprezzatura-ribbon34-campaign/m11695_cuda_integrated/sheet_extract_v3_z384/` | `APPROVE_WITH_MINOR_NOTES` (`Stage2 Stretch & Z384 Diff Reviewer`; post-review fixes verified locally and on `m:11695`; Low #5 `s1_maj` behavior preserved; `/mnt` archive checked by parent) |
| Local `build/release` + `GTX 1660` `sm_75` (Section 6.5) | Unbiased `prob_peaks` (`165/165`, `1.25`), Stage-1+2 `mesh_max_stretch` (`control8e`), `surface_amg.hpp` (`control9a`), Z-band stitching (`control9b`, `3.68e-11 um`), automated `--schwarz-bands` (`12/12` CUDA self-test, `res_err=0`), C++20 `validate_scroll_physical.cpp --self-test` | Local command outputs only; real Paris4 GPU run pending | `APPROVE_WITH_MINOR_NOTES` (`Whole-Scroll Fixes Diff Reviewer`; initial 3 Medium + Low fixes and C++20 audit port rechecked) |
| Local `build/release` + `GTX 1660` `sm_75` (Section 6.6) | `SPZOBS1` compact slabs (`12 B/obs`), `--out-dtype fp32` (`13/13` CUDA self-test, `f32_err=0`, `band_diff=1.95e-4`, `ds_diff=1.24e-4`), optimized `01_full_scroll_pipeline.ipynb` + `common.sh` + `fixtures.cpp` fix | Local command outputs only; real whole-scroll GPU run pending | `APPROVE_WITH_MINOR_NOTES` (`Compact Disk & Notebook Diff Reviewer`; 3 Medium + targeted Low fixes rechecked) |
| `main_504f941_gpu_val/` (outside Git, Section 6.7) | Real RTX 4090 `3.686 mm` validation (`rel med_slope=0.9862`, `pair_err=0.2544`, `SPZOBS1=4.75 GB / 16.4x`, `turn_mid_amg` `0` tris `>1.5`, `col 21=5.66 um`) + 6 bug fixes + post-fix 32-window RTX 4090 matrix (9 unique configs across 11 passing runs, `aff <= 0.008%`, `flux <= 0.32%`, `32/32` signs, `first_heur_b1=3.78 win/s`, `nn_cuda_bf16_test PASS`) | Logs archived under `/mnt/fast4/vesuvius-org/experiments/sprezzatura-ribbon34-campaign/main_504f941_gpu_val/` | `APPROVE_WITH_MINOR_NOTES` (`Post-Val GPU Fixes Diff Reviewer`; post-review 4 surgical fixes rechecked locally; `/mnt` unmounted in reviewer sandbox) |
| Local `build/release` + `2x GTX 1660` `sm_75` (Section 6.8) | Streaming `--stitch-out`/`--stitch-mask`/`--cleanup-bands` (`13/13 SELF_TEST=PASS`, `st_err=9.16e-7`), auto `cudnn-frontend` clone & CUDA solver cache in `common.sh`, `COMPACT_WHOLE_SCROLL` mode in `01_full_scroll_pipeline.ipynb` (`notebooks_test.sh`, `colab_workflow.sh`, cylindrical E2E `audit-surface NUMERICAL_CHECKS_PASSED`) | Local command outputs only; real `PHerc1447` GPU run pending | `APPROVE_WITH_MINOR_NOTES` (`Colab Sub-2TB & cuDNN-FE Diff Reviewer`; M1–M5 + L1–L5 hardening applied and rechecked locally) |
| Local `build/release` + `2x GTX 1660` `sm_75` (Section 6.9) | Incremental `--compact-grid`/`--align-sign` super-band packing (`13/13 SELF_TEST=PASS`, XY-inset `sb_sign_cos=-1`, `sb_diff=2.93e-5`), observed-only `SCHWARZ_SUMMARY.json` range, `fixtures range`, Phase A/B notebook split (`TARGET_LEVELS`, tiled `tifxyz`), and `run_whole_scroll.sh` (`solve`/`extract` 2-level `2x GTX 1660` E2E `NUMERICAL_CHECKS_PASSED`) | Local command outputs only; real `PHerc1447` GPU run pending | `APPROVE_WITH_MINOR_NOTES` (`Phase A/B & Superband Diff Reviewer`; 2 High, 3 Medium, 2 Low fixes + `jq -e` hardening applied and rechecked) |

State records are mirrored in `records/state.json` under
`parity_b16108f.fibre_turns.paris4_band` and in
`docs/migration/STATUS.md`. Copies of the solver sources, headers, protocol
notes, logs and manifests were added under `benchmarks/paris4/` together
with `FOLLOWUP_INDEX.md`; compiled binaries and private input archives
(`train.bin`, `held.bin`, `umbilicus.json`) remain outside Git in the
private experiment workspace.

## 8. What is required before GO

1. Obtain and validate AFV-CT registration (`physical_registration`) and a
   continuous independent physical reference covering **three consecutive
   complete turns of the same physical sheet in Paris4 CT**.
2. Reconcile CT access coverage (the local 300-block / 600 MiB budget is
   consumed; thousands of required positions remain unavailable) without
   using CT in any fit or weakening the blind acceptance protocol.
3. Run the full 9.83 mm band (or whole relevant height) at 34.56 um on a
   suitably sized host/GPU, with independent negative controls and a fresh
   `scientific-reviewer` audit.
4. Only after blind physical acceptance of three turns with no significant
   drift, jumps, inversions or critical gaps should the engineering GO be
   reconsidered. A full-scroll reconstruction requires separate evidence.
