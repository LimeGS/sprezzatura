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
