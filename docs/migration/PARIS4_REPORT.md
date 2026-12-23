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
  Needs roughly 256 GB+ RAM on CPU (64-96 cores, ~25-45 min) or an
  80 GB GPU (H100/A100) with a CUDA implementation of order-2 curvature
  (~1 day port; ~3-5 min solve).
- Existing 9.6 cm AFV: ~3.9B active / ~5.8B box nodes; CPU ~4-8 h on a
  large-RAM host or GPU ~25-50 min after porting.
- Whole ~18 cm scroll: ~7B active / ~10.5B box nodes (~84 GB final FP64
  field); CT fibre tracing is additionally required for unscanned ends;
  CPU ~8-15 h or GPU ~45-90 min solver time.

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
