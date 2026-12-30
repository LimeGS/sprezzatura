# Paris4 34.56 um experimental solver sources and evidence

> **Promoted whole-scroll tools:** The reusable whole-scroll CUDA/CPU solvers,
> `SPZPAIR1` pair filter, and blind 3-turn audit harness moved to
> `engine/src/scroll/`. Phase A/B orchestration moved into
> `sprezzatura scroll whole-solve` and `sprezzatura scroll whole-extract`
> (`engine/src/workflow/whole_scroll.cpp`). See
> [docs/guides/field/native-whole-scroll-cuda.md](../../docs/guides/field/native-whole-scroll-cuda.md)
> for current build and run instructions. This directory keeps historical Paris4
> campaign evidence and `ribbon_schwarz.cpp`.

This directory versions the C++20 sources, common headers, protocol notes,
run logs and SHA-256 records from the Paris4 `34.56 um` winding-field
campaign. Subdirectories correspond to the original local
`build/evidence/` bundles:

- `fine34.qSNFZ33t`: 5x5x0.28 mm crop, order-1 vs order-2 ablation.
- `fine34w.XmuFIzJW`: 10x10x0.14 mm crop, CHOLMOD order-2.
- `ring153.Fc1vdhhv`: 153.6 um 360-degree negative control.
- `ring34.LvJwCWtK`: 34.56 um 360-degree 3-plane ring.
- `ring34hv.pUeyx9RV`: Ribbon-Schwarz memory optimization and uniform HV prior negative.
- `ring34z17.mkZYvlzW`: 17-plane (0.55 mm) 360-degree 3D solve.
- `ring34z33.Ym2tf6G7`: 33-plane (1.11 mm) 360-degree 3D solve.
- `ring34rob.R8dzJCN1`: Huber delta=0.1 and trilinear 2x2x2 follow-ups (negatives).
- `FOLLOWUP_INDEX.md`: copy of the private chronological experiment index.

Compiled binaries are deliberately not committed; they remain in the
private experiment workspace with the input archives `train.bin`,
`held.bin` and `umbilicus.json` (all outside Git). The archived manifests
(`SHA256-FINAL`, `binary.sha256`) record the original digests including
the locally built binaries. Logs and sources are sufficient to inspect,
diff and rebuild the experiments on a host with Eigen, SuiteSparse CHOLMOD,
OpenSSL and the built `libwf_workflow.a` / `libwf_cpu.a` libraries. For
example:

```sh
c++ -std=c++20 -O2 -ffp-contract=off -fopenmp -Wall -Wextra -Werror \
  -Iengine/include -isystem /usr/include/eigen3 -isystem /usr/include/suitesparse \
  ring34z33.Ym2tf6G7/ring34z33.cpp \
  build/parity-cpu/engine/src/workflow/libwf_workflow.a \
  build/parity-cpu/libwf_cpu.a \
  -lcholmod -lcrypto -pthread -lz -ldl -o ring34z33
```

See `docs/migration/PARIS4_REPORT.md` for the full scientific summary,
numbers, limitations and evidence manifests.

## Consolidated pure-fibres solver (`ribbon_schwarz.cpp`)

`ribbon_schwarz.cpp` reuses the archived `ring34z33.Ym2tf6G7` headers
(`arc.hpp` and its includes) without duplicating them and keeps the winning
quadratic-XY / linear-Z B-spline order-2 formulation. It defaults to a
matrix-free Hybrid Geometric + Sheet-Aggregate Multigrid preconditioner
(`--solver mg`) with **Option A2** whole-scroll readiness (64-bit packed
`VertexStencil` / `uint64_t` node indexing, single-pass `build_l1_inv_diag_fine`,
lock-free `compact_triplets`, quantized `uint8_t` tie-breaker in
`SheetAggSolver`, NUMA parallel first-touch `par_zero`/`par_zero_f32`, and
`--precision mixed`), while preserving the legacy `--solver ribbon` and
`--precision fp64` paths.

Key CLI flags:

- `--solver mg|ribbon`: preconditioner backend (default `mg`).
- `--precision mixed|fp64`: linear solver precision for `--solver mg`
  (default `mixed`: `FP32` inner PCG + `FP32` L0 MG with streaming zero-`r_d`
  `FP64` outer defect correction, intended for `--gap-floor > 0` such as
  `1e-2`; use `fp64` when `--gap-floor 0` where `floor_lam = 1e-14` exceeds
  `FP32` dynamic range).
- `--mg-cycle v|w`: coarse cycle type (default `v`, exact symmetric; `w` is
  opt-in for well-conditioned `--gap-floor > 0`).
- `--mg-smooth K`: coarse-level Chebyshev smoothing degree (default `2`).
- `--mg-l0-smooth K`: fine Level-0 smoothing degree (`0` = additive Level 0,
  zero extra L0 matvecs and no `tmp0`/`tmp0_f` allocation; default `1`).
- `--mg-first-stride S`: first XY coarsening stride (`>= 2`; Z uses
  `min(4, S)` when `nz >= 7`; default `2`; `16` gave the best measured speed
  and memory at `nz = 33`).
- `--mg-coarse-max N`: coarsest direct CHOLMOD threshold (default `60000`).
- `--agg-radius R`: `SheetAggSolver` radius in voxels (`0` disables; omitted
  uses `auto`: `3.0` on `crop`, `max(5.0, 5.0 * sqrt(seen / 7.5e6))` on `ring`).
- `--unseen-smooth K`: unseen-node Chebyshev smoother degree when
  `--mg-l0-smooth 0` or `--solver ribbon` (`0` = Jacobi diagonal; default `2`).
- `--nz N`: Z plane count for `ring` mode (default `33`; use `65`, `129` or
  `285` to reduce Z truncation and raise 360-degree percolation).
- `--gap-floor G`: symmetric first-order damping `G * lambda` applied only on
  grid edges whose two endpoints are unobserved, anchoring the order-2 affine
  nullspace inside empty pockets (default `0.0` for exact `ring34z33` parity).
- `--huber-delta D` and `--irls-steps K`: opt-in continuation Huber solver
  stepping geometrically from `max(D, 0.05)` down to `D` via active-set
  Semismooth Newton (`H_k dx = -grad J_delta(x_k)`) with backtracking line
  search and dynamic `HybridMGPrecond::refresh_numeric` (default `D = 0.0` for
  exact L2; recommended `D = 0.005` or `0.01` with `K >= 1`, e.g. `K = 4`).
  Edge residuals follow the Core B3-R / `ring34rob` half-increment convention
  (`0.5 * (d_v - d_{v-1})`), where `D = 0.1` misses 20 um-sampled 1-turn radial
  bridges (`|r_half| < 0.1`). Keep `D = 0.0` as the default until sub-`0.01`
  runs on the target host confirm no local breakdown on stacked bridges.
- `--slab-z S`, `--tile-xy T`, `--tile-overlap O`, `--coarse-xy CXY`,
  `--coarse-z CZ`, `--coarse-basis p1|b2`, `--rtol R` and `--maxiter M`:
  legacy `--solver ribbon` and shared tolerance controls (default `R = 1e-11`,
  `M = 2500`).

Build and run the self-contained synthetic controls (requires Eigen3 and
SuiteSparse CHOLMOD):

```sh
make -f benchmarks/Makefile BUILD=build/release CXXFLAGS="-O2 -march=native -Wall -Wextra -Werror" build/benchmarks/paris4_ribbon_schwarz
GOMP_SPINCOUNT=0 OMP_NUM_THREADS=2 build/benchmarks/paris4_ribbon_schwarz
```

### Option A2 whole-scroll runbook (populated DDR5 host)

For a whole ~18 cm scroll at 34.56 um (~10.5B box nodes / ~7B active),
dense fine arrays in `--precision mixed --mg-l0-smooth 0` require
`8 + 5 * 4 + 1 = 29 B/node` (`~305 GB` at 10.5B nodes), plus trace,
multigrid and `SheetAggSolver` overhead (`~70-90 GB` planning estimate,
`~375-395 GB` total peak RSS). Use a host with **>= 512 GB RAM** and
**populated memory channels** (for example `566-755 GB` DDR5 across
12-24 channels on dual EPYC 9xxx, never 128 GB spread across 2 sockets).

Before launching a solve, bind threads across NUMA sockets with
`OMP_PROC_BIND=spread OMP_PLACES=cores` (keep `OMP_NUM_THREADS` around
`32-96`, not 384 SMT threads, to limit per-thread scratch RAM and barrier
latency):

```sh
# 1. Build Release workflow libs + AVX-512 solver binary
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DWF_NN=OFF
cmake --build build/release --target wf_workflow wf_cpu -j 32
make -f benchmarks/Makefile BUILD=build/release CXXFLAGS="-O2 -march=native -Wall -Wextra -Werror" build/benchmarks/paris4_ribbon_schwarz
GOMP_SPINCOUNT=0 OMP_NUM_THREADS=2 build/benchmarks/paris4_ribbon_schwarz

# 2. Practical solve (rtol = 1e-7, ~23-45 min planning estimate at 260-500 GB/s)
OMP_NUM_THREADS=64 OMP_PROC_BIND=spread OMP_PLACES=cores \
  build/benchmarks/paris4_ribbon_schwarz umbilicus.json 0 ring \
  --nz 285 --gap-floor 1e-2 --solver mg --precision mixed \
  --mg-l0-smooth 0 --mg-first-stride 16 --unseen-smooth 0 \
  --rtol 1e-7 --maxiter 4000

# 3. Audit-grade solve (rtol = 1e-11, independent long-double verification <= 1e-10)
OMP_NUM_THREADS=64 OMP_PROC_BIND=spread OMP_PLACES=cores \
  build/benchmarks/paris4_ribbon_schwarz umbilicus.json 0 ring \
  --nz 285 --gap-floor 1e-2 --solver mg --precision mixed \
  --mg-l0-smooth 0 --mg-first-stride 16 --unseen-smooth 0 \
  --rtol 1e-11 --maxiter 4000
```

Add `--huber-delta 0.005 --irls-steps 4` (or `0.01`) only after validating
on `nz = 33` / `65` that it reduces false bridges without degrading
`val_H_strict_sup` or `seen_W_span`.

## Global 3D MG-PCG + Huber solver (`wsm_ridge_global.cpp`, `wsm_ridge_global_cuda.cu`)

These opt-in solvers share `wsm_ridge_common.hpp` (`mmap`-backed NumPy reader,
chunked `<f8` writer, `SPZPAIR1` pair loader, 64-bit trilinear stencils, and
strict CLI parser) and keep `engine/` and CPU-only builds unaffected:

- `wsm_ridge_global.cpp`: OpenMP CPU reference solver (Eigen3 + SuiteSparse
  CHOLMOD).
- `wsm_ridge_global_cuda.cu`: CUDA solver with zero external dependencies
  beyond `libcudart` and C++20. Features mixed-precision MG-PCG
  (`--precision mixed`: `FP32` inner V-cycle/PCG + `FP64` reductions/scalars +
  exact `FP64` outer defect correction) plus `--precision fp64` audit mode,
  on-the-fly nodal edge weights at L0 when `huber_wsm == 0` (`~38.9 B/node`),
  symmetric Red-Black Gauss-Seidel (`rbgs`) and damped Jacobi (`jacobi`)
  smoothers, atomic-free separable shared-memory restriction, Schur-delta
  coarse-tile prolongation (`rbgs_prolong_black_delta_kernel`), fused
  `jacobi_post_kernel`, fused L0 `dot(r, z)` when `np == 0`, GPU
  `inpaint_target`, GPU anisotropic semi-coarsening (`--coarsen arith`
  default; `harmonic` opt-in), GPU Huber edge/pair reweighting, single-block
  `FP64` Cholesky coarsest solve (`<= 4096` nodes), and CUDA Graph capture per
  PCG iteration. `--use_fast_math` is intentionally not enabled.

Build and run the self-contained CUDA verification suite (`sm_75` shown; pass
multiple `-gencode` flags for deployment):

```sh
make -f benchmarks/Makefile CXXFLAGS="-O3 -march=native -Wall -Wextra -Werror" \
  build/benchmarks/paris4_wsm_ridge_global
make -f benchmarks/Makefile CUDA_ARCH="-arch=sm_75" \
  build/benchmarks/paris4_wsm_ridge_global_cuda

# Multi-architecture build (Turing, Ampere A100/GA100, RTX 30xx, Ada, Blackwell + PTX)
make -f benchmarks/Makefile \
  CUDA_ARCH="-gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120" \
  build/benchmarks/paris4_wsm_ridge_global_cuda

build/benchmarks/paris4_wsm_ridge_global_cuda --device 0 --self-test
build/benchmarks/paris4_wsm_ridge_global_cuda --device 0 --benchmark 44 1024 1024 --profile --maxiter 40 --rtol 1e-12
```

Key CLI flags:

- Positional: `<dir> <pairs.bin> <out.npy> <alpha_fib> <min_w> <huber_wsm> <irls_steps> [inpaint_passes] [max_lag] [huber_pairs] [ox oy oz sp]`.
- `--device <int>`: CUDA device ordinal (default `0`).
- `--precision mixed|fp64|bf16`: inner solver precision (default `mixed`; `bf16` runs Polak-Ribière FPCG with exact `FP64` outer defect correction).
- `--smoother rbgs|jacobi`: MG smoother (default `rbgs`).
- `--coarsen arith|harmonic|galerkin`: coarse-weight homogenization (default `arith`; `galerkin` builds exact 27-pt `P^T A P` coarse levels with 8-color symmetric GS for WSM-only solves; on the real `331.6M`-node Paris4 band, `galerkin` loses SPD in the coarsest Cholesky factor under `float32` `atomicAdd` accumulation across 9 dyadic levels, so keep `arith` as default).
- `--vcycle-sweeps <int>`, `--coarse-max <int>`, `--rtol <double>`,
  `--irls-rtol <double>` (default `1e-5`), `--irls-maxiter <int>` (default `120`),
  `--fmg 0|1`, `--init-sol <path.npy>`, `--from-winding <manifest> <Z0> <Z1>`,
  `--confidence-weights 0|1` (default `1`, matching `scroll prepare`),
  `--unobserved-weight <d>` (default `1e-4`, in `(0, 1]`),
  `--prob-peaks` (unbiased 1D `surface_prob` peak-density pitch scaling using
  domain-clipped parabolic sub-sample adjacent-interval integration,
  `smooth_passes = 12`, `prior_weight = 0.0`, `kMaxSheetGapUm = 600.0`; cannot
  be combined with `--ct-pitch`), `--prob-npy <path.npy>` (required with
  `--prob-peaks` when omitting `--from-winding`),
  `--ct-pitch <ct.npy>`, `--z-lo-pin <2d.npy>` (Dirichlet boundary plane at
  `z == 0`), `--z-hi-pin <2d.npy>` (Dirichlet boundary plane at `z == nz - 1`;
  incompatible with `--coarsen galerkin`), `--downsample <int>` (in `[1, 16]`,
  `W`-weighted cell-centered coarsening after `--from-winding`;
  `downsample_band_inplace` preserves `cW` on observed coarse cells and marks
  `cO` only where `obs_cnt > 0 && w_obs > 0`),
  `--schwarz-bands <odir>` (automated streaming-coarse ingest + multi-GPU
  Red-Black 2-Level Schwarz solve; requires `--from-winding M Z0 Z1` or
  `--from-compact D Z0 Z1`),
  `--schwarz-sweeps <int>` (in `[0, 16]`, default `2`),
  `--coarse-ds <int>` (in `[0, 16]`, default `0` = auto),
  `--pack-compact <dir>` (streams `--from-winding M Z0 Z1` into `SPZOBS1`
  observed-only slabs at `12 B/observed voxel`, applying `--prob-peaks` at pack
  time, and writes `<dir>/compact_manifest.json`),
  `--compact-grid <NZ> <NY> <NX> <OX> <OY> <OZ>` (declares the global whole-scroll
  lattice when incrementally packing overlapping Z super-bands into one shared
  `<compact_dir>`),
  `--align-sign` (correlates up to 32 overlapping planes against existing
  `SPZOBS1` slabs, flips `(-Tx,-Ty,-Tz)` if `dot < 0`, rejects `|cos| < 0.2`,
  and appends only new Z planes beyond existing coverage),
  `--from-compact <dir> <Z0> <Z1>` (ingests `SPZOBS1` slabs directly into
  single-band or `--schwarz-bands` solves; incompatible with `--from-winding`,
  `--prob-peaks`, and `--ct-pitch`),
  `--out-dtype fp64|fp32` (output `winding.npy` dtype, default `fp64`),
  `--stitch-out <path.npy>` (streams cosine-blended `--schwarz-bands` field to
  one `.npy` file and records `stitched_min/max/span` in `SCHWARZ_SUMMARY.json`),
  `--stitch-mask <path.npy>` (streams `|b1` observed mask from `--from-compact`),
  `--cleanup-bands` (deletes per-band `winding.npy` and `pins/` after `--stitch-out`),
  `--fork-bands` (uses fork/exec instead of default persistent thread-per-GPU
  workers), `--maxiter <int>`, `--check-every <int>`, `--cuda-graph 0|1`,
  `--src-sp <double>`.
- `--self-test`: 13-control numerical suite (controls `[1]`–`[6]` plus `[7]`
  Galerkin 27-pt symmetry and spiral convergence vs `arith`, `[8]` `bf16` FPCG
  convergence and `fp64` parity, `[9]` FMG Galerkin warm-start + GPU
  `ct_pitch_scale_kernel` sanity check, `[10]` unbiased 1D `surface_prob`
  peak-density pitch scaling, `[11]` exact Dirichlet Z-face pinning
  symmetry/SPD, monolithic subdomain identity, and 2-Level Schwarz alternating
  convergence, `[12]` `cW` preservation, streaming coarse slab parity,
  cell-centered resampling, and 3-band Red-Black 2-Level Schwarz convergence,
  and `[13]` `SPZOBS1` compact slab round-trip, cross-slab ingest, streaming
  coarse parity, and `--out-dtype fp32` output round-trip).
  Fixes a pre-existing `normalize_f64_to_f32_kernel` aliasing race where
  zeroing `x_in` overlapped `d_r64` reads in `d_work[0..2N)` (now cleared via
  `cudaMemsetAsync` immediately after normalization).

### Sub-2 TB whole-scroll disk workflow (`SPZOBS1` + `fp32` field)

Uncompressed `96^3` WSM NPZ tiles occupy `42.47 MB` each (`grad_phi_xyz` in
`<f8`) or `31.85 MB` each (`SPREZZATURA_NN_GRAD_FP32=1`), so keeping all
`~158k–210k` live tiles of a 21 cm scroll (`PHerc1447` at `17.28 um`) takes
`5.0–8.9 TB`. Packing observed voxels only into `SPZOBS1` (`12 B/obs`:
`uint32 xy_idx` + `fp16 tx, ty, tz, w`, 80-byte header, per-plane offset table)
and writing final `winding.npy` bands in `fp32` keeps peak disk under `2 TB`:

1. Run `sprezzatura winding` per `~2 cm` super-band with
   `SPREZZATURA_NN_PRECISION=bf16`, `SPREZZATURA_NN_LAYOUT=first`,
   `SPREZZATURA_NN_ALGORITHMS=heuristic`, `SPREZZATURA_NN_GRAD_FP32=1`,
   `batch=2`, `sparse_air: true`, `fast_fsync: true`, and `robust_sync: true`
   (`first + heuristic` measured `1.54x` faster than `last` on RTX 4090 cuDNN 9.1).
2. Pack each overlapping super-band into one shared `<compact_dir>` using
   `--compact-grid <NZ> <NY> <NX> <OX> <OY> <OZ> --align-sign --prob-peaks`,
   then delete its raw `.npz` tiles immediately (`~420–450 GB` total with XY
   crop, `~680 GB` full box):

```sh
build/benchmarks/paris4_wsm_ridge_global_cuda \
  --from-winding <super_band>/winding_tiles.json <Z0_local> <Z1_local> \
  --compact-grid <FULL_NZ> <FULL_NY> <FULL_NX> <OX> <OY> <OZ> \
  --align-sign --prob-peaks --pack-compact <compact_dir>
```

3. Run automated multi-GPU Red-Black 2-Level Schwarz directly from
   `<compact_dir>` with `--out-dtype fp32`, `--stitch-out`, `--stitch-mask`,
   and `--cleanup-bands` (`~550–560 GB` with XY crop):

```sh
build/benchmarks/paris4_wsm_ridge_global_cuda \
  --from-compact <compact_dir> 0 <FULL_NZ> \
  --schwarz-bands <out_dir> --schwarz-sweeps 1 --coarse-ds 0 \
  --out-dtype fp32 --stitch-out <out_dir>/field.npy \
  --stitch-mask <out_dir>/observed.npy --cleanup-bands \
  --devices 0,1,2,3 --precision mixed --smoother rbgs --fmg 1 --rtol 1e-8 --maxiter 800
```

Or run the full Phase A (`solve`, with automatic `--superband-z`,
`--superband-halo 64`, `--overlap-pack 1` overlapping CPU `SPZOBS1` packing of
super-band `k` with GPU inference of `k+1`, `--align-sign`, `--delete-raw-npz`,
and `field_range.json`) and Phase B (`extract`, multi-level `extract-sheet` +
tiled `tifxyz` + optional `audit-surface`) via the CLI runner:

```sh
build/release/sprezzatura scroll whole-solve \
  --plan <PLAN.json> --ct <scan.zarr/0> \
  --checkpoint <winding_surface_model_v3.pt> --checkpoint-sha256 <SHA256> \
  --output <run_dir> --devices 0,1,2,3 --superband-z 1024 --delete-raw-npz --resume

build/release/sprezzatura scroll whole-extract \
  --run <run_dir> --levels auto:5 --z-band-planes 72 --z-overlap-planes 16 \
  --audit --output <run_dir>/sheets
```

Peak disk stays near `~1.05–1.5 TB` with CT streaming (or `~1.6–1.8 TB`
including a local masked Zarr) when `--superband-z` keeps active raw `.npz`
tiles below `~0.6 TB` total. Note that `--overlap-pack 1` (default) retains
super-band `k`'s raw `.npz` tiles until its background pack finishes while
super-band `k+1` runs inference (holding up to two super-bands of raw tiles and
overlapping pack host RAM with `sprezzatura-nn`); pass `--overlap-pack 0` when
scratch disk or host RAM is tight.

### 2-Level Schwarz multi-band coupling & blind audit harness

Independent Neumann Z bands integrate different low-frequency WSM curl modes
and produce `+/-0.4`-sheet XY seam dipoles across wide scrolls. To couple Z
bands automatically without seams:

1. Solve a streaming downsampled global coarse field via
   `ingest_winding_manifest_downsampled` (`--coarse-ds` or auto) with
   `--prob-peaks` and `--fmg 1`.
2. Run fine `19.2 um` bands in parallel (`Pass 1`), pinning interior Z faces
   with `--z-lo-pin` / `--z-hi-pin` sampled trilinearly from the coarse solve.
3. Run `--schwarz-sweeps` (default `2`) Red-Black alternating fine exchanges,
   warm-starting each band via `--init-sol` and updating Dirichlet Z-face pins
   from neighboring bands' interior planes, then cosine-blend overlaps with
   zero scalar shift.

One-command whole-scroll GPU recipe (replace `<manifest>`, `<Z0>`, `<Z1>`,
and `<out_dir>`):

```sh
build/benchmarks/paris4_wsm_ridge_global_cuda \
  --from-winding <manifest> <Z0> <Z1> --prob-peaks \
  --schwarz-bands <out_dir> --schwarz-sweeps 2 --coarse-ds 0 \
  --devices 0,1 --precision mixed --smoother rbgs --fmg 1 \
  --rtol 1e-8 --maxiter 800
```

Validate 1 or 3 extracted consecutive turns (plus optional CT, Z seams, and
read-only external reference point clouds) with the standalone C++20 harness
`engine/src/scroll/validate_scroll_physical.cpp` (`--self-test` runs synthetic
positive and negative controls while preserving `NO_GO / BLOCKED` and
`physical_registration = PENDING`):

```sh
make -f benchmarks/Makefile BUILD=build/release \
  CXXFLAGS="-O3 -march=native -Wall -Wextra -Werror" \
  build/benchmarks/paris4_validate_scroll_physical
build/benchmarks/paris4_validate_scroll_physical --self-test
build/benchmarks/paris4_validate_scroll_physical \
  --config <audit_cfg.json> --output <out_dir>/PHYSICAL_AUDIT.json
```
- `--benchmark [nz ny nx]` and `--profile`: synthetic STREAM-calibrated
  bandwidth, VRAM estimate, and per-phase CUDA event timing.
- `--skip-vram-check`: bypass the pre-allocation `cudaMemGetInfo` guard.
- `--plan-bands <total_nz> <ny> <nx>`: dynamically compute balanced,
  VRAM-safe Z bands across detected (`--devices`) or simulated
  (`--sim-gpus G:GB`) GPUs, honoring `--z-begin`, `--overlap-z`, `--align-z`,
  `--min-band-z`, `--max-band-z`, `--band-z`, `--num-bands`, `--vram-util`,
  `--reserve-mb`, `--est-pairs`, `--huber-wsm`, `--huber-pairs`,
  `--inpaint-passes`, `--plan-out <plan.json>`, and `--json`.
- `--run-bands <plan.json> <bands_root> <out_root> [solver positional args]`:
  execute planned bands concurrently across `--devices` (one process per GPU,
  dynamic work queue, shifted per-band `oz`, per-band `solve.log`, atomic
  `RECEIPT.json`, and `RUN_SUMMARY.json`). Re-running skips completed bands
  unless `--force` is passed; `--dry-run` prints commands without launching.

### VRAM budget, dynamic band planning, and target GPU runbook (`19.2 um` Paris4)

Before allocating Phase 1 GPU buffers, the solver queries `cudaMemGetInfo` and
rejects grids whose estimated peak exceeds free VRAM minus headroom (printing
the maximum feasible `nz`). Measured memory density (`38.91 B/node` at `46.1M`
nodes) projects `~12.9 GB` for a `44`-plane (`331.6M`-node) `mixed rbgs`
band. With dynamic planning (`--vram-util 0.78 --reserve-mb 1024 --align-z 8
--overlap-z 8`) over a `4400 x 2560 x 2944` volume:

- `8x 32 GB` (RTX 5090, WSM-only): `band_z = 80`, `64` bands (`23.43 GB`/GPU).
- `8x 32 GB` (RTX 5090, WSM + `80k` pairs): `band_z = 72`, `72` bands (`23.71 GB`/GPU).
- `4x 96 GB` (RTX PRO 6000, WSM-only): `band_z = 232`, `20` bands (`67.94 GB`/GPU).

Target-hardware runs on RTX 5090 and RTX PRO 6000 remain pending:

```sh
# 1. Plan and persist exact band boundaries for reproducible resume
build/benchmarks/paris4_wsm_ridge_global_cuda \
  --plan-bands 4400 2560 2944 --devices 0,1,2,3,4,5,6,7 \
  --precision mixed --smoother rbgs --inpaint-passes 32 \
  --plan-out <out_root>/plan.json

# 2. Execute bands across GPUs (re-run safely skips completed RECEIPT.json bands)
build/benchmarks/paris4_wsm_ridge_global_cuda \
  --run-bands <out_root>/plan.json <bands_root> <out_root> \
  0 0.2 0 1 32 1 0 17203.2 11059.2 82944.0 19.2 \
  --devices 0,1,2,3,4,5,6,7 --precision mixed --smoother rbgs --rtol 1e-8 --maxiter 600
```
