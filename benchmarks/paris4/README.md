# Paris4 34.56 um experimental solver sources and evidence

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
