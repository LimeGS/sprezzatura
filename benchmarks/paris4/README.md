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
quadratic-XY / linear-Z B-spline order-2 Ribbon-Schwarz formulation. It adds
command-line controls to test the post-`ring34z33` hypotheses without editing
source code:

- `--nz N`: Z plane count for `ring` mode (default `33`; use `65`, `129` or
  `285` to reduce Z truncation and raise 360-degree percolation).
- `--gap-floor G`: symmetric first-order damping `G * lambda` applied only on
  grid edges whose two endpoints are unobserved, anchoring the order-2 affine
  nullspace inside empty pockets (default `0.0` for exact `ring34z33` parity).
- `--huber-delta D` and `--irls-steps K`: opt-in continuation Huber solver
  stepping geometrically from `max(D, 0.05)` down to `D` via active-set
  Semismooth Newton (`H_k dx = -grad J_delta(x_k)`) with backtracking line
  search and cached L2 Ribbon-Schwarz preconditioning (default `D = 0.0` for
  exact L2; recommended `D = 0.005` or `0.01` with `K >= 1`, e.g. `K = 4`).
  Edge residuals follow the Core B3-R / `ring34rob` half-increment convention
  (`0.5 * (d_v - d_{v-1})`), where `D = 0.1` misses 20 um-sampled 1-turn radial
  bridges (`|r_half| < 0.1`). Keep `D = 0.0` as the default because
  `e_w / v_mass` is large at 20 um spacing and sub-`0.01` Huber can exceed its
  local breakdown load when stacked false bridges outnumber clean in-sheet
  traces on a plane.
- `--slab-z S`, `--coarse-xy CXY`, `--coarse-z CZ`, `--rtol R` and
  `--maxiter M`: solver and preconditioner controls (defaults `S = 7`,
  `CXY = 8` for `ring` / `4` for `crop`, `CZ` scaled by `nz`, `R = 1e-12`).

Build and run the self-contained synthetic controls (requires Eigen3 and
SuiteSparse CHOLMOD):

```sh
make -f benchmarks/Makefile BUILD=build/release CXXFLAGS="-O2 -Wall -Wextra -Werror" build/benchmarks/paris4_ribbon_schwarz
OMP_NUM_THREADS=2 build/benchmarks/paris4_ribbon_schwarz
```

On a host with the private Paris4 archives (`umbilicus.json`, `train.bin`,
`held.bin`), run:

```sh
OMP_NUM_THREADS=8 build/benchmarks/paris4_ribbon_schwarz umbilicus.json 0 ring --nz 65 --gap-floor 1e-2 --huber-delta 0.005 --irls-steps 4
OMP_NUM_THREADS=8 build/benchmarks/paris4_ribbon_schwarz umbilicus.json 1 ring --nz 65 --gap-floor 1e-2 --huber-delta 0.005 --irls-steps 4
```
