# Whole-scroll CUDA solver and sub-2 TB workflow

The whole-scroll reconstruction tools live in [engine/src/scroll](../../../engine/src/scroll/CMakeLists.txt) and [engine/src/workflow/whole_scroll.cpp](../../../engine/src/workflow/whole_scroll.cpp).
They keep core `sprezzatura` free of mandatory CUDA, Eigen, and CHOLMOD dependencies (`C-OPS-004`).

## Build the targets

Configure CMake with `-DWF_CUDA=ON` to build `sprezzatura-scroll-cuda` alongside `sprezzatura-scroll-pairs` and `sprezzatura-scroll-audit`.
When you have Eigen3 and SuiteSparse CHOLMOD, add `-DWF_SCROLL_CPU=ON`. That flag builds the CPU reference solver `sprezzatura-scroll-cpu`.

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release \
  -DWF_WORKFLOW=ON -DWF_CT=ON -DWF_CUDA=ON -DWF_SCROLL=ON
cmake --build build/release --parallel 4
```

| Executable | Source | Role |
| --- | --- | --- |
| `sprezzatura-scroll-cuda` | `engine/src/scroll/wsm_ridge_global_cuda.cu` | Mixed-precision CUDA 3D MG-PCG + 2-level Schwarz + Huber solver (`libcudart` only) |
| `sprezzatura-scroll-pairs` | `engine/src/scroll/fibres_to_r14_pairs.cpp` | Streaming C++20 R14/G14 fibre pair filter into `SPZPAIR1` |
| `sprezzatura-scroll-audit` | `engine/src/scroll/validate_scroll_physical.cpp` | Standalone C++20 1-turn or 3-turn geometry, CT ridge, and Z-seam audit harness |
| `sprezzatura-scroll-cpu` | `engine/src/scroll/wsm_ridge_global.cpp` | Optional Eigen3 + CHOLMOD OpenMP CPU reference solver (`-DWF_SCROLL_CPU=ON`) |

The legacy `benchmarks/Makefile` targets `paris4_wsm_ridge_global`, `paris4_wsm_ridge_global_cuda`, and `paris4_validate_scroll_physical` still build from `engine/src/scroll/`.
Historical Paris4 campaign records and `ribbon_schwarz.cpp` stay in [benchmarks/paris4](../../../benchmarks/paris4/README.md).

## Run self-tests

Run these synthetic checks after each build to verify numerical parity and round-trip storage.

```sh
build/release/sprezzatura-scroll-pairs --self-test
build/release/sprezzatura-scroll-audit --self-test
build/release/sprezzatura-scroll-cuda --device 0 --self-test
```

The CUDA self-test runs 14 controls. They check Galerkin symmetry, `bf16` FPCG parity, FMG warm-start, `surface_prob` peak-density scaling, and Dirichlet Z-face pins. They also check 3-band Red-Black 2-level Schwarz convergence, `SPZOBS1` compact slab round-trips, and `SPZPAIR1` Z-histogram partitioning.

## Sub-2 TB disk workflow (`SPZOBS1` + `fp32` field)

Uncompressed `96^3` WSM NPZ tiles occupy `42.47 MB` each in `float64` or `31.85 MB` in `float32`.
Packing observed voxels into `SPZOBS1` uses `12 B` per observed voxel.
Together with `fp32` stitched output in `field.npy`, peak disk stays below `2 TB` for a 21 cm scroll.

Use `sprezzatura scroll whole-solve` to run Phase A.
It performs inference, super-band packing with `--align-sign`, multi-GPU 2-level Schwarz solves, and stitching.
Use `sprezzatura scroll whole-extract` to run Phase B (multi-level `extract-sheet` and optional `audit-surface`).
Both commands run natively without Bash or `jq`. Use `--output` to select the destination directory and `--no-sheet-lock` to disable CT sheet locking during extraction.
When you omit `--checkpoint-sha256`, `scroll whole-solve` reads `SPREZZATURA_NN_CHECKPOINT_SHA256` (not the retired script variable `SPREZZATURA_WINDING_SHA256`).
Additional tuning flags include `--superband-halo`, `--prob-peaks`, `--vram-util`, `--layout`, `--algorithms`, `--grad-fp32`, `--batch`, `--readers`, and `--writers` on `scroll whole-solve`, and `--pitch-um`, `--offsets-um`, `--sheet-step`, `--max-error-sheets`, and `--max-stretch` on `scroll whole-extract` (see the [command reference](../../ref/commands.md)).

```sh
build/release/sprezzatura scroll whole-solve \
  --plan /data/PLAN.json --ct /data/scan.zarr/0 \
  --checkpoint /weights/winding_surface_model_v3.pt --checkpoint-sha256 "$PIN" \
  --output /runs/scroll --devices 0,1,2,3 --superband-z 1024 --delete-raw-npz --resume

build/release/sprezzatura scroll whole-extract \
  --run /runs/scroll --levels auto:5 --z-band-planes 72 --z-overlap-planes 16 \
  --audit --output /runs/scroll/sheets
```

## Input modes (`scroll whole-solve`)

Supply exactly one input source:

| Flag | Format | Behavior |
| --- | --- | --- |
| `--plan` | `winding-surface-scroll-v1` `PLAN.json` | Runs WSM inference via `sprezzatura-nn`, packs `SPZOBS1`, and solves. Requires `--checkpoint` and a SHA-256 pin. |
| `--winding-manifest` | `winding-tiles-v1` or `winding-tiles-paged-v1` | Skips inference, packs existing signed tiles into `SPZOBS1`, and solves. Requires `--ct-voxel-um`. |
| `--compact-dir` | Existing `SPZOBS1` directory | Skips inference and packing, reads `compact_manifest.json`, and solves. Requires `--ct-voxel-um`. |

When you start from an existing manifest or `SPZOBS1` directory, pass `--ct-voxel-um` and `--ct-origin-xyz`.

```sh
build/release/sprezzatura scroll whole-solve \
  --winding-manifest /data/winding_tiles.json --ct /data/scan.zarr/0 \
  --ct-voxel-um 7.91 --ct-origin-xyz 0,0,0 \
  --output /runs/scroll --devices 0,1 --out-dtype fp32
```

```sh
build/release/sprezzatura scroll whole-solve \
  --compact-dir /runs/scroll/compact_obs --ct /data/scan.zarr/0 \
  --ct-voxel-um 7.91 --ct-origin-xyz 0,0,0 \
  --output /runs/scroll_resumed --devices 0,1 --out-dtype fp32
```

To add `SPZPAIR1` fibre constraints and Huber IRLS weights, pass `--pairs` and the Huber options.

```sh
build/release/sprezzatura scroll whole-solve \
  --compact-dir /runs/scroll/compact_obs --ct /data/scan.zarr/0 \
  --ct-voxel-um 7.91 --ct-origin-xyz 0,0,0 \
  --pairs /data/pairs.bin --alpha-fib 50.0 --min-pair-weight 0.1 \
  --huber-wsm 0.5 --huber-pairs 0.25 --max-lag 255 --irls-steps 2 \
  --output /runs/scroll_fibres --devices 0,1 --out-dtype fp32
```

If scratch disk or host RAM runs low, set `--overlap-pack 0`.
That setting finishes packing super-band `k` before inference starts on super-band `k+1`.
With `--resume`, `scroll whole-solve` reads `compact_manifest.json` and skips super-bands already covered by stored slabs.

To invoke the solver directly on a pre-packed `SPZOBS1` directory:

```sh
build/release/sprezzatura-scroll-cuda \
  --from-compact /runs/scroll/compact_obs 0 4400 \
  --schwarz-bands /runs/scroll/schwarz --schwarz-sweeps 1 --coarse-ds 0 \
  --out-dtype fp32 --stitch-out /runs/scroll/field.npy \
  --stitch-mask /runs/scroll/observed.npy --cleanup-bands \
  --devices 0,1,2,3 --precision mixed --smoother rbgs --fmg 1 --rtol 1e-8 --maxiter 800
```

`sprezzatura scroll whole-solve` and `sprezzatura benchmark` look for `sprezzatura-scroll-cuda` first and fall back to legacy `paris4_wsm_ridge_global_cuda`.
Override the binary path with `--cuda-solver` or `SPREZZATURA_CUDA_SOLVER`.

## Output files and receipts

Both commands write receipts atomically via temporary files, `fsync`, and rename.

| File | Schema | Contents |
| --- | --- | --- |
| `compact_obs/compact_manifest.json` | `SPZOBS1` manifest | Global grid geometry, origin, spacing, and packed slab Z ranges. |
| `schwarz_<dtype>/field.npy` | Stitched NPY (`fp32` or `fp64`) | Global solved scalar winding field. |
| `schwarz_<dtype>/observed.npy` | Stitched NPY (`uint8`) | Binary support mask of observed voxels. |
| `field_range.json` | Observed range JSON | Sampled finite observed `count`, `min`, `p05`, `p50`, `p95`, `max`, and `span`. |
| `PHASE_A_RECEIPT.json` | `sprezzatura-whole-scroll-phase-a-v1` | Pinned input digests, grid metadata, output digests, `field_range`, and optional `pairs`. |
| `<extract_out>/EXTRACT_SUMMARY.json` | `sprezzatura-whole-scroll-phase-b-v1` | Per-level `tifxyz` paths, `verify` status, `audit` status, error, stretch, and `audit_failures`. |

Both `PHASE_A_RECEIPT.json` and `EXTRACT_SUMMARY.json` record `physical_acceptance: false` and `physical_review: "unassessed"`.

## Python SDK

The generated wrappers in `sprezzatura.commands` invoke both commands in process through `libsprezzatura`.

```python
from sprezzatura import commands

solve_res = commands.scroll_whole_solve(
    ct="/data/scan.zarr/0",
    compact_dir="/runs/scroll/compact_obs",
    ct_voxel_um=7.91,
    devices="0,1",
    out_dtype="fp32",
    output="/runs/scroll",
)
extract_res = commands.scroll_whole_extract(
    run="/runs/scroll",
    levels="auto:5",
    z_band_planes=72,
    z_overlap_planes=16,
    audit=True,
    output="/runs/scroll/sheets",
)
```

## Plan VRAM and multi-GPU Z bands

Before allocation, `sprezzatura-scroll-cuda` queries `cudaMemGetInfo` and rejects grids that exceed free VRAM minus headroom.
Use `--plan-bands` to size balanced Z bands across real or simulated GPUs.

```sh
build/release/sprezzatura-scroll-cuda \
  --plan-bands 4400 2560 2944 --devices 0,1,2,3,4,5,6,7 \
  --precision mixed --smoother rbgs --inpaint-passes 32 \
  --plan-out /runs/scroll/plan.json
```

See the [Paris4 campaign README](../../../benchmarks/paris4/README.md) for measured `38.91 B/node` memory density, `19.2 um` projections, and all legacy CLI flags.

## Scientific limits

> [!NOTE]
> Self-tests, `SPZOBS1` round-trips, Schwarz residual drops, and `sprezzatura-scroll-audit` report numerical checks only.
> Automated outputs keep `physical_acceptance: false` and `physical_review: "unassessed"` until direct CT inspection confirms physical sheet identity.
