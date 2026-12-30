# Mesh Extraction & Flattening Performance Audit and Technical Limits

**Historical study at `7be9003`.** Use the measurements only for the reported configurations.
The roofline calculations depend on the stated assumptions.
The GPU scaling and whole-scroll times are projections. They do not establish production performance.
Read the numerical differences in the report before you compare the results.

## Summary

The study examined the CPU code for mesh extraction (`extract_surface_nets`, `lock_mesh_to_sheet`) and flattening.
The flattening code included `flatten`, `seed_lscm`, `refine_slim`, `flatten_fibre_aligned`, `rasterize_smooth_grid` and the supernodal sparse direct solver (`surface_solver.cpp`).

The study kept these requirements for the optimized code.

- Full FP64 accuracy and deterministic summation
- Zero inverted triangles and exact 2D validation of overlap and contact
- Safety for fork and `dlclose` with no global or static background threads
- `-D_GLIBCXX_ASSERTIONS` and no warnings with `-Wall -Wextra -Wpedantic -Wformat=2 -Werror -Wconversion -Wsign-conversion`

### Results for the 10× target

The 256-node test used a `48×256×256` grid with approximately 55,000 faces and 28,000 vertices.

- **`mesh` (Surface Nets)** exceeded the target. The speedup was **10.34×** (`247.1 → 23.89 ms/pass`, `2.30M faces/s`, `127.9M cells/s`).
- **`mesh --sheet-lock`** gave a **9.59×** speedup (`644.0 → 67.12 ms/pass`). The speedup was **10.6×** for extraction and **9.03×** for CT sheet locking.
- **Flattening** gave a speedup of **4.10×** for `lscm`, **4.15×** for `slim` and **3.77×** for `fibre-slim`.
  The baseline already used a multithreaded direct Cholesky solver. Individual solver kernels gave speedups of up to **8.62×**.

The study used a model of planar strip fill and DRAM bandwidth to estimate the limits on the 4-core Skylake CPU.
The model put a 10× speedup outside the expected range for direct FP64 flattening on this CPU.

---

## Reference Host Roofline

The study used an `Intel(R) Core(TM) i7-6700K @ 4.00 GHz` (Skylake, AVX2 + FMA + BMI2, 4 physical cores × 2 HT = 8 vCPUs, 16 MiB L3, 23.4 GiB RAM).

| Hardware Resource | 1 Thread | 8 Hardware Threads (4 Physical Cores) | Notes |
|---|---:|---:|---|
| **FP64 AVX2+FMA Compute Peak** | 64.1 GFLOP/s | **194.4 GFLOP/s** | 3.03× scaling (4 physical FMA pipelines + AVX2 turbo) |
| **STREAM Triad DRAM Bandwidth (effective)** | 16.43 GB/s | 19.78 GB/s | 24 B/element |
| **STREAM Triad DRAM Bandwidth (w/ write-alloc)** | 21.90 GB/s | **26.37 GB/s** | 32 B/element with x86 RFO write-allocate |
| **Roofline Ridge Point** | 2.93 FLOP/B | **7.37 FLOP/B** | In this model, DRAM bandwidth limits kernels below 7.4 FLOP/B |
| **Host GPUs (2× NVIDIA GTX 1660, `sm_75`)** | — | **157 GFLOP/s FP64** (theoretical/GPU) | 1/32 FP64 rate — slower in FP64 than the CPU |

---

## Verified Benchmarks

The study used `sprezzatura benchmark --seconds 4` (Release build, `-O3 -DNDEBUG -D_GLIBCXX_ASSERTIONS`).

### 256-Node Grid (`48×256×256`, 3.15M voxels, ~55k faces, ~28k verts)

| Stage / Mode | Baseline (`ff4f8af`) | Optimized | Speedup | Throughput | Whole-Scroll ETA (50 turns) |
|---|---:|---:|---:|---:|---:|
| **`mesh` (Surface Nets)** | 247.1 ms/pass | **23.89 ms/pass** | **10.34×** | 2,304.2 kface/s (127.9M cells/s) | 6.45 h → **0.62 h** |
| **`mesh --sheet-lock`** | 644.0 ms/pass | **67.12 ms/pass** | **9.59×** *(ext 10.6×, lock 9.03×)* | 820.1 kface/s | 16.8 h → **1.75 h** |
| **`slim --flatten lscm`** | 251.6 ms/pass | **61.40 ms/pass** | **4.10×** *(lscm 4.36×)* | 889.1 kface/s | 6.60 h → **1.61 h** |
| **`slim --flatten slim`** | 772.7 ms/pass | **186.23 ms/pass** | **4.15×** *(slim 4.22×)* | 293.2 kface/s | 20.3 h → **4.89 h** |
| **`slim --flatten fibre-slim`** | 388.0 ms/pass | **102.97 ms/pass** | **3.77×** *(slim 3.91×)* | 530.2 kface/s | 10.2 h → **2.71 h** |

### 128-Node Grid (`48×128×128`, 0.79M voxels, ~27k faces, ~14k verts)

| Stage / Mode | Baseline (`ff4f8af`) | Optimized | Speedup | Throughput | Whole-Scroll ETA (50 turns) |
|---|---:|---:|---:|---:|---:|
| **`mesh` (Surface Nets)** | 72.6 ms/pass | **12.10 ms/pass** | **6.00×** | 2,262.6 kface/s (62.6M cells/s) | 3.81 h → **0.63 h** |
| **`mesh --sheet-lock`** | 238.8 ms/pass | **35.28 ms/pass** | **6.77×** *(ext 5.92×, lock 7.23×)* | 776.2 kface/s | 12.5 h → **1.85 h** |
| **`slim --flatten fibre-slim`** | 282.3 ms/pass | **75.89 ms/pass** | **3.72×** | 354.7 kface/s | 15.0 h → **4.04 h** |
| **`slim --flatten slim`** | 326.6 ms/pass | **99.44 ms/pass** | **3.28×** | 270.7 kface/s | 17.4 h → **5.30 h** |
| **`slim --flatten lscm`** | 116.7 ms/pass | **35.62 ms/pass** | **3.28×** | 755.5 kface/s | 6.22 h → **1.90 h** |

### Sparse Direct Solver Kernel Micro-Benchmarks (256-Node Mesh, `nv = 27,809`, `nf = 54,348`)

| Kernel | Baseline (`ff4f8af`) | Optimized | Speedup | Achieved Performance |
|---|---:|---:|---:|---|
| `SymbolicCholesky::analyze` | 93.1 ms | **14.6 ms** | **6.38×** | `nnz(L) = 1.54M` (`55.4/v`), `max_h = 158` |
| `RealCholesky::factor` | 29.3 ms | **3.4 ms** | **8.62×** | **22.32 GFLOP/s** (75.3 MFLOP) |
| `HermitianCholesky::factor + solve` | 43.0 ms | **8.4 + 2.9 = 11.3 ms** | **3.81×** | Factorization **35.97 GFLOP/s**, solve **17.0 GB/s** |
| `Block2x2Cholesky::factor + solve` | 96.8 ms | **19.8 + 4.0 = 23.8 ms** | **4.07×** | Factorization **30.47 GFLOP/s**, solve **24.65 GB/s** (**93.4% DRAM peak**) |

---

## CPU implementation in the study

### Thread pool

In `engine/src/workflow/surface_pool.hpp`, the pool used a lock-free atomic generation and a barrier.
The barrier used a limited number of `_mm_pause()` calls before sleep and a Dekker `seq_cst` wakeup.
The implementation used `ScopedPool::parallel_chunks` without heap allocations for `std::function`.
It had no static or global background threads.

### Sparse solver

The changes in `engine/src/workflow/surface_solver.{hpp,cpp}` affected ordering, factorization and triangular solves.

- The solver used Gilbert–Ng–Peyton column counts ($O(|A|\alpha(n))$).
  It remapped the elimination tree in postorder ($O(n)$).
- `NestedDissector` exchanged pointers without copies in three sweeps.
  It used minimum-width balanced cuts in `[0.35N, 0.65N]` and thinned separators on both sides.
  Recursion ran in parallel at the top three levels.
  The parameters for leaf-subtree amalgamation included `kMaxSupernodeWidth = 48` and `kRelaxSubtreeMax = 6`.
- At runtime the solver selected AVX2 and FMA kernels with `__attribute__((target("avx2,fma")))`.
  These kernels included `8×4` real DGEMM (`dgemm_nn_avx2`) and `4×4` complex ZGEMM (`zgemm_nn_avx2`).
- The solver scheduled the tail DAG by level for parallel execution.
  It divided updates within a supernode by row and used an external `ScopedPool*`.
  It used `std::make_unique_for_overwrite` with parallel `clear_values()` for the 49.3 MB `l_vals_` array.
  This removed the cost of single-threaded zero-page faults in the kernel.
- Forward and backward triangular solves (`solve_into` and `solve2_into`) ran in parallel across leaf buckets.
  They used AVX2 and FMA functions for contiguous data.

### Sheet extraction

In `engine/src/workflow/sheet_extract.cpp`, Surface Nets scanned Z slabs in parallel.
The runtime AVX2 test examined four cells at a time to skip cells with a uniform sign.
The code kept `root_edges[12][12]` on the stack.
An L2-resident `FlatCellMap` replaced the 12 MB `cell_to_active` array and `std::unordered_map`.

The code emitted quads in parallel and triangulated non-saddle cases directly.
The checks for normals, disks and bowties used counting sorts with one or two passes.
The code used a shared `ScopedPool`.

Sheet locking used a precomputed `GaussianKernelLut` and prefix sums `p1` and `p2`.
Uniform grids needed no `std::exp` calls.
The code used `ProfileScratch` again and did one check for IEEE-754 trilinear sampling.
Huber-IRLS stopped early at an exact fixed point.
SSOR-PCG used the Eisenstat trick without barriers.
For unobserved holes the solver could select the exact `RealCholesky` or AMG alternative on demand.

Fibre-aligned SLIM used a zero-copy path for a disk with one component.
A shared `FaSlotGroup` by column and a vertex-face CSR permitted parallel scatter without atomic operations.
The code calculated local SVDs, frames and metrics in parallel and used `std::nth_element` for percentiles.
The rasterizer `rasterize_smooth_grid` adjusted the strip height and incremented edge functions.

### Mesh and chart operations

The changes affected `engine/src/workflow/mesh.cpp`, `slim_cpu.cpp`, `chart_detail.hpp` and `mesh_detail.hpp`.

- `topology()` used a counting sort with one pass. `pack_charts()` used flat arrays.
- `Equation` and `residual_dd()` ran in parallel.
  Hermitian and `Block2x2` scatter ran in parallel by column without atomic operations.
  The functions `seed_lscm` and `refine_slim` shared a `ScopedPool*`.
- `OverlapCheck` used a Shewchuk FP64 orientation filter.
  It used `long double` only within `1e-12 * mag`.
  An exact 2D SAT filter used open half-planes to identify disjoint triangles.
- The code built the top three levels of the BVH in parallel with a packed 32-byte `Box2`.
  It used contiguous leaf arrays in spatial order and traversed the BVH in parallel to detect self-collisions.

## Estimated limits for direct FP64 flattening

### Baseline and model

The baseline `ff4f8af` already used nested dissection for direct $LDL^T$ factorization across leaf buckets.
It used multiple threads for this work and for BVH validation.
The study set a 10× speedup target relative to this baseline.
On four physical cores, this target was approximately 35× to 40× the speed of single-threaded scalar C++.

The study modeled the 256-node mesh as a `48 × 580` cylindrical strip ($n = 27,809$).
It used a Lipton–Rose–Tarjan estimate with a minimum balanced separator width of 48.
For serial 1D RCM the study gave $\text{nnz}(L) \ge nW \approx 1.34\text{M}$ and $F \ge 64.1\text{ MFLOP}$.
With nested dissection, the model connected each interior strip to two separators of width 48.
This gave a minimum front height of $3W = 144$.

The study reported `max_h = 158` (within 9.7% of the estimated optimum) and `nnz(L) = 1.54M` (within 15% of the serial 1D bound).
Leaf parallelism was 76%.
The ordering required `49.3 MB` of storage (approximately three times the reported L3 capacity) and `602.5 MFLOP` per `Block2x2` SLIM iteration.

### DRAM bandwidth and arithmetic

For the `Block2x2` triangular solve, the arithmetic intensity was $\approx 0.5\text{ FLOP/B} \ll 7.37\text{ FLOP/B}$.
The model gave a minimum time of $2 \times 49.3\text{ MB} / 26.37\text{ GB/s} = \mathbf{3.74\text{ ms}}$.
The measured time was **4.0 ms** (**24.65 GB/s**, or **93.4%** of the STREAM Triad peak).

For `Block2x2` factorization, the minimum time at peak throughput was $602.5\text{ MFLOP} / 194.4\text{ GFLOP/s} = 3.10\text{ ms}$.
The estimate also included DRAM transfers ($3.74\text{ ms}$), sparse panel packing, scatter-add and a 24% ancestor tail on the critical path.
The study estimated 11–15 ms (approximately 40–55 GFLOP/s) on the 4-core Skylake CPU.
The AVX2 and FMA solver used no external dependencies.
It took **19.8 ms (30.5 GFLOP/s)** for `Block2x2` and **8.4 ms (36.0 GFLOP/s)** for `Hermitian`.

### Total time on the 256-node grid

| Method | Target for 10× | Approximate minimum at peak throughput | Estimated 4-core limit | Measured time | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lscm` | `25.2 ms` | `24 ms` | `45–55 ms` | 61.4 ms | 4.10× |
| `fibre-slim` | `38.8 ms` | `38 ms` | `75–90 ms` | 103.0 ms | 3.77× |
| `slim` | `77.3 ms` | `68 ms` | `140–165 ms` | 186.2 ms | 4.15× |

## GPU implementation in the study

The C++ engine `sprezzatura` had no dependency on CUDA or cuDSS at compile time or link time (`C-OPS-004`).
It loaded the optional shared plugins for GPU surface extraction and flattening with `dlopen`.

### The cuDSS plugin

The build used `-DWF_CUDSS=ON` for `libwf_cudss.so`.
For `fibre-slim`, `wf_cuda_fibre_slim_v1` used `wf::slim_probe::Factor` for the real Poisson seed and the `Block2x2` SLIM steps.
This was the same cuDSS sparse direct solver as for `cuda-slim`.

The precision selector in `Factor` used `cudaDevAttrSingleToDoublePrecisionPerfRatio` (`Auto`, or `WF_CUDSS_PRECISION=fp64|mixed`).
The mixed path applied to Blackwell workstations with a 1/64 FP64 rate (RTX 5090 and RTX PRO 6000).
It also applied to GPUs with a 1/32 FP64 rate.
It applied symmetric diagonal equilibration $D^{-1/2} A D^{-1/2}$ and used cuDSS for FP32 factorization.
It used FP64 iterative refinement to $\|r\|_2 \le 10^{-11}\|b\|_2$ and selected full FP64 cuDSS for ill-conditioned problems.
On GPUs with a 1/2 FP64 rate (A100, H100 and B200), `Auto` selected native FP64 cuDSS.

### The CUDA surface plugin

The build used `-DWF_CUDA=ON` for `libwf_surface_cuda.so`.
The header `engine/include/wf/surface_cuda.h` specified the C ABI.

- **Surface Nets** (`wf_cuda_surface_nets_v1`) extracted 3D cells in parallel.
  It used damped trilinear Newton projection, quad triangulation, vertex compaction and smooth vertex normals in the gradient direction.
- **Sheet locking** (`wf_cuda_sheet_lock_v1`) sampled CT or surface probability along vertex normals in parallel.
  It used a Gaussian lookup table for NCC peak localization.
  It solved the screened Poisson problem with Huber-IRLS and Jacobi-PCG on the GPU, with direct Cholesky as an alternative.
  Bisection kept the result within the continuous sheet bounds.
- **Rasterization** (`wf_cuda_rasterize_v1`) used deterministic `atomicMin` bins for face ownership and shaded pixels in parallel.
- **LSCM and overlap detection** (`wf_cuda_lscm_v1` and `wf_cuda_overlap_check_v1`) used a 30-bit Morton sort and a parallel $O(n)$ LBVH (Karras, 2012).
  The exact conflict test used FMA double-double orientation and 2D SAT.
  This removed serial host operations before and after `slim` and `cuda-slim`.
- **Fibre-SLIM and SLIM v2** (`wf_cuda_fibre_slim_v1` and `wf_cuda_slim_v2`) used `GpuRealSpdSolver` and `GpuHermitianSpdSolver`.
  These solvers loaded `libcudss.so` with `dlopen` when available.
  On development hosts without cuDSS, they used CUDA Toolkit `cusolverSp` with METIS nested dissection and FP32/FP64 iterative refinement.

### Measurements on the development host

The study compared seven GPU entry points with the CPU (`workflow-surface_cuda`).
The host had an `NVIDIA GeForce GTX 1660` (`sm_75`, 192 GB/s) without `libcudss.so`.

| Comparison | Result in the study |
| --- | --- |
| Surface Nets | Identical vertex and face counts |
| CT sheet locking | Maximum XYZ difference `1.1e-8 um` |
| LSCM | Maximum UV difference `2.9e-8 um` for `fp64` and `1.3e-7 um` for `mixed` |
| Curved dome with 32k faces | 27 iterations for `fibre-slim` and 8 for `slim`. The CPU and GPU gave the same counts, energy and p95 stretch, with zero flips and `rel_E_diff = 0.0`. |
| Rasterizer | 0 mask differences and a maximum XYZ difference of `1.3e-11 um` |

The study reported these timings.

- For `mesh --sheet-lock` on the 256-node grid, the GPU took `23.4 ms/pass` (`1,049.5 kface/s`).
  The optimized CPU took `49.5 ms/pass` (`715.5 kface/s`).
  The study reported a **2.11×** speedup relative to that CPU case and **14.1×** relative to the initial baseline.
  The CPU time for this comparison differs from the 67.12 ms/pass in the 256-node benchmark table.

  The table gives 644.0 ms/pass for the initial case. That time and 23.4 ms/pass do not give 14.1×.
  The times and rates imply approximately 24,600 faces on the GPU and 35,400 on the CPU.
  The study does not establish that these workloads were equal.
- For smooth rasterization on grids of 40k pixels, the GPU gave `17.0 Mpix/s` and the CPU gave `10.0 Mpix/s`.
  The speedup was **1.7×**.
- For `fibre-slim` on the curved dome with 32k faces and 27 iterations, `mixed` took `903 ms` and `fp64` took `1,294 ms`.
  The speedup was **1.43×** with `cusolverSp` and `rel_E_diff = 0.0`.

The study projected bandwidth scaling for sheet locking on GDDR7 and HBM3e GPUs (1.8–3.3 TB/s).
It projected similar scaling for rasterization on sheets of 16M pixels.
It also projected a reduction in the cost of the 1/64 FP64 rate on RTX 5090 and RTX PRO 6000 nodes with cuDSS.

### CLI options in the study

- `sprezzatura benchmark --surface-cuda /path/to/libwf_surface_cuda.so --surface-precision auto|fp64|mixed`
- `sprezzatura reconstruct --flatten fibre-slim --cudss /path/to/libwf_cudss.so` (or `--surface-cuda /path/to/libwf_surface_cuda.so --surface-precision auto|fp64|mixed`)
