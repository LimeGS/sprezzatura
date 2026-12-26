// Optimized CUDA 3D Geometric Multigrid PCG + Huber IRLS solver for exact
// wf::GridOperator + SPZPAIR1 (Paris4 global winding-field reconstruction).
//
// Zero external dependencies beyond CUDA Runtime (libcudart) and C++20.
// Key optimizations:
//   - Mixed-precision MG-PCG (FP32 inner V-cycle/PCG + FP64 reductions/scalars
//     + exact FP64 outer defect correction), plus exact FP64 audit mode.
//   - On-the-fly nodal edge weights at L0 when huber_wsm == 0 (4 B/node vs 12 B/node).
//   - Proven-symmetric Red-Black Gauss-Seidel (RBGS) smoother with zero-init pre-sweep,
//     Red-only prolongation, skipped Black residual, and fused L0 dot(r, z) when np == 0.
//   - 2.5D Z-streaming shared-memory stencil kernels + shared-memory coarse restriction.
//   - GPU inpaint_target, GPU anisotropic semi-coarsening, GPU Huber reweighting.
//   - Self-contained GPU single-block FP64 Cholesky coarsest solver (zero PCIe sync).
//   - Device-side scalars + CUDA Graph capture per PCG iteration.

#include "wsm_ridge_bands.hpp"
#include "wsm_ridge_common.hpp"
#include "wsm_ridge_ingest.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace {
using wsm_ridge::MappedNpy;
using wsm_ridge::PairRec;
using wsm_ridge::PairStencil64;
using wsm_ridge::SolverConfig;
using wsm_ridge::check;

#define CUDA_CHECK(expr)                                                               \
    do {                                                                               \
        cudaError_t err__ = (expr);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +  \
                                     std::to_string(__LINE__) + ": " +                 \
                                     cudaGetErrorString(err__));                       \
        }                                                                              \
    } while (0)

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t n = 0;

    DevBuf() = default;
    explicit DevBuf(size_t count) { alloc(count); }
    ~DevBuf() { reset(); }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), n(o.n) {
        o.ptr = nullptr;
        o.n = 0;
    }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            n = o.n;
            o.ptr = nullptr;
            o.n = 0;
        }
        return *this;
    }

    void alloc(size_t count) {
        reset();
        if (!count) return;
        check(count <= std::numeric_limits<size_t>::max() / sizeof(T), "VRAM alloc overflow");
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)));
        n = count;
    }
    void zero(cudaStream_t s = nullptr) {
        if (ptr && n) CUDA_CHECK(cudaMemsetAsync(ptr, 0, n * sizeof(T), s));
    }
    void reset() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            n = 0;
        }
    }
};

template <typename T>
struct PinnedBuf {
    T* ptr = nullptr;
    size_t n = 0;
    PinnedBuf() = default;
    explicit PinnedBuf(size_t count) { alloc(count); }
    ~PinnedBuf() { reset(); }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;
    void alloc(size_t count) {
        reset();
        if (!count) return;
        CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&ptr), count * sizeof(T)));
        n = count;
    }
    void reset() {
        if (ptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
            n = 0;
        }
    }
};

struct DevState {
    double r2 = 0.0;
    int converged = 0;
    int status = 0;
    int iters = 0;
};

struct DevScalars {
    double* rz = nullptr;
    double* pAp = nullptr;
    double* r2 = nullptr;
    double* rz_new = nullptr;
    double* alpha = nullptr;
    double* beta = nullptr;
    double* pr_num = nullptr;
    int* converged = nullptr;
    int* status = nullptr;
    int* iters = nullptr;
    DevBuf<char> raw;

    DevScalars() {
        // Pack all device scalars in one contiguous allocation.
        constexpr size_t kBytes = 7 * sizeof(double) + 4 * sizeof(int);
        raw.alloc(kBytes);
        double* d = reinterpret_cast<double*>(raw.ptr);
        rz = d + 0;
        pAp = d + 1;
        r2 = d + 2;
        rz_new = d + 3;
        alpha = d + 4;
        beta = d + 5;
        pr_num = d + 6;
        int* iv = reinterpret_cast<int*>(d + 7);
        converged = iv + 0;
        status = iv + 1;
        iters = iv + 2;
    }
};

__device__ __forceinline__ double warp_reduce_sum_d(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ void block_atomic_add_d(double* dst, double val) {
    __shared__ double warp_sums[8];
    const int lane = threadIdx.x & 31;
    const int wid = (threadIdx.x + threadIdx.y * blockDim.x) >> 5;
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int nwarps = (blockDim.x * blockDim.y) >> 5;
    val = warp_reduce_sum_d(val);
    if (lane == 0) warp_sums[wid] = val;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < nwarps) ? warp_sums[lane] : 0.0;
        v = warp_reduce_sum_d(v);
        if (lane == 0 && v != 0.0) atomicAdd(dst, v);
    }
    (void)tid;
}

__device__ __forceinline__ void block_atomic_add_d_1d(double* dst, double val) {
    __shared__ double warp_sums[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    val = warp_reduce_sum_d(val);
    if (lane == 0) warp_sums[wid] = val;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < nwarps) ? warp_sums[lane] : 0.0;
        v = warp_reduce_sum_d(v);
        if (lane == 0 && v != 0.0) atomicAdd(dst, v);
    }
}

__device__ __forceinline__ float edge_w_nodal(float wi, float wj) {
    return 0.5f * (wi + wj);
}

__host__ __device__ __forceinline__ bool is_pinned_node(size_t z, size_t nz, size_t i, uint8_t pin_flags) {
    if (pin_flags == 0u) return (i == 0);
    if ((pin_flags & 1u) && z == 0) return true;
    if ((pin_flags & 2u) && z + 1 == nz) return true;
    return false;
}

__host__ __device__ __forceinline__ bool is_pinned_1d(size_t i, size_t n, size_t plane, uint8_t pin_flags) {
    if (pin_flags == 0u) return (i == 0);
    if ((pin_flags & 1u) && i < plane) return true;
    if ((pin_flags & 2u) && i >= n - plane) return true;
    return false;
}

#include "wsm_ridge_ext_cuda.cuh"

// ============================================================================
// Phase 1 kernels: inpaint_target (SoA), build_edges, build_rhs, reweight_edges
// ============================================================================

constexpr int BX = 32;
constexpr int BY = 8;

__global__ void inpaint_pass_kernel(
    size_t nz, size_t ny, size_t nx, size_t plane,
    const float* __restrict__ Tx, const float* __restrict__ Ty, const float* __restrict__ Tz,
    const uint8_t* __restrict__ O, const uint8_t* __restrict__ valid,
    float* __restrict__ Tx_n, float* __restrict__ Ty_n, float* __restrict__ Tz_n,
    uint8_t* __restrict__ valid_n) {
    const size_t x = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t y = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t z = size_t(blockIdx.z);
    if (x >= nx || y >= ny || z >= nz) return;
    const size_t i = z * plane + y * nx + x;
    if (O[i]) {
        Tx_n[i] = Tx[i];
        Ty_n[i] = Ty[i];
        Tz_n[i] = Tz[i];
        valid_n[i] = 1;
        return;
    }
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    int cnt = 0;
    if (x > 0 && valid[i - 1]) {
        s0 += Tx[i - 1]; s1 += Ty[i - 1]; s2 += Tz[i - 1]; ++cnt;
    }
    if (x + 1 < nx && valid[i + 1]) {
        s0 += Tx[i + 1]; s1 += Ty[i + 1]; s2 += Tz[i + 1]; ++cnt;
    }
    if (y > 0 && valid[i - nx]) {
        s0 += Tx[i - nx]; s1 += Ty[i - nx]; s2 += Tz[i - nx]; ++cnt;
    }
    if (y + 1 < ny && valid[i + nx]) {
        s0 += Tx[i + nx]; s1 += Ty[i + nx]; s2 += Tz[i + nx]; ++cnt;
    }
    if (z > 0 && valid[i - plane]) {
        s0 += Tx[i - plane]; s1 += Ty[i - plane]; s2 += Tz[i - plane]; ++cnt;
    }
    if (z + 1 < nz && valid[i + plane]) {
        s0 += Tx[i + plane]; s1 += Ty[i + plane]; s2 += Tz[i + plane]; ++cnt;
    }
    if (cnt > 0) {
        const double inv = 1.0 / double(cnt);
        Tx_n[i] = static_cast<float>(s0 * inv);
        Ty_n[i] = static_cast<float>(s1 * inv);
        Tz_n[i] = static_cast<float>(s2 * inv);
        valid_n[i] = 1;
    } else {
        Tx_n[i] = 0.0f;
        Ty_n[i] = 0.0f;
        Tz_n[i] = 0.0f;
        valid_n[i] = 0;
    }
}

__global__ void count_u8_kernel(size_t n, const uint8_t* __restrict__ a, unsigned long long* out) {
    unsigned long long s = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        s += (a[i] != 0) ? 1ULL : 0ULL;
    }
    __shared__ unsigned long long ws[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0) ws[wid] = s;
    __syncthreads();
    if (wid == 0) {
        unsigned long long v = (lane < (blockDim.x >> 5)) ? ws[lane] : 0ULL;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0 && v) atomicAdd(out, v);
    }
}

__global__ void build_rhs_from_nodal_kernel(
    size_t nz, size_t ny, size_t nx, size_t plane, double sp,
    const float* __restrict__ W,
    const float* __restrict__ Tx, const float* __restrict__ Ty, const float* __restrict__ Tz,
    double* __restrict__ rhs, uint8_t pin_flags = 0u) {
    const size_t x = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t y = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t z = size_t(blockIdx.z);
    if (x >= nx || y >= ny || z >= nz) return;
    const size_t i = z * plane + y * nx + x;
    if (is_pinned_node(z, nz, i, pin_flags)) { rhs[i] = 0.0; return; }
    const float wi = W[i];
    const double txi = double(Tx[i]);
    const double tyi = double(Ty[i]);
    const double tzi = double(Tz[i]);
    double b = 0.0;
    if (x + 1 < nx) {
        const double w = double(edge_w_nodal(wi, W[i + 1]));
        const double te = double(static_cast<float>(0.5 * (txi + double(Tx[i + 1])) * sp));
        b -= w * te;
    }
    if (x > 0) {
        const double w = double(edge_w_nodal(W[i - 1], wi));
        const double te = double(static_cast<float>(0.5 * (double(Tx[i - 1]) + txi) * sp));
        b += w * te;
    }
    if (y + 1 < ny) {
        const double w = double(edge_w_nodal(wi, W[i + nx]));
        const double te = double(static_cast<float>(0.5 * (tyi + double(Ty[i + nx])) * sp));
        b -= w * te;
    }
    if (y > 0) {
        const double w = double(edge_w_nodal(W[i - nx], wi));
        const double te = double(static_cast<float>(0.5 * (double(Ty[i - nx]) + tyi) * sp));
        b += w * te;
    }
    if (z + 1 < nz) {
        const double w = double(edge_w_nodal(wi, W[i + plane]));
        const double te = double(static_cast<float>(0.5 * (tzi + double(Tz[i + plane])) * sp));
        b -= w * te;
    }
    if (z > 0) {
        const double w = double(edge_w_nodal(W[i - plane], wi));
        const double te = double(static_cast<float>(0.5 * (double(Tz[i - plane]) + tzi) * sp));
        b += w * te;
    }
    rhs[i] = b;
}

__global__ void build_edge_targets_and_weights_kernel(
    size_t nz, size_t ny, size_t nx, size_t plane, double sp,
    const float* __restrict__ W,
    const float* __restrict__ Tx, const float* __restrict__ Ty, const float* __restrict__ Tz,
    float* __restrict__ wx, float* __restrict__ wy, float* __restrict__ wz,
    float* __restrict__ txe, float* __restrict__ tye, float* __restrict__ tze) {
    const size_t x = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t y = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t z = size_t(blockIdx.z);
    if (x >= nx || y >= ny || z >= nz) return;
    const size_t i = z * plane + y * nx + x;
    const double wi = double(W[i]);
    if (x + 1 < nx) {
        wx[i] = static_cast<float>(0.5 * (wi + double(W[i + 1])));
        txe[i] = static_cast<float>(0.5 * (double(Tx[i]) + double(Tx[i + 1])) * sp);
    } else { wx[i] = 0.0f; txe[i] = 0.0f; }
    if (y + 1 < ny) {
        wy[i] = static_cast<float>(0.5 * (wi + double(W[i + nx])));
        tye[i] = static_cast<float>(0.5 * (double(Ty[i]) + double(Ty[i + nx])) * sp);
    } else { wy[i] = 0.0f; tye[i] = 0.0f; }
    if (z + 1 < nz) {
        wz[i] = static_cast<float>(0.5 * (wi + double(W[i + plane])));
        tze[i] = static_cast<float>(0.5 * (double(Tz[i]) + double(Tz[i + plane])) * sp);
    } else { wz[i] = 0.0f; tze[i] = 0.0f; }
}

__global__ void reweight_edges_huber_kernel(
    size_t nz, size_t ny, size_t nx, size_t plane, double huber_wsm,
    const float* __restrict__ W,
    const double* __restrict__ sol,
    const float* __restrict__ txe, const float* __restrict__ tye, const float* __restrict__ tze,
    float* __restrict__ wx, float* __restrict__ wy, float* __restrict__ wz,
    unsigned long long* down_cnt, unsigned long long* tot_cnt) {
    const size_t x = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t y = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t z = size_t(blockIdx.z);
    unsigned long long ld = 0, lt = 0;
    if (x < nx && y < ny && z < nz) {
        const size_t i = z * plane + y * nx + x;
        const double si = sol[i];
        const double wi = double(W[i]);
        if (x + 1 < nx) {
            ++lt;
            const float bw = static_cast<float>(0.5 * (wi + double(W[i + 1])));
            const double res = fabs((sol[i + 1] - si) - double(txe[i]));
            if (res > huber_wsm) { ++ld; wx[i] = static_cast<float>(double(bw) * (huber_wsm / res)); }
            else wx[i] = bw;
        }
        if (y + 1 < ny) {
            ++lt;
            const float bw = static_cast<float>(0.5 * (wi + double(W[i + nx])));
            const double res = fabs((sol[i + nx] - si) - double(tye[i]));
            if (res > huber_wsm) { ++ld; wy[i] = static_cast<float>(double(bw) * (huber_wsm / res)); }
            else wy[i] = bw;
        }
        if (z + 1 < nz) {
            ++lt;
            const float bw = static_cast<float>(0.5 * (wi + double(W[i + plane])));
            const double res = fabs((sol[i + plane] - si) - double(tze[i]));
            if (res > huber_wsm) { ++ld; wz[i] = static_cast<float>(double(bw) * (huber_wsm / res)); }
            else wz[i] = bw;
        }
    }
    if (ld) atomicAdd(down_cnt, ld);
    if (lt) atomicAdd(tot_cnt, lt);
}

__global__ void build_rhs_from_edges_kernel(
    size_t nz, size_t ny, size_t nx, size_t plane,
    const float* __restrict__ wx, const float* __restrict__ wy, const float* __restrict__ wz,
    const float* __restrict__ txe, const float* __restrict__ tye, const float* __restrict__ tze,
    double* __restrict__ rhs, uint8_t pin_flags = 0u) {
    const size_t x = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t y = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t z = size_t(blockIdx.z);
    if (x >= nx || y >= ny || z >= nz) return;
    const size_t i = z * plane + y * nx + x;
    if (is_pinned_node(z, nz, i, pin_flags)) { rhs[i] = 0.0; return; }
    double b = 0.0;
    if (x + 1 < nx) b -= double(wx[i]) * double(txe[i]);
    if (x > 0)      b += double(wx[i - 1]) * double(txe[i - 1]);
    if (y + 1 < ny) b -= double(wy[i]) * double(tye[i]);
    if (y > 0)      b += double(wy[i - nx]) * double(tye[i - nx]);
    if (z + 1 < nz) b -= double(wz[i]) * double(tze[i]);
    if (z > 0)      b += double(wz[i - plane]) * double(tze[i - plane]);
    rhs[i] = b;
}

// ============================================================================
// PairSoA kernels (SPZPAIR1 trilinear constraints)
// ============================================================================

__global__ void pair_reweight_huber_kernel(
    size_t np, double huber_pairs,
    const uint64_t* __restrict__ idx, const float* __restrict__ c,
    const float* __restrict__ base_w, const double* __restrict__ sol,
    float* __restrict__ w, unsigned long long* down_cnt) {
    const size_t pi = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pi >= np) return;
    double dot = 0.0;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        dot += double(c[size_t(k) * np + pi]) * sol[idx[size_t(k) * np + pi]];
    }
    const double ad = fabs(dot);
    if (ad > huber_pairs) {
        atomicAdd(down_cnt, 1ULL);
        w[pi] = static_cast<float>(double(base_w[pi]) * (huber_pairs / ad));
    } else {
        w[pi] = base_w[pi];
    }
}

template <typename Real>
__global__ void pair_build_diag_kernel(
    size_t np, size_t nodes, size_t plane, uint8_t pin_flags,
    const uint64_t* __restrict__ idx, const float* __restrict__ c,
    const float* __restrict__ w, Real* __restrict__ pair_diag) {
    const size_t pi = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pi >= np) return;
    const Real wp = static_cast<Real>(w[pi]);
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const uint64_t col = idx[size_t(k) * np + pi];
        if (is_pinned_1d(col, nodes, plane, pin_flags)) continue;
        const Real ak = static_cast<Real>(fabsf(c[size_t(k) * np + pi]));
        if (ak > Real(0)) atomicAdd(&pair_diag[col], Real(2) * wp * ak);
    }
}

template <typename Real>
__global__ void pair_matvec_add_kernel(
    size_t np, size_t nodes, size_t plane, uint8_t pin_flags,
    const uint64_t* __restrict__ idx, const float* __restrict__ c,
    const float* __restrict__ w, const Real* __restrict__ x, Real* __restrict__ y) {
    const size_t pi = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pi >= np) return;
    Real dot = Real(0);
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const uint64_t col = idx[size_t(k) * np + pi];
        const Real ck = static_cast<Real>(c[size_t(k) * np + pi]);
        dot += ck * x[col];
    }
    const Real val = static_cast<Real>(w[pi]) * dot;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const uint64_t col = idx[size_t(k) * np + pi];
        if (is_pinned_1d(col, nodes, plane, pin_flags)) continue;
        const Real d = val * static_cast<Real>(c[size_t(k) * np + pi]);
        if (d != Real(0)) atomicAdd(&y[col], d);
    }
}

template <typename Real, int ColorFilter>  // -1 = all, 0 = Red only, 1 = Black only
__global__ void pair_compute_dots_kernel(
    size_t np, size_t nx, size_t ny, size_t plane,
    const uint64_t* __restrict__ idx, const float* __restrict__ c,
    const float* __restrict__ w, const Real* __restrict__ x,
    Real* __restrict__ dots) {
    const size_t pi = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pi >= np) return;
    Real dot = Real(0);
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const uint64_t col = idx[size_t(k) * np + pi];
        if constexpr (ColorFilter >= 0) {
            const size_t z = col / plane;
            const size_t rem = col - z * plane;
            const size_t y = rem / nx;
            const size_t cx = rem - y * nx;
            if (((cx + y + z) & 1u) != static_cast<unsigned>(ColorFilter)) continue;
        }
        dot += static_cast<Real>(c[size_t(k) * np + pi]) * x[col];
    }
    dots[pi] = static_cast<Real>(w[pi]) * dot;
}

template <typename Real, bool ExplicitEdges, int Color>
__global__ void pair_rbgs_scatter_kernel(
    size_t np, size_t nz, size_t ny, size_t nx, size_t plane, uint8_t pin_flags,
    const uint64_t* __restrict__ idx, const float* __restrict__ c,
    const Real* __restrict__ dots,
    const float* __restrict__ W,
    const float* __restrict__ wx, const float* __restrict__ wy, const float* __restrict__ wz,
    const Real* __restrict__ pair_diag,
    Real* __restrict__ x) {
    const size_t pi = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pi >= np) return;
    const Real val = dots[pi];
    if (val == Real(0)) return;
    const size_t nodes = nz * plane;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const uint64_t col = idx[size_t(k) * np + pi];
        if (is_pinned_1d(col, nodes, plane, pin_flags)) continue;
        const size_t z = col / plane;
        const size_t rem = col - z * plane;
        const size_t y = rem / nx;
        const size_t cx = rem - y * nx;
        if (((cx + y + z) & 1u) != static_cast<unsigned>(Color)) continue;
        const Real ck = static_cast<Real>(c[size_t(k) * np + pi]);
        if (ck == Real(0)) continue;
        Real d = pair_diag[col];
        if constexpr (ExplicitEdges) {
            if (cx + 1 < nx) d += static_cast<Real>(wx[col]);
            if (cx > 0)      d += static_cast<Real>(wx[col - 1]);
            if (y + 1 < ny)  d += static_cast<Real>(wy[col]);
            if (y > 0)       d += static_cast<Real>(wy[col - nx]);
            if (z + 1 < nz)  d += static_cast<Real>(wz[col]);
            if (z > 0)       d += static_cast<Real>(wz[col - plane]);
        } else {
            const float wi = W[col];
            if (cx + 1 < nx) d += static_cast<Real>(edge_w_nodal(wi, W[col + 1]));
            if (cx > 0)      d += static_cast<Real>(edge_w_nodal(W[col - 1], wi));
            if (y + 1 < ny)  d += static_cast<Real>(edge_w_nodal(wi, W[col + nx]));
            if (y > 0)       d += static_cast<Real>(edge_w_nodal(W[col - nx], wi));
            if (z + 1 < nz)  d += static_cast<Real>(edge_w_nodal(wi, W[col + plane]));
            if (z > 0)       d += static_cast<Real>(edge_w_nodal(W[col - plane], wi));
        }
        if (d > Real(0)) {
            atomicAdd(&x[col], -(val * ck) / d);
        }
    }
}

template <typename Real>
__global__ void pair_residual_restrict_kernel(
    size_t np, size_t fnz, size_t fny, size_t fnx, size_t fpl,
    size_t cnz, size_t cny, size_t cnx, size_t cpl,
    double sz, double sy, double sx, uint8_t pin_flags,
    const uint64_t* __restrict__ idx, const float* __restrict__ c,
    const float* __restrict__ w, const Real* __restrict__ x,
    Real* __restrict__ cr) {
    const size_t pi = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pi >= np) return;
    Real dot = Real(0);
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        dot += static_cast<Real>(c[size_t(k) * np + pi]) * x[idx[size_t(k) * np + pi]];
    }
    const Real val = -static_cast<Real>(w[pi]) * dot;
    if (val == Real(0)) return;
    const size_t fnodes = fnz * fpl;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const uint64_t fi = idx[size_t(k) * np + pi];
        if (is_pinned_1d(fi, fnodes, fpl, pin_flags)) continue;
        const Real rf = val * static_cast<Real>(c[size_t(k) * np + pi]);
        if (rf == Real(0)) continue;
        const size_t fz = fi / fpl;
        const size_t rem = fi - fz * fpl;
        const size_t fy = rem / fnx;
        const size_t fx = rem - fy * fnx;

        const double gz = double(fz) * sz;
        const size_t z0 = (cnz > 1) ? min(cnz - 2, static_cast<size_t>(gz)) : 0;
        const size_t z1 = min(cnz - 1, z0 + 1);
        const Real tz = static_cast<Real>((z0 == z1) ? 0.0 : (gz - double(z0)));

        const double gy = double(fy) * sy;
        const size_t y0 = (cny > 1) ? min(cny - 2, static_cast<size_t>(gy)) : 0;
        const size_t y1 = min(cny - 1, y0 + 1);
        const Real ty = static_cast<Real>((y0 == y1) ? 0.0 : (gy - double(y0)));

        const double gx = double(fx) * sx;
        const size_t x0 = (cnx > 1) ? min(cnx - 2, static_cast<size_t>(gx)) : 0;
        const size_t x1 = min(cnx - 1, x0 + 1);
        const Real tx = static_cast<Real>((x0 == x1) ? 0.0 : (gx - double(x0)));

        const Real wz0 = Real(1) - tz, wz1 = tz;
        const Real wy0 = Real(1) - ty, wy1 = ty;
        const Real wx0 = Real(1) - tx, wx1 = tx;

        auto add_pt = [&](size_t cz, size_t cy, size_t cx, Real wt) {
            const size_t ci = cz * cpl + cy * cnx + cx;
            if (!is_pinned_node(cz, cnz, ci, pin_flags)) atomicAdd(&cr[ci], rf * wt);
        };
        add_pt(z0, y0, x0, wz0 * wy0 * wx0);
        if (x1 != x0) add_pt(z0, y0, x1, wz0 * wy0 * wx1);
        if (y1 != y0) {
            add_pt(z0, y1, x0, wz0 * wy1 * wx0);
            if (x1 != x0) add_pt(z0, y1, x1, wz0 * wy1 * wx1);
        }
        if (z1 != z0) {
            add_pt(z1, y0, x0, wz1 * wy0 * wx0);
            if (x1 != x0) add_pt(z1, y0, x1, wz1 * wy0 * wx1);
            if (y1 != y0) {
                add_pt(z1, y1, x0, wz1 * wy1 * wx0);
                if (x1 != x0) add_pt(z1, y1, x1, wz1 * wy1 * wx1);
            }
        }
    }
}

// ============================================================================
// 2.5D Z-streaming shared-memory stencil kernels
// ============================================================================

template <typename Real, bool ExplicitEdges, bool AccumDot>
__global__ __launch_bounds__(256) void matvec_dot_kernel(
    size_t nz, size_t ny, size_t nx, size_t plane, size_t z_chunk,
    const float* __restrict__ W,
    const float* __restrict__ wx, const float* __restrict__ wy, const float* __restrict__ wz,
    const Real* __restrict__ x,
    Real* __restrict__ y,
    double* __restrict__ dot_out, uint8_t pin_flags = 0u) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const size_t gx = size_t(blockIdx.x) * BX + tx;
    const size_t gy = size_t(blockIdx.y) * BY + ty;
    const bool valid_xy = (gx < nx && gy < ny);
    const size_t z_start = size_t(blockIdx.z) * z_chunk;
    const size_t z_end = min(nz, z_start + z_chunk);

    __shared__ Real s_x[BY + 2][BX + 2];
    __shared__ float s_w[ExplicitEdges ? 1 : (BY + 2)][ExplicitEdges ? 1 : (BX + 2)];
    __shared__ float s_wx[ExplicitEdges ? BY : 1][ExplicitEdges ? (BX + 1) : 1];
    __shared__ float s_wy[ExplicitEdges ? (BY + 1) : 1][ExplicitEdges ? BX : 1];

    const size_t xy_off = gy * nx + gx;
    Real x_prev = Real(0), x_curr = Real(0), x_next = Real(0);
    float w_prev = 0.0f, w_curr = 0.0f, w_next = 0.0f;
    float wz_prev = 0.0f;

    size_t i = z_start * plane + xy_off;
    if (valid_xy && z_start > 0) {
        const size_t idx_p = i - plane;
        x_prev = x[idx_p];
        if constexpr (ExplicitEdges) wz_prev = wz[idx_p];
        else w_prev = W[idx_p];
    }
    if (valid_xy && z_start < nz) {
        x_curr = x[i];
        if constexpr (!ExplicitEdges) w_curr = W[i];
    }

    double local_dot = 0.0;
    for (size_t z = z_start; z < z_end; ++z, i += plane) {
        float wz_curr = 0.0f;
        if (valid_xy) {
            if (z + 1 < nz) {
                const size_t idx_n = i + plane;
                x_next = x[idx_n];
                if constexpr (ExplicitEdges) wz_curr = wz[i];
                else w_next = W[idx_n];
            } else {
                x_next = Real(0);
                if constexpr (!ExplicitEdges) w_next = 0.0f;
            }
            s_x[ty + 1][tx + 1] = x_curr;
            if constexpr (ExplicitEdges) {
                s_wx[ty][tx + 1] = (gx + 1 < nx) ? wx[i] : 0.0f;
                s_wy[ty + 1][tx] = (gy + 1 < ny) ? wy[i] : 0.0f;
            } else {
                s_w[ty + 1][tx + 1] = w_curr;
            }
            if (tx == 0) {
                if (gx > 0) {
                    s_x[ty + 1][0] = x[i - 1];
                    if constexpr (ExplicitEdges) s_wx[ty][0] = wx[i - 1];
                    else s_w[ty + 1][0] = W[i - 1];
                } else {
                    s_x[ty + 1][0] = Real(0);
                    if constexpr (ExplicitEdges) s_wx[ty][0] = 0.0f;
                    else s_w[ty + 1][0] = 0.0f;
                }
            }
            if (tx == BX - 1) {
                if (gx + 1 < nx) {
                    s_x[ty + 1][BX + 1] = x[i + 1];
                    if constexpr (!ExplicitEdges) s_w[ty + 1][BX + 1] = W[i + 1];
                } else {
                    s_x[ty + 1][BX + 1] = Real(0);
                    if constexpr (!ExplicitEdges) s_w[ty + 1][BX + 1] = 0.0f;
                }
            }
            if (ty == 0) {
                if (gy > 0) {
                    s_x[0][tx + 1] = x[i - nx];
                    if constexpr (ExplicitEdges) s_wy[0][tx] = wy[i - nx];
                    else s_w[0][tx + 1] = W[i - nx];
                } else {
                    s_x[0][tx + 1] = Real(0);
                    if constexpr (ExplicitEdges) s_wy[0][tx] = 0.0f;
                    else s_w[0][tx + 1] = 0.0f;
                }
            }
            if (ty == BY - 1) {
                if (gy + 1 < ny) {
                    s_x[BY + 1][tx + 1] = x[i + nx];
                    if constexpr (!ExplicitEdges) s_w[BY + 1][tx + 1] = W[i + nx];
                } else {
                    s_x[BY + 1][tx + 1] = Real(0);
                    if constexpr (!ExplicitEdges) s_w[BY + 1][tx + 1] = 0.0f;
                }
            }
        }
        __syncthreads();

        if (valid_xy) {
            Real acc = Real(0);
            if (!is_pinned_node(z, nz, i, pin_flags)) {
                if constexpr (ExplicitEdges) {
                    if (gx + 1 < nx) acc += static_cast<Real>(s_wx[ty][tx + 1]) * (x_curr - s_x[ty + 1][tx + 2]);
                    if (gx > 0)      acc += static_cast<Real>(s_wx[ty][tx])     * (x_curr - s_x[ty + 1][tx]);
                    if (gy + 1 < ny) acc += static_cast<Real>(s_wy[ty + 1][tx]) * (x_curr - s_x[ty + 2][tx + 1]);
                    if (gy > 0)      acc += static_cast<Real>(s_wy[ty][tx])     * (x_curr - s_x[ty][tx + 1]);
                    if (z + 1 < nz)  acc += static_cast<Real>(wz_curr)          * (x_curr - x_next);
                    if (z > 0)       acc += static_cast<Real>(wz_prev)          * (x_curr - x_prev);
                } else {
                    if (gx + 1 < nx) acc += static_cast<Real>(edge_w_nodal(w_curr, s_w[ty + 1][tx + 2])) * (x_curr - s_x[ty + 1][tx + 2]);
                    if (gx > 0)      acc += static_cast<Real>(edge_w_nodal(s_w[ty + 1][tx], w_curr))     * (x_curr - s_x[ty + 1][tx]);
                    if (gy + 1 < ny) acc += static_cast<Real>(edge_w_nodal(w_curr, s_w[ty + 2][tx + 1])) * (x_curr - s_x[ty + 2][tx + 1]);
                    if (gy > 0)      acc += static_cast<Real>(edge_w_nodal(s_w[ty][tx + 1], w_curr))     * (x_curr - s_x[ty][tx + 1]);
                    if (z + 1 < nz)  acc += static_cast<Real>(edge_w_nodal(w_curr, w_next))              * (x_curr - x_next);
                    if (z > 0)       acc += static_cast<Real>(edge_w_nodal(w_prev, w_curr))              * (x_curr - x_prev);
                }
            }
            y[i] = acc;
            if constexpr (AccumDot) local_dot += double(x_curr) * double(acc);
            x_prev = x_curr;
            x_curr = x_next;
            if constexpr (ExplicitEdges) wz_prev = wz_curr;
            else { w_prev = w_curr; w_curr = w_next; }
        }
        __syncthreads();
    }
    if constexpr (AccumDot) {
        block_atomic_add_d(dot_out, local_dot);
    }
}

// Compute outer FP64 residual r64 = rhs - A * sol using float-valued edge weights
// (matching CPU Level::wx/wy/wz) and accumulate ||r64||^2.
template <bool ExplicitEdges>
__global__ __launch_bounds__(256) void outer_residual_f64_kernel(
    size_t nz, size_t ny, size_t nx, size_t plane, size_t z_chunk,
    const float* __restrict__ W,
    const float* __restrict__ wx, const float* __restrict__ wy, const float* __restrict__ wz,
    const double* __restrict__ rhs,
    const double* __restrict__ sol,
    double* __restrict__ r64,
    double* __restrict__ r2_out, uint8_t pin_flags = 0u) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const size_t gx = size_t(blockIdx.x) * BX + tx;
    const size_t gy = size_t(blockIdx.y) * BY + ty;
    const bool valid_xy = (gx < nx && gy < ny);
    const size_t z_start = size_t(blockIdx.z) * z_chunk;
    const size_t z_end = min(nz, z_start + z_chunk);

    __shared__ double s_x[BY + 2][BX + 2];
    __shared__ float s_w[ExplicitEdges ? 1 : (BY + 2)][ExplicitEdges ? 1 : (BX + 2)];
    __shared__ float s_wx[ExplicitEdges ? BY : 1][ExplicitEdges ? (BX + 1) : 1];
    __shared__ float s_wy[ExplicitEdges ? (BY + 1) : 1][ExplicitEdges ? BX : 1];

    const size_t xy_off = gy * nx + gx;
    double x_prev = 0.0, x_curr = 0.0, x_next = 0.0;
    float w_prev = 0.0f, w_curr = 0.0f, w_next = 0.0f, wz_prev = 0.0f;

    size_t i = z_start * plane + xy_off;
    if (valid_xy && z_start > 0) {
        const size_t idx_p = i - plane;
        x_prev = sol[idx_p];
        if constexpr (ExplicitEdges) wz_prev = wz[idx_p];
        else w_prev = W[idx_p];
    }
    if (valid_xy && z_start < nz) {
        x_curr = sol[i];
        if constexpr (!ExplicitEdges) w_curr = W[i];
    }

    double local_r2 = 0.0;
    for (size_t z = z_start; z < z_end; ++z, i += plane) {
        float wz_curr = 0.0f;
        if (valid_xy) {
            if (z + 1 < nz) {
                const size_t idx_n = i + plane;
                x_next = sol[idx_n];
                if constexpr (ExplicitEdges) wz_curr = wz[i];
                else w_next = W[idx_n];
            } else {
                x_next = 0.0;
                if constexpr (!ExplicitEdges) w_next = 0.0f;
            }
            s_x[ty + 1][tx + 1] = x_curr;
            if constexpr (ExplicitEdges) {
                s_wx[ty][tx + 1] = (gx + 1 < nx) ? wx[i] : 0.0f;
                s_wy[ty + 1][tx] = (gy + 1 < ny) ? wy[i] : 0.0f;
            } else {
                s_w[ty + 1][tx + 1] = w_curr;
            }
            if (tx == 0) {
                if (gx > 0) {
                    s_x[ty + 1][0] = sol[i - 1];
                    if constexpr (ExplicitEdges) s_wx[ty][0] = wx[i - 1];
                    else s_w[ty + 1][0] = W[i - 1];
                } else {
                    s_x[ty + 1][0] = 0.0;
                    if constexpr (ExplicitEdges) s_wx[ty][0] = 0.0f;
                    else s_w[ty + 1][0] = 0.0f;
                }
            }
            if (tx == BX - 1) {
                if (gx + 1 < nx) {
                    s_x[ty + 1][BX + 1] = sol[i + 1];
                    if constexpr (!ExplicitEdges) s_w[ty + 1][BX + 1] = W[i + 1];
                } else {
                    s_x[ty + 1][BX + 1] = 0.0;
                    if constexpr (!ExplicitEdges) s_w[ty + 1][BX + 1] = 0.0f;
                }
            }
            if (ty == 0) {
                if (gy > 0) {
                    s_x[0][tx + 1] = sol[i - nx];
                    if constexpr (ExplicitEdges) s_wy[0][tx] = wy[i - nx];
                    else s_w[0][tx + 1] = W[i - nx];
                } else {
                    s_x[0][tx + 1] = 0.0;
                    if constexpr (ExplicitEdges) s_wy[0][tx] = 0.0f;
                    else s_w[0][tx + 1] = 0.0f;
                }
            }
            if (ty == BY - 1) {
                if (gy + 1 < ny) {
                    s_x[BY + 1][tx + 1] = sol[i + nx];
                    if constexpr (!ExplicitEdges) s_w[BY + 1][tx + 1] = W[i + nx];
                } else {
                    s_x[BY + 1][tx + 1] = 0.0;
                    if constexpr (!ExplicitEdges) s_w[BY + 1][tx + 1] = 0.0f;
                }
            }
        }
        __syncthreads();

        if (valid_xy) {
            double rv = 0.0;
            if (!is_pinned_node(z, nz, i, pin_flags)) {
                double acc = 0.0;
                if constexpr (ExplicitEdges) {
                    if (gx + 1 < nx) acc += double(s_wx[ty][tx + 1]) * (x_curr - s_x[ty + 1][tx + 2]);
                    if (gx > 0)      acc += double(s_wx[ty][tx])     * (x_curr - s_x[ty + 1][tx]);
                    if (gy + 1 < ny) acc += double(s_wy[ty + 1][tx]) * (x_curr - s_x[ty + 2][tx + 1]);
                    if (gy > 0)      acc += double(s_wy[ty][tx])     * (x_curr - s_x[ty][tx + 1]);
                    if (z + 1 < nz)  acc += double(wz_curr)          * (x_curr - x_next);
                    if (z > 0)       acc += double(wz_prev)          * (x_curr - x_prev);
                } else {
                    if (gx + 1 < nx) acc += double(edge_w_nodal(w_curr, s_w[ty + 1][tx + 2])) * (x_curr - s_x[ty + 1][tx + 2]);
                    if (gx > 0)      acc += double(edge_w_nodal(s_w[ty + 1][tx], w_curr))     * (x_curr - s_x[ty + 1][tx]);
                    if (gy + 1 < ny) acc += double(edge_w_nodal(w_curr, s_w[ty + 2][tx + 1])) * (x_curr - s_x[ty + 2][tx + 1]);
                    if (gy > 0)      acc += double(edge_w_nodal(s_w[ty][tx + 1], w_curr))     * (x_curr - s_x[ty][tx + 1]);
                    if (z + 1 < nz)  acc += double(edge_w_nodal(w_curr, w_next))              * (x_curr - x_next);
                    if (z > 0)       acc += double(edge_w_nodal(w_prev, w_curr))              * (x_curr - x_prev);
                }
                rv = rhs[i] - acc;
            }
            r64[i] = rv;
            local_r2 += rv * rv;
            x_prev = x_curr;
            x_curr = x_next;
            if constexpr (ExplicitEdges) wz_prev = wz_curr;
            else { w_prev = w_curr; w_curr = w_next; }
        }
        __syncthreads();
    }
    if (r2_out) block_atomic_add_d(r2_out, local_r2);
}

// RBGS sweep kernel for Color in {0, 1}.
// When ZeroInit == true, skips reading x altogether (x = b / D).
// When AccumRZ == true, accumulates double(b[i]) * double(x_new) into rz_out.
template <typename Real, bool ExplicitEdges, int Color, bool ZeroInit, bool HasPairs, bool AccumRZ, bool SkipSelfX = false>
__global__ __launch_bounds__(256) void rbgs_sweep_kernel(
    size_t nz, size_t ny, size_t nx, size_t plane, size_t z_chunk,
    const float* __restrict__ W,
    const float* __restrict__ wx, const float* __restrict__ wy, const float* __restrict__ wz,
    const Real* __restrict__ pair_diag,
    const Real* __restrict__ b,
    Real* __restrict__ x,
    double* __restrict__ rz_out, uint8_t pin_flags = 0u) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const size_t gx = size_t(blockIdx.x) * BX + tx;
    const size_t gy = size_t(blockIdx.y) * BY + ty;
    const bool valid_xy = (gx < nx && gy < ny);
    const size_t z_start = size_t(blockIdx.z) * z_chunk;
    const size_t z_end = min(nz, z_start + z_chunk);

    __shared__ Real s_x[ZeroInit ? 1 : (BY + 2)][ZeroInit ? 1 : (BX + 2)];
    __shared__ float s_w[ExplicitEdges ? 1 : (BY + 2)][ExplicitEdges ? 1 : (BX + 2)];
    __shared__ float s_wx[ExplicitEdges ? BY : 1][ExplicitEdges ? (BX + 1) : 1];
    __shared__ float s_wy[ExplicitEdges ? (BY + 1) : 1][ExplicitEdges ? BX : 1];

    const size_t xy_off = gy * nx + gx;
    Real x_prev = Real(0), x_curr = Real(0), x_next = Real(0);
    float w_prev = 0.0f, w_curr = 0.0f, w_next = 0.0f, wz_prev = 0.0f;

    size_t i = z_start * plane + xy_off;
    if (valid_xy && z_start > 0) {
        const size_t idx_p = i - plane;
        if constexpr (!ZeroInit) x_prev = x[idx_p];
        if constexpr (ExplicitEdges) wz_prev = wz[idx_p];
        else w_prev = W[idx_p];
    }
    if (valid_xy && z_start < nz) {
        if constexpr (!ZeroInit) x_curr = x[i];
        if constexpr (!ExplicitEdges) w_curr = W[i];
    }

    double local_rz = 0.0;
    for (size_t z = z_start; z < z_end; ++z, i += plane) {
        float wz_curr = 0.0f;
        if (valid_xy) {
            if (z + 1 < nz) {
                const size_t idx_n = i + plane;
                if constexpr (!ZeroInit) x_next = x[idx_n];
                if constexpr (ExplicitEdges) wz_curr = wz[i];
                else w_next = W[idx_n];
            } else {
                if constexpr (!ZeroInit) x_next = Real(0);
                if constexpr (!ExplicitEdges) w_next = 0.0f;
            }
            if constexpr (!ZeroInit) s_x[ty + 1][tx + 1] = x_curr;
            if constexpr (ExplicitEdges) {
                s_wx[ty][tx + 1] = (gx + 1 < nx) ? wx[i] : 0.0f;
                s_wy[ty + 1][tx] = (gy + 1 < ny) ? wy[i] : 0.0f;
            } else {
                s_w[ty + 1][tx + 1] = w_curr;
            }
            if (tx == 0) {
                if (gx > 0) {
                    if constexpr (!ZeroInit) s_x[ty + 1][0] = x[i - 1];
                    if constexpr (ExplicitEdges) s_wx[ty][0] = wx[i - 1];
                    else s_w[ty + 1][0] = W[i - 1];
                } else {
                    if constexpr (!ZeroInit) s_x[ty + 1][0] = Real(0);
                    if constexpr (ExplicitEdges) s_wx[ty][0] = 0.0f;
                    else s_w[ty + 1][0] = 0.0f;
                }
            }
            if (tx == BX - 1) {
                if (gx + 1 < nx) {
                    if constexpr (!ZeroInit) s_x[ty + 1][BX + 1] = x[i + 1];
                    if constexpr (!ExplicitEdges) s_w[ty + 1][BX + 1] = W[i + 1];
                } else {
                    if constexpr (!ZeroInit) s_x[ty + 1][BX + 1] = Real(0);
                    if constexpr (!ExplicitEdges) s_w[ty + 1][BX + 1] = 0.0f;
                }
            }
            if (ty == 0) {
                if (gy > 0) {
                    if constexpr (!ZeroInit) s_x[0][tx + 1] = x[i - nx];
                    if constexpr (ExplicitEdges) s_wy[0][tx] = wy[i - nx];
                    else s_w[0][tx + 1] = W[i - nx];
                } else {
                    if constexpr (!ZeroInit) s_x[0][tx + 1] = Real(0);
                    if constexpr (ExplicitEdges) s_wy[0][tx] = 0.0f;
                    else s_w[0][tx + 1] = 0.0f;
                }
            }
            if (ty == BY - 1) {
                if (gy + 1 < ny) {
                    if constexpr (!ZeroInit) s_x[BY + 1][tx + 1] = x[i + nx];
                    if constexpr (!ExplicitEdges) s_w[BY + 1][tx + 1] = W[i + nx];
                } else {
                    if constexpr (!ZeroInit) s_x[BY + 1][tx + 1] = Real(0);
                    if constexpr (!ExplicitEdges) s_w[BY + 1][tx + 1] = 0.0f;
                }
            }
        }
        __syncthreads();

        if (valid_xy) {
            const bool is_color = (((gx + gy + z) & 1u) == static_cast<unsigned>(Color));
            Real x_new = Real(0);
            if (is_color && !is_pinned_node(z, nz, i, pin_flags)) {
                const Real bi = b[i];
                Real d = Real(0);
                Real s = bi;
                if constexpr (ExplicitEdges) {
                    if (gx + 1 < nx) { const Real w = static_cast<Real>(s_wx[ty][tx + 1]); d += w; if constexpr (!ZeroInit) s += w * s_x[ty + 1][tx + 2]; }
                    if (gx > 0)      { const Real w = static_cast<Real>(s_wx[ty][tx]);     d += w; if constexpr (!ZeroInit) s += w * s_x[ty + 1][tx]; }
                    if (gy + 1 < ny) { const Real w = static_cast<Real>(s_wy[ty + 1][tx]); d += w; if constexpr (!ZeroInit) s += w * s_x[ty + 2][tx + 1]; }
                    if (gy > 0)      { const Real w = static_cast<Real>(s_wy[ty][tx]);     d += w; if constexpr (!ZeroInit) s += w * s_x[ty][tx + 1]; }
                    if (z + 1 < nz)  { const Real w = static_cast<Real>(wz_curr);          d += w; if constexpr (!ZeroInit) s += w * x_next; }
                    if (z > 0)       { const Real w = static_cast<Real>(wz_prev);          d += w; if constexpr (!ZeroInit) s += w * x_prev; }
                } else {
                    if (gx + 1 < nx) { const Real w = static_cast<Real>(edge_w_nodal(w_curr, s_w[ty + 1][tx + 2])); d += w; if constexpr (!ZeroInit) s += w * s_x[ty + 1][tx + 2]; }
                    if (gx > 0)      { const Real w = static_cast<Real>(edge_w_nodal(s_w[ty + 1][tx], w_curr));     d += w; if constexpr (!ZeroInit) s += w * s_x[ty + 1][tx]; }
                    if (gy + 1 < ny) { const Real w = static_cast<Real>(edge_w_nodal(w_curr, s_w[ty + 2][tx + 1])); d += w; if constexpr (!ZeroInit) s += w * s_x[ty + 2][tx + 1]; }
                    if (gy > 0)      { const Real w = static_cast<Real>(edge_w_nodal(s_w[ty][tx + 1], w_curr));     d += w; if constexpr (!ZeroInit) s += w * s_x[ty][tx + 1]; }
                    if (z + 1 < nz)  { const Real w = static_cast<Real>(edge_w_nodal(w_curr, w_next));              d += w; if constexpr (!ZeroInit) s += w * x_next; }
                    if (z > 0)       { const Real w = static_cast<Real>(edge_w_nodal(w_prev, w_curr));              d += w; if constexpr (!ZeroInit) s += w * x_prev; }
                }
                if constexpr (HasPairs) {
                    const Real dp = pair_diag[i];
                    d += dp;
                    if constexpr (!ZeroInit && !SkipSelfX) s += dp * x_curr;
                }
                if (d > Real(0)) x_new = s / d;
                if constexpr (AccumRZ) local_rz += double(bi) * double(x_new);
            }
            if constexpr (ZeroInit) {
                // Full coalesced warp write avoids L2 read-for-ownership; pre-Black overwrites Black nodes.
                x[i] = is_color ? x_new : Real(0);
            } else if (is_color) {
                x[i] = x_new;
            }
            if constexpr (!ZeroInit) { x_prev = x_curr; x_curr = x_next; }
            if constexpr (ExplicitEdges) wz_prev = wz_curr;
            else { w_prev = w_curr; w_curr = w_next; }
        }
        __syncthreads();
    }
    if constexpr (AccumRZ) {
        block_atomic_add_d(rz_out, local_rz);
    }
}

// Damped Jacobi diagonal builder (used only when --smoother jacobi).
template <typename Real, bool ExplicitEdges, bool HasPairs>
__global__ void build_inv_diag_kernel(
    size_t nz, size_t ny, size_t nx, size_t plane, Real omega,
    const float* __restrict__ W,
    const float* __restrict__ wx, const float* __restrict__ wy, const float* __restrict__ wz,
    const Real* __restrict__ pair_diag,
    Real* __restrict__ inv_diag, uint8_t pin_flags = 0u) {
    const size_t x = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t y = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t z = size_t(blockIdx.z);
    if (x >= nx || y >= ny || z >= nz) return;
    const size_t i = z * plane + y * nx + x;
    if (is_pinned_node(z, nz, i, pin_flags)) { inv_diag[i] = Real(0); return; }
    Real d = Real(0);
    if constexpr (ExplicitEdges) {
        if (x + 1 < nx) d += static_cast<Real>(wx[i]);
        if (x > 0)      d += static_cast<Real>(wx[i - 1]);
        if (y + 1 < ny) d += static_cast<Real>(wy[i]);
        if (y > 0)      d += static_cast<Real>(wy[i - nx]);
        if (z + 1 < nz) d += static_cast<Real>(wz[i]);
        if (z > 0)      d += static_cast<Real>(wz[i - plane]);
    } else {
        const float wi = W[i];
        if (x + 1 < nx) d += static_cast<Real>(edge_w_nodal(wi, W[i + 1]));
        if (x > 0)      d += static_cast<Real>(edge_w_nodal(W[i - 1], wi));
        if (y + 1 < ny) d += static_cast<Real>(edge_w_nodal(wi, W[i + nx]));
        if (y > 0)      d += static_cast<Real>(edge_w_nodal(W[i - nx], wi));
        if (z + 1 < nz) d += static_cast<Real>(edge_w_nodal(wi, W[i + plane]));
        if (z > 0)      d += static_cast<Real>(edge_w_nodal(W[i - plane], wi));
    }
    if constexpr (HasPairs) d += pair_diag[i];
    inv_diag[i] = (d > Real(0)) ? (omega / d) : Real(0);
}

// Fused residual + atomic-free separable trilinear restriction into coarse C.r.
// Since build_coarse_levels halves X/Y via max(2, (n+1)/2), nx_c <= 20 and ny_c <= 8
// hold at every level (ny_c * nx_c <= 160 <= 256).
// When RBGSSinglePre == true (np == 0 && rbgs && sweeps == 1), r_B == 0 identically
// and r_R = +sum_{j in N(R)} w_{Rj} x_B[j] (never reads b or x_R!).
template <typename Real, bool ExplicitEdges, bool RBGSSinglePre>
__global__ __launch_bounds__(256) void residual_restrict_kernel(
    size_t fnz, size_t fny, size_t fnx, size_t fpl, size_t z_chunk,
    size_t cnz, size_t cny, size_t cnx, size_t cpl,
    Real sz, Real sy, Real sx,
    const float* __restrict__ W,
    const float* __restrict__ wx, const float* __restrict__ wy, const float* __restrict__ wz,
    const Real* __restrict__ b,
    const Real* __restrict__ x,
    Real* __restrict__ cr, uint8_t pin_flags = 0u) {
    constexpr int MAX_CX = 20;
    constexpr int MAX_CY = 8;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BX + tx;
    const int x0_blk = static_cast<int>(blockIdx.x) * BX;
    const int y0_blk = static_cast<int>(blockIdx.y) * BY;
    const int gx_i = x0_blk + tx;
    const int gy_i = y0_blk + ty;
    const int fnx_i = static_cast<int>(fnx);
    const int fny_i = static_cast<int>(fny);
    const int fnz_i = static_cast<int>(fnz);
    const int cnx_i = static_cast<int>(cnx);
    const int cny_i = static_cast<int>(cny);
    const int cnz_i = static_cast<int>(cnz);
    const bool valid_xy = (gx_i < fnx_i && gy_i < fny_i);
    const int z_start = static_cast<int>(size_t(blockIdx.z) * z_chunk);
    const int z_end = min(fnz_i, z_start + static_cast<int>(z_chunk));

    __shared__ Real s_x[BY + 2][BX + 2];
    __shared__ float s_w[ExplicitEdges ? 1 : (BY + 2)][ExplicitEdges ? 1 : (BX + 2)];
    __shared__ float s_wx[ExplicitEdges ? BY : 1][ExplicitEdges ? (BX + 1) : 1];
    __shared__ float s_wy[ExplicitEdges ? (BY + 1) : 1][ExplicitEdges ? BX : 1];
    __shared__ Real s_rf[BY][BX];
    __shared__ Real s_rx[BY][MAX_CX];
    __shared__ Real s_c[2][MAX_CY][MAX_CX];
    __shared__ Real s_xwt0[BX];
    __shared__ uint8_t s_xc0[BX];
    __shared__ Real s_ywt0[BY];
    __shared__ uint8_t s_yc0[BY];

    auto clamp01 = [](Real v) -> Real {
        return v < Real(0) ? Real(0) : (v > Real(1) ? Real(1) : v);
    };
    auto c0_of = [&](int f, int cn, Real s) -> int {
        return (cn > 1) ? min(cn - 2, static_cast<int>(static_cast<Real>(f) * s)) : 0;
    };

    const int x_cnt = min(BX, fnx_i - x0_blk);
    const int y_cnt = min(BY, fny_i - y0_blk);
    const int cx_base = c0_of(x0_blk, cnx_i, sx);
    const int cx_max = min(cnx_i - 1, c0_of(x0_blk + x_cnt - 1, cnx_i, sx) + 1);
    const int nx_c = min(MAX_CX, cx_max - cx_base + 1);
    const int cy_base = c0_of(y0_blk, cny_i, sy);
    const int cy_max = min(cny_i - 1, c0_of(y0_blk + y_cnt - 1, cny_i, sy) + 1);
    const int ny_c = min(MAX_CY, cy_max - cy_base + 1);
    const int nc_xy = ny_c * nx_c;
    int cz_base = c0_of(z_start, cnz_i, sz);

    // Precompute 1D X/Y hat weights once per block in shared memory.
    if (ty == 0 && tx < x_cnt) {
        const Real gx_v = static_cast<Real>(x0_blk + tx) * sx;
        const int c0 = (cnx_i > 1) ? min(cnx_i - 2, static_cast<int>(gx_v)) : 0;
        const int c1 = min(cnx_i - 1, c0 + 1);
        const Real t = (c0 == c1) ? Real(0) : clamp01(gx_v - static_cast<Real>(c0));
        s_xc0[tx] = static_cast<uint8_t>(c0 - cx_base);
        s_xwt0[tx] = (c0 == c1) ? Real(1) : (Real(1) - t);
    }
    if (ty == 1 && tx < y_cnt) {
        const Real gy_v = static_cast<Real>(y0_blk + tx) * sy;
        const int c0 = (cny_i > 1) ? min(cny_i - 2, static_cast<int>(gy_v)) : 0;
        const int c1 = min(cny_i - 1, c0 + 1);
        const Real t = (c0 == c1) ? Real(0) : clamp01(gy_v - static_cast<Real>(c0));
        s_yc0[tx] = static_cast<uint8_t>(c0 - cy_base);
        s_ywt0[tx] = (c0 == c1) ? Real(1) : (Real(1) - t);
    }
    __syncthreads();

    // Precompute separable fine->coarse ranges and pack into one 32-bit register.
    int kx_lo = 0, kx_hi = 0;
    if (tx < nx_c) {
        bool found = false;
        for (int k = 0; k < x_cnt; ++k) {
            const int c0 = static_cast<int>(s_xc0[k]);
            if (c0 == tx || (cnx_i > 1 && c0 + 1 == tx)) {
                if (!found) { kx_lo = k; found = true; }
                kx_hi = k + 1;
            }
        }
    }
    int ky_lo = 0, ky_hi = 0;
    const int ly_my = (tid < nc_xy) ? (tid / nx_c) : 0;
    const int lx_my = (tid < nc_xy) ? (tid - ly_my * nx_c) : 0;
    if (tid < nc_xy) {
        bool found = false;
        for (int j = 0; j < y_cnt; ++j) {
            const int c0 = static_cast<int>(s_yc0[j]);
            if (c0 == ly_my || (cny_i > 1 && c0 + 1 == ly_my)) {
                if (!found) { ky_lo = j; found = true; }
                ky_hi = j + 1;
            }
        }
    }
    const uint32_t k_pack = (static_cast<uint32_t>(kx_lo) & 0xffu) |
                            ((static_cast<uint32_t>(kx_hi) & 0xffu) << 8) |
                            ((static_cast<uint32_t>(ky_lo) & 0xffu) << 16) |
                            ((static_cast<uint32_t>(ky_hi) & 0xffu) << 24);

    if (tid < nc_xy) {
        s_c[0][ly_my][lx_my] = Real(0);
        s_c[1][ly_my][lx_my] = Real(0);
    }

    const size_t xy_off = static_cast<size_t>(gy_i) * fnx + static_cast<size_t>(gx_i);
    Real x_prev = Real(0), x_curr = Real(0), x_next = Real(0);
    float w_prev = 0.0f, w_curr = 0.0f, w_next = 0.0f, wz_prev = 0.0f;

    size_t i = static_cast<size_t>(z_start) * fpl + xy_off;
    if (valid_xy && z_start > 0) {
        const size_t idx_p = i - fpl;
        x_prev = x[idx_p];
        if constexpr (ExplicitEdges) wz_prev = wz[idx_p];
        else w_prev = W[idx_p];
    }
    if (valid_xy && z_start < fnz_i) {
        x_curr = x[i];
        if constexpr (!ExplicitEdges) w_curr = W[i];
    }

    auto flush_slice = [&](int slot, int cz_glob) {
        if (cz_glob < cnz_i && tid < nc_xy) {
            const Real v = s_c[slot][ly_my][lx_my];
            if (v != Real(0)) {
                const int cyg = cy_base + ly_my;
                const int cxg = cx_base + lx_my;
                const size_t ci = static_cast<size_t>(cz_glob) * cpl +
                                  static_cast<size_t>(cyg) * static_cast<size_t>(cnx_i) +
                                  static_cast<size_t>(cxg);
                if (!is_pinned_node(static_cast<size_t>(cz_glob), cnz, ci, pin_flags)) atomicAdd(&cr[ci], v);
                s_c[slot][ly_my][lx_my] = Real(0);
            }
        }
    };

    for (int z_i = z_start; z_i < z_end; ++z_i, i += fpl) {
        const Real cgz = static_cast<Real>(z_i) * sz;
        const int cz0 = (cnz_i > 1) ? min(cnz_i - 2, static_cast<int>(cgz)) : 0;
        const int cz1 = min(cnz_i - 1, cz0 + 1);
        const Real tz_c = (cz0 == cz1) ? Real(0) : clamp01(cgz - static_cast<Real>(cz0));

        while (cz0 > cz_base) {
            __syncthreads();
            flush_slice(0, cz_base);
            __syncthreads();
            if (tid < nc_xy) {
                s_c[0][ly_my][lx_my] = s_c[1][ly_my][lx_my];
                s_c[1][ly_my][lx_my] = Real(0);
            }
            ++cz_base;
        }

        float wz_curr = 0.0f;
        if (valid_xy) {
            if (z_i + 1 < fnz_i) {
                const size_t idx_n = i + fpl;
                x_next = x[idx_n];
                if constexpr (ExplicitEdges) wz_curr = wz[i];
                else w_next = W[idx_n];
            } else {
                x_next = Real(0);
                if constexpr (!ExplicitEdges) w_next = 0.0f;
            }
            s_x[ty + 1][tx + 1] = x_curr;
            if constexpr (ExplicitEdges) {
                s_wx[ty][tx + 1] = (gx_i + 1 < fnx_i) ? wx[i] : 0.0f;
                s_wy[ty + 1][tx] = (gy_i + 1 < fny_i) ? wy[i] : 0.0f;
            } else {
                s_w[ty + 1][tx + 1] = w_curr;
            }
            if (tx == 0) {
                if (gx_i > 0) {
                    s_x[ty + 1][0] = x[i - 1];
                    if constexpr (ExplicitEdges) s_wx[ty][0] = wx[i - 1];
                    else s_w[ty + 1][0] = W[i - 1];
                } else {
                    s_x[ty + 1][0] = Real(0);
                    if constexpr (ExplicitEdges) s_wx[ty][0] = 0.0f;
                    else s_w[ty + 1][0] = 0.0f;
                }
            }
            if (tx == BX - 1) {
                if (gx_i + 1 < fnx_i) {
                    s_x[ty + 1][BX + 1] = x[i + 1];
                    if constexpr (!ExplicitEdges) s_w[ty + 1][BX + 1] = W[i + 1];
                } else {
                    s_x[ty + 1][BX + 1] = Real(0);
                    if constexpr (!ExplicitEdges) s_w[ty + 1][BX + 1] = 0.0f;
                }
            }
            if (ty == 0) {
                if (gy_i > 0) {
                    s_x[0][tx + 1] = x[i - fnx];
                    if constexpr (ExplicitEdges) s_wy[0][tx] = wy[i - fnx];
                    else s_w[0][tx + 1] = W[i - fnx];
                } else {
                    s_x[0][tx + 1] = Real(0);
                    if constexpr (ExplicitEdges) s_wy[0][tx] = 0.0f;
                    else s_w[0][tx + 1] = 0.0f;
                }
            }
            if (ty == BY - 1) {
                if (gy_i + 1 < fny_i) {
                    s_x[BY + 1][tx + 1] = x[i + fnx];
                    if constexpr (!ExplicitEdges) s_w[BY + 1][tx + 1] = W[i + fnx];
                } else {
                    s_x[BY + 1][tx + 1] = Real(0);
                    if constexpr (!ExplicitEdges) s_w[BY + 1][tx + 1] = 0.0f;
                }
            }
        }
        __syncthreads();

        Real rf = Real(0);
        if (valid_xy) {
            if (!is_pinned_node(static_cast<size_t>(z_i), fnz, i, pin_flags)) {
                if constexpr (RBGSSinglePre) {
                    if (((gx_i + gy_i + z_i) & 1) == 0) {
                        if constexpr (ExplicitEdges) {
                            if (gx_i + 1 < fnx_i) rf += static_cast<Real>(s_wx[ty][tx + 1]) * s_x[ty + 1][tx + 2];
                            if (gx_i > 0)         rf += static_cast<Real>(s_wx[ty][tx])     * s_x[ty + 1][tx];
                            if (gy_i + 1 < fny_i) rf += static_cast<Real>(s_wy[ty + 1][tx]) * s_x[ty + 2][tx + 1];
                            if (gy_i > 0)         rf += static_cast<Real>(s_wy[ty][tx])     * s_x[ty][tx + 1];
                            if (z_i + 1 < fnz_i)  rf += static_cast<Real>(wz_curr)          * x_next;
                            if (z_i > 0)          rf += static_cast<Real>(wz_prev)          * x_prev;
                        } else {
                            if (gx_i + 1 < fnx_i) rf += static_cast<Real>(edge_w_nodal(w_curr, s_w[ty + 1][tx + 2])) * s_x[ty + 1][tx + 2];
                            if (gx_i > 0)         rf += static_cast<Real>(edge_w_nodal(s_w[ty + 1][tx], w_curr))     * s_x[ty + 1][tx];
                            if (gy_i + 1 < fny_i) rf += static_cast<Real>(edge_w_nodal(w_curr, s_w[ty + 2][tx + 1])) * s_x[ty + 2][tx + 1];
                            if (gy_i > 0)         rf += static_cast<Real>(edge_w_nodal(s_w[ty][tx + 1], w_curr))     * s_x[ty][tx + 1];
                            if (z_i + 1 < fnz_i)  rf += static_cast<Real>(edge_w_nodal(w_curr, w_next))              * x_next;
                            if (z_i > 0)          rf += static_cast<Real>(edge_w_nodal(w_prev, w_curr))              * x_prev;
                        }
                    }
                } else {
                    Real acc = Real(0);
                    if constexpr (ExplicitEdges) {
                        if (gx_i + 1 < fnx_i) acc += static_cast<Real>(s_wx[ty][tx + 1]) * (x_curr - s_x[ty + 1][tx + 2]);
                        if (gx_i > 0)         acc += static_cast<Real>(s_wx[ty][tx])     * (x_curr - s_x[ty + 1][tx]);
                        if (gy_i + 1 < fny_i) acc += static_cast<Real>(s_wy[ty + 1][tx]) * (x_curr - s_x[ty + 2][tx + 1]);
                        if (gy_i > 0)         acc += static_cast<Real>(s_wy[ty][tx])     * (x_curr - s_x[ty][tx + 1]);
                        if (z_i + 1 < fnz_i)  acc += static_cast<Real>(wz_curr)          * (x_curr - x_next);
                        if (z_i > 0)          acc += static_cast<Real>(wz_prev)          * (x_curr - x_prev);
                    } else {
                        if (gx_i + 1 < fnx_i) acc += static_cast<Real>(edge_w_nodal(w_curr, s_w[ty + 1][tx + 2])) * (x_curr - s_x[ty + 1][tx + 2]);
                        if (gx_i > 0)         acc += static_cast<Real>(edge_w_nodal(s_w[ty + 1][tx], w_curr))     * (x_curr - s_x[ty + 1][tx]);
                        if (gy_i + 1 < fny_i) acc += static_cast<Real>(edge_w_nodal(w_curr, s_w[ty + 2][tx + 1])) * (x_curr - s_x[ty + 2][tx + 1]);
                        if (gy_i > 0)         acc += static_cast<Real>(edge_w_nodal(s_w[ty][tx + 1], w_curr))     * (x_curr - s_x[ty][tx + 1]);
                        if (z_i + 1 < fnz_i)  acc += static_cast<Real>(edge_w_nodal(w_curr, w_next))              * (x_curr - x_next);
                        if (z_i > 0)          acc += static_cast<Real>(edge_w_nodal(w_prev, w_curr))              * (x_curr - x_prev);
                    }
                    rf = b[i] - acc;
                }
            }
            x_prev = x_curr;
            x_curr = x_next;
            if constexpr (ExplicitEdges) wz_prev = wz_curr;
            else { w_prev = w_curr; w_curr = w_next; }
        }
        s_rf[ty][tx] = rf;
        __syncwarp();
        if (tx < nx_c) {
            Real rx = Real(0);
            if (gy_i < fny_i) {
                const int k0 = static_cast<int>(k_pack & 0xffu);
                const int k1 = static_cast<int>((k_pack >> 8) & 0xffu);
                for (int k = k0; k < k1; ++k) {
                    const Real w0 = s_xwt0[k];
                    const Real w = (static_cast<int>(s_xc0[k]) == tx) ? w0 : (Real(1) - w0);
                    rx += s_rf[ty][k] * w;
                }
            }
            s_rx[ty][tx] = rx;
        }
        __syncthreads();
        if (tid < nc_xy) {
            Real rxy = Real(0);
            const int j0 = static_cast<int>((k_pack >> 16) & 0xffu);
            const int j1 = static_cast<int>((k_pack >> 24) & 0xffu);
            for (int j = j0; j < j1; ++j) {
                const Real w0 = s_ywt0[j];
                const Real w = (static_cast<int>(s_yc0[j]) == ly_my) ? w0 : (Real(1) - w0);
                rxy += s_rx[j][lx_my] * w;
            }
            if (rxy != Real(0)) {
                s_c[0][ly_my][lx_my] += rxy * (Real(1) - tz_c);
                if (cz1 != cz0) s_c[1][ly_my][lx_my] += rxy * tz_c;
            }
        }
    }
    __syncthreads();
    flush_slice(0, cz_base);
    flush_slice(1, cz_base + 1);
}

template <typename Real>
__device__ __forceinline__ Real clamp01_r(Real v) {
    return v < Real(0) ? Real(0) : (v > Real(1) ? Real(1) : v);
}

template <typename Real>
__device__ __forceinline__ Real trilin_eval_coarse(
    size_t fz, size_t fy, size_t fx,
    size_t cnz, size_t cny, size_t cnx, size_t cpl,
    Real sz, Real sy, Real sx,
    const Real* __restrict__ xc) {
    const Real gz = static_cast<Real>(fz) * sz;
    const size_t z0 = (cnz > 1) ? min(cnz - 2, static_cast<size_t>(gz)) : 0;
    const size_t z1 = min(cnz - 1, z0 + 1);
    const Real tz = (z0 == z1) ? Real(0) : clamp01_r(gz - static_cast<Real>(z0));

    const Real gy = static_cast<Real>(fy) * sy;
    const size_t y0 = (cny > 1) ? min(cny - 2, static_cast<size_t>(gy)) : 0;
    const size_t y1 = min(cny - 1, y0 + 1);
    const Real ty = (y0 == y1) ? Real(0) : clamp01_r(gy - static_cast<Real>(y0));

    const Real gx = static_cast<Real>(fx) * sx;
    const size_t x0 = (cnx > 1) ? min(cnx - 2, static_cast<size_t>(gx)) : 0;
    const size_t x1 = min(cnx - 1, x0 + 1);
    const Real tx = (x0 == x1) ? Real(0) : clamp01_r(gx - static_cast<Real>(x0));

    const size_t b00 = z0 * cpl + y0 * cnx;
    const size_t b01 = z0 * cpl + y1 * cnx;
    const size_t b10 = z1 * cpl + y0 * cnx;
    const size_t b11 = z1 * cpl + y1 * cnx;

    const Real v00 = (Real(1) - tx) * __ldg(&xc[b00 + x0]) + tx * __ldg(&xc[b00 + x1]);
    const Real v01 = (Real(1) - tx) * __ldg(&xc[b01 + x0]) + tx * __ldg(&xc[b01 + x1]);
    const Real v10 = (Real(1) - tx) * __ldg(&xc[b10 + x0]) + tx * __ldg(&xc[b10 + x1]);
    const Real v11 = (Real(1) - tx) * __ldg(&xc[b11 + x0]) + tx * __ldg(&xc[b11 + x1]);
    const Real v0 = (Real(1) - ty) * v00 + ty * v01;
    const Real v1 = (Real(1) - ty) * v10 + ty * v11;
    return (Real(1) - tz) * v0 + tz * v1;
}

template <typename Real>
__device__ __forceinline__ Real trilin_eval_coarse_i32(
    int fz, int fy, int fx,
    int cnz, int cny, int cnx, size_t cpl,
    Real sz, Real sy, Real sx,
    const Real* __restrict__ xc) {
    if ((fz | fy | fx) == 0) return Real(0);
    const Real gz = static_cast<Real>(fz) * sz;
    const int z0 = (cnz > 1) ? min(cnz - 2, static_cast<int>(gz)) : 0;
    const int z1 = min(cnz - 1, z0 + 1);
    const Real tz = (z0 == z1) ? Real(0) : clamp01_r(gz - static_cast<Real>(z0));

    const Real gy = static_cast<Real>(fy) * sy;
    const int y0 = (cny > 1) ? min(cny - 2, static_cast<int>(gy)) : 0;
    const int y1 = min(cny - 1, y0 + 1);
    const Real ty = (y0 == y1) ? Real(0) : clamp01_r(gy - static_cast<Real>(y0));

    const Real gx = static_cast<Real>(fx) * sx;
    const int x0 = (cnx > 1) ? min(cnx - 2, static_cast<int>(gx)) : 0;
    const int x1 = min(cnx - 1, x0 + 1);
    const Real tx = (x0 == x1) ? Real(0) : clamp01_r(gx - static_cast<Real>(x0));

    const size_t cnx_u = static_cast<size_t>(cnx);
    const size_t b00 = static_cast<size_t>(z0) * cpl + static_cast<size_t>(y0) * cnx_u;
    const size_t b01 = static_cast<size_t>(z0) * cpl + static_cast<size_t>(y1) * cnx_u;
    const size_t b10 = static_cast<size_t>(z1) * cpl + static_cast<size_t>(y0) * cnx_u;
    const size_t b11 = static_cast<size_t>(z1) * cpl + static_cast<size_t>(y1) * cnx_u;

    const Real v00 = (Real(1) - tx) * __ldg(&xc[b00 + x0]) + tx * __ldg(&xc[b00 + x1]);
    const Real v01 = (Real(1) - tx) * __ldg(&xc[b01 + x0]) + tx * __ldg(&xc[b01 + x1]);
    const Real v10 = (Real(1) - tx) * __ldg(&xc[b10 + x0]) + tx * __ldg(&xc[b10 + x1]);
    const Real v11 = (Real(1) - tx) * __ldg(&xc[b11 + x0]) + tx * __ldg(&xc[b11 + x1]);
    const Real v0 = (Real(1) - ty) * v00 + ty * v01;
    const Real v1 = (Real(1) - ty) * v10 + ty * v11;
    return (Real(1) - tz) * v0 + tz * v1;
}

// Exact Schur-delta fused prolong + post-smooth Black kernel (!has_p && use_rbgs).
// After pre-smooth ends with Black (x_B = D_B^{-1}(b_B - A_{BR} x_R)), prolonging Red
// by p_R = (P x_c)_R and post-smoothing Black equals:
//   x_B_new = x_B + D_B^{-1} * sum_{j in N(B)} w_{Bj} p_R[j]   (with p_R[0] = 0).
// Never reads x_R or Red halos; reads b[i] only for Black nodes when AccumRZ == true.
template <typename Real, bool ExplicitEdges, bool AccumRZ>
__global__ __launch_bounds__(256) void rbgs_prolong_black_delta_kernel(
    size_t nz, size_t ny, size_t nx, size_t plane, size_t z_chunk,
    size_t cnz, size_t cny, size_t cnx, size_t cpl,
    Real sz, Real sy, Real sx,
    const float* __restrict__ W,
    const float* __restrict__ wx, const float* __restrict__ wy, const float* __restrict__ wz,
    const Real* __restrict__ xc,
    const Real* __restrict__ b,
    Real* __restrict__ x,
    double* __restrict__ rz_out, uint8_t pin_flags = 0u) {
    constexpr int MAX_CX = 20;
    constexpr int MAX_CY = 8;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BX + tx;
    const int x0_blk = static_cast<int>(blockIdx.x) * BX;
    const int y0_blk = static_cast<int>(blockIdx.y) * BY;
    const int gx_i = x0_blk + tx;
    const int gy_i = y0_blk + ty;
    const int nx_i = static_cast<int>(nx);
    const int ny_i = static_cast<int>(ny);
    const int nz_i = static_cast<int>(nz);
    const int cnx_i = static_cast<int>(cnx);
    const int cny_i = static_cast<int>(cny);
    const int cnz_i = static_cast<int>(cnz);
    const bool valid_xy = (gx_i < nx_i && gy_i < ny_i);
    const int z_start = static_cast<int>(size_t(blockIdx.z) * z_chunk);
    const int z_end = min(nz_i, z_start + static_cast<int>(z_chunk));

    __shared__ Real s_xc[3][MAX_CY][MAX_CX];
    __shared__ Real s_p[BY + 2][BX + 2];
    __shared__ float s_w[ExplicitEdges ? 1 : (BY + 2)][ExplicitEdges ? 1 : (BX + 2)];
    __shared__ float s_wx[ExplicitEdges ? BY : 1][ExplicitEdges ? (BX + 1) : 1];
    __shared__ float s_wy[ExplicitEdges ? (BY + 1) : 1][ExplicitEdges ? BX : 1];

    auto c0_of = [&](int f, int cn, Real s) -> int {
        return (cn > 1) ? min(cn - 2, static_cast<int>(static_cast<Real>(f) * s)) : 0;
    };

    const int hx_lo = max(0, x0_blk - 1);
    const int hx_hi = min(nx_i - 1, x0_blk + BX);
    const int hy_lo = max(0, y0_blk - 1);
    const int hy_hi = min(ny_i - 1, y0_blk + BY);
    const int cx_base = c0_of(hx_lo, cnx_i, sx);
    const int cx_max = min(cnx_i - 1, c0_of(hx_hi, cnx_i, sx) + 1);
    const int nx_c = min(MAX_CX, cx_max - cx_base + 1);
    const int cy_base = c0_of(hy_lo, cny_i, sy);
    const int cy_max = min(cny_i - 1, c0_of(hy_hi, cny_i, sy) + 1);
    const int ny_c = min(MAX_CY, cy_max - cy_base + 1);
    const int nc_xy = ny_c * nx_c;
    const size_t cnx_u = static_cast<size_t>(cnx_i);

    auto load_xc_slice = [&](int cz) {
        if (cz >= 0 && cz < cnz_i && tid < nc_xy) {
            const int ly = tid / nx_c;
            const int lx = tid - ly * nx_c;
            const size_t ci = static_cast<size_t>(cz) * cpl +
                              static_cast<size_t>(cy_base + ly) * cnx_u +
                              static_cast<size_t>(cx_base + lx);
            s_xc[cz % 3][ly][lx] = __ldg(&xc[ci]);
        }
    };

    // Precompute interior thread's local coarse XY coords once across all Z planes.
    int lcx0 = 0, lcx1 = 0, lcy0 = 0, lcy1 = 0;
    Real tx_c = Real(0), ty_c = Real(0);
    if (valid_xy) {
        const Real gx_c = static_cast<Real>(gx_i) * sx;
        const int cx0 = (cnx_i > 1) ? min(cnx_i - 2, static_cast<int>(gx_c)) : 0;
        const int cx1 = min(cnx_i - 1, cx0 + 1);
        tx_c = (cx0 == cx1) ? Real(0) : clamp01_r(gx_c - static_cast<Real>(cx0));
        lcx0 = cx0 - cx_base;
        lcx1 = cx1 - cx_base;

        const Real gy_c = static_cast<Real>(gy_i) * sy;
        const int cy0 = (cny_i > 1) ? min(cny_i - 2, static_cast<int>(gy_c)) : 0;
        const int cy1 = min(cny_i - 1, cy0 + 1);
        ty_c = (cy0 == cy1) ? Real(0) : clamp01_r(gy_c - static_cast<Real>(cy0));
        lcy0 = cy0 - cy_base;
        lcy1 = cy1 - cy_base;
    }
    const bool xy_zero = ((gx_i | gy_i) == 0);

    auto eval_p_self = [&](int zc) -> Real {
        if (pin_flags == 0u ? (xy_zero && zc == 0)
                            : (((pin_flags & 1u) && zc == 0) || ((pin_flags & 2u) && zc + 1 == nz_i))) {
            return Real(0);
        }
        const Real gz = static_cast<Real>(zc) * sz;
        const int z0 = (cnz_i > 1) ? min(cnz_i - 2, static_cast<int>(gz)) : 0;
        const int z1 = min(cnz_i - 1, z0 + 1);
        const Real tz = (z0 == z1) ? Real(0) : clamp01_r(gz - static_cast<Real>(z0));
        const int s0 = z0 % 3;
        const int s1 = z1 % 3;
        const Real v00 = (Real(1) - tx_c) * s_xc[s0][lcy0][lcx0] + tx_c * s_xc[s0][lcy0][lcx1];
        const Real v01 = (Real(1) - tx_c) * s_xc[s0][lcy1][lcx0] + tx_c * s_xc[s0][lcy1][lcx1];
        const Real v10 = (Real(1) - tx_c) * s_xc[s1][lcy0][lcx0] + tx_c * s_xc[s1][lcy0][lcx1];
        const Real v11 = (Real(1) - tx_c) * s_xc[s1][lcy1][lcx0] + tx_c * s_xc[s1][lcy1][lcx1];
        const Real v0 = (Real(1) - ty_c) * v00 + ty_c * v01;
        const Real v1 = (Real(1) - ty_c) * v10 + ty_c * v11;
        return (Real(1) - tz) * v0 + tz * v1;
    };

    auto eval_halo_p = [&](int zc, int hy, int hx) -> Real {
        if (((hx + hy + zc) & 1) != 0) return Real(0);
        if (pin_flags == 0u ? ((hx | hy | zc) == 0)
                            : (((pin_flags & 1u) && zc == 0) || ((pin_flags & 2u) && zc + 1 == nz_i))) {
            return Real(0);
        }
        const Real gz = static_cast<Real>(zc) * sz;
        const int z0 = (cnz_i > 1) ? min(cnz_i - 2, static_cast<int>(gz)) : 0;
        const int z1 = min(cnz_i - 1, z0 + 1);
        const Real tz = (z0 == z1) ? Real(0) : clamp01_r(gz - static_cast<Real>(z0));
        const int s0 = z0 % 3;
        const int s1 = z1 % 3;
        const Real gy_c = static_cast<Real>(hy) * sy;
        const int y0 = (cny_i > 1) ? min(cny_i - 2, static_cast<int>(gy_c)) : 0;
        const int y1 = min(cny_i - 1, y0 + 1);
        const Real ty_h = (y0 == y1) ? Real(0) : clamp01_r(gy_c - static_cast<Real>(y0));
        const Real gx_c = static_cast<Real>(hx) * sx;
        const int x0 = (cnx_i > 1) ? min(cnx_i - 2, static_cast<int>(gx_c)) : 0;
        const int x1 = min(cnx_i - 1, x0 + 1);
        const Real tx_h = (x0 == x1) ? Real(0) : clamp01_r(gx_c - static_cast<Real>(x0));
        const int ly0 = y0 - cy_base, ly1 = y1 - cy_base;
        const int lx0 = x0 - cx_base, lx1 = x1 - cx_base;
        const Real v00 = (Real(1) - tx_h) * s_xc[s0][ly0][lx0] + tx_h * s_xc[s0][ly0][lx1];
        const Real v01 = (Real(1) - tx_h) * s_xc[s0][ly1][lx0] + tx_h * s_xc[s0][ly1][lx1];
        const Real v10 = (Real(1) - tx_h) * s_xc[s1][ly0][lx0] + tx_h * s_xc[s1][ly0][lx1];
        const Real v11 = (Real(1) - tx_h) * s_xc[s1][ly1][lx0] + tx_h * s_xc[s1][ly1][lx1];
        const Real v0 = (Real(1) - ty_h) * v00 + ty_h * v01;
        const Real v1 = (Real(1) - ty_h) * v10 + ty_h * v11;
        return (Real(1) - tz) * v0 + tz * v1;
    };

    // Preload initial coarse Z slices for z_start - 1 and z_start.
    int cz_loaded = c0_of(max(0, z_start - 1), cnz_i, sz) - 1;
    const int cz_init_end = (z_start < nz_i) ? min(cnz_i - 1, c0_of(z_start, cnz_i, sz) + 1) : cz_loaded;
    while (cz_loaded < cz_init_end) {
        load_xc_slice(++cz_loaded);
    }
    __syncthreads();

    const size_t xy_off = static_cast<size_t>(gy_i) * nx + static_cast<size_t>(gx_i);
    Real p_prev = Real(0), p_curr = Real(0), p_next = Real(0);
    float w_prev = 0.0f, w_curr = 0.0f, w_next = 0.0f, wz_prev = 0.0f;

    size_t i = static_cast<size_t>(z_start) * plane + xy_off;
    if (valid_xy && z_start > 0) {
        if (((gx_i + gy_i + z_start - 1) & 1) == 0) p_prev = eval_p_self(z_start - 1);
        const size_t idx_p = i - plane;
        if constexpr (ExplicitEdges) wz_prev = wz[idx_p];
        else w_prev = W[idx_p];
    }
    if (valid_xy && z_start < nz_i) {
        if (((gx_i + gy_i + z_start) & 1) == 0) p_curr = eval_p_self(z_start);
        if constexpr (!ExplicitEdges) w_curr = W[i];
    }

    double local_rz = 0.0;
    for (int z_i = z_start; z_i < z_end; ++z_i, i += plane) {
        const int cz_need = min(cnz_i - 1, c0_of(min(nz_i - 1, z_i + 1), cnz_i, sz) + 1);
        if (cz_loaded < cz_need) {
            __syncthreads();
            while (cz_loaded < cz_need) {
                load_xc_slice(++cz_loaded);
            }
            __syncthreads();
        }
        const bool is_red = (((gx_i + gy_i + z_i) & 1) == 0);
        float wz_curr = 0.0f;
        if (valid_xy) {
            if (z_i + 1 < nz_i) {
                p_next = (!is_red) ? eval_p_self(z_i + 1) : Real(0);
                if constexpr (ExplicitEdges) wz_curr = wz[i];
                else w_next = W[i + plane];
            } else {
                p_next = Real(0);
                if constexpr (!ExplicitEdges) w_next = 0.0f;
            }
            if (is_red) s_p[ty + 1][tx + 1] = p_curr;
            if constexpr (ExplicitEdges) {
                s_wx[ty][tx + 1] = (gx_i + 1 < nx_i) ? wx[i] : 0.0f;
                s_wy[ty + 1][tx] = (gy_i + 1 < ny_i) ? wy[i] : 0.0f;
            } else {
                s_w[ty + 1][tx + 1] = w_curr;
            }
            if (tx == 0) {
                if (gx_i > 0) {
                    s_p[ty + 1][0] = eval_halo_p(z_i, gy_i, gx_i - 1);
                    if constexpr (ExplicitEdges) s_wx[ty][0] = wx[i - 1];
                    else s_w[ty + 1][0] = W[i - 1];
                } else {
                    s_p[ty + 1][0] = Real(0);
                    if constexpr (ExplicitEdges) s_wx[ty][0] = 0.0f;
                    else s_w[ty + 1][0] = 0.0f;
                }
            }
            if (tx == BX - 1) {
                if (gx_i + 1 < nx_i) {
                    s_p[ty + 1][BX + 1] = eval_halo_p(z_i, gy_i, gx_i + 1);
                    if constexpr (!ExplicitEdges) s_w[ty + 1][BX + 1] = W[i + 1];
                } else {
                    s_p[ty + 1][BX + 1] = Real(0);
                    if constexpr (!ExplicitEdges) s_w[ty + 1][BX + 1] = 0.0f;
                }
            }
            if (ty == 0) {
                if (gy_i > 0) {
                    s_p[0][tx + 1] = eval_halo_p(z_i, gy_i - 1, gx_i);
                    if constexpr (ExplicitEdges) s_wy[0][tx] = wy[i - nx];
                    else s_w[0][tx + 1] = W[i - nx];
                } else {
                    s_p[0][tx + 1] = Real(0);
                    if constexpr (ExplicitEdges) s_wy[0][tx] = 0.0f;
                    else s_w[0][tx + 1] = 0.0f;
                }
            }
            if (ty == BY - 1) {
                if (gy_i + 1 < ny_i) {
                    s_p[BY + 1][tx + 1] = eval_halo_p(z_i, gy_i + 1, gx_i);
                    if constexpr (!ExplicitEdges) s_w[BY + 1][tx + 1] = W[i + nx];
                } else {
                    s_p[BY + 1][tx + 1] = Real(0);
                    if constexpr (!ExplicitEdges) s_w[BY + 1][tx + 1] = 0.0f;
                }
            }
        }
        __syncthreads();

        if (valid_xy) {
            if (!is_red && !is_pinned_node(static_cast<size_t>(z_i), nz, i, pin_flags)) {
                Real d = Real(0);
                Real ds = Real(0);
                if constexpr (ExplicitEdges) {
                    if (gx_i + 1 < nx_i) { const Real w = static_cast<Real>(s_wx[ty][tx + 1]); d += w; ds += w * s_p[ty + 1][tx + 2]; }
                    if (gx_i > 0)        { const Real w = static_cast<Real>(s_wx[ty][tx]);     d += w; ds += w * s_p[ty + 1][tx]; }
                    if (gy_i + 1 < ny_i) { const Real w = static_cast<Real>(s_wy[ty + 1][tx]); d += w; ds += w * s_p[ty + 2][tx + 1]; }
                    if (gy_i > 0)        { const Real w = static_cast<Real>(s_wy[ty][tx]);     d += w; ds += w * s_p[ty][tx + 1]; }
                    if (z_i + 1 < nz_i)  { const Real w = static_cast<Real>(wz_curr);          d += w; ds += w * p_next; }
                    if (z_i > 0)         { const Real w = static_cast<Real>(wz_prev);          d += w; ds += w * p_prev; }
                } else {
                    if (gx_i + 1 < nx_i) { const Real w = static_cast<Real>(edge_w_nodal(w_curr, s_w[ty + 1][tx + 2])); d += w; ds += w * s_p[ty + 1][tx + 2]; }
                    if (gx_i > 0)        { const Real w = static_cast<Real>(edge_w_nodal(s_w[ty + 1][tx], w_curr));     d += w; ds += w * s_p[ty + 1][tx]; }
                    if (gy_i + 1 < ny_i) { const Real w = static_cast<Real>(edge_w_nodal(w_curr, s_w[ty + 2][tx + 1])); d += w; ds += w * s_p[ty + 2][tx + 1]; }
                    if (gy_i > 0)        { const Real w = static_cast<Real>(edge_w_nodal(s_w[ty][tx + 1], w_curr));     d += w; ds += w * s_p[ty][tx + 1]; }
                    if (z_i + 1 < nz_i)  { const Real w = static_cast<Real>(edge_w_nodal(w_curr, w_next));              d += w; ds += w * p_next; }
                    if (z_i > 0)         { const Real w = static_cast<Real>(edge_w_nodal(w_prev, w_curr));              d += w; ds += w * p_prev; }
                }
                const Real x_new = x[i] + ((d > Real(0)) ? (ds / d) : Real(0));
                x[i] = x_new;
                if constexpr (AccumRZ) local_rz += double(b[i]) * double(x_new);
            }
            p_prev = p_curr;
            p_curr = p_next;
            if constexpr (ExplicitEdges) wz_prev = wz_curr;
            else { w_prev = w_curr; w_curr = w_next; }
        }
        __syncthreads();
    }
    if constexpr (AccumRZ) {
        block_atomic_add_d(rz_out, local_rz);
    }
}

// Fused damped Jacobi post-smooth (sweeps == 1 && !has_p): reads x_in, writes x_out,
// optionally accumulating double(b[i]) * double(x_new) into rz_out.
template <typename Real, bool ExplicitEdges, bool AccumRZ>
__global__ __launch_bounds__(256) void jacobi_post_kernel(
    size_t nz, size_t ny, size_t nx, size_t plane, size_t z_chunk,
    const float* __restrict__ W,
    const float* __restrict__ wx, const float* __restrict__ wy, const float* __restrict__ wz,
    const Real* __restrict__ inv_diag,
    const Real* __restrict__ b,
    const Real* __restrict__ x_in,
    Real* __restrict__ x_out,
    double* __restrict__ rz_out, uint8_t pin_flags = 0u) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const size_t gx = size_t(blockIdx.x) * BX + tx;
    const size_t gy = size_t(blockIdx.y) * BY + ty;
    const bool valid_xy = (gx < nx && gy < ny);
    const size_t z_start = size_t(blockIdx.z) * z_chunk;
    const size_t z_end = min(nz, z_start + z_chunk);

    __shared__ Real s_x[BY + 2][BX + 2];
    __shared__ float s_w[ExplicitEdges ? 1 : (BY + 2)][ExplicitEdges ? 1 : (BX + 2)];
    __shared__ float s_wx[ExplicitEdges ? BY : 1][ExplicitEdges ? (BX + 1) : 1];
    __shared__ float s_wy[ExplicitEdges ? (BY + 1) : 1][ExplicitEdges ? BX : 1];

    const size_t xy_off = gy * nx + gx;
    Real x_prev = Real(0), x_curr = Real(0), x_next = Real(0);
    float w_prev = 0.0f, w_curr = 0.0f, w_next = 0.0f, wz_prev = 0.0f;

    size_t i = z_start * plane + xy_off;
    if (valid_xy && z_start > 0) {
        const size_t idx_p = i - plane;
        x_prev = x_in[idx_p];
        if constexpr (ExplicitEdges) wz_prev = wz[idx_p];
        else w_prev = W[idx_p];
    }
    if (valid_xy && z_start < nz) {
        x_curr = x_in[i];
        if constexpr (!ExplicitEdges) w_curr = W[i];
    }

    double local_rz = 0.0;
    for (size_t z = z_start; z < z_end; ++z, i += plane) {
        float wz_curr = 0.0f;
        if (valid_xy) {
            if (z + 1 < nz) {
                const size_t idx_n = i + plane;
                x_next = x_in[idx_n];
                if constexpr (ExplicitEdges) wz_curr = wz[i];
                else w_next = W[idx_n];
            } else {
                x_next = Real(0);
                if constexpr (!ExplicitEdges) w_next = 0.0f;
            }
            s_x[ty + 1][tx + 1] = x_curr;
            if constexpr (ExplicitEdges) {
                s_wx[ty][tx + 1] = (gx + 1 < nx) ? wx[i] : 0.0f;
                s_wy[ty + 1][tx] = (gy + 1 < ny) ? wy[i] : 0.0f;
            } else {
                s_w[ty + 1][tx + 1] = w_curr;
            }
            if (tx == 0) {
                if (gx > 0) {
                    s_x[ty + 1][0] = x_in[i - 1];
                    if constexpr (ExplicitEdges) s_wx[ty][0] = wx[i - 1];
                    else s_w[ty + 1][0] = W[i - 1];
                } else {
                    s_x[ty + 1][0] = Real(0);
                    if constexpr (ExplicitEdges) s_wx[ty][0] = 0.0f;
                    else s_w[ty + 1][0] = 0.0f;
                }
            }
            if (tx == BX - 1) {
                if (gx + 1 < nx) {
                    s_x[ty + 1][BX + 1] = x_in[i + 1];
                    if constexpr (!ExplicitEdges) s_w[ty + 1][BX + 1] = W[i + 1];
                } else {
                    s_x[ty + 1][BX + 1] = Real(0);
                    if constexpr (!ExplicitEdges) s_w[ty + 1][BX + 1] = 0.0f;
                }
            }
            if (ty == 0) {
                if (gy > 0) {
                    s_x[0][tx + 1] = x_in[i - nx];
                    if constexpr (ExplicitEdges) s_wy[0][tx] = wy[i - nx];
                    else s_w[0][tx + 1] = W[i - nx];
                } else {
                    s_x[0][tx + 1] = Real(0);
                    if constexpr (ExplicitEdges) s_wy[0][tx] = 0.0f;
                    else s_w[0][tx + 1] = 0.0f;
                }
            }
            if (ty == BY - 1) {
                if (gy + 1 < ny) {
                    s_x[BY + 1][tx + 1] = x_in[i + nx];
                    if constexpr (!ExplicitEdges) s_w[BY + 1][tx + 1] = W[i + nx];
                } else {
                    s_x[BY + 1][tx + 1] = Real(0);
                    if constexpr (!ExplicitEdges) s_w[BY + 1][tx + 1] = 0.0f;
                }
            }
        }
        __syncthreads();

        if (valid_xy) {
            Real x_new = Real(0);
            if (!is_pinned_node(z, nz, i, pin_flags)) {
                Real acc = Real(0);
                if constexpr (ExplicitEdges) {
                    if (gx + 1 < nx) acc += static_cast<Real>(s_wx[ty][tx + 1]) * (x_curr - s_x[ty + 1][tx + 2]);
                    if (gx > 0)      acc += static_cast<Real>(s_wx[ty][tx])     * (x_curr - s_x[ty + 1][tx]);
                    if (gy + 1 < ny) acc += static_cast<Real>(s_wy[ty + 1][tx]) * (x_curr - s_x[ty + 2][tx + 1]);
                    if (gy > 0)      acc += static_cast<Real>(s_wy[ty][tx])     * (x_curr - s_x[ty][tx + 1]);
                    if (z + 1 < nz)  acc += static_cast<Real>(wz_curr)          * (x_curr - x_next);
                    if (z > 0)       acc += static_cast<Real>(wz_prev)          * (x_curr - x_prev);
                } else {
                    if (gx + 1 < nx) acc += static_cast<Real>(edge_w_nodal(w_curr, s_w[ty + 1][tx + 2])) * (x_curr - s_x[ty + 1][tx + 2]);
                    if (gx > 0)      acc += static_cast<Real>(edge_w_nodal(s_w[ty + 1][tx], w_curr))     * (x_curr - s_x[ty + 1][tx]);
                    if (gy + 1 < ny) acc += static_cast<Real>(edge_w_nodal(w_curr, s_w[ty + 2][tx + 1])) * (x_curr - s_x[ty + 2][tx + 1]);
                    if (gy > 0)      acc += static_cast<Real>(edge_w_nodal(s_w[ty][tx + 1], w_curr))     * (x_curr - s_x[ty][tx + 1]);
                    if (z + 1 < nz)  acc += static_cast<Real>(edge_w_nodal(w_curr, w_next))              * (x_curr - x_next);
                    if (z > 0)       acc += static_cast<Real>(edge_w_nodal(w_prev, w_curr))              * (x_curr - x_prev);
                }
                const Real bi = b[i];
                x_new = x_curr + inv_diag[i] * (bi - acc);
                if constexpr (AccumRZ) local_rz += double(bi) * double(x_new);
            }
            x_out[i] = x_new;
            x_prev = x_curr;
            x_curr = x_next;
            if constexpr (ExplicitEdges) wz_prev = wz_curr;
            else { w_prev = w_curr; w_curr = w_next; }
        }
        __syncthreads();
    }
    if constexpr (AccumRZ) {
        block_atomic_add_d(rz_out, local_rz);
    }
}

template <typename Real, bool RedOnly>
__global__ void prolong_add_trilin_kernel(
    size_t fnz, size_t fny, size_t fnx, size_t fpl,
    size_t cnz, size_t cny, size_t cnx, size_t cpl,
    Real sz, Real sy, Real sx,
    const Real* __restrict__ xc,
    Real* __restrict__ xf, uint8_t pin_flags = 0u) {
    const size_t fx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t fy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t fz = size_t(blockIdx.z);
    if (fx >= fnx || fy >= fny || fz >= fnz) return;
    const size_t fi = fz * fpl + fy * fnx + fx;
    if (is_pinned_node(fz, fnz, fi, pin_flags)) return;
    if constexpr (RedOnly) {
        if (((fx + fy + fz) & 1u) != 0u) return;
    }
    xf[fi] += trilin_eval_coarse<Real>(fz, fy, fx, cnz, cny, cnx, cpl, sz, sy, sx, xc);
}

// GPU anisotropic semi-coarsening kernel.
// Harmonic == true uses series-harmonic / parallel-arithmetic homogenization,
// preserving 1e-4 air-gap insulation normal to sheets while preserving full
// conductance tangent to sheets (and equals exact scale*w on uniform media).
template <bool FineExplicitEdges, bool Harmonic>
__global__ void coarsen_grid_weights_kernel(
    size_t fnz, size_t fny, size_t fnx, size_t fpl,
    size_t cnz, size_t cny, size_t cnx, size_t cpl,
    double sz, double sy, double sx,
    double scale_x, double scale_y, double scale_z,
    const float* __restrict__ fW,
    const float* __restrict__ fwx, const float* __restrict__ fwy, const float* __restrict__ fwz,
    float* __restrict__ cwx, float* __restrict__ cwy, float* __restrict__ cwz) {
    const size_t cx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t cy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t cz = size_t(blockIdx.z);
    if (cx >= cnx || cy >= cny || cz >= cnz) return;
    const size_t fz0 = min(fnz - 1, static_cast<size_t>(floor(double(cz) * sz)));
    const size_t fz1 = min(fnz, max(fz0 + 1, static_cast<size_t>(ceil(double(cz + 1) * sz))));
    const size_t fy0 = min(fny - 1, static_cast<size_t>(floor(double(cy) * sy)));
    const size_t fy1 = min(fny, max(fy0 + 1, static_cast<size_t>(ceil(double(cy + 1) * sy))));
    const size_t fx0 = min(fnx - 1, static_cast<size_t>(floor(double(cx) * sx)));
    const size_t fx1 = min(fnx, max(fx0 + 1, static_cast<size_t>(ceil(double(cx + 1) * sx))));
    auto get_wx = [&](size_t fi) -> double {
        if constexpr (FineExplicitEdges) return double(fwx[fi]);
        else return double(edge_w_nodal(fW[fi], fW[fi + 1]));
    };
    auto get_wy = [&](size_t fi) -> double {
        if constexpr (FineExplicitEdges) return double(fwy[fi]);
        else return double(edge_w_nodal(fW[fi], fW[fi + fnx]));
    };
    auto get_wz = [&](size_t fi) -> double {
        if constexpr (FineExplicitEdges) return double(fwz[fi]);
        else return double(edge_w_nodal(fW[fi], fW[fi + fpl]));
    };
    double swx = 0.0, swy = 0.0, swz = 0.0;
    int nx_c = 0, ny_c = 0, nz_c = 0;
    if constexpr (Harmonic) {
        if (cx + 1 < cnx) {
            for (size_t fz = fz0; fz < fz1; ++fz) {
                for (size_t fy = fy0; fy < fy1; ++fy) {
                    double res = 0.0;
                    int cnt = 0;
                    for (size_t fx = fx0; fx < fx1; ++fx) {
                        if (fx + 1 < fnx) {
                            res += 1.0 / fmax(get_wx(fz * fpl + fy * fnx + fx), 1e-30);
                            ++cnt;
                        }
                    }
                    if (cnt > 0) { swx += double(cnt) / res; ++nx_c; }
                }
            }
        }
        if (cy + 1 < cny) {
            for (size_t fz = fz0; fz < fz1; ++fz) {
                for (size_t fx = fx0; fx < fx1; ++fx) {
                    double res = 0.0;
                    int cnt = 0;
                    for (size_t fy = fy0; fy < fy1; ++fy) {
                        if (fy + 1 < fny) {
                            res += 1.0 / fmax(get_wy(fz * fpl + fy * fnx + fx), 1e-30);
                            ++cnt;
                        }
                    }
                    if (cnt > 0) { swy += double(cnt) / res; ++ny_c; }
                }
            }
        }
        if (cz + 1 < cnz) {
            for (size_t fy = fy0; fy < fy1; ++fy) {
                for (size_t fx = fx0; fx < fx1; ++fx) {
                    double res = 0.0;
                    int cnt = 0;
                    for (size_t fz = fz0; fz < fz1; ++fz) {
                        if (fz + 1 < fnz) {
                            res += 1.0 / fmax(get_wz(fz * fpl + fy * fnx + fx), 1e-30);
                            ++cnt;
                        }
                    }
                    if (cnt > 0) { swz += double(cnt) / res; ++nz_c; }
                }
            }
        }
    } else {
        for (size_t fz = fz0; fz < fz1; ++fz) {
            for (size_t fy = fy0; fy < fy1; ++fy) {
                for (size_t fx = fx0; fx < fx1; ++fx) {
                    const size_t fi = fz * fpl + fy * fnx + fx;
                    if (fx + 1 < fnx) { swx += get_wx(fi); ++nx_c; }
                    if (fy + 1 < fny) { swy += get_wy(fi); ++ny_c; }
                    if (fz + 1 < fnz) { swz += get_wz(fi); ++nz_c; }
                }
            }
        }
    }
    const size_t ci = cz * cpl + cy * cnx + cx;
    cwx[ci] = (cx + 1 < cnx && nx_c) ? static_cast<float>(scale_x * swx / double(nx_c)) : 0.0f;
    cwy[ci] = (cy + 1 < cny && ny_c) ? static_cast<float>(scale_y * swy / double(ny_c)) : 0.0f;
    cwz[ci] = (cz + 1 < cnz && nz_c) ? static_cast<float>(scale_z * swz / double(nz_c)) : 0.0f;
}

// ============================================================================
// Vectorized 1D PCG / Jacobi / helper kernels
// ============================================================================

template <typename Real>
__global__ void jacobi_init_kernel(size_t n, size_t plane, uint8_t pin_flags,
                                   const Real* __restrict__ inv_diag,
                                   const Real* __restrict__ b, Real* __restrict__ x) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = is_pinned_1d(i, n, plane, pin_flags) ? Real(0) : (inv_diag[i] * b[i]);
}

template <typename Real>
__global__ void jacobi_update_kernel(size_t n, size_t plane, uint8_t pin_flags,
                                     const Real* __restrict__ inv_diag,
                                     const Real* __restrict__ b, const Real* __restrict__ ax,
                                     Real* __restrict__ x) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = is_pinned_1d(i, n, plane, pin_flags) ? Real(0) : (x[i] + inv_diag[i] * (b[i] - ax[i]));
}

template <typename Real>
__global__ void sub_kernel(size_t n, size_t plane, uint8_t pin_flags,
                           const Real* __restrict__ a, const Real* __restrict__ b,
                           Real* __restrict__ out) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = is_pinned_1d(i, n, plane, pin_flags) ? Real(0) : (a[i] - b[i]);
}

template <typename Real>
__global__ void dot_kernel(size_t n, const Real* __restrict__ a, const Real* __restrict__ b,
                           double* __restrict__ out) {
    double s = 0.0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        s += double(a[i]) * double(b[i]);
    }
    block_atomic_add_d_1d(out, s);
}

__global__ void normalize_f64_to_f32_kernel(size_t n, size_t plane, uint8_t pin_flags,
                                            double inv_scale,
                                            const double* __restrict__ r64,
                                            float* __restrict__ r32) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        r32[i] = is_pinned_1d(i, n, plane, pin_flags) ? 0.0f : static_cast<float>(r64[i] * inv_scale);
    }
}

__global__ void accum_sol_kernel(size_t n, size_t plane, uint8_t pin_flags,
                                 double scale, const float* __restrict__ x32,
                                 double* __restrict__ sol) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        if (pin_flags == 0u) {
            sol[i] = (i == 0) ? 0.0 : (sol[i] + scale * double(x32[i]));
        } else if (!is_pinned_1d(i, n, plane, pin_flags)) {
            sol[i] += scale * double(x32[i]);
        }
    }
}

template <typename Real>
__global__ void copy_kernel(size_t n, const Real* __restrict__ src, Real* __restrict__ dst) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void zero_iter_scalars_kernel(double* pAp, double* r2, double* rz_new) {
    *pAp = 0.0;
    *r2 = 0.0;
    *rz_new = 0.0;
}

__global__ void compute_alpha_kernel(const double* rz, const double* pAp,
                                     const int* converged, int* status, double* alpha) {
    if (*converged || *status != 0) {
        *alpha = 0.0;
        return;
    }
    const double den = *pAp;
    const double num = *rz;
    if (!isfinite(den) || den <= 0.0 || !isfinite(num) || num <= 0.0) {
        *status = 2;
        *alpha = 0.0;
        return;
    }
    const double a = num / den;
    if (!isfinite(a)) {
        *status = 4;
        *alpha = 0.0;
        return;
    }
    *alpha = a;
}

template <typename Real>
__global__ void axpy_norm2_kernel(size_t n, const double* __restrict__ alpha_ptr,
                                  const Real* __restrict__ p, const Real* __restrict__ ap,
                                  Real* __restrict__ x, Real* __restrict__ r,
                                  double* __restrict__ r2_out, uint8_t pin_flags = 0u) {
    double s = 0.0;
    if constexpr (std::is_same_v<Real, float>) {
        const float af = static_cast<float>(*alpha_ptr);
        const bool aligned16 = (((reinterpret_cast<uintptr_t>(p) | reinterpret_cast<uintptr_t>(ap) |
                                  reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(r)) & 15u) == 0u);
        const size_t n4 = aligned16 ? (n >> 2) : 0;
        const float4* p4 = aligned16 ? reinterpret_cast<const float4*>(p) : nullptr;
        const float4* ap4 = aligned16 ? reinterpret_cast<const float4*>(ap) : nullptr;
        float4* x4 = aligned16 ? reinterpret_cast<float4*>(x) : nullptr;
        float4* r4 = aligned16 ? reinterpret_cast<float4*>(r) : nullptr;
        for (size_t i4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
             i4 < n4; i4 += size_t(gridDim.x) * blockDim.x) {
            float4 rv = r4[i4];
            if (af != 0.0f) {
                float4 xv = x4[i4];
                const float4 pv = p4[i4];
                const float4 apv = ap4[i4];
                xv.x = fmaf(af, pv.x, xv.x);
                xv.y = fmaf(af, pv.y, xv.y);
                xv.z = fmaf(af, pv.z, xv.z);
                xv.w = fmaf(af, pv.w, xv.w);
                rv.x = fmaf(-af, apv.x, rv.x);
                rv.y = fmaf(-af, apv.y, rv.y);
                rv.z = fmaf(-af, apv.z, rv.z);
                rv.w = fmaf(-af, apv.w, rv.w);
                if (pin_flags == 0u && i4 == 0) { xv.x = 0.0f; rv.x = 0.0f; }
                x4[i4] = xv;
                r4[i4] = rv;
            } else if (pin_flags == 0u && i4 == 0) {
                float4 xv = x4[0];
                xv.x = 0.0f;
                rv.x = 0.0f;
                x4[0] = xv;
                r4[0] = rv;
            }
            s += double(rv.x) * double(rv.x) + double(rv.y) * double(rv.y) +
                 double(rv.z) * double(rv.z) + double(rv.w) * double(rv.w);
        }
        const size_t tail = n4 << 2;
        for (size_t i = tail + size_t(blockIdx.x) * blockDim.x + threadIdx.x;
             i < n; i += size_t(gridDim.x) * blockDim.x) {
            if (pin_flags == 0u && i == 0) { x[0] = 0.0f; r[0] = 0.0f; continue; }
            float rn = r[i];
            if (af != 0.0f) {
                x[i] = fmaf(af, p[i], x[i]);
                rn = fmaf(-af, ap[i], rn);
                r[i] = rn;
            }
            s += double(rn) * double(rn);
        }
    } else {
        const Real a = static_cast<Real>(*alpha_ptr);
        for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
             i < n; i += size_t(gridDim.x) * blockDim.x) {
            if (pin_flags == 0u && i == 0) { x[0] = Real(0); r[0] = Real(0); continue; }
            Real rn = r[i];
            if (a != Real(0)) {
                x[i] += a * p[i];
                rn -= a * ap[i];
                r[i] = rn;
            }
            s += double(rn) * double(rn);
        }
    }
    block_atomic_add_d_1d(r2_out, s);
}

__global__ void check_r2_kernel(double target_r2, const double* r2,
                                int* converged, int* status, int* iters, double* beta) {
    if (*converged || *status != 0) {
        if (*status != 0) *converged = 1;
        *beta = 0.0;
        return;
    }
    *iters += 1;
    const double v = *r2;
    if (!isfinite(v)) {
        *status = 4;
        *converged = 1;
        *beta = 0.0;
        return;
    }
    if (v <= target_r2) {
        *status = 1;
        *converged = 1;
        *beta = 0.0;
        return;
    }
}

__global__ void compute_beta_kernel(double* rz, const double* rz_new,
                                    int* converged, int* status, double* beta) {
    if (*converged || *status != 0) {
        *beta = 0.0;
        return;
    }
    const double num = *rz_new;
    const double den = *rz;
    if (!isfinite(num) || num <= 0.0 || !isfinite(den) || den <= 0.0) {
        *status = 3;
        *converged = 1;
        *beta = 0.0;
        return;
    }
    const double b = num / den;
    if (!isfinite(b)) {
        *status = 4;
        *converged = 1;
        *beta = 0.0;
        return;
    }
    *beta = b;
    *rz = num;
}

template <typename Real>
__global__ void p_update_kernel(size_t n, const double* __restrict__ beta_ptr,
                                const Real* __restrict__ z, Real* __restrict__ p,
                                uint8_t pin_flags = 0u) {
    if constexpr (std::is_same_v<Real, float>) {
        const float bf = static_cast<float>(*beta_ptr);
        const bool aligned16 = (((reinterpret_cast<uintptr_t>(z) | reinterpret_cast<uintptr_t>(p)) & 15u) == 0u);
        const size_t n4 = aligned16 ? (n >> 2) : 0;
        const float4* z4 = aligned16 ? reinterpret_cast<const float4*>(z) : nullptr;
        float4* p4 = aligned16 ? reinterpret_cast<float4*>(p) : nullptr;
        for (size_t i4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
             i4 < n4; i4 += size_t(gridDim.x) * blockDim.x) {
            const float4 zv = z4[i4];
            float4 pv = p4[i4];
            pv.x = fmaf(bf, pv.x, zv.x);
            pv.y = fmaf(bf, pv.y, zv.y);
            pv.z = fmaf(bf, pv.z, zv.z);
            pv.w = fmaf(bf, pv.w, zv.w);
            if (pin_flags == 0u && i4 == 0) pv.x = 0.0f;
            p4[i4] = pv;
        }
        const size_t tail = n4 << 2;
        for (size_t i = tail + size_t(blockIdx.x) * blockDim.x + threadIdx.x;
             i < n; i += size_t(gridDim.x) * blockDim.x) {
            p[i] = (pin_flags == 0u && i == 0) ? 0.0f : fmaf(bf, p[i], z[i]);
        }
    } else {
        const Real b = static_cast<Real>(*beta_ptr);
        for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
             i < n; i += size_t(gridDim.x) * blockDim.x) {
            if (pin_flags == 0u && i == 0) p[0] = Real(0);
            else p[i] = z[i] + b * p[i];
        }
    }
}

// ============================================================================
// Self-contained GPU single-block FP64 Cholesky coarsest solver
// Single packed M x M matrix S:
//   i > k: S[k * M + i] = L[i, k]      (contiguous column k for forward solve)
//   i < k: S[k * M + i] = L[k, i]      (contiguous row k for backward solve)
//   i == k: S[k * M + k] = 1.0 / L[k, k]
// ============================================================================

template <typename Real>
__global__ void coarsest_chol_solve_kernel(
    int M, int off, const double* __restrict__ S,
    const Real* __restrict__ rhs,
    Real* __restrict__ x) {
    extern __shared__ double sh[];
    double* sx = sh;              // [M]
    double* s_val = sh + M;       // [1]
    const int tid = threadIdx.x;
    for (int i = tid; i < M; i += blockDim.x) {
        sx[i] = double(rhs[i + off]);
    }
    __syncthreads();
    for (int k = 0; k < M; ++k) {
        if (tid == 0) {
            const double yk = sx[k] * S[size_t(k) * M + k];
            sx[k] = yk;
            *s_val = yk;
        }
        __syncthreads();
        const double yk = *s_val;
        const double* col = S + size_t(k) * M;
        for (int i = k + 1 + tid; i < M; i += blockDim.x) {
            sx[i] -= col[i] * yk;
        }
        __syncthreads();
    }
    for (int k = M - 1; k >= 0; --k) {
        if (tid == 0) {
            const double xk = sx[k] * S[size_t(k) * M + k];
            sx[k] = xk;
            *s_val = xk;
        }
        __syncthreads();
        const double xk = *s_val;
        const double* row = S + size_t(k) * M;
        for (int i = tid; i < k; i += blockDim.x) {
            sx[i] -= row[i] * xk;
        }
        __syncthreads();
    }
    if (off == 1 && tid == 0) x[0] = Real(0);
    for (int i = tid; i < M; i += blockDim.x) {
        x[i + off] = static_cast<Real>(sx[i]);
    }
}

static size_t pick_z_chunk(size_t nz, size_t ny, size_t nx) {
    const size_t nxy = ((nx + BX - 1) / BX) * ((ny + BY - 1) / BY);
    // Keep enough blocks to saturate GPU SMs while maximizing Z register reuse.
    if (nz <= 16) return nz;
    if (nxy >= 2048) return std::min<size_t>(nz, 16);
    if (nxy >= 512) return std::min<size_t>(nz, 8);
    if (nxy >= 128) return std::min<size_t>(nz, 4);
    return std::min<size_t>(nz, 2);
}

static dim3 grid_3d(size_t nz, size_t ny, size_t nx, size_t z_chunk) {
    const unsigned gx = static_cast<unsigned>((nx + BX - 1) / BX);
    const unsigned gy = static_cast<unsigned>((ny + BY - 1) / BY);
    const unsigned gz = static_cast<unsigned>((nz + z_chunk - 1) / z_chunk);
    return dim3(gx, gy, gz);
}

static dim3 grid_planes(size_t nz, size_t ny, size_t nx) {
    return dim3(static_cast<unsigned>((nx + BX - 1) / BX),
                static_cast<unsigned>((ny + BY - 1) / BY),
                static_cast<unsigned>(nz));
}

static unsigned grid_1d_cap(size_t n, unsigned block = 256, unsigned max_blocks = 4096) {
    const size_t b = (n + block - 1) / block;
    return static_cast<unsigned>(std::max<size_t>(1, std::min<size_t>(max_blocks, b)));
}

static unsigned grid_1d_full(size_t n, unsigned block = 256) {
    return static_cast<unsigned>(std::max<size_t>(1, (n + block - 1) / block));
}

// ============================================================================
// GPU Level & Hierarchy
// ============================================================================

template <typename Real>
struct PairSoA {
    size_t np = 0;
    size_t nt = 0;
    size_t n_red = 0;
    size_t n_black = 0;
    DevBuf<uint64_t> idx;    // [16 * np]
    DevBuf<float> c;         // [16 * np]
    DevBuf<float> base_w;    // [np] (L0 only if huber_pairs > 0)
    DevBuf<float> w;         // [np]
    DevBuf<Real> dots;       // [np]
    DevBuf<Real> pair_diag;  // [nodes]
    // C1: Atomic-free node-to-pair transposed CSR.
    DevBuf<uint64_t> touched_nodes; // [nt]
    DevBuf<uint32_t> node_ptr;      // [nt + 1]
    DevBuf<uint32_t> pair_id;       // [nnz]
    DevBuf<float> pair_coeff;       // [nnz]
    DevBuf<uint32_t> red_tids;      // [n_red]
    DevBuf<uint32_t> black_tids;    // [n_black]
    DevBuf<Real> inv_d_touched;     // [nt]
    std::vector<uint64_t> h_idx;
    std::vector<float> h_c;
    std::vector<float> h_w;

    void release_host() {
        std::vector<uint64_t>{}.swap(h_idx);
        std::vector<float>{}.swap(h_c);
        std::vector<float>{}.swap(h_w);
    }

    void build_csr(size_t nz, size_t ny, size_t nx, uint8_t pin_flags, cudaStream_t stream) {
        if (!np) return;
        const size_t plane = ny * nx;
        const size_t nodes = nz * plane;
        std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, float>>> adj;
        adj.reserve(np * 8);
        for (size_t pi = 0; pi < np; ++pi) {
            for (int k = 0; k < 16; ++k) {
                const uint64_t col = h_idx[size_t(k) * np + pi];
                const float ck = h_c[size_t(k) * np + pi];
                if (is_pinned_1d(col, nodes, plane, pin_flags) || ck == 0.0f) continue;
                adj[col].emplace_back(static_cast<uint32_t>(pi), ck);
            }
        }
        std::vector<uint64_t> nodes_sorted;
        nodes_sorted.reserve(adj.size());
        for (const auto& kv : adj) nodes_sorted.push_back(kv.first);
        std::sort(nodes_sorted.begin(), nodes_sorted.end());
        nt = nodes_sorted.size();
        if (!nt) return;

        std::vector<uint32_t> ptr(nt + 1, 0), pids, reds, blacks;
        std::vector<float> coeffs;
        size_t nnz = 0;
        for (size_t t = 0; t < nt; ++t) nnz += adj[nodes_sorted[t]].size();
        pids.reserve(nnz);
        coeffs.reserve(nnz);
        for (size_t t = 0; t < nt; ++t) {
            const uint64_t col = nodes_sorted[t];
            const size_t z = col / plane, rem = col - z * plane, y = rem / nx, x = rem - y * nx;
            if (((x + y + z) & 1u) == 0u) reds.push_back(static_cast<uint32_t>(t));
            else blacks.push_back(static_cast<uint32_t>(t));
            for (const auto& ec : adj[col]) {
                pids.push_back(ec.first);
                coeffs.push_back(ec.second);
            }
            ptr[t + 1] = static_cast<uint32_t>(pids.size());
        }
        n_red = reds.size();
        n_black = blacks.size();
        touched_nodes.alloc(nt);
        node_ptr.alloc(nt + 1);
        pair_id.alloc(nnz);
        pair_coeff.alloc(nnz);
        inv_d_touched.alloc(nt);
        CUDA_CHECK(cudaMemcpyAsync(touched_nodes.ptr, nodes_sorted.data(), nt * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(node_ptr.ptr, ptr.data(), (nt + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        if (nnz) {
            CUDA_CHECK(cudaMemcpyAsync(pair_id.ptr, pids.data(), nnz * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(pair_coeff.ptr, coeffs.data(), nnz * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        if (n_red) {
            red_tids.alloc(n_red);
            CUDA_CHECK(cudaMemcpyAsync(red_tids.ptr, reds.data(), n_red * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        }
        if (n_black) {
            black_tids.alloc(n_black);
            CUDA_CHECK(cudaMemcpyAsync(black_tids.ptr, blacks.data(), n_black * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        }
    }

    void upload(size_t nodes, size_t ny, size_t nx, bool keep_base_w, bool keep_host_for_coarse,
                cudaStream_t stream, uint8_t pin_flags = 0u) {
        if (!np) return;
        const size_t plane = ny * nx;
        const size_t nz = nodes / plane;
        idx.alloc(16 * np);
        c.alloc(16 * np);
        w.alloc(np);
        dots.alloc(np);
        pair_diag.alloc(nodes);
        CUDA_CHECK(cudaMemcpyAsync(idx.ptr, h_idx.data(), 16 * np * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(c.ptr, h_c.data(), 16 * np * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(w.ptr, h_w.data(), np * sizeof(float), cudaMemcpyHostToDevice, stream));
        if (keep_base_w) {
            base_w.alloc(np);
            CUDA_CHECK(cudaMemcpyAsync(base_w.ptr, h_w.data(), np * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        build_csr(nz, ny, nx, pin_flags, stream);
        rebuild_diag(nodes, plane, pin_flags, stream);
        if (!keep_host_for_coarse) release_host();
    }

    void rebuild_diag(size_t nodes, size_t plane, uint8_t pin_flags, cudaStream_t stream) {
        if (!np) return;
        pair_diag.zero(stream);
        pair_build_diag_kernel<Real><<<grid_1d_full(np), 256, 0, stream>>>(
            np, nodes, plane, pin_flags, idx.ptr, c.ptr, w.ptr, pair_diag.ptr);
    }

    void rebuild_inv_d(size_t nz, size_t ny, size_t nx, size_t plane, bool explicit_edges,
                       const float* W_ext, const float* wx, const float* wy, const float* wz,
                       cudaStream_t stream) {
        if (!nt) return;
        if (explicit_edges) {
            wsm_ext::pair_csr_build_inv_d_kernel<Real, true><<<grid_1d_full(nt), 256, 0, stream>>>(
                nt, nz, ny, nx, plane, touched_nodes.ptr, nullptr, wx, wy, wz, pair_diag.ptr, inv_d_touched.ptr);
        } else {
            wsm_ext::pair_csr_build_inv_d_kernel<Real, false><<<grid_1d_full(nt), 256, 0, stream>>>(
                nt, nz, ny, nx, plane, touched_nodes.ptr, W_ext, nullptr, nullptr, nullptr, pair_diag.ptr, inv_d_touched.ptr);
        }
    }

    size_t csr_bytes() const {
        return (touched_nodes.n * sizeof(uint64_t)) +
               (node_ptr.n + pair_id.n + red_tids.n + black_tids.n) * sizeof(uint32_t) +
               pair_coeff.n * sizeof(float) + inv_d_touched.n * sizeof(Real);
    }
};

template <typename Real>
struct GpuLevel {
    size_t nz = 0, ny = 0, nx = 0, plane = 0, nodes = 0, z_chunk = 1;
    bool explicit_edges = true;
    bool is_galerkin = false;
    // L0 uses external d_W when !explicit_edges; coarse levels own wx/wy/wz (or g_diag/g_off).
    const float* W_ext = nullptr;
    DevBuf<float> wx, wy, wz;
    DevBuf<float> g_diag, g_off;  // 27-point Galerkin symmetric matrix: diag[nodes], off[13*nodes]
    DevBuf<Real> inv_diag;        // Only allocated for Jacobi smoother.
    DevBuf<Real> r, x, tmp;       // L0 aliases external buffers; tmp only when needed.
    PairSoA<Real> pairs;

    const float* wx_ptr() const { return wx.ptr; }
    const float* wy_ptr() const { return wy.ptr; }
    const float* wz_ptr() const { return wz.ptr; }
    const Real* pd_ptr() const { return pairs.pair_diag.ptr; }
};

static std::vector<double> build_and_factor_coarsest_chol(
    size_t nz, size_t ny, size_t nx,
    const std::vector<float>& wx, const std::vector<float>& wy, const std::vector<float>& wz,
    const std::vector<uint64_t>& p_idx, const std::vector<float>& p_c, const std::vector<float>& p_w, size_t np,
    uint8_t pin_flags, int& out_M, int& out_off) {
    const size_t plane = ny * nx;
    const size_t nodes = nz * plane;
    check(nodes >= 2 && nodes <= 4096, "coarsest level node count out of range");
    const int off = (pin_flags == 0u) ? 1 : 0;
    const int M = static_cast<int>(nodes - static_cast<size_t>(off));
    out_M = M;
    out_off = off;
    std::vector<double> A(size_t(M) * size_t(M), 0.0);
    auto add_edge = [&](size_t a, size_t b, double w) {
        if (w <= 0.0) return;
        const bool pa = is_pinned_1d(a, nodes, plane, pin_flags);
        const bool pb = is_pinned_1d(b, nodes, plane, pin_flags);
        if (!pa) A[size_t(a - off) * M + (a - off)] += w;
        if (!pb) A[size_t(b - off) * M + (b - off)] += w;
        if (!pa && !pb) {
            A[size_t(a - off) * M + (b - off)] -= w;
            A[size_t(b - off) * M + (a - off)] -= w;
        }
    };
    for (size_t z = 0; z < nz; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            for (size_t x = 0; x < nx; ++x) {
                const size_t i = z * plane + y * nx + x;
                if (x + 1 < nx) add_edge(i, i + 1, wx[i]);
                if (y + 1 < ny) add_edge(i, i + nx, wy[i]);
                if (z + 1 < nz) add_edge(i, i + plane, wz[i]);
            }
        }
    }
    for (size_t pi = 0; pi < np; ++pi) {
        const double wp = double(p_w[pi]);
        for (int a = 0; a < 16; ++a) {
            const uint64_t ia = p_idx[size_t(a) * np + pi];
            const double ca = double(p_c[size_t(a) * np + pi]);
            if (is_pinned_1d(ia, nodes, plane, pin_flags) || ca == 0.0) continue;
            for (int b = 0; b < 16; ++b) {
                const uint64_t ib = p_idx[size_t(b) * np + pi];
                const double cb = double(p_c[size_t(b) * np + pi]);
                if (is_pinned_1d(ib, nodes, plane, pin_flags) || cb == 0.0) continue;
                A[size_t(ia - off) * M + (ib - off)] += wp * ca * cb;
            }
        }
    }
    if (pin_flags != 0u) {
        for (size_t i = 0; i < nodes; ++i) {
            if (is_pinned_1d(i, nodes, plane, pin_flags)) {
                A[i * M + i] = 1.0;
            }
        }
    }
    // In-place lower Cholesky A = L L^T.
    std::vector<double> L(size_t(M) * size_t(M), 0.0);
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[size_t(i) * M + j];
            for (int k = 0; k < j; ++k) {
                s -= L[size_t(i) * M + k] * L[size_t(j) * M + k];
            }
            if (i == j) {
                check(s > 0.0 && std::isfinite(s), "coarsest matrix is not SPD in Cholesky");
                L[size_t(i) * M + j] = std::sqrt(s);
            } else {
                L[size_t(i) * M + j] = s / L[size_t(j) * M + j];
            }
        }
    }
    // Pack into symmetric S: S[k*M+i] = L[i,k] (i>k), S[k*M+i] = L[k,i] (i<k), S[k*M+k] = 1/L[k,k].
    std::vector<double> S(size_t(M) * size_t(M), 0.0);
    for (int k = 0; k < M; ++k) {
        S[size_t(k) * M + k] = 1.0 / L[size_t(k) * M + k];
        for (int i = k + 1; i < M; ++i) {
            const double v = L[size_t(i) * M + k];
            S[size_t(k) * M + i] = v;
            S[size_t(i) * M + k] = v;
        }
    }
    return S;
}

template <typename Real>
__global__ void fmg_restrict_trilin_kernel(
    size_t fnz, size_t fny, size_t fnx, size_t fpl,
    size_t cnz, size_t cny, size_t cnx, size_t cpl,
    Real sz, Real sy, Real sx, uint8_t pin_flags,
    const Real* __restrict__ bf, Real* __restrict__ bc) {
    const size_t fx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t fy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t fz = size_t(blockIdx.z);
    if (fx >= fnx || fy >= fny || fz >= fnz) return;
    const size_t fi = fz * fpl + fy * fnx + fx;
    if (is_pinned_node(fz, fnz, fi, pin_flags)) return;
    const Real v = bf[fi];
    if (v == Real(0)) return;
    const Real gz = Real(fz) * sz, gy = Real(fy) * sy, gx = Real(fx) * sx;
    const size_t z0 = (cnz > 1) ? min(cnz - 2, size_t(gz)) : 0, z1 = min(cnz - 1, z0 + 1);
    const size_t y0 = (cny > 1) ? min(cny - 2, size_t(gy)) : 0, y1 = min(cny - 1, y0 + 1);
    const size_t x0 = (cnx > 1) ? min(cnx - 2, size_t(gx)) : 0, x1 = min(cnx - 1, x0 + 1);
    const Real tz = (z0 == z1) ? Real(0) : (gz - Real(z0));
    const Real ty = (y0 == y1) ? Real(0) : (gy - Real(y0));
    const Real tx = (x0 == x1) ? Real(0) : (gx - Real(x0));
    auto add_c = [&](size_t cz, size_t cy, size_t cx, Real wt) {
        const size_t ci = cz * cpl + cy * cnx + cx;
        if (!is_pinned_node(cz, cnz, ci, pin_flags)) atomicAdd(&bc[ci], v * wt);
    };
    add_c(z0, y0, x0, (Real(1)-tz)*(Real(1)-ty)*(Real(1)-tx));
    if (x1 != x0) add_c(z0, y0, x1, (Real(1)-tz)*(Real(1)-ty)*tx);
    if (y1 != y0) {
        add_c(z0, y1, x0, (Real(1)-tz)*ty*(Real(1)-tx));
        if (x1 != x0) add_c(z0, y1, x1, (Real(1)-tz)*ty*tx);
    }
    if (z1 != z0) {
        add_c(z1, y0, x0, tz*(Real(1)-ty)*(Real(1)-tx));
        if (x1 != x0) add_c(z1, y0, x1, tz*(Real(1)-ty)*tx);
        if (y1 != y0) {
            add_c(z1, y1, x0, tz*ty*(Real(1)-tx));
            if (x1 != x0) add_c(z1, y1, x1, tz*ty*tx);
        }
    }
}

template <typename Real>
struct CudaMGHierarchy {
    std::vector<GpuLevel<Real>> lvls;
    DevBuf<double> coarsest_S;
    int coarsest_M = 0;
    int coarsest_off = 1;
    uint8_t pin_flags = 0u;
    bool use_rbgs = true;
    bool use_galerkin = false;
    int vcycle_sweeps = 1;
    cudaStream_t stream = nullptr;

    void launch_matvec(size_t lv, const Real* x_ptr, Real* y_ptr, double* dot_out = nullptr) const {
        const GpuLevel<Real>& L = lvls[lv];
        const dim3 gr = grid_3d(L.nz, L.ny, L.nx, L.z_chunk);
        const dim3 bl(BX, BY, 1);
        if (L.explicit_edges) {
            if (dot_out) {
                matvec_dot_kernel<Real, true, true><<<gr, bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                    nullptr, L.wx_ptr(), L.wy_ptr(), L.wz_ptr(), x_ptr, y_ptr, dot_out, pin_flags);
            } else {
                matvec_dot_kernel<Real, true, false><<<gr, bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                    nullptr, L.wx_ptr(), L.wy_ptr(), L.wz_ptr(), x_ptr, y_ptr, nullptr, pin_flags);
            }
        } else {
            if (dot_out) {
                matvec_dot_kernel<Real, false, true><<<gr, bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                    L.W_ext, nullptr, nullptr, nullptr, x_ptr, y_ptr, dot_out, pin_flags);
            } else {
                matvec_dot_kernel<Real, false, false><<<gr, bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                    L.W_ext, nullptr, nullptr, nullptr, x_ptr, y_ptr, nullptr, pin_flags);
            }
        }
        if (L.pairs.np > 0) {
            if (L.pairs.nt > 0) {
                pair_compute_dots_kernel<Real, -1><<<grid_1d_full(L.pairs.np), 256, 0, stream>>>(
                    L.pairs.np, L.nx, L.ny, L.plane, L.pairs.idx.ptr, L.pairs.c.ptr,
                    L.pairs.w.ptr, x_ptr, L.pairs.dots.ptr);
                wsm_ext::pair_csr_gather_add_dot_kernel<Real><<<grid_1d_cap(L.pairs.nt), 256, 0, stream>>>(
                    L.pairs.nt, L.pairs.touched_nodes.ptr, L.pairs.node_ptr.ptr,
                    L.pairs.pair_id.ptr, L.pairs.pair_coeff.ptr, L.pairs.dots.ptr,
                    x_ptr, y_ptr, dot_out);
            } else {
                pair_matvec_add_kernel<Real><<<grid_1d_full(L.pairs.np), 256, 0, stream>>>(
                    L.pairs.np, L.nodes, L.plane, pin_flags, L.pairs.idx.ptr, L.pairs.c.ptr,
                    L.pairs.w.ptr, x_ptr, y_ptr);
            }
        }
    }

    template <int Color, bool ZeroInit, bool AccumRZ>
    void launch_rbgs_color(size_t lv, const Real* b_ptr, Real* x_ptr, double* rz_out) const {
        const GpuLevel<Real>& L = lvls[lv];
        const dim3 gr = grid_3d(L.nz, L.ny, L.nx, L.z_chunk);
        const dim3 bl(BX, BY, 1);
        const bool has_p = (L.pairs.np > 0);
        const bool use_csr = (has_p && L.pairs.nt > 0);
        if (has_p && !ZeroInit) {
            pair_compute_dots_kernel<Real, -1><<<grid_1d_full(L.pairs.np), 256, 0, stream>>>(
                L.pairs.np, L.nx, L.ny, L.plane, L.pairs.idx.ptr, L.pairs.c.ptr,
                L.pairs.w.ptr, x_ptr, L.pairs.dots.ptr);
        }
        if (L.explicit_edges) {
            if (has_p) {
                if constexpr (AccumRZ) {
                    if (use_csr) {
                        rbgs_sweep_kernel<Real, true, Color, ZeroInit, true, true><<<gr, bl, 0, stream>>>(
                            L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                            nullptr, L.wx_ptr(), L.wy_ptr(), L.wz_ptr(), L.pd_ptr(), b_ptr, x_ptr, rz_out, pin_flags);
                    } else {
                        rbgs_sweep_kernel<Real, true, Color, ZeroInit, true, false><<<gr, bl, 0, stream>>>(
                            L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                            nullptr, L.wx_ptr(), L.wy_ptr(), L.wz_ptr(), L.pd_ptr(), b_ptr, x_ptr, nullptr, pin_flags);
                    }
                } else {
                    rbgs_sweep_kernel<Real, true, Color, ZeroInit, true, false><<<gr, bl, 0, stream>>>(
                        L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                        nullptr, L.wx_ptr(), L.wy_ptr(), L.wz_ptr(), L.pd_ptr(), b_ptr, x_ptr, nullptr, pin_flags);
                }
            } else {
                rbgs_sweep_kernel<Real, true, Color, ZeroInit, false, AccumRZ><<<gr, bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                    nullptr, L.wx_ptr(), L.wy_ptr(), L.wz_ptr(), nullptr, b_ptr, x_ptr, rz_out, pin_flags);
            }
        } else {
            if (has_p) {
                if constexpr (AccumRZ) {
                    if (use_csr) {
                        rbgs_sweep_kernel<Real, false, Color, ZeroInit, true, true><<<gr, bl, 0, stream>>>(
                            L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                            L.W_ext, nullptr, nullptr, nullptr, L.pd_ptr(), b_ptr, x_ptr, rz_out, pin_flags);
                    } else {
                        rbgs_sweep_kernel<Real, false, Color, ZeroInit, true, false><<<gr, bl, 0, stream>>>(
                            L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                            L.W_ext, nullptr, nullptr, nullptr, L.pd_ptr(), b_ptr, x_ptr, nullptr, pin_flags);
                    }
                } else {
                    rbgs_sweep_kernel<Real, false, Color, ZeroInit, true, false><<<gr, bl, 0, stream>>>(
                        L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                        L.W_ext, nullptr, nullptr, nullptr, L.pd_ptr(), b_ptr, x_ptr, nullptr, pin_flags);
                }
            } else {
                rbgs_sweep_kernel<Real, false, Color, ZeroInit, false, AccumRZ><<<gr, bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                    L.W_ext, nullptr, nullptr, nullptr, nullptr, b_ptr, x_ptr, rz_out, pin_flags);
            }
        }
        if (has_p && !ZeroInit) {
            if (use_csr) {
                const size_t nc = (Color == 0) ? L.pairs.n_red : L.pairs.n_black;
                const uint32_t* ctids = (Color == 0) ? L.pairs.red_tids.ptr : L.pairs.black_tids.ptr;
                if (nc > 0) {
                    wsm_ext::pair_csr_rbgs_add_kernel<Real><<<grid_1d_cap(nc), 256, 0, stream>>>(
                        nc, ctids, L.pairs.touched_nodes.ptr, L.pairs.node_ptr.ptr,
                        L.pairs.pair_id.ptr, L.pairs.pair_coeff.ptr, L.pairs.dots.ptr,
                        L.pairs.inv_d_touched.ptr, b_ptr, x_ptr, AccumRZ ? rz_out : nullptr);
                }
            } else if (L.explicit_edges) {
                pair_rbgs_scatter_kernel<Real, true, Color><<<grid_1d_full(L.pairs.np), 256, 0, stream>>>(
                    L.pairs.np, L.nz, L.ny, L.nx, L.plane, pin_flags, L.pairs.idx.ptr, L.pairs.c.ptr,
                    L.pairs.dots.ptr, nullptr, L.wx_ptr(), L.wy_ptr(), L.wz_ptr(), L.pd_ptr(), x_ptr);
            } else {
                pair_rbgs_scatter_kernel<Real, false, Color><<<grid_1d_full(L.pairs.np), 256, 0, stream>>>(
                    L.pairs.np, L.nz, L.ny, L.nx, L.plane, pin_flags, L.pairs.idx.ptr, L.pairs.c.ptr,
                    L.pairs.dots.ptr, L.W_ext, nullptr, nullptr, nullptr, L.pd_ptr(), x_ptr);
            }
        }
    }

    void launch_rbgs_pre_black_from_red(size_t lv, const Real* b_ptr, Real* x_ptr) const {
        const GpuLevel<Real>& L = lvls[lv];
        const dim3 gr = grid_3d(L.nz, L.ny, L.nx, L.z_chunk);
        const dim3 bl(BX, BY, 1);
        const bool has_p = (L.pairs.np > 0);
        const bool use_csr = (has_p && L.pairs.nt > 0);
        if (has_p) {
            pair_compute_dots_kernel<Real, 0><<<grid_1d_full(L.pairs.np), 256, 0, stream>>>(
                L.pairs.np, L.nx, L.ny, L.plane, L.pairs.idx.ptr, L.pairs.c.ptr,
                L.pairs.w.ptr, x_ptr, L.pairs.dots.ptr);
        }
        if (L.explicit_edges) {
            if (has_p) {
                rbgs_sweep_kernel<Real, true, 1, false, true, false, true><<<gr, bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                    nullptr, L.wx_ptr(), L.wy_ptr(), L.wz_ptr(), L.pd_ptr(), b_ptr, x_ptr, nullptr, pin_flags);
                if (use_csr && L.pairs.n_black > 0) {
                    wsm_ext::pair_csr_rbgs_add_kernel<Real><<<grid_1d_cap(L.pairs.n_black), 256, 0, stream>>>(
                        L.pairs.n_black, L.pairs.black_tids.ptr, L.pairs.touched_nodes.ptr, L.pairs.node_ptr.ptr,
                        L.pairs.pair_id.ptr, L.pairs.pair_coeff.ptr, L.pairs.dots.ptr,
                        L.pairs.inv_d_touched.ptr, b_ptr, x_ptr, nullptr);
                } else if (!use_csr) {
                    pair_rbgs_scatter_kernel<Real, true, 1><<<grid_1d_full(L.pairs.np), 256, 0, stream>>>(
                        L.pairs.np, L.nz, L.ny, L.nx, L.plane, pin_flags, L.pairs.idx.ptr, L.pairs.c.ptr,
                        L.pairs.dots.ptr, nullptr, L.wx_ptr(), L.wy_ptr(), L.wz_ptr(), L.pd_ptr(), x_ptr);
                }
            } else {
                rbgs_sweep_kernel<Real, true, 1, false, false, false><<<gr, bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                    nullptr, L.wx_ptr(), L.wy_ptr(), L.wz_ptr(), nullptr, b_ptr, x_ptr, nullptr, pin_flags);
            }
        } else {
            if (has_p) {
                rbgs_sweep_kernel<Real, false, 1, false, true, false, true><<<gr, bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                    L.W_ext, nullptr, nullptr, nullptr, L.pd_ptr(), b_ptr, x_ptr, nullptr, pin_flags);
                if (use_csr && L.pairs.n_black > 0) {
                    wsm_ext::pair_csr_rbgs_add_kernel<Real><<<grid_1d_cap(L.pairs.n_black), 256, 0, stream>>>(
                        L.pairs.n_black, L.pairs.black_tids.ptr, L.pairs.touched_nodes.ptr, L.pairs.node_ptr.ptr,
                        L.pairs.pair_id.ptr, L.pairs.pair_coeff.ptr, L.pairs.dots.ptr,
                        L.pairs.inv_d_touched.ptr, b_ptr, x_ptr, nullptr);
                } else if (!use_csr) {
                    pair_rbgs_scatter_kernel<Real, false, 1><<<grid_1d_full(L.pairs.np), 256, 0, stream>>>(
                        L.pairs.np, L.nz, L.ny, L.nx, L.plane, pin_flags, L.pairs.idx.ptr, L.pairs.c.ptr,
                        L.pairs.dots.ptr, L.W_ext, nullptr, nullptr, nullptr, L.pd_ptr(), x_ptr);
                }
            } else {
                rbgs_sweep_kernel<Real, false, 1, false, false, false><<<gr, bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                    L.W_ext, nullptr, nullptr, nullptr, nullptr, b_ptr, x_ptr, nullptr, pin_flags);
            }
        }
    }

    bool can_fuse_rz_l0() const {
        return vcycle_sweeps == 1 && lvls[0].pairs.np == 0 && !use_galerkin;
    }

    void launch_vcycle(size_t lv, const Real* b_ptr, Real* x_ptr, double* fuse_rz_out = nullptr) const {
        const GpuLevel<Real>& L = lvls[lv];
        if (lv + 1 == lvls.size()) {
            const int sh_bytes = (coarsest_M + 1) * static_cast<int>(sizeof(double));
            const int tpb = std::min(512, std::max(64, ((coarsest_M + 31) / 32) * 32));
            coarsest_chol_solve_kernel<Real><<<1, tpb, sh_bytes, stream>>>(
                coarsest_M, coarsest_off, coarsest_S.ptr, b_ptr, x_ptr);
            return;
        }
        const GpuLevel<Real>& C = lvls[lv + 1];
        const int sweeps = (lv >= 2) ? std::max(vcycle_sweeps, 2) : vcycle_sweeps;
        const bool has_p = (L.pairs.np > 0);
        const dim3 bl(BX, BY, 1);
        const dim3 gp = grid_planes(L.nz, L.ny, L.nx);

        if (L.is_galerkin) {
            for (int s = 0; s < sweeps; ++s) {
                for (int c = 0; c < 8; ++c) {
                    if (s == 0 && c == 0) {
                        wsm_ext::galerkin_8color_gs_kernel<Real, true><<<gp, bl, 0, stream>>>(
                            L.nz, L.ny, L.nx, L.plane, L.nodes, c,
                            L.g_diag.ptr, L.g_off.ptr, has_p ? L.pd_ptr() : nullptr, b_ptr, x_ptr);
                    } else {
                        wsm_ext::galerkin_8color_gs_kernel<Real, false><<<gp, bl, 0, stream>>>(
                            L.nz, L.ny, L.nx, L.plane, L.nodes, c,
                            L.g_diag.ptr, L.g_off.ptr, has_p ? L.pd_ptr() : nullptr, b_ptr, x_ptr);
                    }
                }
            }
            CUDA_CHECK(cudaMemsetAsync(C.r.ptr, 0, C.nodes * sizeof(Real), stream));
            wsm_ext::galerkin_res_restrict_27pt_kernel<Real><<<gp, bl, 0, stream>>>(
                L.nz, L.ny, L.nx, L.plane, L.nodes, C.nz, C.ny, C.nx, C.plane,
                L.g_diag.ptr, L.g_off.ptr, b_ptr, x_ptr, C.r.ptr);
            launch_vcycle(lv + 1, C.r.ptr, C.x.ptr, nullptr);
            wsm_ext::galerkin_prolong_add_kernel<Real><<<gp, bl, 0, stream>>>(
                L.nz, L.ny, L.nx, L.plane, C.nz, C.ny, C.nx, C.plane, C.x.ptr, x_ptr);
            for (int s = 0; s < sweeps; ++s) {
                for (int c = 7; c >= 0; --c) {
                    wsm_ext::galerkin_8color_gs_kernel<Real, false><<<gp, bl, 0, stream>>>(
                        L.nz, L.ny, L.nx, L.plane, L.nodes, c,
                        L.g_diag.ptr, L.g_off.ptr, has_p ? L.pd_ptr() : nullptr, b_ptr, x_ptr);
                }
            }
            return;
        }

        if (C.is_galerkin) {
            if (use_rbgs) {
                launch_rbgs_color<0, true, false>(lv, b_ptr, x_ptr, nullptr);
                launch_rbgs_pre_black_from_red(lv, b_ptr, x_ptr);
                for (int s = 1; s < sweeps; ++s) {
                    launch_rbgs_color<0, false, false>(lv, b_ptr, x_ptr, nullptr);
                    launch_rbgs_color<1, false, false>(lv, b_ptr, x_ptr, nullptr);
                }
            } else {
                jacobi_init_kernel<Real><<<grid_1d_full(L.nodes), 256, 0, stream>>>(
                    L.nodes, L.plane, pin_flags, L.inv_diag.ptr, b_ptr, x_ptr);
                for (int s = 1; s < sweeps; ++s) {
                    launch_matvec(lv, x_ptr, L.tmp.ptr, nullptr);
                    jacobi_update_kernel<Real><<<grid_1d_full(L.nodes), 256, 0, stream>>>(
                        L.nodes, L.plane, pin_flags, L.inv_diag.ptr, b_ptr, L.tmp.ptr, x_ptr);
                }
            }
            CUDA_CHECK(cudaMemsetAsync(C.r.ptr, 0, C.nodes * sizeof(Real), stream));
            if (L.explicit_edges) {
                wsm_ext::galerkin_res_restrict_7pt_kernel<Real, true><<<gp, bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, C.nz, C.ny, C.nx, C.plane,
                    nullptr, L.wx_ptr(), L.wy_ptr(), L.wz_ptr(), b_ptr, x_ptr, C.r.ptr);
            } else {
                wsm_ext::galerkin_res_restrict_7pt_kernel<Real, false><<<gp, bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, C.nz, C.ny, C.nx, C.plane,
                    L.W_ext, nullptr, nullptr, nullptr, b_ptr, x_ptr, C.r.ptr);
            }
            launch_vcycle(lv + 1, C.r.ptr, C.x.ptr, nullptr);
            wsm_ext::galerkin_prolong_add_kernel<Real><<<gp, bl, 0, stream>>>(
                L.nz, L.ny, L.nx, L.plane, C.nz, C.ny, C.nx, C.plane, C.x.ptr, x_ptr);
            if (use_rbgs) {
                for (int s = 0; s < sweeps; ++s) {
                    launch_rbgs_color<1, false, false>(lv, b_ptr, x_ptr, nullptr);
                    launch_rbgs_color<0, false, false>(lv, b_ptr, x_ptr, nullptr);
                }
            } else {
                for (int s = 0; s < sweeps; ++s) {
                    launch_matvec(lv, x_ptr, L.tmp.ptr, nullptr);
                    jacobi_update_kernel<Real><<<grid_1d_full(L.nodes), 256, 0, stream>>>(
                        L.nodes, L.plane, pin_flags, L.inv_diag.ptr, b_ptr, L.tmp.ptr, x_ptr);
                }
            }
            return;
        }

        const bool single_pre_rbgs = (use_rbgs && sweeps == 1 && !has_p);
        const bool red_only_prolong = (use_rbgs && !has_p);
        const bool single_fused_jacobi = (!use_rbgs && sweeps == 1 && !has_p);
        Real* work_x = single_fused_jacobi ? L.tmp.ptr : x_ptr;

        if (use_rbgs) {
            // Pre-smooth: Red -> Black (first Red uses ZeroInit = true!).
            // Note: Pre-sweep Black for has_p uses Red-only pair dots since x_B is still 0.
            launch_rbgs_color<0, true, false>(lv, b_ptr, x_ptr, nullptr);
            launch_rbgs_pre_black_from_red(lv, b_ptr, x_ptr);
            for (int s = 1; s < sweeps; ++s) {
                launch_rbgs_color<0, false, false>(lv, b_ptr, x_ptr, nullptr);
                launch_rbgs_color<1, false, false>(lv, b_ptr, x_ptr, nullptr);
            }
        } else {
            // Symmetric damped Jacobi pre-smooth.
            jacobi_init_kernel<Real><<<grid_1d_full(L.nodes), 256, 0, stream>>>(
                L.nodes, L.plane, pin_flags, L.inv_diag.ptr, b_ptr, work_x);
            for (int s = 1; s < sweeps; ++s) {
                launch_matvec(lv, x_ptr, L.tmp.ptr, nullptr);
                jacobi_update_kernel<Real><<<grid_1d_full(L.nodes), 256, 0, stream>>>(
                    L.nodes, L.plane, pin_flags, L.inv_diag.ptr, b_ptr, L.tmp.ptr, x_ptr);
            }
        }

        // Fused residual + trilinear restriction into C.r.
        CUDA_CHECK(cudaMemsetAsync(C.r.ptr, 0, C.nodes * sizeof(Real), stream));
        const double sz_d = (L.nz > 1) ? double(C.nz - 1) / double(L.nz - 1) : 0.0;
        const double sy_d = (L.ny > 1) ? double(C.ny - 1) / double(L.ny - 1) : 0.0;
        const double sx_d = (L.nx > 1) ? double(C.nx - 1) / double(L.nx - 1) : 0.0;
        const Real sz = static_cast<Real>(sz_d);
        const Real sy = static_cast<Real>(sy_d);
        const Real sx = static_cast<Real>(sx_d);
        const dim3 gr = grid_3d(L.nz, L.ny, L.nx, L.z_chunk);
        if (L.explicit_edges) {
            if (single_pre_rbgs) {
                residual_restrict_kernel<Real, true, true><<<gr, bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, L.z_chunk, C.nz, C.ny, C.nx, C.plane, sz, sy, sx,
                    nullptr, L.wx_ptr(), L.wy_ptr(), L.wz_ptr(), b_ptr, work_x, C.r.ptr, pin_flags);
            } else {
                residual_restrict_kernel<Real, true, false><<<gr, bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, L.z_chunk, C.nz, C.ny, C.nx, C.plane, sz, sy, sx,
                    nullptr, L.wx_ptr(), L.wy_ptr(), L.wz_ptr(), b_ptr, work_x, C.r.ptr, pin_flags);
            }
        } else {
            if (single_pre_rbgs) {
                residual_restrict_kernel<Real, false, true><<<gr, bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, L.z_chunk, C.nz, C.ny, C.nx, C.plane, sz, sy, sx,
                    L.W_ext, nullptr, nullptr, nullptr, b_ptr, work_x, C.r.ptr, pin_flags);
            } else {
                residual_restrict_kernel<Real, false, false><<<gr, bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, L.z_chunk, C.nz, C.ny, C.nx, C.plane, sz, sy, sx,
                    L.W_ext, nullptr, nullptr, nullptr, b_ptr, work_x, C.r.ptr, pin_flags);
            }
        }
        if (has_p) {
            pair_residual_restrict_kernel<Real><<<grid_1d_full(L.pairs.np), 256, 0, stream>>>(
                L.pairs.np, L.nz, L.ny, L.nx, L.plane, C.nz, C.ny, C.nx, C.plane, sz_d, sy_d, sx_d,
                pin_flags, L.pairs.idx.ptr, L.pairs.c.ptr, L.pairs.w.ptr, x_ptr, C.r.ptr);
        }

        // Recurse.
        launch_vcycle(lv + 1, C.r.ptr, C.x.ptr, nullptr);

        // Prolongate and post-smooth (Black -> Red for exact symmetry).
        if (red_only_prolong) {
            // Exact Schur-delta prolongation + first Post-smooth Black (never reads x_R or writes (P x_c)_R).
            const bool acc0 = (fuse_rz_out != nullptr && lv == 0 && sweeps == 1);
            if (L.explicit_edges) {
                if (acc0) {
                    rbgs_prolong_black_delta_kernel<Real, true, true><<<gr, bl, 0, stream>>>(
                        L.nz, L.ny, L.nx, L.plane, L.z_chunk, C.nz, C.ny, C.nx, C.plane, sz, sy, sx,
                        nullptr, L.wx_ptr(), L.wy_ptr(), L.wz_ptr(), C.x.ptr, b_ptr, x_ptr, fuse_rz_out, pin_flags);
                } else {
                    rbgs_prolong_black_delta_kernel<Real, true, false><<<gr, bl, 0, stream>>>(
                        L.nz, L.ny, L.nx, L.plane, L.z_chunk, C.nz, C.ny, C.nx, C.plane, sz, sy, sx,
                        nullptr, L.wx_ptr(), L.wy_ptr(), L.wz_ptr(), C.x.ptr, b_ptr, x_ptr, nullptr, pin_flags);
                }
            } else {
                if (acc0) {
                    rbgs_prolong_black_delta_kernel<Real, false, true><<<gr, bl, 0, stream>>>(
                        L.nz, L.ny, L.nx, L.plane, L.z_chunk, C.nz, C.ny, C.nx, C.plane, sz, sy, sx,
                        L.W_ext, nullptr, nullptr, nullptr, C.x.ptr, b_ptr, x_ptr, fuse_rz_out, pin_flags);
                } else {
                    rbgs_prolong_black_delta_kernel<Real, false, false><<<gr, bl, 0, stream>>>(
                        L.nz, L.ny, L.nx, L.plane, L.z_chunk, C.nz, C.ny, C.nx, C.plane, sz, sy, sx,
                        L.W_ext, nullptr, nullptr, nullptr, C.x.ptr, b_ptr, x_ptr, nullptr, pin_flags);
                }
            }
            if (acc0) launch_rbgs_color<0, false, true>(lv, b_ptr, x_ptr, fuse_rz_out);
            else      launch_rbgs_color<0, false, false>(lv, b_ptr, x_ptr, nullptr);
            for (int s = 1; s < sweeps; ++s) {
                const bool acc = (fuse_rz_out != nullptr && lv == 0 && s + 1 == sweeps);
                if (acc) {
                    launch_rbgs_color<1, false, true>(lv, b_ptr, x_ptr, fuse_rz_out);
                    launch_rbgs_color<0, false, true>(lv, b_ptr, x_ptr, fuse_rz_out);
                } else {
                    launch_rbgs_color<1, false, false>(lv, b_ptr, x_ptr, nullptr);
                    launch_rbgs_color<0, false, false>(lv, b_ptr, x_ptr, nullptr);
                }
            }
        } else if (single_fused_jacobi) {
            prolong_add_trilin_kernel<Real, false><<<gp, bl, 0, stream>>>(
                L.nz, L.ny, L.nx, L.plane, C.nz, C.ny, C.nx, C.plane, sz, sy, sx, C.x.ptr, L.tmp.ptr, pin_flags);
            const bool acc0 = (fuse_rz_out != nullptr && lv == 0);
            if (L.explicit_edges) {
                if (acc0) {
                    jacobi_post_kernel<Real, true, true><<<gr, bl, 0, stream>>>(
                        L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                        nullptr, L.wx_ptr(), L.wy_ptr(), L.wz_ptr(),
                        L.inv_diag.ptr, b_ptr, L.tmp.ptr, x_ptr, fuse_rz_out, pin_flags);
                } else {
                    jacobi_post_kernel<Real, true, false><<<gr, bl, 0, stream>>>(
                        L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                        nullptr, L.wx_ptr(), L.wy_ptr(), L.wz_ptr(),
                        L.inv_diag.ptr, b_ptr, L.tmp.ptr, x_ptr, nullptr, pin_flags);
                }
            } else {
                if (acc0) {
                    jacobi_post_kernel<Real, false, true><<<gr, bl, 0, stream>>>(
                        L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                        L.W_ext, nullptr, nullptr, nullptr,
                        L.inv_diag.ptr, b_ptr, L.tmp.ptr, x_ptr, fuse_rz_out, pin_flags);
                } else {
                    jacobi_post_kernel<Real, false, false><<<gr, bl, 0, stream>>>(
                        L.nz, L.ny, L.nx, L.plane, L.z_chunk,
                        L.W_ext, nullptr, nullptr, nullptr,
                        L.inv_diag.ptr, b_ptr, L.tmp.ptr, x_ptr, nullptr, pin_flags);
                }
            }
        } else {
            prolong_add_trilin_kernel<Real, false><<<gp, bl, 0, stream>>>(
                L.nz, L.ny, L.nx, L.plane, C.nz, C.ny, C.nx, C.plane, sz, sy, sx, C.x.ptr, x_ptr, pin_flags);
            if (use_rbgs) {
                for (int s = 0; s < sweeps; ++s) {
                    launch_rbgs_color<1, false, false>(lv, b_ptr, x_ptr, nullptr);
                    launch_rbgs_color<0, false, false>(lv, b_ptr, x_ptr, nullptr);
                }
            } else {
                for (int s = 0; s < sweeps; ++s) {
                    launch_matvec(lv, x_ptr, L.tmp.ptr, nullptr);
                    jacobi_update_kernel<Real><<<grid_1d_full(L.nodes), 256, 0, stream>>>(
                        L.nodes, L.plane, pin_flags, L.inv_diag.ptr, b_ptr, L.tmp.ptr, x_ptr);
                }
            }
        }
    }

    void launch_fmg_init(const Real* b_l0, Real* x_l0) const {
        if (lvls.size() <= 1) {
            launch_vcycle(0, b_l0, x_l0, nullptr);
            return;
        }
        const dim3 bl(BX, BY, 1);
        for (size_t lv = 0; lv + 1 < lvls.size(); ++lv) {
            const GpuLevel<Real>& L = lvls[lv];
            const GpuLevel<Real>& C = lvls[lv + 1];
            const Real* src_b = (lv == 0) ? b_l0 : L.r.ptr;
            CUDA_CHECK(cudaMemsetAsync(C.r.ptr, 0, C.nodes * sizeof(Real), stream));
            if (C.is_galerkin) {
                wsm_ext::restrict_vec_gal_kernel<Real><<<grid_planes(L.nz, L.ny, L.nx), bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, C.nz, C.ny, C.nx, C.plane, src_b, C.r.ptr);
            } else {
                const Real sz = static_cast<Real>((L.nz > 1) ? double(C.nz - 1) / double(L.nz - 1) : 0.0);
                const Real sy = static_cast<Real>((L.ny > 1) ? double(C.ny - 1) / double(L.ny - 1) : 0.0);
                const Real sx = static_cast<Real>((L.nx > 1) ? double(C.nx - 1) / double(L.nx - 1) : 0.0);
                fmg_restrict_trilin_kernel<Real><<<grid_planes(L.nz, L.ny, L.nx), bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, C.nz, C.ny, C.nx, C.plane, sz, sy, sx, pin_flags, src_b, C.r.ptr);
            }
        }
        {
            const GpuLevel<Real>& CL = lvls.back();
            const int sh_bytes = (coarsest_M + 1) * static_cast<int>(sizeof(double));
            const int tpb = std::min(512, std::max(64, ((coarsest_M + 31) / 32) * 32));
            coarsest_chol_solve_kernel<Real><<<1, tpb, sh_bytes, stream>>>(
                coarsest_M, coarsest_off, coarsest_S.ptr, CL.r.ptr, CL.x.ptr);
        }
        for (size_t idx = lvls.size() - 1; idx > 0; --idx) {
            const size_t lv = idx - 1;
            const GpuLevel<Real>& L = lvls[lv];
            const GpuLevel<Real>& C = lvls[lv + 1];
            const Real* b_cur = (lv == 0) ? b_l0 : L.r.ptr;
            Real* x_cur = (lv == 0) ? x_l0 : L.x.ptr;
            CUDA_CHECK(cudaMemsetAsync(x_cur, 0, L.nodes * sizeof(Real), stream));
            const dim3 gp = grid_planes(L.nz, L.ny, L.nx);
            if (C.is_galerkin) {
                wsm_ext::galerkin_prolong_add_kernel<Real><<<gp, bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, C.nz, C.ny, C.nx, C.plane, C.x.ptr, x_cur);
            } else {
                const Real sz = static_cast<Real>((L.nz > 1) ? double(C.nz - 1) / double(L.nz - 1) : 0.0);
                const Real sy = static_cast<Real>((L.ny > 1) ? double(C.ny - 1) / double(L.ny - 1) : 0.0);
                const Real sx = static_cast<Real>((L.nx > 1) ? double(C.nx - 1) / double(L.nx - 1) : 0.0);
                prolong_add_trilin_kernel<Real, false><<<gp, bl, 0, stream>>>(
                    L.nz, L.ny, L.nx, L.plane, C.nz, C.ny, C.nx, C.plane, sz, sy, sx, C.x.ptr, x_cur, pin_flags);
            }
            if (L.is_galerkin) {
                for (int s = 0; s < 2; ++s) {
                    for (int c = 0; c < 8; ++c) {
                        wsm_ext::galerkin_8color_gs_kernel<Real, false><<<gp, bl, 0, stream>>>(
                            L.nz, L.ny, L.nx, L.plane, L.nodes, c,
                            L.g_diag.ptr, L.g_off.ptr, (L.pairs.np > 0) ? L.pd_ptr() : nullptr, b_cur, x_cur);
                    }
                    for (int c = 7; c >= 0; --c) {
                        wsm_ext::galerkin_8color_gs_kernel<Real, false><<<gp, bl, 0, stream>>>(
                            L.nz, L.ny, L.nx, L.plane, L.nodes, c,
                            L.g_diag.ptr, L.g_off.ptr, (L.pairs.np > 0) ? L.pd_ptr() : nullptr, b_cur, x_cur);
                    }
                }
            } else if (use_rbgs) {
                for (int s = 0; s < 2; ++s) {
                    launch_rbgs_color<1, false, false>(lv, b_cur, x_cur, nullptr);
                    launch_rbgs_color<0, false, false>(lv, b_cur, x_cur, nullptr);
                }
            } else {
                for (int s = 0; s < 2; ++s) {
                    launch_matvec(lv, x_cur, L.tmp.ptr, nullptr);
                    jacobi_update_kernel<Real><<<grid_1d_full(L.nodes), 256, 0, stream>>>(
                        L.nodes, L.plane, pin_flags, L.inv_diag.ptr, b_cur, L.tmp.ptr, x_cur);
                }
            }
        }
    }

    void build_coarse_levels(
        const SolverConfig& cfg,
        const std::vector<PairRec>& raw_pairs,
        const std::vector<float>* l0_pair_weights,
        cudaStream_t st) {
        stream = st;
        use_rbgs = (cfg.smoother == "rbgs");
        use_galerkin = (cfg.coarsen == "galerkin" && raw_pairs.empty() && pin_flags == 0u);
        vcycle_sweeps = cfg.vcycle_sweeps;
        lvls.resize(1);
        GpuLevel<Real>& L0 = lvls[0];
        if (L0.pairs.np > 0) {
            L0.pairs.rebuild_inv_d(L0.nz, L0.ny, L0.nx, L0.plane, L0.explicit_edges,
                                   L0.W_ext, L0.wx_ptr(), L0.wy_ptr(), L0.wz_ptr(), stream);
        }
        if (!use_rbgs) {
            L0.inv_diag.alloc(L0.nodes);
            if (L0.explicit_edges) {
                if (L0.pairs.np > 0) {
                    build_inv_diag_kernel<Real, true, true><<<grid_planes(L0.nz, L0.ny, L0.nx), dim3(BX, BY, 1), 0, stream>>>(
                        L0.nz, L0.ny, L0.nx, L0.plane, Real(0.8), nullptr,
                        L0.wx_ptr(), L0.wy_ptr(), L0.wz_ptr(), L0.pd_ptr(), L0.inv_diag.ptr, pin_flags);
                } else {
                    build_inv_diag_kernel<Real, true, false><<<grid_planes(L0.nz, L0.ny, L0.nx), dim3(BX, BY, 1), 0, stream>>>(
                        L0.nz, L0.ny, L0.nx, L0.plane, Real(0.8), nullptr,
                        L0.wx_ptr(), L0.wy_ptr(), L0.wz_ptr(), nullptr, L0.inv_diag.ptr, pin_flags);
                }
            } else {
                if (L0.pairs.np > 0) {
                    build_inv_diag_kernel<Real, false, true><<<grid_planes(L0.nz, L0.ny, L0.nx), dim3(BX, BY, 1), 0, stream>>>(
                        L0.nz, L0.ny, L0.nx, L0.plane, Real(0.8), L0.W_ext,
                        nullptr, nullptr, nullptr, L0.pd_ptr(), L0.inv_diag.ptr, pin_flags);
                } else {
                    build_inv_diag_kernel<Real, false, false><<<grid_planes(L0.nz, L0.ny, L0.nx), dim3(BX, BY, 1), 0, stream>>>(
                        L0.nz, L0.ny, L0.nx, L0.plane, Real(0.8), L0.W_ext,
                        nullptr, nullptr, nullptr, nullptr, L0.inv_diag.ptr, pin_flags);
                }
            }
            if (!L0.tmp.ptr) L0.tmp.alloc(L0.nodes);
        }

        const size_t min_z = (pin_flags == 3u) ? 3u : 2u;
        double cur_spx = cfg.sp, cur_spy = cfg.sp, cur_spz = cfg.sp;
        while (lvls.back().nodes > static_cast<size_t>(cfg.coarse_max)) {
            const GpuLevel<Real>& prev = lvls.back();
            GpuLevel<Real> nxt;
            nxt.nz = use_galerkin ? wsm_ext::gal_coarse_dim(prev.nz)
                                  : std::min(prev.nz, std::max<size_t>(min_z, (prev.nz + 1) / 2));
            nxt.ny = use_galerkin ? wsm_ext::gal_coarse_dim(prev.ny) : std::max<size_t>(2, (prev.ny + 1) / 2);
            nxt.nx = use_galerkin ? wsm_ext::gal_coarse_dim(prev.nx) : std::max<size_t>(2, (prev.nx + 1) / 2);
            if (nxt.nz == prev.nz && nxt.ny == prev.ny && nxt.nx == prev.nx) break;
            nxt.plane = nxt.ny * nxt.nx;
            nxt.nodes = nxt.nz * nxt.plane;
            nxt.z_chunk = pick_z_chunk(nxt.nz, nxt.ny, nxt.nx);
            nxt.explicit_edges = true;
            nxt.is_galerkin = use_galerkin;
            nxt.r.alloc(nxt.nodes);
            nxt.x.alloc(nxt.nodes);

            if (use_galerkin) {
                nxt.g_diag.alloc(nxt.nodes);
                nxt.g_off.alloc(13 * nxt.nodes);
                nxt.g_diag.zero(stream);
                nxt.g_off.zero(stream);
                const dim3 pgp = grid_planes(prev.nz, prev.ny, prev.nx);
                const dim3 pbl(BX, BY, 1);
                if (!prev.is_galerkin) {
                    if (prev.explicit_edges) {
                        wsm_ext::galerkin_7to27_kernel<true><<<pgp, pbl, 0, stream>>>(
                            prev.nz, prev.ny, prev.nx, prev.plane,
                            nxt.nz, nxt.ny, nxt.nx, nxt.plane, nxt.nodes,
                            nullptr, prev.wx_ptr(), prev.wy_ptr(), prev.wz_ptr(),
                            nxt.g_diag.ptr, nxt.g_off.ptr);
                    } else {
                        wsm_ext::galerkin_7to27_kernel<false><<<pgp, pbl, 0, stream>>>(
                            prev.nz, prev.ny, prev.nx, prev.plane,
                            nxt.nz, nxt.ny, nxt.nx, nxt.plane, nxt.nodes,
                            prev.W_ext, nullptr, nullptr, nullptr,
                            nxt.g_diag.ptr, nxt.g_off.ptr);
                    }
                } else {
                    wsm_ext::galerkin_27to27_kernel<<<pgp, pbl, 0, stream>>>(
                        prev.nz, prev.ny, prev.nx, prev.plane, prev.nodes,
                        nxt.nz, nxt.ny, nxt.nx, nxt.plane, nxt.nodes,
                        prev.g_diag.ptr, prev.g_off.ptr,
                        nxt.g_diag.ptr, nxt.g_off.ptr);
                }
                lvls.push_back(std::move(nxt));
                continue;
            }

            nxt.wx.alloc(nxt.nodes);
            nxt.wy.alloc(nxt.nodes);
            nxt.wz.alloc(nxt.nodes);
            if (!use_rbgs) nxt.tmp.alloc(nxt.nodes);

            const double sz = double(prev.nz - 1) / double(nxt.nz - 1);
            const double sy = double(prev.ny - 1) / double(nxt.ny - 1);
            const double sx = double(prev.nx - 1) / double(nxt.nx - 1);
            const double scale_x = (sy * sz) / sx;
            const double scale_y = (sx * sz) / sy;
            const double scale_z = (sx * sy) / sz;

            const bool harmonic = (cfg.coarsen != "arith");
            if (prev.explicit_edges) {
                if (harmonic) {
                    coarsen_grid_weights_kernel<true, true><<<grid_planes(nxt.nz, nxt.ny, nxt.nx), dim3(BX, BY, 1), 0, stream>>>(
                        prev.nz, prev.ny, prev.nx, prev.plane, nxt.nz, nxt.ny, nxt.nx, nxt.plane,
                        sz, sy, sx, scale_x, scale_y, scale_z,
                        nullptr, prev.wx_ptr(), prev.wy_ptr(), prev.wz_ptr(),
                        nxt.wx.ptr, nxt.wy.ptr, nxt.wz.ptr);
                } else {
                    coarsen_grid_weights_kernel<true, false><<<grid_planes(nxt.nz, nxt.ny, nxt.nx), dim3(BX, BY, 1), 0, stream>>>(
                        prev.nz, prev.ny, prev.nx, prev.plane, nxt.nz, nxt.ny, nxt.nx, nxt.plane,
                        sz, sy, sx, scale_x, scale_y, scale_z,
                        nullptr, prev.wx_ptr(), prev.wy_ptr(), prev.wz_ptr(),
                        nxt.wx.ptr, nxt.wy.ptr, nxt.wz.ptr);
                }
            } else {
                if (harmonic) {
                    coarsen_grid_weights_kernel<false, true><<<grid_planes(nxt.nz, nxt.ny, nxt.nx), dim3(BX, BY, 1), 0, stream>>>(
                        prev.nz, prev.ny, prev.nx, prev.plane, nxt.nz, nxt.ny, nxt.nx, nxt.plane,
                        sz, sy, sx, scale_x, scale_y, scale_z,
                        prev.W_ext, nullptr, nullptr, nullptr,
                        nxt.wx.ptr, nxt.wy.ptr, nxt.wz.ptr);
                } else {
                    coarsen_grid_weights_kernel<false, false><<<grid_planes(nxt.nz, nxt.ny, nxt.nx), dim3(BX, BY, 1), 0, stream>>>(
                        prev.nz, prev.ny, prev.nx, prev.plane, nxt.nz, nxt.ny, nxt.nx, nxt.plane,
                        sz, sy, sx, scale_x, scale_y, scale_z,
                        prev.W_ext, nullptr, nullptr, nullptr,
                        nxt.wx.ptr, nxt.wy.ptr, nxt.wz.ptr);
                }
            }

            cur_spx *= sx;
            cur_spy *= sy;
            cur_spz *= sz;

            if (cfg.alpha_fib > 0.0 && !raw_pairs.empty()) {
                std::vector<PairStencil64> ps_list;
                ps_list.reserve(raw_pairs.size());
                for (size_t ri = 0; ri < raw_pairs.size(); ++ri) {
                    PairStencil64 ps{};
                    if (wsm_ridge::build_trilin_pair(raw_pairs[ri], cfg.src_sp, cfg.ox, cfg.oy, cfg.oz,
                                                     cur_spx, cur_spy, cur_spz,
                                                     nxt.nz, nxt.ny, nxt.nx, cfg.alpha_fib, ps,
                                                     cfg.src_ox, cfg.src_oy, cfg.src_oz)) {
                        if (l0_pair_weights && ri < l0_pair_weights->size()) {
                            ps.w = (*l0_pair_weights)[ri];
                        }
                        ps_list.push_back(ps);
                    }
                }
                const size_t np = ps_list.size();
                nxt.pairs.np = np;
                if (np > 0) {
                    nxt.pairs.h_idx.resize(16 * np);
                    nxt.pairs.h_c.resize(16 * np);
                    nxt.pairs.h_w.resize(np);
                    for (size_t pi = 0; pi < np; ++pi) {
                        nxt.pairs.h_w[pi] = ps_list[pi].w;
                        for (int k = 0; k < 16; ++k) {
                            nxt.pairs.h_idx[size_t(k) * np + pi] = ps_list[pi].idx[k];
                            nxt.pairs.h_c[size_t(k) * np + pi] = ps_list[pi].c[k];
                        }
                    }
                    const bool keep_host = (nxt.nodes <= static_cast<size_t>(cfg.coarse_max));
                    nxt.pairs.upload(nxt.nodes, nxt.ny, nxt.nx, false, keep_host, stream, pin_flags);
                    nxt.pairs.rebuild_inv_d(nxt.nz, nxt.ny, nxt.nx, nxt.plane, true,
                                            nullptr, nxt.wx_ptr(), nxt.wy_ptr(), nxt.wz_ptr(), stream);
                }
            }

            if (!use_rbgs) {
                nxt.inv_diag.alloc(nxt.nodes);
                if (nxt.pairs.np > 0) {
                    build_inv_diag_kernel<Real, true, true><<<grid_planes(nxt.nz, nxt.ny, nxt.nx), dim3(BX, BY, 1), 0, stream>>>(
                        nxt.nz, nxt.ny, nxt.nx, nxt.plane, Real(0.8), nullptr,
                        nxt.wx_ptr(), nxt.wy_ptr(), nxt.wz_ptr(), nxt.pd_ptr(), nxt.inv_diag.ptr, pin_flags);
                } else {
                    build_inv_diag_kernel<Real, true, false><<<grid_planes(nxt.nz, nxt.ny, nxt.nx), dim3(BX, BY, 1), 0, stream>>>(
                        nxt.nz, nxt.ny, nxt.nx, nxt.plane, Real(0.8), nullptr,
                        nxt.wx_ptr(), nxt.wy_ptr(), nxt.wz_ptr(), nullptr, nxt.inv_diag.ptr, pin_flags);
                }
            }
            lvls.push_back(std::move(nxt));
        }

        // Factor coarsest level on host in FP64 (< 1 ms) and upload packed symmetric S.
        GpuLevel<Real>& CL = lvls.back();
        std::vector<double> S;
        if (CL.is_galerkin) {
            std::vector<float> h_diag(CL.nodes), h_off(13 * CL.nodes);
            CUDA_CHECK(cudaMemcpyAsync(h_diag.data(), CL.g_diag.ptr, CL.nodes * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_off.data(), CL.g_off.ptr, 13 * CL.nodes * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            coarsest_off = 1;
            S = wsm_ext::build_and_factor_coarsest_chol_27pt<Real>(
                CL.nz, CL.ny, CL.nx, h_diag, h_off,
                CL.pairs.h_idx, CL.pairs.h_c, CL.pairs.h_w, CL.pairs.np, coarsest_M);
        } else {
            std::vector<float> h_wx(CL.nodes), h_wy(CL.nodes), h_wz(CL.nodes);
            CUDA_CHECK(cudaMemcpyAsync(h_wx.data(), CL.wx.ptr, CL.nodes * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_wy.data(), CL.wy.ptr, CL.nodes * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_wz.data(), CL.wz.ptr, CL.nodes * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            S = build_and_factor_coarsest_chol(
                CL.nz, CL.ny, CL.nx, h_wx, h_wy, h_wz,
                CL.pairs.h_idx, CL.pairs.h_c, CL.pairs.h_w, CL.pairs.np, pin_flags, coarsest_M, coarsest_off);
        }
        CL.pairs.release_host();
        coarsest_S.alloc(S.size());
        CUDA_CHECK(cudaMemcpyAsync(coarsest_S.ptr, S.data(), S.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    size_t coarse_bytes() const {
        size_t total = coarsest_S.n * sizeof(double);
        for (size_t i = 1; i < lvls.size(); ++i) {
            const auto& L = lvls[i];
            total += (L.wx.n + L.wy.n + L.wz.n + L.g_diag.n + L.g_off.n +
                      L.pairs.c.n + L.pairs.w.n + L.pairs.base_w.n) * sizeof(float);
            total += (L.inv_diag.n + L.r.n + L.x.n + L.tmp.n + L.pairs.dots.n + L.pairs.pair_diag.n) * sizeof(Real);
            total += L.pairs.idx.n * sizeof(uint64_t) + L.pairs.csr_bytes();
        }
        return total;
    }
};

// ============================================================================
// Inner PCG runner with optional CUDA Graph capture
// ============================================================================

template <typename Real>
static void launch_one_inner_iter(
    const CudaMGHierarchy<Real>& mg, const DevScalars& sc, double target_r2,
    Real* x_ptr, Real* p_ptr, Real* r_ptr, Real* zap_ptr, cudaStream_t stream) {
    const GpuLevel<Real>& L0 = mg.lvls[0];
    const size_t n = L0.nodes;
    const unsigned g1 = grid_1d_cap(n);
    zero_iter_scalars_kernel<<<1, 1, 0, stream>>>(sc.pAp, sc.r2, sc.rz_new);
    if (L0.pairs.np == 0 || L0.pairs.nt > 0) {
        mg.launch_matvec(0, p_ptr, zap_ptr, sc.pAp);
    } else {
        mg.launch_matvec(0, p_ptr, zap_ptr, nullptr);
        dot_kernel<Real><<<g1, 256, 0, stream>>>(n, p_ptr, zap_ptr, sc.pAp);
    }
    compute_alpha_kernel<<<1, 1, 0, stream>>>(sc.rz, sc.pAp, sc.converged, sc.status, sc.alpha);
    axpy_norm2_kernel<Real><<<g1, 256, 0, stream>>>(n, sc.alpha, p_ptr, zap_ptr, x_ptr, r_ptr, sc.r2, mg.pin_flags);
    check_r2_kernel<<<1, 1, 0, stream>>>(target_r2, sc.r2, sc.converged, sc.status, sc.iters, sc.beta);
    const bool fuse = mg.can_fuse_rz_l0();
    mg.launch_vcycle(0, r_ptr, zap_ptr, fuse ? sc.rz_new : nullptr);
    if (!fuse) {
        dot_kernel<Real><<<g1, 256, 0, stream>>>(n, r_ptr, zap_ptr, sc.rz_new);
    }
    compute_beta_kernel<<<1, 1, 0, stream>>>(sc.rz, sc.rz_new, sc.converged, sc.status, sc.beta);
    p_update_kernel<Real><<<g1, 256, 0, stream>>>(n, sc.beta, zap_ptr, p_ptr, mg.pin_flags);
}

template <typename Real>
static int run_inner_pcg(
    const CudaMGHierarchy<Real>& mg,
    const DevScalars& sc,
    double bnorm, double inner_rtol, int max_it, int check_every, bool use_graph,
    Real* x_ptr, Real* p_ptr, Real* r_ptr, Real* zap_ptr,
    cudaStream_t stream,
    bool verbose, const char* tag,
    double& out_rel) {
    const GpuLevel<Real>& L0 = mg.lvls[0];
    const size_t n = L0.nodes;
    const unsigned g1 = grid_1d_cap(n);
    const double target_r2 = (inner_rtol * bnorm) * (inner_rtol * bnorm);

    PinnedBuf<DevState> h_st(1);
    CUDA_CHECK(cudaMemsetAsync(sc.raw.ptr, 0, sc.raw.n, stream));
    dot_kernel<Real><<<g1, 256, 0, stream>>>(n, r_ptr, r_ptr, sc.r2);
    double init_r2 = 0.0;
    CUDA_CHECK(cudaMemcpyAsync(&init_r2, sc.r2, sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    out_rel = std::sqrt(init_r2) / std::max(1e-300, bnorm);
    if (init_r2 <= target_r2 || max_it <= 0) return 0;

    // Initial preconditioned direction: z = M^{-1} r; p = z; rz = (r, z).
    CUDA_CHECK(cudaMemsetAsync(sc.rz, 0, sizeof(double), stream));
    const bool fuse = mg.can_fuse_rz_l0();
    mg.launch_vcycle(0, r_ptr, zap_ptr, fuse ? sc.rz : nullptr);
    if (!fuse) {
        dot_kernel<Real><<<g1, 256, 0, stream>>>(n, r_ptr, zap_ptr, sc.rz);
    }
    copy_kernel<Real><<<grid_1d_full(n), 256, 0, stream>>>(n, zap_ptr, p_ptr);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    if (use_graph) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch_one_inner_iter(mg, sc, target_r2, x_ptr, p_ptr, r_ptr, zap_ptr, stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    }

    int launched = 0;
    int total_iters = 0;
    double best_rel = out_rel;
    int stag_checks = 0;
    while (launched < max_it) {
        const int batch = std::min(check_every, max_it - launched);
        for (int b = 0; b < batch; ++b) {
            if (use_graph) CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
            else launch_one_inner_iter(mg, sc, target_r2, x_ptr, p_ptr, r_ptr, zap_ptr, stream);
        }
        launched += batch;
        CUDA_CHECK(cudaMemcpyAsync(&h_st.ptr->r2, sc.r2, sizeof(double), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(&h_st.ptr->converged, sc.converged, 3 * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        total_iters = h_st.ptr->iters;
        const double rel = std::sqrt(std::max(0.0, h_st.ptr->r2)) / std::max(1e-300, bnorm);
        out_rel = rel;
        if (verbose && (launched % 20 == 0 || h_st.ptr->converged)) {
            std::cerr << tag << " it=" << total_iters << " inner_rel=" << rel << std::endl;
        }
        if (h_st.ptr->converged || h_st.ptr->status != 0) {
            if (h_st.ptr->status == 2 || h_st.ptr->status == 3 || h_st.ptr->status == 4) {
                std::cerr << tag << " warning: stopped with status=" << h_st.ptr->status
                          << " at it=" << total_iters << std::endl;
            }
            break;
        }
        if (rel < best_rel * 0.995) {
            best_rel = rel;
            stag_checks = 0;
        } else {
            ++stag_checks;
            if (stag_checks >= 25) break;
        }
    }
    if (graph_exec) cudaGraphExecDestroy(graph_exec);
    if (graph) cudaGraphDestroy(graph);
    return total_iters;
}

// Subtract A_pair * sol from r64 (for outer residual check).
__global__ void pair_sub_matvec_f64_kernel(
    size_t np, size_t nodes, size_t plane, uint8_t pin_flags,
    const uint64_t* __restrict__ idx, const float* __restrict__ c,
    const float* __restrict__ w, const double* __restrict__ sol, double* __restrict__ r64) {
    const size_t pi = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pi >= np) return;
    double dot = 0.0;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        dot += double(c[size_t(k) * np + pi]) * sol[idx[size_t(k) * np + pi]];
    }
    const double val = -double(w[pi]) * dot;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const uint64_t col = idx[size_t(k) * np + pi];
        if (is_pinned_1d(col, nodes, plane, pin_flags)) continue;
        const double d = val * double(c[size_t(k) * np + pi]);
        if (d != 0.0) atomicAdd(&r64[col], d);
    }
}

static double compute_outer_residual_f64(
    size_t nz, size_t ny, size_t nx, size_t plane, size_t z_chunk,
    bool explicit_edges,
    const float* d_W, const float* d_wx, const float* d_wy, const float* d_wz,
    size_t np, const uint64_t* p_idx, const float* p_c, const float* p_w,
    const double* d_rhs, const double* d_sol, double* d_r64,
    double* d_r2_scalar, cudaStream_t stream, uint8_t pin_flags = 0u) {
    const size_t nodes = nz * plane;
    const dim3 gr = grid_3d(nz, ny, nx, z_chunk);
    const dim3 bl(BX, BY, 1);
    CUDA_CHECK(cudaMemsetAsync(d_r2_scalar, 0, sizeof(double), stream));
    if (explicit_edges) {
        outer_residual_f64_kernel<true><<<gr, bl, 0, stream>>>(
            nz, ny, nx, plane, z_chunk, nullptr, d_wx, d_wy, d_wz,
            d_rhs, d_sol, d_r64, (np > 0 ? nullptr : d_r2_scalar), pin_flags);
    } else {
        outer_residual_f64_kernel<false><<<gr, bl, 0, stream>>>(
            nz, ny, nx, plane, z_chunk, d_W, nullptr, nullptr, nullptr,
            d_rhs, d_sol, d_r64, (np > 0 ? nullptr : d_r2_scalar), pin_flags);
    }
    if (np > 0) {
        pair_sub_matvec_f64_kernel<<<grid_1d_full(np), 256, 0, stream>>>(
            np, nodes, plane, pin_flags, p_idx, p_c, p_w, d_sol, d_r64);
        dot_kernel<double><<<grid_1d_cap(nodes), 256, 0, stream>>>(nodes, d_r64, d_r64, d_r2_scalar);
    }
    double r2 = 0.0;
    CUDA_CHECK(cudaMemcpyAsync(&r2, d_r2_scalar, sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return r2;
}

// ============================================================================
// High-level Solve Driver (shared by CLI, --self-test, and --benchmark)
// ============================================================================

struct SolveStats {
    int total_iters = 0;
    double true_rel = 0.0;
    double setup_s = 0.0;
    double pcg_s = 0.0;
    double total_s = 0.0;
    size_t peak_vram_est_bytes = 0;
    unsigned long long down_edges = 0;
    unsigned long long tot_edges = 0;
    unsigned long long down_pairs = 0;
    size_t active_pairs = 0;
    size_t num_levels = 0;
    int coarsest_M = 0;
    double wmin = 0.0;
    double wmax = 0.0;
};

struct Bf16CoarseLevel {
    size_t nz = 0, ny = 0, nx = 0, plane = 0, nodes = 0;
    DevBuf<wsm_ext::Bf16> wx, wy, wz, x, r;
    DevBuf<float> r_f32;
};

static void launch_bf16_vcycle_rec(
    size_t idx,
    std::vector<Bf16CoarseLevel>& cl,
    int coarsest_M,
    const double* coarsest_S,
    cudaStream_t stream) {
    Bf16CoarseLevel& L = cl[idx];
    if (idx + 1 == cl.size()) {
        const int sh_bytes = (coarsest_M + 1) * static_cast<int>(sizeof(double));
        const int tpb = std::min(512, std::max(64, ((coarsest_M + 31) / 32) * 32));
        wsm_ext::bf16_coarsest_chol_solve_kernel<<<1, tpb, sh_bytes, stream>>>(
            coarsest_M, coarsest_S, L.r.ptr, L.x.ptr);
        return;
    }
    Bf16CoarseLevel& C = cl[idx + 1];
    const dim3 bl(BX, BY, 1);
    const dim3 gp = grid_planes(L.nz, L.ny, L.nx);
    wsm_ext::rbgs_bf16_edges_sweep_kernel<<<gp, bl, 0, stream>>>(
        L.nz, L.ny, L.nx, L.plane, 0, true, L.wx.ptr, L.wy.ptr, L.wz.ptr, L.r.ptr, L.x.ptr);
    wsm_ext::rbgs_bf16_edges_sweep_kernel<<<gp, bl, 0, stream>>>(
        L.nz, L.ny, L.nx, L.plane, 1, false, L.wx.ptr, L.wy.ptr, L.wz.ptr, L.r.ptr, L.x.ptr);
    C.r_f32.zero(stream);
    wsm_ext::bf16_res_restrict_coarse_kernel<<<gp, bl, 0, stream>>>(
        L.nz, L.ny, L.nx, L.plane, C.nz, C.ny, C.nx, C.plane,
        L.wx.ptr, L.wy.ptr, L.wz.ptr, L.r.ptr, L.x.ptr, C.r_f32.ptr);
    wsm_ext::f32_to_bf16_kernel<<<grid_1d_full(C.nodes), 256, 0, stream>>>(C.nodes, C.r_f32.ptr, C.r.ptr);
    launch_bf16_vcycle_rec(idx + 1, cl, coarsest_M, coarsest_S, stream);
    wsm_ext::bf16_prolong_add_kernel<<<gp, bl, 0, stream>>>(
        L.nz, L.ny, L.nx, L.plane, C.nz, C.ny, C.nx, C.plane, C.x.ptr, L.x.ptr);
    wsm_ext::rbgs_bf16_edges_sweep_kernel<<<gp, bl, 0, stream>>>(
        L.nz, L.ny, L.nx, L.plane, 1, false, L.wx.ptr, L.wy.ptr, L.wz.ptr, L.r.ptr, L.x.ptr);
    wsm_ext::rbgs_bf16_edges_sweep_kernel<<<gp, bl, 0, stream>>>(
        L.nz, L.ny, L.nx, L.plane, 0, false, L.wx.ptr, L.wy.ptr, L.wz.ptr, L.r.ptr, L.x.ptr);
}

static void launch_bf16_l0_vcycle(
    size_t nz, size_t ny, size_t nx, size_t plane, size_t nodes,
    const wsm_ext::Bf16* W0_b,
    const float* b0_f32, wsm_ext::Bf16* b0_b, wsm_ext::Bf16* x0_b, float* z0_f32,
    std::vector<Bf16CoarseLevel>& cl,
    int coarsest_M, const double* coarsest_S, cudaStream_t stream) {
    const dim3 bl(BX, BY, 1);
    const dim3 gp = grid_planes(nz, ny, nx);
    wsm_ext::f32_to_bf16_kernel<<<grid_1d_full(nodes), 256, 0, stream>>>(nodes, b0_f32, b0_b);
    wsm_ext::rbgs_bf16_sweep_kernel<<<gp, bl, 0, stream>>>(nz, ny, nx, plane, 0, true, W0_b, b0_b, x0_b);
    wsm_ext::rbgs_bf16_sweep_kernel<<<gp, bl, 0, stream>>>(nz, ny, nx, plane, 1, false, W0_b, b0_b, x0_b);
    if (!cl.empty()) {
        Bf16CoarseLevel& C = cl[0];
        C.r_f32.zero(stream);
        wsm_ext::bf16_res_restrict_l0_kernel<<<gp, bl, 0, stream>>>(
            nz, ny, nx, plane, C.nz, C.ny, C.nx, C.plane, W0_b, b0_f32, x0_b, C.r_f32.ptr);
        wsm_ext::f32_to_bf16_kernel<<<grid_1d_full(C.nodes), 256, 0, stream>>>(C.nodes, C.r_f32.ptr, C.r.ptr);
        launch_bf16_vcycle_rec(0, cl, coarsest_M, coarsest_S, stream);
        wsm_ext::bf16_prolong_add_kernel<<<gp, bl, 0, stream>>>(
            nz, ny, nx, plane, C.nz, C.ny, C.nx, C.plane, C.x.ptr, x0_b);
    }
    wsm_ext::rbgs_bf16_sweep_kernel<<<gp, bl, 0, stream>>>(nz, ny, nx, plane, 1, false, W0_b, b0_b, x0_b);
    wsm_ext::rbgs_bf16_l0_to_f32_kernel<<<gp, bl, 0, stream>>>(nz, ny, nx, plane, W0_b, b0_f32, x0_b, z0_f32);
}

static void launch_one_fpcg_iter(
    const CudaMGHierarchy<float>& mg,
    const wsm_ext::Bf16* W0_b, wsm_ext::Bf16* b0_b, wsm_ext::Bf16* x0_b,
    std::vector<Bf16CoarseLevel>& cl,
    const DevScalars& sc, double target_r2,
    float* x_ptr, float* p_ptr, float* r_ptr, float* r_old_ptr, float* zap_ptr,
    cudaStream_t stream) {
    const GpuLevel<float>& L0 = mg.lvls[0];
    const size_t n = L0.nodes;
    const unsigned g1 = grid_1d_cap(n);
    CUDA_CHECK(cudaMemsetAsync(sc.pAp, 0, sizeof(double), stream));
    CUDA_CHECK(cudaMemsetAsync(sc.r2, 0, sizeof(double), stream));
    CUDA_CHECK(cudaMemsetAsync(sc.rz_new, 0, sizeof(double), stream));
    CUDA_CHECK(cudaMemsetAsync(sc.pr_num, 0, sizeof(double), stream));
    mg.launch_matvec(0, p_ptr, zap_ptr, sc.pAp);
    compute_alpha_kernel<<<1, 1, 0, stream>>>(sc.rz, sc.pAp, sc.converged, sc.status, sc.alpha);
    copy_kernel<float><<<grid_1d_full(n), 256, 0, stream>>>(n, r_ptr, r_old_ptr);
    axpy_norm2_kernel<float><<<g1, 256, 0, stream>>>(n, sc.alpha, p_ptr, zap_ptr, x_ptr, r_ptr, sc.r2);
    check_r2_kernel<<<1, 1, 0, stream>>>(target_r2, sc.r2, sc.converged, sc.status, sc.iters, sc.beta);
    launch_bf16_l0_vcycle(L0.nz, L0.ny, L0.nx, L0.plane, n, W0_b, r_ptr, b0_b, x0_b, zap_ptr,
                          cl, mg.coarsest_M, mg.coarsest_S.ptr, stream);
    wsm_ext::fpcg_dot_rz_pr_kernel<<<g1, 256, 0, stream>>>(n, r_ptr, r_old_ptr, zap_ptr, sc.rz_new, sc.pr_num);
    wsm_ext::fpcg_compute_beta_kernel<<<1, 1, 0, stream>>>(sc.rz, sc.rz_new, sc.pr_num, sc.converged, sc.status, sc.beta);
    p_update_kernel<float><<<g1, 256, 0, stream>>>(n, sc.beta, zap_ptr, p_ptr);
}

static SolveStats run_bf16_fpcg_solve(
    const SolverConfig& cfg,
    size_t nz, size_t ny, size_t nx,
    DevBuf<float>& d_W,
    DevBuf<double>& d_rhs, DevBuf<double>& d_sol,
    cudaStream_t stream,
    bool quiet,
    bool warm_start) {
    const auto t_start = std::chrono::steady_clock::now();
    const size_t plane = ny * nx, nodes = nz * plane;
    const size_t z_chunk = pick_z_chunk(nz, ny, nx);
    SolveStats stats;
    DevScalars sc;

    SolverConfig mc = cfg;
    mc.precision = "mixed";
    mc.smoother = "rbgs";
    if (mc.coarsen == "galerkin") mc.coarsen = "arith";

    CudaMGHierarchy<float> mg;
    mg.lvls.resize(1);
    mg.lvls[0].nz = nz; mg.lvls[0].ny = ny; mg.lvls[0].nx = nx;
    mg.lvls[0].plane = plane; mg.lvls[0].nodes = nodes;
    mg.lvls[0].z_chunk = z_chunk; mg.lvls[0].explicit_edges = false;
    mg.lvls[0].W_ext = d_W.ptr;
    mg.build_coarse_levels(mc, {}, nullptr, stream);
    stats.num_levels = mg.lvls.size();
    stats.coarsest_M = mg.coarsest_M;

    DevBuf<wsm_ext::Bf16> W0_b(nodes), b0_b(nodes), x0_b(nodes);
    wsm_ext::f32_to_bf16_kernel<<<grid_1d_full(nodes), 256, 0, stream>>>(nodes, d_W.ptr, W0_b.ptr);
    std::vector<Bf16CoarseLevel> cl;
    size_t cl_bytes = (W0_b.n + b0_b.n + x0_b.n) * sizeof(wsm_ext::Bf16);
    if (mg.lvls.size() > 1) {
        cl.resize(mg.lvls.size() - 1);
        for (size_t i = 1; i < mg.lvls.size(); ++i) {
            auto& Lf = mg.lvls[i];
            auto& Lb = cl[i - 1];
            Lb.nz = Lf.nz; Lb.ny = Lf.ny; Lb.nx = Lf.nx; Lb.plane = Lf.plane; Lb.nodes = Lf.nodes;
            Lb.wx.alloc(Lf.nodes); Lb.wy.alloc(Lf.nodes); Lb.wz.alloc(Lf.nodes);
            Lb.x.alloc(Lf.nodes); Lb.r.alloc(Lf.nodes); Lb.r_f32.alloc(Lf.nodes);
            wsm_ext::f32_to_bf16_kernel<<<grid_1d_full(Lf.nodes), 256, 0, stream>>>(Lf.nodes, Lf.wx.ptr, Lb.wx.ptr);
            wsm_ext::f32_to_bf16_kernel<<<grid_1d_full(Lf.nodes), 256, 0, stream>>>(Lf.nodes, Lf.wy.ptr, Lb.wy.ptr);
            wsm_ext::f32_to_bf16_kernel<<<grid_1d_full(Lf.nodes), 256, 0, stream>>>(Lf.nodes, Lf.wz.ptr, Lb.wz.ptr);
            // Release float coarse buffers immediately so VRAM reflects BF16 coarse footprint.
            Lf.wx.reset(); Lf.wy.reset(); Lf.wz.reset(); Lf.r.reset(); Lf.x.reset();
            cl_bytes += (Lb.wx.n + Lb.wy.n + Lb.wz.n + Lb.x.n + Lb.r.n) * sizeof(wsm_ext::Bf16) +
                        Lb.r_f32.n * sizeof(float);
        }
    }

    DevBuf<double> d_r64(nodes);
    DevBuf<float> x_in(nodes), p_f(nodes), r_f(nodes), r_old_f(nodes), zap_f(nodes);
    CUDA_CHECK(cudaMemsetAsync(sc.r2, 0, sizeof(double), stream));
    dot_kernel<double><<<grid_1d_cap(nodes), 256, 0, stream>>>(nodes, d_rhs.ptr, d_rhs.ptr, sc.r2);
    double b2 = 0.0;
    CUDA_CHECK(cudaMemcpyAsync(&b2, sc.r2, sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const double bnorm = std::max(1.0, std::sqrt(b2));
    stats.peak_vram_est_bytes = d_W.n * sizeof(float) +
                                (d_rhs.n + d_sol.n + d_r64.n + mg.coarsest_S.n) * sizeof(double) +
                                5 * nodes * sizeof(float) + cl_bytes;

    const auto t_pcg0 = std::chrono::steady_clock::now();
    stats.setup_s = std::chrono::duration<double>(t_pcg0 - t_start).count();

    PinnedBuf<DevState> h_st(1);
    const unsigned g1 = grid_1d_cap(nodes);
    int total_iters = 0;
    double true_rel = 1.0;

    for (int def = 0; def < 25; ++def) {
        double r2 = 0.0;
        if (def == 0 && !warm_start) {
            CUDA_CHECK(cudaMemcpyAsync(d_r64.ptr, d_rhs.ptr, nodes * sizeof(double), cudaMemcpyDeviceToDevice, stream));
            r2 = b2;
        } else {
            r2 = compute_outer_residual_f64(
                nz, ny, nx, plane, z_chunk, false,
                d_W.ptr, nullptr, nullptr, nullptr,
                0, nullptr, nullptr, nullptr,
                d_rhs.ptr, d_sol.ptr, d_r64.ptr, sc.r2, stream);
        }
        true_rel = std::sqrt(std::max(0.0, r2)) / bnorm;
        if (true_rel <= cfg.rtol || total_iters >= cfg.maxiter) break;
        const double r_norm = std::sqrt(r2);
        if (r_norm == 0.0) break;

        normalize_f64_to_f32_kernel<<<grid_1d_full(nodes), 256, 0, stream>>>(
            nodes, plane, 0u, 1.0 / r_norm, d_r64.ptr, r_f.ptr);
        x_in.zero(stream);
        const double inner_rtol = std::clamp(0.25 * cfg.rtol / true_rel, 2e-4, 0.5);
        const double target_r2 = inner_rtol * inner_rtol;
        const int rem = cfg.maxiter - total_iters;

        CUDA_CHECK(cudaMemsetAsync(sc.raw.ptr, 0, sc.raw.n, stream));
        launch_bf16_l0_vcycle(nz, ny, nx, plane, nodes, W0_b.ptr, r_f.ptr, b0_b.ptr, x0_b.ptr, zap_f.ptr,
                              cl, mg.coarsest_M, mg.coarsest_S.ptr, stream);
        dot_kernel<float><<<g1, 256, 0, stream>>>(nodes, r_f.ptr, zap_f.ptr, sc.rz);
        copy_kernel<float><<<grid_1d_full(nodes), 256, 0, stream>>>(nodes, zap_f.ptr, p_f.ptr);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        int launched = 0, def_it = 0;
        double best_rel = 1.0;
        int stag = 0;
        while (launched < rem) {
            const int batch = std::min(cfg.check_every, rem - launched);
            for (int b = 0; b < batch; ++b) {
                launch_one_fpcg_iter(mg, W0_b.ptr, b0_b.ptr, x0_b.ptr, cl, sc, target_r2,
                                     x_in.ptr, p_f.ptr, r_f.ptr, r_old_f.ptr, zap_f.ptr, stream);
            }
            launched += batch;
            CUDA_CHECK(cudaMemcpyAsync(&h_st.ptr->r2, sc.r2, sizeof(double), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(&h_st.ptr->converged, sc.converged, 3 * sizeof(int), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            def_it = h_st.ptr->iters;
            const double rel = std::sqrt(std::max(0.0, h_st.ptr->r2));
            if (!quiet && (launched % 20 == 0 || h_st.ptr->converged)) {
                std::cerr << "bf16 def=" << def << " it=" << def_it << " inner_rel=" << rel << std::endl;
            }
            if (h_st.ptr->converged || h_st.ptr->status != 0) break;
            if (rel < best_rel * 0.995) { best_rel = rel; stag = 0; }
            else if (++stag >= 25) break;
        }
        total_iters += def_it;
        accum_sol_kernel<<<grid_1d_full(nodes), 256, 0, stream>>>(nodes, plane, 0u, r_norm, x_in.ptr, d_sol.ptr);
        if (def_it == 0) break;
    }

    const double r2_final = compute_outer_residual_f64(
        nz, ny, nx, plane, z_chunk, false,
        d_W.ptr, nullptr, nullptr, nullptr,
        0, nullptr, nullptr, nullptr,
        d_rhs.ptr, d_sol.ptr, d_r64.ptr, sc.r2, stream);
    stats.true_rel = std::sqrt(std::max(0.0, r2_final)) / bnorm;
    stats.total_iters = total_iters;
    stats.pcg_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pcg0).count();
    stats.total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    if (!quiet) {
        std::cout << "outer=0 prec=bf16 iters=" << stats.total_iters << " true_rel=" << stats.true_rel
                  << " pcg_s=" << stats.pcg_s << " elapsed_s=" << stats.total_s << std::endl;
    }
    return stats;
}

// Expects d_W, d_rhs, d_sol already resident on device (and d_wx/y/z + d_txe/ye/ze when explicit_edges).
static SolveStats run_gpu_solve(
    const SolverConfig& cfg,
    size_t nz, size_t ny, size_t nx,
    DevBuf<float>& d_W,
    DevBuf<float>& d_wx, DevBuf<float>& d_wy, DevBuf<float>& d_wz,
    DevBuf<float>& d_txe, DevBuf<float>& d_tye, DevBuf<float>& d_tze,
    DevBuf<double>& d_rhs, DevBuf<double>& d_sol,
    const std::vector<PairRec>& raw_pairs,
    const std::vector<PairStencil64>& l0_stencils,
    cudaStream_t stream,
    bool quiet = false,
    bool warm_start = false,
    uint8_t pin_flags = 0u) {
    const auto t_start = std::chrono::steady_clock::now();
    const size_t plane = ny * nx;
    const size_t nodes = nz * plane;
    const size_t z_chunk = pick_z_chunk(nz, ny, nx);
    const bool explicit_edges = (cfg.huber_wsm > 0.0);
    const size_t np = l0_stencils.size();
    if (cfg.precision == "bf16") {
        if (!explicit_edges && np == 0 && pin_flags == 0u) {
            return run_bf16_fpcg_solve(cfg, nz, ny, nx, d_W, d_rhs, d_sol, stream, quiet, warm_start);
        }
        if (!quiet) {
            std::cerr << "note: bf16 FPCG currently targets unpinned nodal WSM-only; falling back to mixed precision\n";
        }
    }
    const bool has_init = (warm_start || pin_flags != 0u);
    const bool mixed = (cfg.precision != "fp64");
    const int n_outer = (cfg.huber_wsm > 0.0 || cfg.huber_pairs > 0.0) ? std::max(1, cfg.irls_steps) : 1;

    DevScalars sc;
    SolveStats stats;
    stats.active_pairs = np;

    // Upload L0 pairs in SoA layout.
    std::vector<uint64_t> l0_idx(16 * np);
    std::vector<float> l0_c(16 * np), l0_w(np);
    for (size_t pi = 0; pi < np; ++pi) {
        l0_w[pi] = l0_stencils[pi].w;
        for (int k = 0; k < 16; ++k) {
            l0_idx[size_t(k) * np + pi] = l0_stencils[pi].idx[k];
            l0_c[size_t(k) * np + pi] = l0_stencils[pi].c[k];
        }
    }

    // Track per-raw-pair weights for Huber outer updates.
    std::vector<size_t> raw_to_l0;
    std::vector<float> raw_w_cur;
    if (np > 0 && cfg.huber_pairs > 0.0) {
        raw_to_l0.assign(raw_pairs.size(), std::numeric_limits<size_t>::max());
        raw_w_cur.resize(raw_pairs.size(), 0.0f);
        size_t pos = 0;
        for (size_t ri = 0; ri < raw_pairs.size(); ++ri) {
            PairStencil64 ps{};
            if (wsm_ridge::build_trilin_pair(raw_pairs[ri], cfg.src_sp, cfg.ox, cfg.oy, cfg.oz,
                                             cfg.sp, cfg.sp, cfg.sp, nz, ny, nx, cfg.alpha_fib, ps,
                                             cfg.src_ox, cfg.src_oy, cfg.src_oz)) {
                raw_to_l0[ri] = pos;
                raw_w_cur[ri] = ps.w;
                ++pos;
            }
        }
    }

    DevBuf<unsigned long long> d_cnts(3);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (mixed) {
        // Phase 2 single contiguous work buffer: 4 * work_stride floats (>= 2 * N doubles).
        // Round stride up to 32 floats (128 bytes) so float4* loads remain 16-byte aligned even when N % 4 != 0.
        const size_t work_stride = (nodes + 31u) & ~size_t(31u);
        DevBuf<float> d_work(4 * work_stride);
        double* d_r64 = reinterpret_cast<double*>(d_work.ptr);
        float* x_in = d_work.ptr + 0 * work_stride;
        float* p_f  = d_work.ptr + 1 * work_stride;
        float* r_f  = d_work.ptr + 2 * work_stride;
        float* zap_f = d_work.ptr + 3 * work_stride;

        CudaMGHierarchy<float> mg;
        mg.pin_flags = pin_flags;
        mg.lvls.resize(1);
        mg.lvls[0].nz = nz; mg.lvls[0].ny = ny; mg.lvls[0].nx = nx;
        mg.lvls[0].plane = plane; mg.lvls[0].nodes = nodes;
        mg.lvls[0].z_chunk = z_chunk;
        mg.lvls[0].explicit_edges = explicit_edges;
        mg.lvls[0].W_ext = d_W.ptr;
        if (explicit_edges) {
            mg.lvls[0].wx = std::move(d_wx);
            mg.lvls[0].wy = std::move(d_wy);
            mg.lvls[0].wz = std::move(d_wz);
        }
        if (np > 0) {
            mg.lvls[0].pairs.np = np;
            mg.lvls[0].pairs.h_idx = l0_idx;
            mg.lvls[0].pairs.h_c = l0_c;
            mg.lvls[0].pairs.h_w = l0_w;
            mg.lvls[0].pairs.upload(nodes, ny, nx, cfg.huber_pairs > 0.0, false, stream, pin_flags);
        }

        for (int outer = 0; outer < n_outer; ++outer) {
            const auto t_outer0 = std::chrono::steady_clock::now();
            unsigned long long down_edges = 0, tot_edges = 0, down_pairs = 0;
            d_cnts.zero(stream);

            if (outer > 0 && cfg.huber_pairs > 0.0 && np > 0) {
                pair_reweight_huber_kernel<<<grid_1d_full(np), 256, 0, stream>>>(
                    np, cfg.huber_pairs, mg.lvls[0].pairs.idx.ptr, mg.lvls[0].pairs.c.ptr,
                    mg.lvls[0].pairs.base_w.ptr, d_sol.ptr, mg.lvls[0].pairs.w.ptr, d_cnts.ptr + 2);
                mg.lvls[0].pairs.rebuild_diag(nodes, plane, pin_flags, stream);
                mg.lvls[0].pairs.rebuild_inv_d(nz, ny, nx, plane, explicit_edges,
                                               d_W.ptr, mg.lvls[0].wx_ptr(), mg.lvls[0].wy_ptr(), mg.lvls[0].wz_ptr(),
                                               stream);
                CUDA_CHECK(cudaMemcpyAsync(l0_w.data(), mg.lvls[0].pairs.w.ptr, np * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                for (size_t ri = 0; ri < raw_pairs.size(); ++ri) {
                    if (raw_to_l0[ri] != std::numeric_limits<size_t>::max()) raw_w_cur[ri] = l0_w[raw_to_l0[ri]];
                }
            }
            if (outer > 0 && explicit_edges) {
                reweight_edges_huber_kernel<<<grid_planes(nz, ny, nx), dim3(BX, BY, 1), 0, stream>>>(
                    nz, ny, nx, plane, cfg.huber_wsm, d_W.ptr, d_sol.ptr,
                    d_txe.ptr, d_tye.ptr, d_tze.ptr,
                    mg.lvls[0].wx.ptr, mg.lvls[0].wy.ptr, mg.lvls[0].wz.ptr,
                    d_cnts.ptr + 0, d_cnts.ptr + 1);
                build_rhs_from_edges_kernel<<<grid_planes(nz, ny, nx), dim3(BX, BY, 1), 0, stream>>>(
                    nz, ny, nx, plane, mg.lvls[0].wx.ptr, mg.lvls[0].wy.ptr, mg.lvls[0].wz.ptr,
                    d_txe.ptr, d_tye.ptr, d_tze.ptr, d_rhs.ptr, pin_flags);
            }
            if (outer > 0) {
                unsigned long long hc[3]{};
                CUDA_CHECK(cudaMemcpyAsync(hc, d_cnts.ptr, 3 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                down_edges = hc[0]; tot_edges = hc[1]; down_pairs = hc[2];
            }

            mg.build_coarse_levels(cfg, raw_pairs, (cfg.huber_pairs > 0.0 && outer > 0) ? &raw_w_cur : nullptr, stream);
            stats.num_levels = mg.lvls.size();
            stats.coarsest_M = mg.coarsest_M;

            const size_t base_bytes = d_W.n * sizeof(float) + (d_rhs.n + d_sol.n) * sizeof(double) +
                                      d_work.n * sizeof(float) +
                                      (mg.lvls[0].wx.n + mg.lvls[0].wy.n + mg.lvls[0].wz.n +
                                       d_txe.n + d_tye.n + d_tze.n) * sizeof(float) +
                                      mg.lvls[0].inv_diag.n * sizeof(float) + mg.lvls[0].tmp.n * sizeof(float) +
                                      mg.lvls[0].pairs.idx.n * sizeof(uint64_t) +
                                      mg.lvls[0].pairs.csr_bytes() +
                                      (mg.lvls[0].pairs.c.n + mg.lvls[0].pairs.w.n + mg.lvls[0].pairs.base_w.n +
                                       mg.lvls[0].pairs.dots.n + mg.lvls[0].pairs.pair_diag.n) * sizeof(float);
            stats.peak_vram_est_bytes = std::max(stats.peak_vram_est_bytes, base_bytes + mg.coarse_bytes());

            CUDA_CHECK(cudaMemsetAsync(sc.r2, 0, sizeof(double), stream));
            dot_kernel<double><<<grid_1d_cap(nodes), 256, 0, stream>>>(nodes, d_rhs.ptr, d_rhs.ptr, sc.r2);
            double b2 = 0.0;
            CUDA_CHECK(cudaMemcpyAsync(&b2, sc.r2, sizeof(double), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const double bnorm = std::max(1.0, std::sqrt(b2));
            const double target_rtol = (outer + 1 == n_outer) ? cfg.rtol : std::max(cfg.rtol, cfg.irls_rtol);
            const int outer_budget = (outer + 1 == n_outer) ? cfg.maxiter : std::min(cfg.maxiter, cfg.irls_maxiter);

            const auto t_pcg0 = std::chrono::steady_clock::now();
            stats.setup_s += std::chrono::duration<double>(t_pcg0 - t_outer0).count();

            bool used_fmg = false;
            if (outer == 0 && cfg.fmg && !has_init && b2 > 0.0) {
                normalize_f64_to_f32_kernel<<<grid_1d_full(nodes), 256, 0, stream>>>(
                    nodes, plane, pin_flags, 1.0 / std::sqrt(b2), d_rhs.ptr, r_f);
                CUDA_CHECK(cudaMemsetAsync(x_in, 0, nodes * sizeof(float), stream));
                mg.launch_fmg_init(r_f, x_in);
                accum_sol_kernel<<<grid_1d_full(nodes), 256, 0, stream>>>(nodes, plane, pin_flags, std::sqrt(b2), x_in, d_sol.ptr);
                used_fmg = true;
            }

            int outer_iters = 0;
            double true_rel = 1.0;
            for (int def = 0; def < 25; ++def) {
                double r2 = 0.0;
                if (outer == 0 && def == 0 && !has_init && !used_fmg) {
                    // Initial sol is zero -> exact residual is rhs.
                    CUDA_CHECK(cudaMemcpyAsync(d_r64, d_rhs.ptr, nodes * sizeof(double), cudaMemcpyDeviceToDevice, stream));
                    r2 = b2;
                } else {
                    r2 = compute_outer_residual_f64(
                        nz, ny, nx, plane, z_chunk, explicit_edges,
                        d_W.ptr, mg.lvls[0].wx_ptr(), mg.lvls[0].wy_ptr(), mg.lvls[0].wz_ptr(),
                        np, mg.lvls[0].pairs.idx.ptr, mg.lvls[0].pairs.c.ptr, mg.lvls[0].pairs.w.ptr,
                        d_rhs.ptr, d_sol.ptr, d_r64, sc.r2, stream, pin_flags);
                }
                true_rel = std::sqrt(std::max(0.0, r2)) / bnorm;
                if (true_rel <= target_rtol || outer_iters >= outer_budget) break;
                const double r_norm = std::sqrt(r2);
                if (r_norm == 0.0) break;

                normalize_f64_to_f32_kernel<<<grid_1d_full(nodes), 256, 0, stream>>>(
                    nodes, plane, pin_flags, 1.0 / r_norm, d_r64, r_f);
                CUDA_CHECK(cudaMemsetAsync(x_in, 0, nodes * sizeof(float), stream));
                const double inner_rtol = std::clamp(0.25 * target_rtol / true_rel, 1e-5, 0.5);
                const int rem = outer_budget - outer_iters;
                double inner_rel = 0.0;
                char tag[64];
                std::snprintf(tag, sizeof(tag), "outer=%d def=%d", outer, def);
                const int it_d = run_inner_pcg<float>(
                    mg, sc, 1.0, inner_rtol, rem, cfg.check_every, cfg.cuda_graph,
                    x_in, p_f, r_f, zap_f, stream, !quiet, tag, inner_rel);
                outer_iters += it_d;
                accum_sol_kernel<<<grid_1d_full(nodes), 256, 0, stream>>>(nodes, plane, pin_flags, r_norm, x_in, d_sol.ptr);
                if (it_d == 0) break;
            }
            const double r2_final = compute_outer_residual_f64(
                nz, ny, nx, plane, z_chunk, explicit_edges,
                d_W.ptr, mg.lvls[0].wx_ptr(), mg.lvls[0].wy_ptr(), mg.lvls[0].wz_ptr(),
                np, mg.lvls[0].pairs.idx.ptr, mg.lvls[0].pairs.c.ptr, mg.lvls[0].pairs.w.ptr,
                d_rhs.ptr, d_sol.ptr, d_r64, sc.r2, stream, pin_flags);
            true_rel = std::sqrt(std::max(0.0, r2_final)) / bnorm;
            const double pcg_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pcg0).count();
            stats.pcg_s += pcg_dt;
            stats.total_iters += outer_iters;
            stats.true_rel = true_rel;
            stats.down_edges = down_edges;
            stats.tot_edges = tot_edges;
            stats.down_pairs = down_pairs;
            if (!quiet) {
                const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                std::cout << "outer=" << outer << " iters=" << outer_iters << " true_rel=" << true_rel
                          << " down_edges=" << down_edges << "/" << tot_edges
                          << " down_pairs=" << down_pairs << "/" << np
                          << " pcg_s=" << pcg_dt << " elapsed_s=" << elapsed << std::endl;
            }
        }
        if (explicit_edges) {
            d_wx = std::move(mg.lvls[0].wx);
            d_wy = std::move(mg.lvls[0].wy);
            d_wz = std::move(mg.lvls[0].wz);
        }
    } else {
        // Exact FP64 mode.
        DevBuf<double> d_p(nodes), d_r(nodes), d_zap(nodes);
        CudaMGHierarchy<double> mg;
        mg.pin_flags = pin_flags;
        mg.lvls.resize(1);
        mg.lvls[0].nz = nz; mg.lvls[0].ny = ny; mg.lvls[0].nx = nx;
        mg.lvls[0].plane = plane; mg.lvls[0].nodes = nodes;
        mg.lvls[0].z_chunk = z_chunk;
        mg.lvls[0].explicit_edges = explicit_edges;
        mg.lvls[0].W_ext = d_W.ptr;
        if (explicit_edges) {
            mg.lvls[0].wx = std::move(d_wx);
            mg.lvls[0].wy = std::move(d_wy);
            mg.lvls[0].wz = std::move(d_wz);
        }
        if (np > 0) {
            mg.lvls[0].pairs.np = np;
            mg.lvls[0].pairs.h_idx = l0_idx;
            mg.lvls[0].pairs.h_c = l0_c;
            mg.lvls[0].pairs.h_w = l0_w;
            mg.lvls[0].pairs.upload(nodes, ny, nx, cfg.huber_pairs > 0.0, false, stream, pin_flags);
        }

        for (int outer = 0; outer < n_outer; ++outer) {
            const auto t_outer0 = std::chrono::steady_clock::now();
            unsigned long long down_edges = 0, tot_edges = 0, down_pairs = 0;
            d_cnts.zero(stream);

            if (outer > 0 && cfg.huber_pairs > 0.0 && np > 0) {
                pair_reweight_huber_kernel<<<grid_1d_full(np), 256, 0, stream>>>(
                    np, cfg.huber_pairs, mg.lvls[0].pairs.idx.ptr, mg.lvls[0].pairs.c.ptr,
                    mg.lvls[0].pairs.base_w.ptr, d_sol.ptr, mg.lvls[0].pairs.w.ptr, d_cnts.ptr + 2);
                mg.lvls[0].pairs.rebuild_diag(nodes, plane, pin_flags, stream);
                mg.lvls[0].pairs.rebuild_inv_d(nz, ny, nx, plane, explicit_edges,
                                               d_W.ptr, mg.lvls[0].wx_ptr(), mg.lvls[0].wy_ptr(), mg.lvls[0].wz_ptr(),
                                               stream);
                CUDA_CHECK(cudaMemcpyAsync(l0_w.data(), mg.lvls[0].pairs.w.ptr, np * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                for (size_t ri = 0; ri < raw_pairs.size(); ++ri) {
                    if (raw_to_l0[ri] != std::numeric_limits<size_t>::max()) raw_w_cur[ri] = l0_w[raw_to_l0[ri]];
                }
            }
            if (outer > 0 && explicit_edges) {
                reweight_edges_huber_kernel<<<grid_planes(nz, ny, nx), dim3(BX, BY, 1), 0, stream>>>(
                    nz, ny, nx, plane, cfg.huber_wsm, d_W.ptr, d_sol.ptr,
                    d_txe.ptr, d_tye.ptr, d_tze.ptr,
                    mg.lvls[0].wx.ptr, mg.lvls[0].wy.ptr, mg.lvls[0].wz.ptr,
                    d_cnts.ptr + 0, d_cnts.ptr + 1);
                build_rhs_from_edges_kernel<<<grid_planes(nz, ny, nx), dim3(BX, BY, 1), 0, stream>>>(
                    nz, ny, nx, plane, mg.lvls[0].wx.ptr, mg.lvls[0].wy.ptr, mg.lvls[0].wz.ptr,
                    d_txe.ptr, d_tye.ptr, d_tze.ptr, d_rhs.ptr, pin_flags);
            }
            if (outer > 0) {
                unsigned long long hc[3]{};
                CUDA_CHECK(cudaMemcpyAsync(hc, d_cnts.ptr, 3 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                down_edges = hc[0]; tot_edges = hc[1]; down_pairs = hc[2];
            }

            mg.build_coarse_levels(cfg, raw_pairs, (cfg.huber_pairs > 0.0 && outer > 0) ? &raw_w_cur : nullptr, stream);
            stats.num_levels = mg.lvls.size();
            stats.coarsest_M = mg.coarsest_M;

            const size_t base_bytes = d_W.n * sizeof(float) +
                                      (d_rhs.n + d_sol.n + d_p.n + d_r.n + d_zap.n) * sizeof(double) +
                                      (mg.lvls[0].wx.n + mg.lvls[0].wy.n + mg.lvls[0].wz.n +
                                       d_txe.n + d_tye.n + d_tze.n) * sizeof(float) +
                                      (mg.lvls[0].inv_diag.n + mg.lvls[0].tmp.n) * sizeof(double) +
                                      mg.lvls[0].pairs.idx.n * sizeof(uint64_t) +
                                      mg.lvls[0].pairs.csr_bytes() +
                                      (mg.lvls[0].pairs.c.n + mg.lvls[0].pairs.w.n + mg.lvls[0].pairs.base_w.n) * sizeof(float) +
                                      (mg.lvls[0].pairs.dots.n + mg.lvls[0].pairs.pair_diag.n) * sizeof(double);
            stats.peak_vram_est_bytes = std::max(stats.peak_vram_est_bytes, base_bytes + mg.coarse_bytes());

            CUDA_CHECK(cudaMemsetAsync(sc.r2, 0, sizeof(double), stream));
            dot_kernel<double><<<grid_1d_cap(nodes), 256, 0, stream>>>(nodes, d_rhs.ptr, d_rhs.ptr, sc.r2);
            double b2 = 0.0;
            CUDA_CHECK(cudaMemcpyAsync(&b2, sc.r2, sizeof(double), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const double bnorm = std::max(1.0, std::sqrt(b2));
            const double target_rtol = (outer + 1 == n_outer) ? cfg.rtol : std::max(cfg.rtol, cfg.irls_rtol);
            const int outer_budget = (outer + 1 == n_outer) ? cfg.maxiter : std::min(cfg.maxiter, cfg.irls_maxiter);

            const auto t_pcg0 = std::chrono::steady_clock::now();
            stats.setup_s += std::chrono::duration<double>(t_pcg0 - t_outer0).count();

            if (outer == 0 && cfg.fmg && !has_init && b2 > 0.0) {
                mg.launch_fmg_init(d_rhs.ptr, d_sol.ptr);
            }

            compute_outer_residual_f64(
                nz, ny, nx, plane, z_chunk, explicit_edges,
                d_W.ptr, mg.lvls[0].wx_ptr(), mg.lvls[0].wy_ptr(), mg.lvls[0].wz_ptr(),
                np, mg.lvls[0].pairs.idx.ptr, mg.lvls[0].pairs.c.ptr, mg.lvls[0].pairs.w.ptr,
                d_rhs.ptr, d_sol.ptr, d_r.ptr, sc.r2, stream, pin_flags);
            double inner_rel = 0.0;
            char tag[64];
            std::snprintf(tag, sizeof(tag), "outer=%d", outer);
            const int outer_iters = run_inner_pcg<double>(
                mg, sc, bnorm, target_rtol, outer_budget, cfg.check_every, cfg.cuda_graph,
                d_sol.ptr, d_p.ptr, d_r.ptr, d_zap.ptr, stream, !quiet, tag, inner_rel);

            const double r2_final = compute_outer_residual_f64(
                nz, ny, nx, plane, z_chunk, explicit_edges,
                d_W.ptr, mg.lvls[0].wx_ptr(), mg.lvls[0].wy_ptr(), mg.lvls[0].wz_ptr(),
                np, mg.lvls[0].pairs.idx.ptr, mg.lvls[0].pairs.c.ptr, mg.lvls[0].pairs.w.ptr,
                d_rhs.ptr, d_sol.ptr, d_r.ptr, sc.r2, stream, pin_flags);
            const double true_rel = std::sqrt(std::max(0.0, r2_final)) / bnorm;
            const double pcg_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pcg0).count();
            stats.pcg_s += pcg_dt;
            stats.total_iters += outer_iters;
            stats.true_rel = true_rel;
            stats.down_edges = down_edges;
            stats.tot_edges = tot_edges;
            stats.down_pairs = down_pairs;
            if (!quiet) {
                const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                std::cout << "outer=" << outer << " iters=" << outer_iters << " true_rel=" << true_rel
                          << " down_edges=" << down_edges << "/" << tot_edges
                          << " down_pairs=" << down_pairs << "/" << np
                          << " pcg_s=" << pcg_dt << " elapsed_s=" << elapsed << std::endl;
            }
        }
        if (explicit_edges) {
            d_wx = std::move(mg.lvls[0].wx);
            d_wy = std::move(mg.lvls[0].wy);
            d_wz = std::move(mg.lvls[0].wz);
        }
    }
    stats.total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return stats;
}

static void run_gpu_inpaint(
    size_t nz, size_t ny, size_t nx, int passes,
    DevBuf<float>& d_Tx, DevBuf<float>& d_Ty, DevBuf<float>& d_Tz,
    const DevBuf<uint8_t>& d_O, cudaStream_t stream,
    double& out_valid_frac) {
    const size_t plane = ny * nx, nodes = nz * plane;
    DevBuf<float> d_Txn(nodes), d_Tyn(nodes), d_Tzn(nodes);
    DevBuf<uint8_t> d_valid(nodes), d_valid_n(nodes);
    CUDA_CHECK(cudaMemcpyAsync(d_valid.ptr, d_O.ptr, nodes, cudaMemcpyDeviceToDevice, stream));
    const dim3 gp = grid_planes(nz, ny, nx);
    const dim3 bl(BX, BY, 1);
    for (int pass = 0; pass < passes; ++pass) {
        inpaint_pass_kernel<<<gp, bl, 0, stream>>>(
            nz, ny, nx, plane, d_Tx.ptr, d_Ty.ptr, d_Tz.ptr, d_O.ptr, d_valid.ptr,
            d_Txn.ptr, d_Tyn.ptr, d_Tzn.ptr, d_valid_n.ptr);
        std::swap(d_Tx, d_Txn);
        std::swap(d_Ty, d_Tyn);
        std::swap(d_Tz, d_Tzn);
        std::swap(d_valid, d_valid_n);
    }
    DevBuf<unsigned long long> d_cnt(1);
    d_cnt.zero(stream);
    count_u8_kernel<<<grid_1d_cap(nodes), 256, 0, stream>>>(nodes, d_valid.ptr, d_cnt.ptr);
    unsigned long long nval = 0;
    CUDA_CHECK(cudaMemcpyAsync(&nval, d_cnt.ptr, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    out_valid_frac = double(nval) / double(nodes);
}

// ============================================================================
// Built-in Self-Test Suite (5 controls)
// ============================================================================

static double host_dot_d(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

static uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double rand_unit(uint64_t& state) {
    return (double(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static std::vector<double> extract_plane_from_npy_resampled(
    const std::string& npy_path, double src_oz, double src_oy, double src_ox, double src_sp,
    double target_z, double dst_oy, double dst_ox, double dst_sp,
    size_t dst_ny, size_t dst_nx);

struct StitchStats {
    double min_val = 0.0;
    double max_val = 0.0;
    bool valid = false;
    bool obs_valid = false;
    double obs_min = 0.0;
    double obs_p05 = 0.0;
    double obs_p50 = 0.0;
    double obs_p95 = 0.0;
    double obs_max = 0.0;
    size_t obs_count = 0;
};

static void compute_observed_range(const std::string& field_path, const std::string& mask_path, StitchStats& st) {
    MappedNpy f(field_path, true);
    MappedNpy m(mask_path, true);
    if (f.shape().size() != 3 || f.shape() != m.shape()) return;
    const size_t nz = f.shape()[0], ny = f.shape()[1], nx = f.shape()[2];
    const size_t pl = ny * nx;
    const size_t step_z = std::max<size_t>(1, nz / 64);
    const size_t approx_total = ((nz + step_z - 1) / step_z) * pl;
    const size_t stride = std::max<size_t>(1, approx_total / 1048576);
    double lo = std::numeric_limits<double>::infinity();
    double hi = -std::numeric_limits<double>::infinity();
    size_t cnt = 0;
    std::vector<double> samples;
    samples.reserve(std::min<size_t>(approx_total, 1048576));
    for (size_t z = 0; z < nz; z += step_z) {
        const size_t zb = z * pl;
        for (size_t i = 0; i < pl; ++i) {
            if (!m.as_u8(zb + i)) continue;
            const double v = f.as_double(zb + i);
            if (!std::isfinite(v)) continue;
            if (v < lo) lo = v;
            if (v > hi) hi = v;
            if (cnt % stride == 0) samples.push_back(v);
            ++cnt;
        }
    }
    if (!cnt || samples.empty()) return;
    std::sort(samples.begin(), samples.end());
    auto q = [&](double p) {
        const size_t idx = std::min(samples.size() - 1, static_cast<size_t>(p * double(samples.size() - 1)));
        return samples[idx];
    };
    st.obs_valid = true;
    st.obs_min = lo;
    st.obs_p05 = q(0.05);
    st.obs_p50 = q(0.50);
    st.obs_p95 = q(0.95);
    st.obs_max = hi;
    st.obs_count = cnt;
}

static StitchStats stitch_schwarz_bands_npy(
    const wsm_ridge::BandPlan& plan, const std::vector<std::string>& band_npy,
    size_t z_begin, size_t total_nz, size_t ny, size_t nx,
    const std::string& out_dtype, const std::string& out_path,
    bool cleanup_stream = false);

static int run_self_tests(const SolverConfig& base_cfg) {
    CUDA_CHECK(cudaSetDevice(base_cfg.device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, base_cfg.device));
    std::cout << "SELF_TEST device=" << base_cfg.device << " name=\"" << prop.name
              << "\" sm=" << prop.major << prop.minor << std::endl;

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // Control 1: Operator symmetry & V-cycle symmetry/SPD for {rbgs, jacobi} x {no_pairs, pairs} x {nodal, explicit}.
    {
        const size_t nz = 12, ny = 14, nx = 16, plane = ny * nx, nodes = nz * plane;
        uint64_t rng = 12345ULL;
        std::vector<float> h_W(nodes), h_wx(nodes), h_wy(nodes), h_wz(nodes);
        for (size_t i = 0; i < nodes; ++i) {
            h_W[i] = (rand_unit(rng) > 0.3) ? 1.0f : static_cast<float>(1e-4 + 1e-3 * std::abs(rand_unit(rng)));
        }
        for (size_t z = 0; z < nz; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = z * plane + y * nx + x;
                    if (x + 1 < nx) h_wx[i] = 0.5f * (h_W[i] + h_W[i + 1]);
                    if (y + 1 < ny) h_wy[i] = 0.5f * (h_W[i] + h_W[i + nx]);
                    if (z + 1 < nz) h_wz[i] = 0.5f * (h_W[i] + h_W[i + plane]);
                }
        std::vector<PairRec> raw_pairs;
        for (int p = 0; p < 40; ++p) {
            PairRec rec{};
            rec.a[0] = float(1.0 + (nx - 3.0) * (0.5 + 0.5 * rand_unit(rng)));
            rec.a[1] = float(1.0 + (ny - 3.0) * (0.5 + 0.5 * rand_unit(rng)));
            rec.a[2] = float(1.0 + (nz - 3.0) * (0.5 + 0.5 * rand_unit(rng)));
            rec.b[0] = float(1.0 + (nx - 3.0) * (0.5 + 0.5 * rand_unit(rng)));
            rec.b[1] = float(1.0 + (ny - 3.0) * (0.5 + 0.5 * rand_unit(rng)));
            rec.b[2] = float(1.0 + (nz - 3.0) * (0.5 + 0.5 * rand_unit(rng)));
            rec.w = 1.0f;
            rec.tag = 0;
            raw_pairs.push_back(rec);
        }
        std::vector<double> u(nodes, 0.0), v(nodes, 0.0);
        for (size_t i = 1; i < nodes; ++i) { u[i] = rand_unit(rng); v[i] = rand_unit(rng); }

        DevBuf<float> d_W(nodes), d_wx(nodes), d_wy(nodes), d_wz(nodes);
        CUDA_CHECK(cudaMemcpyAsync(d_W.ptr, h_W.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_wx.ptr, h_wx.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_wy.ptr, h_wy.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_wz.ptr, h_wz.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));

        DevBuf<double> d_u(nodes), d_v(nodes), d_out1(nodes), d_out2(nodes);
        CUDA_CHECK(cudaMemcpyAsync(d_u.ptr, u.data(), nodes * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_v.ptr, v.data(), nodes * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<double> o1(nodes), o2(nodes);

        for (int exp_e = 0; exp_e < 2; ++exp_e) {
            for (int use_p = 0; use_p < 2; ++use_p) {
                for (const char* sm : {"rbgs", "jacobi"}) {
                    SolverConfig tc = base_cfg;
                    tc.smoother = sm;
                    tc.coarsen = "arith";
                    tc.coarse_max = 128;
                    tc.alpha_fib = use_p ? 2.0 : 0.0;
                    tc.sp = 1.0; tc.src_sp = 1.0; tc.ox = 0.0; tc.oy = 0.0; tc.oz = 0.0;
                    tc.vcycle_sweeps = 1;

                    CudaMGHierarchy<double> mg;
                    mg.lvls.resize(1);
                    auto& L0 = mg.lvls[0];
                    L0.nz = nz; L0.ny = ny; L0.nx = nx; L0.plane = plane; L0.nodes = nodes;
                    L0.z_chunk = pick_z_chunk(nz, ny, nx);
                    L0.explicit_edges = (exp_e != 0);
                    L0.W_ext = d_W.ptr;
                    if (exp_e) {
                        L0.wx.alloc(nodes); L0.wy.alloc(nodes); L0.wz.alloc(nodes);
                        CUDA_CHECK(cudaMemcpyAsync(L0.wx.ptr, h_wx.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(L0.wy.ptr, h_wy.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(L0.wz.ptr, h_wz.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
                    }
                    if (use_p) {
                        std::vector<PairStencil64> ps_l;
                        for (const auto& rec : raw_pairs) {
                            PairStencil64 ps{};
                            if (wsm_ridge::build_trilin_pair(rec, 1.0, 0, 0, 0, 1, 1, 1, nz, ny, nx, tc.alpha_fib, ps))
                                ps_l.push_back(ps);
                        }
                        L0.pairs.np = ps_l.size();
                        L0.pairs.h_idx.resize(16 * L0.pairs.np);
                        L0.pairs.h_c.resize(16 * L0.pairs.np);
                        L0.pairs.h_w.resize(L0.pairs.np);
                        for (size_t pi = 0; pi < L0.pairs.np; ++pi) {
                            L0.pairs.h_w[pi] = ps_l[pi].w;
                            for (int k = 0; k < 16; ++k) {
                                L0.pairs.h_idx[size_t(k) * L0.pairs.np + pi] = ps_l[pi].idx[k];
                                L0.pairs.h_c[size_t(k) * L0.pairs.np + pi] = ps_l[pi].c[k];
                            }
                        }
                        L0.pairs.upload(nodes, ny, nx, false, false, stream);
                    }
                    mg.build_coarse_levels(tc, use_p ? raw_pairs : std::vector<PairRec>{}, nullptr, stream);

                    // Operator symmetry: u^T A v == v^T A u.
                    mg.launch_matvec(0, d_v.ptr, d_out1.ptr);
                    mg.launch_matvec(0, d_u.ptr, d_out2.ptr);
                    CUDA_CHECK(cudaMemcpyAsync(o1.data(), d_out1.ptr, nodes * sizeof(double), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(o2.data(), d_out2.ptr, nodes * sizeof(double), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    const double uAv = host_dot_d(u, o1);
                    const double vAu = host_dot_d(v, o2);
                    const double sym_A = std::abs(uAv - vAu) / std::max(1.0, std::abs(uAv));
                    check(sym_A < 1e-13, "operator symmetry failed");

                    // V-cycle symmetry & SPD: u^T M^{-1} v == v^T M^{-1} u, u^T M^{-1} u > 0.
                    mg.launch_vcycle(0, d_v.ptr, d_out1.ptr);
                    mg.launch_vcycle(0, d_u.ptr, d_out2.ptr);
                    CUDA_CHECK(cudaMemcpyAsync(o1.data(), d_out1.ptr, nodes * sizeof(double), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(o2.data(), d_out2.ptr, nodes * sizeof(double), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    const double uMv = host_dot_d(u, o1);
                    const double vMu = host_dot_d(v, o2);
                    const double uMu = host_dot_d(u, o2);
                    const double sym_M = std::abs(uMv - vMu) / std::max(1.0, std::abs(uMv));
                    check(sym_M < 1e-12 && uMu > 0.0,
                          std::string("V-cycle symmetry/SPD failed for ") + sm + " exp=" + std::to_string(exp_e) +
                              " pairs=" + std::to_string(use_p) + " sym=" + std::to_string(sym_M));
                    if (mg.can_fuse_rz_l0()) {
                        DevBuf<double> d_rz(1);
                        d_rz.zero(stream);
                        mg.launch_vcycle(0, d_u.ptr, d_out2.ptr, d_rz.ptr);
                        double rz_fused = 0.0;
                        CUDA_CHECK(cudaMemcpyAsync(&rz_fused, d_rz.ptr, sizeof(double), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        const double rz_err = std::abs(rz_fused - uMu) / std::max(1.0, std::abs(uMu));
                        check(rz_err < 1e-12, "fused L0 dot(r,z) mismatch: " + std::to_string(rz_err));
                    }
                    std::cout << "  [1] sym_check sm=" << sm << " explicit=" << exp_e << " pairs=" << use_p
                              << " sym_A=" << sym_A << " sym_M=" << sym_M << " uMu=" << uMu << " PASS\n";
                }
            }
        }
    }

    // Control 2: Exact analytic ramp + sinusoid recovery in mixed and fp64.
    {
        const size_t nz = 16, ny = 32, nx = 32, plane = ny * nx, nodes = nz * plane;
        auto f_exact = [&](size_t z, size_t y, size_t x) {
            return 0.07 * double(x) - 0.05 * double(y) + 0.03 * double(z) +
                   0.4 * std::sin(0.25 * double(x)) * std::cos(0.2 * double(y)) * std::cos(0.15 * double(z));
        };
        std::vector<float> h_W(nodes, 1.0f);
        std::vector<double> h_ex(nodes, 0.0), h_rhs(nodes, 0.0);
        const double f0 = f_exact(0, 0, 0);
        for (size_t z = 0; z < nz; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x)
                    h_ex[z * plane + y * nx + x] = f_exact(z, y, x) - f0;
        for (size_t z = 0; z < nz; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = z * plane + y * nx + x;
                    if (i == 0) continue;
                    double b = 0.0;
                    if (x + 1 < nx) b += h_ex[i] - h_ex[i + 1];
                    if (x > 0)      b += h_ex[i] - h_ex[i - 1];
                    if (y + 1 < ny) b += h_ex[i] - h_ex[i + nx];
                    if (y > 0)      b += h_ex[i] - h_ex[i - nx];
                    if (z + 1 < nz) b += h_ex[i] - h_ex[i + plane];
                    if (z > 0)      b += h_ex[i] - h_ex[i - plane];
                    h_rhs[i] = b;
                }
        for (const char* prec : {"mixed", "fp64"}) {
            DevBuf<float> d_W(nodes), dummy;
            DevBuf<double> d_rhs(nodes), d_sol(nodes);
            CUDA_CHECK(cudaMemcpyAsync(d_W.ptr, h_W.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_rhs.ptr, h_rhs.data(), nodes * sizeof(double), cudaMemcpyHostToDevice, stream));
            d_sol.zero(stream);
            SolverConfig tc = base_cfg;
            tc.precision = prec; tc.smoother = "rbgs"; tc.huber_wsm = 0.0; tc.huber_pairs = 0.0;
            tc.alpha_fib = 0.0; tc.rtol = 1e-10; tc.maxiter = 200; tc.coarse_max = 128;
            auto st = run_gpu_solve(tc, nz, ny, nx, d_W, dummy, dummy, dummy, dummy, dummy, dummy,
                                    d_rhs, d_sol, {}, {}, stream, true);
            std::vector<double> h_sol(nodes);
            CUDA_CHECK(cudaMemcpyAsync(h_sol.data(), d_sol.ptr, nodes * sizeof(double), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            double max_err = 0.0;
            for (size_t i = 0; i < nodes; ++i) max_err = std::max(max_err, std::abs(h_sol[i] - h_ex[i]));
            check(st.true_rel <= 1e-8 && max_err < 1e-7 && h_sol[0] == 0.0,
                  std::string("analytic recovery failed prec=") + prec + " max_err=" + std::to_string(max_err));
            std::cout << "  [2] analytic prec=" << prec << " iters=" << st.total_iters
                      << " true_rel=" << st.true_rel << " max_err=" << max_err << " PASS\n";
        }
    }

    // Control 3: GPU vs CPU inpaint_target 32-pass parity.
    {
        const size_t nz = 12, ny = 40, nx = 40, plane = ny * nx, nodes = nz * plane;
        uint64_t rng = 99999ULL;
        std::vector<float> Tx(nodes, 0.0f), Ty(nodes, 0.0f), Tz(nodes, 0.0f);
        std::vector<uint8_t> O(nodes, 0);
        for (size_t i = 0; i < nodes; ++i) {
            if (rand_unit(rng) > 0.72) {
                O[i] = 1;
                Tx[i] = float(rand_unit(rng));
                Ty[i] = float(rand_unit(rng));
                Tz[i] = float(0.2 * rand_unit(rng));
            }
        }
        // CPU reference.
        std::vector<float> cTx = Tx, cTy = Ty, cTz = Tz, nTx(nodes), nTy(nodes), nTz(nodes);
        std::vector<uint8_t> cv = O, nv(nodes);
        for (int pass = 0; pass < 32; ++pass) {
            for (size_t z = 0; z < nz; ++z)
                for (size_t y = 0; y < ny; ++y)
                    for (size_t x = 0; x < nx; ++x) {
                        const size_t i = z * plane + y * nx + x;
                        if (O[i]) { nTx[i] = cTx[i]; nTy[i] = cTy[i]; nTz[i] = cTz[i]; nv[i] = 1; continue; }
                        double s0 = 0, s1 = 0, s2 = 0; int cnt = 0;
                        auto acc = [&](size_t j) { if (cv[j]) { s0 += cTx[j]; s1 += cTy[j]; s2 += cTz[j]; ++cnt; } };
                        if (x > 0) acc(i - 1); if (x + 1 < nx) acc(i + 1);
                        if (y > 0) acc(i - nx); if (y + 1 < ny) acc(i + nx);
                        if (z > 0) acc(i - plane); if (z + 1 < nz) acc(i + plane);
                        if (cnt > 0) {
                            const double inv = 1.0 / double(cnt);
                            nTx[i] = float(s0 * inv); nTy[i] = float(s1 * inv); nTz[i] = float(s2 * inv); nv[i] = 1;
                        } else { nTx[i] = 0; nTy[i] = 0; nTz[i] = 0; nv[i] = 0; }
                    }
            cTx.swap(nTx); cTy.swap(nTy); cTz.swap(nTz); cv.swap(nv);
        }
        size_t cpu_nval = 0;
        for (auto v : cv) cpu_nval += (v != 0);
        const double cpu_vf = double(cpu_nval) / double(nodes);

        DevBuf<float> d_Tx(nodes), d_Ty(nodes), d_Tz(nodes);
        DevBuf<uint8_t> d_O(nodes);
        CUDA_CHECK(cudaMemcpyAsync(d_Tx.ptr, Tx.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_Ty.ptr, Ty.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_Tz.ptr, Tz.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_O.ptr, O.data(), nodes, cudaMemcpyHostToDevice, stream));
        double gpu_vf = 0.0;
        run_gpu_inpaint(nz, ny, nx, 32, d_Tx, d_Ty, d_Tz, d_O, stream, gpu_vf);
        std::vector<float> gTx(nodes), gTy(nodes), gTz(nodes);
        CUDA_CHECK(cudaMemcpyAsync(gTx.data(), d_Tx.ptr, nodes * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(gTy.data(), d_Ty.ptr, nodes * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(gTz.data(), d_Tz.ptr, nodes * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double max_d = 0.0;
        for (size_t i = 0; i < nodes; ++i) {
            max_d = std::max(max_d, double(std::abs(gTx[i] - cTx[i])));
            max_d = std::max(max_d, double(std::abs(gTy[i] - cTy[i])));
            max_d = std::max(max_d, double(std::abs(gTz[i] - cTz[i])));
        }
        check(max_d < 1e-6 && std::abs(gpu_vf - cpu_vf) < 1e-12,
              "inpaint parity failed max_d=" + std::to_string(max_d));
        std::cout << "  [3] inpaint_32 valid_frac=" << gpu_vf << " max_diff=" << max_d << " PASS\n";
    }

    // Control 4: Discontinuous 1.0/1e-4 weights + inpaint=32 + SPZPAIR1 + Huber WSM + Huber pairs IRLS + graph parity.
    {
        const size_t nz = 16, ny = 48, nx = 48, plane = ny * nx, nodes = nz * plane;
        uint64_t rng = 777ULL;
        std::vector<float> h_W(nodes, 1e-4f), h_Tx(nodes, 0.0f), h_Ty(nodes, 0.0f), h_Tz(nodes, 0.0f);
        std::vector<uint8_t> h_O(nodes, 0);
        for (size_t z = 0; z < nz; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = z * plane + y * nx + x;
                    const double dx = double(x) - 23.5, dy = double(y) - 23.5;
                    const double r = std::hypot(dx, dy);
                    if (std::fmod(r, 6.0) < 1.8) {
                        h_O[i] = 1;
                        h_W[i] = 1.0f;
                        const double invr = 1.0 / std::max(1.0, r);
                        h_Tx[i] = float(0.15 * dx * invr + ((rand_unit(rng) > 0.98) ? 2.5 : 0.0));
                        h_Ty[i] = float(0.15 * dy * invr);
                        h_Tz[i] = 0.005f;
                    }
                }
        std::vector<PairRec> raw_pairs;
        for (int p = 0; p < 120; ++p) {
            PairRec rec{};
            rec.a[0] = float(4.0 + 38.0 * (0.5 + 0.5 * rand_unit(rng)));
            rec.a[1] = float(4.0 + 38.0 * (0.5 + 0.5 * rand_unit(rng)));
            rec.a[2] = float(2.0 + 12.0 * (0.5 + 0.5 * rand_unit(rng)));
            rec.b[0] = rec.a[0] + float(2.0 * rand_unit(rng));
            rec.b[1] = rec.a[1] + float(2.0 * rand_unit(rng));
            rec.b[2] = rec.a[2] + float(0.5 * rand_unit(rng));
            if (p < 12) {
                // Connect two well-supported W=1.0 sheets separated by 3 turns (r=0.7 vs r=18.5).
                rec.a[0] = 24.0f; rec.a[1] = 24.0f; rec.a[2] = float(2 + p);
                rec.b[0] = 42.0f; rec.b[1] = 24.0f; rec.b[2] = float(2 + p);
                rec.w = 1.0f;
            } else {
                rec.w = 1.0f;
            }
            raw_pairs.push_back(rec);
        }
        std::vector<PairStencil64> l0_st;
        for (const auto& r : raw_pairs) {
            PairStencil64 ps{};
            if (wsm_ridge::build_trilin_pair(r, 1.0, 0, 0, 0, 1, 1, 1, nz, ny, nx, 0.1, ps)) l0_st.push_back(ps);
        }

        std::vector<double> sol_graph, sol_nograph;
        for (int g = 0; g < 2; ++g) {
            DevBuf<float> d_W(nodes), d_Tx(nodes), d_Ty(nodes), d_Tz(nodes);
            DevBuf<uint8_t> d_O(nodes);
            CUDA_CHECK(cudaMemcpyAsync(d_W.ptr, h_W.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_Tx.ptr, h_Tx.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_Ty.ptr, h_Ty.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_Tz.ptr, h_Tz.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_O.ptr, h_O.data(), nodes, cudaMemcpyHostToDevice, stream));
            double vf = 0.0;
            run_gpu_inpaint(nz, ny, nx, 32, d_Tx, d_Ty, d_Tz, d_O, stream, vf);
            DevBuf<float> d_wx(nodes), d_wy(nodes), d_wz(nodes), d_txe(nodes), d_tye(nodes), d_tze(nodes);
            DevBuf<double> d_rhs(nodes), d_sol(nodes);
            build_edge_targets_and_weights_kernel<<<grid_planes(nz, ny, nx), dim3(BX, BY, 1), 0, stream>>>(
                nz, ny, nx, plane, 1.0, d_W.ptr, d_Tx.ptr, d_Ty.ptr, d_Tz.ptr,
                d_wx.ptr, d_wy.ptr, d_wz.ptr, d_txe.ptr, d_tye.ptr, d_tze.ptr);
            build_rhs_from_edges_kernel<<<grid_planes(nz, ny, nx), dim3(BX, BY, 1), 0, stream>>>(
                nz, ny, nx, plane, d_wx.ptr, d_wy.ptr, d_wz.ptr, d_txe.ptr, d_tye.ptr, d_tze.ptr, d_rhs.ptr);
            d_sol.zero(stream);
            SolverConfig tc = base_cfg;
            tc.precision = "mixed"; tc.smoother = "rbgs"; tc.alpha_fib = 0.1;
            tc.huber_wsm = 0.2; tc.huber_pairs = 0.25; tc.irls_steps = 3;
            tc.sp = 1.0; tc.src_sp = 1.0; tc.ox = 0.0; tc.oy = 0.0; tc.oz = 0.0;
            tc.rtol = 1e-8; tc.maxiter = 1000; tc.coarse_max = 256; tc.cuda_graph = (g == 1);
            auto st = run_gpu_solve(tc, nz, ny, nx, d_W, d_wx, d_wy, d_wz, d_txe, d_tye, d_tze,
                                    d_rhs, d_sol, raw_pairs, l0_st, stream, true);
            std::vector<double> hs(nodes);
            CUDA_CHECK(cudaMemcpyAsync(hs.data(), d_sol.ptr, nodes * sizeof(double), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            check(st.true_rel <= 1e-8 && st.down_edges > 0 && st.down_pairs > 0 && hs[0] == 0.0,
                  "Huber IRLS self-test failed rel=" + std::to_string(st.true_rel) +
                      " down_e=" + std::to_string(st.down_edges) + " down_p=" + std::to_string(st.down_pairs));
            std::cout << "  [4] huber_irls graph=" << g << " iters=" << st.total_iters
                      << " true_rel=" << st.true_rel << " down_edges=" << st.down_edges
                      << " down_pairs=" << st.down_pairs << " PASS\n";
            if (g == 0) sol_nograph = std::move(hs);
            else sol_graph = std::move(hs);
        }
        double gdiff = 0.0, gl2 = 0.0, rl2 = 0.0;
        for (size_t i = 0; i < nodes; ++i) {
            const double d = sol_graph[i] - sol_nograph[i];
            gdiff = std::max(gdiff, std::abs(d));
            gl2 += d * d;
            rl2 += sol_nograph[i] * sol_nograph[i];
        }
        const double grel = std::sqrt(gl2) / std::max(1e-30, std::sqrt(rl2));
        check(grel < 1e-4 && gdiff < 1e-3,
              "CUDA Graph vs non-graph mismatch: rel=" + std::to_string(grel) + " max=" + std::to_string(gdiff));
        std::cout << "  [4b] cuda_graph_parity rel_l2=" << grel << " max_diff=" << gdiff << " PASS\n";
    }

    // Control 5: Thin-Z anisotropic semi-coarsening on a connected 3D spiral (44 x 256 x 288, where nz hits 2).
    {
        const size_t nz = 44, ny = 256, nx = 288, plane = ny * nx, nodes = nz * plane;
        std::vector<float> h_W(nodes, 1e-4f);
        std::vector<double> h_rhs(nodes, 0.0);
        constexpr double kTwoPi = 6.28318530717958647692;
        for (size_t z = 0; z < nz; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = z * plane + y * nx + x;
                    const double dx = double(x) - 0.5 * double(nx - 1);
                    const double dy = double(y) - 0.5 * double(ny - 1);
                    const double r = std::hypot(dx, dy);
                    const double phase = r / 7.0 + std::atan2(dy, dx) / kTwoPi + 0.02 * double(z);
                    if (std::fmod(phase + 100.0, 1.0) < 0.27) h_W[i] = 1.0f;
                }
        for (size_t z = 0; z < nz; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = z * plane + y * nx + x;
                    if (i == 0) continue;
                    const double dx = double(x) - 0.5 * double(nx - 1);
                    const double dy = double(y) - 0.5 * double(ny - 1);
                    const double r = std::max(1.0, std::hypot(dx, dy));
                    const double dx_m = dx - 1.0;
                    const double dy_m = dy - 1.0;
                    double b = 0.0;
                    if (x + 1 < nx) b -= 0.5 * (h_W[i] + h_W[i + 1]) * (dx / r) * 0.15;
                    if (x > 0)      b += 0.5 * (h_W[i - 1] + h_W[i]) * (dx_m / std::max(1.0, std::hypot(dx_m, dy))) * 0.15;
                    if (y + 1 < ny) b -= 0.5 * (h_W[i] + h_W[i + nx]) * (dy / r) * 0.15;
                    if (y > 0)      b += 0.5 * (h_W[i - nx] + h_W[i]) * (dy_m / std::max(1.0, std::hypot(dx, dy_m))) * 0.15;
                    if (z + 1 < nz) b -= 0.5 * (h_W[i] + h_W[i + plane]) * 0.005;
                    if (z > 0)      b += 0.5 * (h_W[i - plane] + h_W[i]) * 0.005;
                    h_rhs[i] = b;
                }
        DevBuf<float> d_W(nodes), dummy;
        DevBuf<double> d_rhs(nodes), d_sol(nodes);
        CUDA_CHECK(cudaMemcpyAsync(d_W.ptr, h_W.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_rhs.ptr, h_rhs.data(), nodes * sizeof(double), cudaMemcpyHostToDevice, stream));
        d_sol.zero(stream);
        SolverConfig tc = base_cfg;
        tc.precision = "mixed"; tc.smoother = "rbgs"; tc.coarsen = "arith";
        tc.huber_wsm = 0.0; tc.huber_pairs = 0.0;
        tc.alpha_fib = 0.0; tc.rtol = 1e-8; tc.maxiter = 800; tc.coarse_max = 512; tc.cuda_graph = true;
        auto st = run_gpu_solve(tc, nz, ny, nx, d_W, dummy, dummy, dummy, dummy, dummy, dummy,
                                d_rhs, d_sol, {}, {}, stream, true);
        check(st.true_rel <= 1e-8, "thin-Z semi-coarsening failed rel=" + std::to_string(st.true_rel));
        std::cout << "  [5] thin_z_44x256x288 levels=" << st.num_levels << " M=" << st.coarsest_M
                  << " iters=" << st.total_iters << " true_rel=" << st.true_rel
                  << " pcg_s=" << st.pcg_s << " PASS\n";
    }

    // Control 6: Dynamic VRAM estimator accuracy, band planner invariants, and JSON round-trip.
    {
        const size_t nz = 16, ny = 48, nx = 48, plane = ny * nx, nodes = nz * plane;
        std::vector<float> h_W(nodes, 1.0f), h_ze(nodes, 0.0f);
        std::vector<double> h_rhs(nodes, 0.0);
        for (size_t z = 0; z < nz; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = z * plane + y * nx + x;
                    if (i != 0 && x + 1 < nx) h_rhs[i] = 1e-3 * ((i & 1) ? 1.0 : -1.0);
                }
        std::vector<PairRec> raw_pairs;
        std::vector<PairStencil64> l0_st;
        for (int p = 0; p < 40; ++p) {
            PairRec rec{};
            rec.a[0] = float(2 + (p % 20)); rec.a[1] = float(2 + (p % 15)); rec.a[2] = float(2 + (p % 10));
            rec.b[0] = rec.a[0] + 1.5f; rec.b[1] = rec.a[1] + 0.5f; rec.b[2] = rec.a[2] + 0.2f;
            rec.w = 1.0f;
            raw_pairs.push_back(rec);
            PairStencil64 ps{};
            if (wsm_ridge::build_trilin_pair(rec, 1.0, 0, 0, 0, 1, 1, 1, nz, ny, nx, 1.0, ps)) l0_st.push_back(ps);
        }
        struct VramCase { const char* prec; const char* sm; double hw; double hp; bool use_p; };
        const VramCase cases[] = {
            {"mixed", "rbgs", 0.0, 0.0, false},
            {"mixed", "jacobi", 0.0, 0.0, false},
            {"fp64", "rbgs", 0.0, 0.0, false},
            {"mixed", "rbgs", 0.2, 0.0, false},
            {"mixed", "rbgs", 0.0, 0.25, true},
        };
        double max_rel = 0.0;
        for (const auto& vc : cases) {
            DevBuf<float> d_W(nodes), d_wx, d_wy, d_wz, d_txe, d_tye, d_tze;
            DevBuf<double> d_rhs(nodes), d_sol(nodes);
            CUDA_CHECK(cudaMemcpyAsync(d_W.ptr, h_W.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_rhs.ptr, h_rhs.data(), nodes * sizeof(double), cudaMemcpyHostToDevice, stream));
            if (vc.hw > 0.0) {
                d_wx.alloc(nodes); d_wy.alloc(nodes); d_wz.alloc(nodes);
                d_txe.alloc(nodes); d_tye.alloc(nodes); d_tze.alloc(nodes);
                CUDA_CHECK(cudaMemcpyAsync(d_wx.ptr, h_W.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_wy.ptr, h_W.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_wz.ptr, h_W.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_txe.ptr, h_ze.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_tye.ptr, h_ze.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_tze.ptr, h_ze.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
            }
            d_sol.zero(stream);
            SolverConfig tc = base_cfg;
            tc.precision = vc.prec; tc.smoother = vc.sm; tc.huber_wsm = vc.hw; tc.huber_pairs = vc.hp;
            tc.alpha_fib = vc.use_p ? 1.0 : 0.0; tc.irls_steps = 1;
            tc.sp = 1.0; tc.src_sp = 1.0; tc.ox = 0.0; tc.oy = 0.0; tc.oz = 0.0;
            tc.rtol = 1e-2; tc.maxiter = 1; tc.coarse_max = 256; tc.cuda_graph = false;
            auto st = run_gpu_solve(tc, nz, ny, nx, d_W, d_wx, d_wy, d_wz, d_txe, d_tye, d_tze,
                                    d_rhs, d_sol, vc.use_p ? raw_pairs : std::vector<PairRec>{},
                                    vc.use_p ? l0_st : std::vector<PairStencil64>{}, stream, true);
            const auto est = wsm_ridge::estimate_vram_bytes(
                nz, ny, nx, vc.prec, vc.sm, tc.coarse_max, vc.hw, vc.hp, 0, vc.use_p ? l0_st.size() : 0);
            const double rel = std::abs(double(est.phase2_bytes) - double(st.peak_vram_est_bytes)) /
                               std::max(1.0, double(st.peak_vram_est_bytes));
            max_rel = std::max(max_rel, rel);
            check(rel < 0.02, std::string("VRAM estimate mismatch rel=") + std::to_string(rel));
        }

        auto verify_plan = [&](const wsm_ridge::BandPlan& p, const wsm_ridge::BandPlanRequest& req) {
            check(!p.bands.empty() && p.bands.size() == p.num_bands, "bad band count");
            check(p.bands.front().z0 == req.z_begin, "plan z_begin mismatch");
            check(p.bands.back().z1 == req.z_begin + req.total_nz, "plan z_end mismatch");
            for (size_t i = 0; i < p.bands.size(); ++i) {
                const auto& b = p.bands[i];
                check(b.z1 - b.z0 == b.nz && b.nz == p.chosen_band_z, "band nz mismatch");
                check(b.est_vram_bytes <= p.vram_budget_bytes, "band exceeds VRAM budget");
                if (i > 0) {
                    check(p.bands[i - 1].z1 >= b.z0, "gap between bands");
                    check(p.bands[i - 1].z1 - b.z0 >= req.overlap_z, "insufficient overlap");
                }
            }
            const auto rt = wsm_ridge::parse_band_plan_json(wsm_ridge::format_band_plan_json(p));
            check(rt.num_bands == p.num_bands && rt.chosen_band_z == p.chosen_band_z &&
                      rt.bands.front().z0 == p.bands.front().z0 &&
                      rt.bands.back().z1 == p.bands.back().z1,
                  "band plan JSON round-trip mismatch");
        };

        for (const char* sim : {"1:32", "8:32", "4:96", "1:12"}) {
            wsm_ridge::BandPlanRequest req;
            req.total_nz = 4400; req.ny = 2560; req.nx = 2944; req.z_begin = 128;
            req.overlap_z = 8; req.align_z = 8; req.min_band_z = 44; req.inpaint_passes = 32;
            req.gpus = wsm_ridge::parse_sim_gpus(sim);
            const auto p = wsm_ridge::compute_band_plan(req);
            verify_plan(p, req);
            if (std::string(sim) == "1:12") {
                check(std::find(p.warnings.begin(), p.warnings.end(), "vram_below_min_band_z") != p.warnings.end(),
                      "expected vram_below_min_band_z warning on 1:12");
            }
        }
        {
            wsm_ridge::BandPlanRequest req;
            req.total_nz = 4400; req.ny = 2560; req.nx = 2944; req.overlap_z = 8;
            req.gpus = wsm_ridge::parse_sim_gpus("1:6");
            bool threw_ov = false;
            try { (void)wsm_ridge::compute_band_plan(req); } catch (const std::exception&) { threw_ov = true; }
            check(threw_ov, "expected overlap_z > nz_cap/2 rejection on 1:6");
        }
        {
            wsm_ridge::BandPlanRequest req;
            req.total_nz = 200; req.ny = 512; req.nx = 512; req.overlap_z = 8;
            req.gpus = wsm_ridge::parse_sim_gpus("2:32");
            req.band_z_override = 64;
            verify_plan(wsm_ridge::compute_band_plan(req), req);
            req.band_z_override = 0; req.num_bands_override = 4;
            verify_plan(wsm_ridge::compute_band_plan(req), req);
            req.num_bands_override = 0; req.band_z_override = 180;
            req.gpus = wsm_ridge::parse_sim_gpus("1:0.5");
            bool threw = false;
            try { (void)wsm_ridge::compute_band_plan(req); } catch (const std::exception&) { threw = true; }
            check(threw, "expected oversized --band-z override to throw");
        }
        std::cout << "  [6] vram_est_and_band_planner max_rel=" << max_rel << " PASS\n";
    }

    // Control 7: Galerkin 27-pt symmetry & SPD + spiral convergence vs arith.
    {
        const size_t nz = 12, ny = 32, nx = 32, plane = ny * nx, nodes = nz * plane;
        uint64_t rng = 4242ULL;
        std::vector<float> h_W(nodes, 1e-4f);
        std::vector<double> h_rhs(nodes, 0.0), u(nodes, 0.0), v(nodes, 0.0);
        for (size_t z = 0; z < nz; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = z * plane + y * nx + x;
                    const double dx = double(x) - 15.5, dy = double(y) - 15.5;
                    const double r = std::hypot(dx, dy);
                    const double ph = r / 5.0 + std::atan2(dy, dx) / 6.28318530717958647692 + 0.03 * double(z);
                    h_W[i] = (std::fmod(ph + 100.0, 1.0) < 0.28) ? 1.0f : 1e-4f;
                    if (i > 0) { u[i] = rand_unit(rng); v[i] = rand_unit(rng); }
                }
        for (size_t z = 0; z < nz; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = z * plane + y * nx + x;
                    if (i == 0) continue;
                    const double dx = double(x) - 15.5, dy = double(y) - 15.5;
                    const double r = std::max(1.0, std::hypot(dx, dy));
                    const double wi = double(h_W[i]);
                    double b = 0.0;
                    if (x + 1 < nx) b -= 0.5 * (wi + h_W[i + 1]) * (dx / r * 0.16);
                    if (x > 0)      b += 0.5 * (h_W[i - 1] + wi) * ((dx - 1.0) / std::max(1.0, std::hypot(dx - 1.0, dy)) * 0.16);
                    if (y + 1 < ny) b -= 0.5 * (wi + h_W[i + nx]) * (dy / r * 0.16);
                    if (y > 0)      b += 0.5 * (h_W[i - nx] + wi) * ((dy - 1.0) / std::max(1.0, std::hypot(dx, dy - 1.0)) * 0.16);
                    if (z + 1 < nz) b -= 0.5 * (wi + h_W[i + plane]) * 0.005;
                    if (z > 0)      b += 0.5 * (h_W[i - plane] + wi) * 0.005;
                    h_rhs[i] = b;
                }
        DevBuf<float> d_W(nodes), dummy;
        DevBuf<double> d_rhs(nodes), d_sol(nodes), d_u(nodes), d_v(nodes), d_o1(nodes), d_o2(nodes);
        CUDA_CHECK(cudaMemcpyAsync(d_W.ptr, h_W.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_rhs.ptr, h_rhs.data(), nodes * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_u.ptr, u.data(), nodes * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_v.ptr, v.data(), nodes * sizeof(double), cudaMemcpyHostToDevice, stream));

        SolverConfig gc = base_cfg;
        gc.precision = "fp64"; gc.smoother = "rbgs"; gc.coarsen = "galerkin";
        gc.coarse_max = 128; gc.alpha_fib = 0.0; gc.huber_wsm = 0.0; gc.huber_pairs = 0.0;
        CudaMGHierarchy<double> mg;
        mg.lvls.resize(1);
        mg.lvls[0].nz = nz; mg.lvls[0].ny = ny; mg.lvls[0].nx = nx;
        mg.lvls[0].plane = plane; mg.lvls[0].nodes = nodes;
        mg.lvls[0].z_chunk = pick_z_chunk(nz, ny, nx);
        mg.lvls[0].explicit_edges = false; mg.lvls[0].W_ext = d_W.ptr;
        mg.build_coarse_levels(gc, {}, nullptr, stream);
        mg.launch_vcycle(0, d_v.ptr, d_o1.ptr);
        mg.launch_vcycle(0, d_u.ptr, d_o2.ptr);
        std::vector<double> o1(nodes), o2(nodes);
        CUDA_CHECK(cudaMemcpyAsync(o1.data(), d_o1.ptr, nodes * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(o2.data(), d_o2.ptr, nodes * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const double uMv = host_dot_d(u, o1), vMu = host_dot_d(v, o2), uMu = host_dot_d(u, o2);
        const double sym_M = std::abs(uMv - vMu) / std::max(1.0, std::abs(uMv));
        check(sym_M < 1e-11 && uMu > 0.0,
              "Galerkin V-cycle symmetry/SPD failed sym=" + std::to_string(sym_M) +
                  " uMv=" + std::to_string(uMv) + " vMu=" + std::to_string(vMu) +
                  " uMu=" + std::to_string(uMu) + " o1[1]=" + std::to_string(o1[1]) +
                  " o2[1]=" + std::to_string(o2[1]));

        gc.precision = "mixed"; gc.rtol = 1e-8; gc.maxiter = 400;
        d_sol.zero(stream);
        const auto st_gal = run_gpu_solve(gc, nz, ny, nx, d_W, dummy, dummy, dummy, dummy, dummy, dummy,
                                          d_rhs, d_sol, {}, {}, stream, true);
        gc.coarsen = "arith";
        d_sol.zero(stream);
        const auto st_ari = run_gpu_solve(gc, nz, ny, nx, d_W, dummy, dummy, dummy, dummy, dummy, dummy,
                                          d_rhs, d_sol, {}, {}, stream, true);
        check(st_gal.true_rel <= 1e-8 && st_ari.true_rel <= 1e-8, "Galerkin vs arith convergence failed");
        std::cout << "  [7] galerkin_27pt sym_M=" << sym_M << " gal_it=" << st_gal.total_iters
                  << " arith_it=" << st_ari.total_iters << " rel=" << st_gal.true_rel << " PASS\n";
    }

    // Control 8: BF16 V-cycle + Polak-Ribiere FPCG convergence & parity vs FP64.
    {
        const size_t nz = 12, ny = 32, nx = 32, plane = ny * nx, nodes = nz * plane;
        std::vector<float> h_W(nodes, 1.0f);
        std::vector<double> h_rhs(nodes, 0.0);
        for (size_t z = 0; z < nz; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = z * plane + y * nx + x;
                    h_W[i] = (((x + y + z) % 5) == 0) ? 1e-3f : 1.0f;
                    if (i > 0) h_rhs[i] = std::sin(0.2 * double(x)) * std::cos(0.15 * double(y) + 0.1 * double(z));
                }
        double mean = 0.0;
        for (size_t i = 1; i < nodes; ++i) mean += h_rhs[i];
        mean /= double(nodes - 1);
        for (size_t i = 1; i < nodes; ++i) h_rhs[i] -= mean;
        DevBuf<float> d_W(nodes), dummy;
        DevBuf<double> d_rhs(nodes), d_sol_b(nodes), d_sol_d(nodes);
        CUDA_CHECK(cudaMemcpyAsync(d_W.ptr, h_W.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_rhs.ptr, h_rhs.data(), nodes * sizeof(double), cudaMemcpyHostToDevice, stream));
        d_sol_b.zero(stream); d_sol_d.zero(stream);
        SolverConfig tc = base_cfg;
        tc.precision = "bf16"; tc.smoother = "rbgs"; tc.coarsen = "arith";
        tc.alpha_fib = 0.0; tc.huber_wsm = 0.0; tc.huber_pairs = 0.0;
        tc.rtol = 1e-8; tc.maxiter = 400; tc.coarse_max = 128;
        const auto st_b = run_gpu_solve(tc, nz, ny, nx, d_W, dummy, dummy, dummy, dummy, dummy, dummy,
                                        d_rhs, d_sol_b, {}, {}, stream, true);
        tc.precision = "fp64";
        const auto st_d = run_gpu_solve(tc, nz, ny, nx, d_W, dummy, dummy, dummy, dummy, dummy, dummy,
                                        d_rhs, d_sol_d, {}, {}, stream, true);
        std::vector<double> sb(nodes), sd(nodes);
        CUDA_CHECK(cudaMemcpyAsync(sb.data(), d_sol_b.ptr, nodes * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(sd.data(), d_sol_d.ptr, nodes * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double max_diff = 0.0, norm_d = 1e-12;
        for (size_t i = 0; i < nodes; ++i) {
            max_diff = std::max(max_diff, std::abs(sb[i] - sd[i]));
            norm_d = std::max(norm_d, std::abs(sd[i]));
        }
        const double rel_diff = max_diff / norm_d;
        check(st_b.true_rel <= 1e-8 && st_d.true_rel <= 1e-8 && rel_diff < 1e-6,
              "bf16 FPCG check failed rel=" + std::to_string(st_b.true_rel) + " diff=" + std::to_string(rel_diff));
        std::cout << "  [8] bf16_fpcg iters=" << st_b.total_iters << " fp64_it=" << st_d.total_iters
                  << " rel=" << st_b.true_rel << " rel_diff=" << rel_diff << " PASS\n";
    }

    // Control 9: FMG warm-start + GPU ct_pitch_scale_kernel + MappedNpz/ingest smoke check.
    {
        const size_t nz = 12, ny = 24, nx = 24, plane = ny * nx, nodes = nz * plane;
        std::vector<float> h_W(nodes, 1.0f);
        std::vector<double> h_rhs(nodes, 0.0);
        for (size_t i = 1; i < nodes; ++i) h_rhs[i] = std::sin(0.13 * double(i % nx)) - 0.1 * std::cos(0.19 * double((i / nx) % ny));
        double mean = 0.0;
        for (size_t i = 1; i < nodes; ++i) mean += h_rhs[i];
        mean /= double(nodes - 1);
        for (size_t i = 1; i < nodes; ++i) h_rhs[i] -= mean;
        DevBuf<float> d_W(nodes), dummy;
        DevBuf<double> d_rhs(nodes), d_sol(nodes);
        CUDA_CHECK(cudaMemcpyAsync(d_W.ptr, h_W.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_rhs.ptr, h_rhs.data(), nodes * sizeof(double), cudaMemcpyHostToDevice, stream));
        d_sol.zero(stream);
        SolverConfig fc = base_cfg;
        fc.precision = "mixed"; fc.smoother = "rbgs"; fc.coarsen = "galerkin"; fc.fmg = true;
        fc.alpha_fib = 0.0; fc.huber_wsm = 0.0; fc.huber_pairs = 0.0;
        fc.rtol = 1e-8; fc.maxiter = 200; fc.coarse_max = 128;
        const auto st_fmg = run_gpu_solve(fc, nz, ny, nx, d_W, dummy, dummy, dummy, dummy, dummy, dummy,
                                          d_rhs, d_sol, {}, {}, stream, true);
        check(st_fmg.true_rel <= 1e-8, "FMG galerkin failed rel=" + std::to_string(st_fmg.true_rel));

        // Verify ct_pitch_scale_kernel runs cleanly and stays finite on synthetic periodic CT stripes.
        std::vector<uint8_t> h_ct(nodes), h_obs(nodes, 1);
        std::vector<float> h_tx(nodes, 0.16f), h_ty(nodes, 0.0f), h_tz(nodes, 0.0f);
        for (size_t z = 0; z < nz; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x)
                    h_ct[z * plane + y * nx + x] = static_cast<uint8_t>(128.0 + 100.0 * std::sin(2.0 * 3.14159265 * double(x) / 6.0));
        DevBuf<uint8_t> d_ct(nodes), d_obs(nodes);
        DevBuf<float> d_tx(nodes), d_ty(nodes), d_tz(nodes);
        CUDA_CHECK(cudaMemcpyAsync(d_ct.ptr, h_ct.data(), nodes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_obs.ptr, h_obs.data(), nodes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tx.ptr, h_tx.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ty.ptr, h_ty.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tz.ptr, h_tz.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        wsm_ext::ct_pitch_scale_kernel<<<grid_planes(nz, ny, nx), dim3(BX, BY, 1), 0, stream>>>(
            nz, ny, nx, plane, 38.4, d_ct.ptr, d_obs.ptr, d_tx.ptr, d_ty.ptr, d_tz.ptr, 230.0, 0.5, 2.0);
        CUDA_CHECK(cudaMemcpyAsync(h_tx.data(), d_tx.ptr, nodes * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        check(std::isfinite(h_tx[plane + nx + 8]) && h_tx[plane + nx + 8] > 0.0f, "ct_pitch_scale_kernel output invalid");
        std::cout << "  [9] fmg_galerkin_it=" << st_fmg.total_iters << " rel=" << st_fmg.true_rel
                  << " ct_pitch_tx=" << h_tx[plane + nx + 8] << " PASS\n";
    }

    // Control 10: 1D surface_prob peak-density pitch scaling (compressed target -> 1.25x).
    {
        const size_t nz = 20, ny = 32, nx = 96, plane = ny * nx, nodes = nz * plane;
        const double sp = 19.2;
        const double period_nodes = 6.0;
        const double true_rate = 1.0 / (period_nodes * sp);
        const double under_rate = 0.80 * true_rate;
        std::vector<float> h_P(nodes, 0.0f), h_Tx(nodes, 0.0f), h_Ty(nodes, 0.0f), h_Tz(nodes, 0.0f);
        std::vector<uint8_t> h_O(nodes, 0);
        constexpr double kTwoPi = 6.28318530717958647692;
        for (size_t z = 0; z < nz; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = z * plane + y * nx + x;
                    const double wave = 0.5 + 0.5 * std::cos(kTwoPi * double(x) / period_nodes);
                    const float p = static_cast<float>(0.85 * std::pow(wave, 4.0));
                    h_P[i] = p;
                    if (p >= 0.20f) {
                        h_O[i] = 1u;
                        h_Tx[i] = static_cast<float>(under_rate);
                    }
                }
        wsm_ridge::ProbPeaksStats pst{};
        wsm_ridge::apply_prob_peaks_inplace(nz, ny, nx, sp, h_P, h_O, h_Tx, h_Ty, h_Tz, &pst);
        check(pst.probes_valid > 0, "prob_peaks self-test produced zero valid probes");
        check(std::abs(pst.mean_obs_scale - 1.25) < 0.015,
              "prob_peaks mean_obs_scale mismatch: " + std::to_string(pst.mean_obs_scale));
        for (size_t i = 0; i < nodes; ++i) {
            if (!h_O[i]) check(h_Tx[i] == 0.0f && h_Ty[i] == 0.0f && h_Tz[i] == 0.0f,
                               "prob_peaks modified unobserved node");
            else check(h_Ty[i] == 0.0f && h_Tz[i] == 0.0f, "prob_peaks altered zero transverse components");
        }
        // Non-integer divisor pitch 180 um + half-air/interior 750 um cavity (no air-dilution bias).
        const size_t cnx = 160, cny = 20, cnz = 16, cpl = cny * cnx, cn = cnz * cpl;
        const double pitch_um = 180.0;
        const double p_nodes = pitch_um / sp;
        const double u_rate = (1.0 / pitch_um) / 1.25;
        std::vector<float> cP(cn, 0.0f), cTx(cn, 0.0f), cTy(cn, 0.0f), cTz(cn, 0.0f);
        std::vector<uint8_t> cO(cn, 0);
        for (size_t z = 0; z < cnz; ++z)
            for (size_t y = 0; y < cny; ++y)
                for (size_t x = 0; x < cnx; ++x) {
                    const double x_um = double(x) * sp;
                    if (x_um < 400.0 || (x_um >= 1000.0 && x_um < 1750.0)) continue;
                    const size_t i = z * cpl + y * cnx + x;
                    const double wave = 0.5 + 0.5 * std::cos(kTwoPi * double(x) / p_nodes);
                    const float p = static_cast<float>(0.85 * std::pow(wave, 4.0));
                    cP[i] = p;
                    if (p >= 0.20f) { cO[i] = 1u; cTx[i] = static_cast<float>(u_rate); }
                }
        wsm_ridge::ProbPeaksStats pst_air{};
        wsm_ridge::apply_prob_peaks_inplace(cnz, cny, cnx, sp, cP, cO, cTx, cTy, cTz, &pst_air);
        check(pst_air.probes_valid > 0 && std::abs(pst_air.mean_obs_scale - 1.25) < 0.025,
              "prob_peaks air-cavity scale mismatch: " + std::to_string(pst_air.mean_obs_scale));
        std::cout << "  [10] prob_peaks probes=" << pst.probes_valid << "/" << pst.probes_total
                  << " p50=" << pst.p50 << " mean_scale=" << pst.mean_obs_scale
                  << " air_scale=" << pst_air.mean_obs_scale << " PASS\n";
    }

    // Control 11: Exact Dirichlet Z-face pinning (11a symmetry/SPD, 11b subdomain identity, 11c 2-level Schwarz).
    {
        // (11a) Symmetry & SPD for pin_flags in {1, 2, 3} x {rbgs, jacobi} x {nodal, explicit}.
        const size_t snz = 12, sny = 12, snx = 12, spl = sny * snx, snodes = snz * spl;
        uint64_t rng = 54321ULL;
        std::vector<float> sW(snodes), swx(snodes, 0.0f), swy(snodes, 0.0f), swz(snodes, 0.0f);
        for (size_t i = 0; i < snodes; ++i) sW[i] = (rand_unit(rng) > 0.25) ? 1.0f : 1e-3f;
        for (size_t z = 0; z < snz; ++z)
            for (size_t y = 0; y < sny; ++y)
                for (size_t x = 0; x < snx; ++x) {
                    const size_t i = z * spl + y * snx + x;
                    if (x + 1 < snx) swx[i] = 0.5f * (sW[i] + sW[i + 1]);
                    if (y + 1 < sny) swy[i] = 0.5f * (sW[i] + sW[i + snx]);
                    if (z + 1 < snz) swz[i] = 0.5f * (sW[i] + sW[i + spl]);
                }
        DevBuf<float> d_sW(snodes), d_swx(snodes), d_swy(snodes), d_swz(snodes);
        CUDA_CHECK(cudaMemcpyAsync(d_sW.ptr, sW.data(), snodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_swx.ptr, swx.data(), snodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_swy.ptr, swy.data(), snodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_swz.ptr, swz.data(), snodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        DevBuf<double> d_u(snodes), d_v(snodes), d_o1(snodes), d_o2(snodes), d_rz(1);
        std::vector<double> o1(snodes), o2(snodes);
        double max_symA = 0.0, max_symM = 0.0;
        for (uint8_t pf : {uint8_t(1), uint8_t(2), uint8_t(3)}) {
            std::vector<double> u(snodes, 0.0), v(snodes, 0.0);
            for (size_t z = 0; z < snz; ++z)
                for (size_t y = 0; y < sny; ++y)
                    for (size_t x = 0; x < snx; ++x) {
                        const size_t i = z * spl + y * snx + x;
                        if (!is_pinned_node(z, snz, i, pf)) {
                            u[i] = rand_unit(rng);
                            v[i] = rand_unit(rng);
                        }
                    }
            CUDA_CHECK(cudaMemcpyAsync(d_u.ptr, u.data(), snodes * sizeof(double), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_v.ptr, v.data(), snodes * sizeof(double), cudaMemcpyHostToDevice, stream));
            for (int exp_e = 0; exp_e < 2; ++exp_e) {
                for (const char* sm : {"rbgs", "jacobi"}) {
                    SolverConfig tc = base_cfg;
                    tc.smoother = sm; tc.coarsen = "arith"; tc.coarse_max = 512; tc.vcycle_sweeps = 1;
                    CudaMGHierarchy<double> mg;
                    mg.pin_flags = pf;
                    mg.lvls.resize(1);
                    auto& L0 = mg.lvls[0];
                    L0.nz = snz; L0.ny = sny; L0.nx = snx; L0.plane = spl; L0.nodes = snodes;
                    L0.z_chunk = pick_z_chunk(snz, sny, snx);
                    L0.explicit_edges = (exp_e != 0);
                    L0.W_ext = d_sW.ptr;
                    if (exp_e) {
                        L0.wx.alloc(snodes); L0.wy.alloc(snodes); L0.wz.alloc(snodes);
                        CUDA_CHECK(cudaMemcpyAsync(L0.wx.ptr, swx.data(), snodes * sizeof(float), cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(L0.wy.ptr, swy.data(), snodes * sizeof(float), cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(L0.wz.ptr, swz.data(), snodes * sizeof(float), cudaMemcpyHostToDevice, stream));
                    }
                    mg.build_coarse_levels(tc, {}, nullptr, stream);
                    mg.launch_matvec(0, d_v.ptr, d_o1.ptr);
                    mg.launch_matvec(0, d_u.ptr, d_o2.ptr);
                    CUDA_CHECK(cudaMemcpyAsync(o1.data(), d_o1.ptr, snodes * sizeof(double), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(o2.data(), d_o2.ptr, snodes * sizeof(double), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    const double uAv = host_dot_d(u, o1), vAu = host_dot_d(v, o2);
                    const double sym_A = std::abs(uAv - vAu) / std::max(1.0, std::abs(uAv));
                    max_symA = std::max(max_symA, sym_A);
                    check(sym_A < 1e-13, "Control 11a operator symmetry failed pf=" + std::to_string(pf));

                    mg.launch_vcycle(0, d_v.ptr, d_o1.ptr);
                    mg.launch_vcycle(0, d_u.ptr, d_o2.ptr);
                    CUDA_CHECK(cudaMemcpyAsync(o1.data(), d_o1.ptr, snodes * sizeof(double), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(o2.data(), d_o2.ptr, snodes * sizeof(double), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    const double uMv = host_dot_d(u, o1), vMu = host_dot_d(v, o2), uMu = host_dot_d(u, o2);
                    const double sym_M = std::abs(uMv - vMu) / std::max(1.0, std::abs(uMv));
                    max_symM = std::max(max_symM, sym_M);
                    check(sym_M < 1e-12 && uMu > 0.0,
                          "Control 11a V-cycle symmetry/SPD failed pf=" + std::to_string(pf) +
                              " sm=" + sm + " exp=" + std::to_string(exp_e) + " sym=" + std::to_string(sym_M));
                    if (mg.can_fuse_rz_l0()) {
                        d_rz.zero(stream);
                        mg.launch_vcycle(0, d_u.ptr, d_o2.ptr, d_rz.ptr);
                        double rz_fused = 0.0;
                        CUDA_CHECK(cudaMemcpyAsync(&rz_fused, d_rz.ptr, sizeof(double), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        const double rz_err = std::abs(rz_fused - uMu) / std::max(1.0, std::abs(uMu));
                        check(rz_err < 1e-12, "Control 11a fused L0 dot(r,z) mismatch: " + std::to_string(rz_err));
                    }
                }
            }
        }

        // (11b) Exact monolithic subdomain identity on 24x24x24 curl-perturbed problem.
        const size_t fnz = 24, fny = 24, fnx = 24, fpl = fny * fnx, fnodes = fnz * fpl;
        std::vector<float> fW(fnodes), fTx(fnodes), fTy(fnodes), fTz(fnodes);
        std::vector<uint8_t> fO(fnodes, 1u);
        for (size_t z = 0; z < fnz; ++z)
            for (size_t y = 0; y < fny; ++y)
                for (size_t x = 0; x < fnx; ++x) {
                    const size_t i = z * fpl + y * fnx + x;
                    const double dx = double(x) - 11.5, dy = double(y) - 11.5;
                    const double ph = std::hypot(dx, dy) / 4.5 + 0.08 * double(z);
                    fW[i] = (std::fmod(ph + 100.0, 1.0) < 0.65) ? 1.0f : 0.05f;
                    // Smooth gradient + deliberate XY curl dipole perturbation varying in Z.
                    const double curl = 0.06 * std::sin(0.25 * double(z)) * (double(y) - 11.5) / 12.0;
                    fTx[i] = static_cast<float>(0.08 + curl);
                    fTy[i] = static_cast<float>(-0.05 + 0.05 * std::cos(0.22 * double(x)));
                    fTz[i] = static_cast<float>(0.12 + 0.03 * std::sin(0.3 * double(x) - 0.2 * double(y)));
                }
        auto solve_slab = [&](size_t z0, size_t z1, uint8_t pf,
                              const std::vector<double>* lo_pin,
                              const std::vector<double>* hi_pin,
                              const std::vector<double>* init_v,
                              const char* prec, double rtol) -> std::vector<double> {
            const size_t sz = z1 - z0, sn = sz * fpl;
            DevBuf<float> dW(sn), dTx(sn), dTy(sn), dTz(sn), dummy;
            CUDA_CHECK(cudaMemcpyAsync(dW.ptr, fW.data() + z0 * fpl, sn * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dTx.ptr, fTx.data() + z0 * fpl, sn * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dTy.ptr, fTy.data() + z0 * fpl, sn * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dTz.ptr, fTz.data() + z0 * fpl, sn * sizeof(float), cudaMemcpyHostToDevice, stream));
            DevBuf<double> drhs(sn), dsol(sn);
            build_rhs_from_nodal_kernel<<<grid_planes(sz, fny, fnx), dim3(BX, BY, 1), 0, stream>>>(
                sz, fny, fnx, fpl, 1.0, dW.ptr, dTx.ptr, dTy.ptr, dTz.ptr, drhs.ptr, pf);
            if (init_v) CUDA_CHECK(cudaMemcpyAsync(dsol.ptr, init_v->data(), sn * sizeof(double), cudaMemcpyHostToDevice, stream));
            else dsol.zero(stream);
            if (lo_pin) CUDA_CHECK(cudaMemcpyAsync(dsol.ptr, lo_pin->data(), fpl * sizeof(double), cudaMemcpyHostToDevice, stream));
            if (hi_pin) CUDA_CHECK(cudaMemcpyAsync(dsol.ptr + (sz - 1) * fpl, hi_pin->data(), fpl * sizeof(double), cudaMemcpyHostToDevice, stream));
            SolverConfig tc = base_cfg;
            tc.precision = prec; tc.smoother = "rbgs"; tc.coarsen = "arith";
            tc.sp = 1.0; tc.huber_wsm = 0.0; tc.huber_pairs = 0.0; tc.alpha_fib = 0.0;
            tc.rtol = rtol; tc.maxiter = 400; tc.coarse_max = 512;
            const auto st = run_gpu_solve(tc, sz, fny, fnx, dW, dummy, dummy, dummy, dummy, dummy, dummy,
                                          drhs, dsol, {}, {}, stream, true, init_v != nullptr, pf);
            if (st.true_rel > rtol * 2.0) {
                std::cerr << "Control 11 FAIL z=[" << z0 << "," << z1 << ") pf=" << int(pf)
                          << " prec=" << prec << " init=" << (init_v != nullptr)
                          << " iters=" << st.total_iters << " rel=" << st.true_rel
                          << " lvls=" << st.num_levels << " M=" << st.coarsest_M << std::endl;
                run_gpu_solve(tc, sz, fny, fnx, dW, dummy, dummy, dummy, dummy, dummy, dummy,
                              drhs, dsol, {}, {}, stream, false, init_v != nullptr, pf);
            }
            check(st.true_rel <= rtol * 2.0, "Control 11 solve failed to converge rel=" + std::to_string(st.true_rel));
            std::vector<double> out(sn);
            CUDA_CHECK(cudaMemcpyAsync(out.data(), dsol.ptr, sn * sizeof(double), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return out;
        };

        const auto u_mono = solve_slab(0, fnz, 0u, nullptr, nullptr, nullptr, "fp64", 1e-11);
        double max_sub_err = 0.0;
        for (const char* prec : {"mixed", "fp64"}) {
            std::vector<double> p6(u_mono.begin() + 6 * fpl, u_mono.begin() + 7 * fpl);
            std::vector<double> p17(u_mono.begin() + 17 * fpl, u_mono.begin() + 18 * fpl);
            std::vector<double> p13(u_mono.begin() + 13 * fpl, u_mono.begin() + 14 * fpl);
            std::vector<double> p10(u_mono.begin() + 10 * fpl, u_mono.begin() + 11 * fpl);
            const auto s_both = solve_slab(6, 18, 3u, &p6, &p17, nullptr, prec, 1e-10);
            const auto s_hi = solve_slab(0, 14, 2u, nullptr, &p13, nullptr, prec, 1e-10);
            const auto s_lo = solve_slab(10, 24, 1u, &p10, nullptr, nullptr, prec, 1e-10);
            for (size_t i = 0; i < 12 * fpl; ++i)
                max_sub_err = std::max(max_sub_err, std::abs(s_both[i] - u_mono[6 * fpl + i]));
            for (size_t i = 0; i < 14 * fpl; ++i)
                max_sub_err = std::max(max_sub_err, std::abs(s_hi[i] - u_mono[i]));
            for (size_t i = 0; i < 14 * fpl; ++i)
                max_sub_err = std::max(max_sub_err, std::abs(s_lo[i] - u_mono[10 * fpl + i]));
        }
        check(max_sub_err < 1e-7, "Control 11b subdomain identity failed max_err=" + std::to_string(max_sub_err));

        // (11c) 2-Level Schwarz: 2x2x2 W-weighted coarse solve + alternating fine bands [0,16) and [8,24).
        wsm_ridge::BandIngestResult ing;
        ing.nz = fnz; ing.ny = fny; ing.nx = fnx; ing.sp = 1.0;
        ing.W = fW; ing.Tx = fTx; ing.Ty = fTy; ing.Tz = fTz; ing.O = fO;
        wsm_ridge::downsample_band_inplace(ing, 2);
        check(ing.nz == 12 && ing.ny == 12 && ing.nx == 12 && ing.sp == 2.0, "Control 11c downsample dims mismatch");
        std::vector<double> u_c(ing.nz * ing.ny * ing.nx);
        {
            const size_t cn = ing.nz * ing.ny * ing.nx;
            DevBuf<float> dW(cn), dTx(cn), dTy(cn), dTz(cn), dummy;
            CUDA_CHECK(cudaMemcpyAsync(dW.ptr, ing.W.data(), cn * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dTx.ptr, ing.Tx.data(), cn * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dTy.ptr, ing.Ty.data(), cn * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dTz.ptr, ing.Tz.data(), cn * sizeof(float), cudaMemcpyHostToDevice, stream));
            DevBuf<double> drhs(cn), dsol(cn);
            build_rhs_from_nodal_kernel<<<grid_planes(ing.nz, ing.ny, ing.nx), dim3(BX, BY, 1), 0, stream>>>(
                ing.nz, ing.ny, ing.nx, ing.ny * ing.nx, ing.sp, dW.ptr, dTx.ptr, dTy.ptr, dTz.ptr, drhs.ptr, 0u);
            dsol.zero(stream);
            SolverConfig tc = base_cfg;
            tc.precision = "mixed"; tc.smoother = "rbgs"; tc.coarsen = "arith";
            tc.sp = ing.sp; tc.huber_wsm = 0.0; tc.huber_pairs = 0.0; tc.alpha_fib = 0.0;
            tc.rtol = 1e-10; tc.maxiter = 400; tc.coarse_max = 512;
            run_gpu_solve(tc, ing.nz, ing.ny, ing.nx, dW, dummy, dummy, dummy, dummy, dummy, dummy,
                          drhs, dsol, {}, {}, stream, true, false, 0u);
            CUDA_CHECK(cudaMemcpyAsync(u_c.data(), dsol.ptr, cn * sizeof(double), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        auto sample_c_plane = [&](size_t fz) -> std::vector<double> {
            std::vector<double> pl(fpl, 0.0);
            const double gz = std::clamp((double(fz) - 0.5) * 0.5, 0.0, double(ing.nz - 1));
            const size_t z0 = std::min(ing.nz - 2, static_cast<size_t>(gz)), z1 = z0 + 1;
            const double tz = gz - double(z0);
            for (size_t y = 0; y < fny; ++y) {
                const double gy = std::clamp((double(y) - 0.5) * 0.5, 0.0, double(ing.ny - 1));
                const size_t y0 = std::min(ing.ny - 2, static_cast<size_t>(gy)), y1 = y0 + 1;
                const double ty = gy - double(y0);
                for (size_t x = 0; x < fnx; ++x) {
                    const double gx = std::clamp((double(x) - 0.5) * 0.5, 0.0, double(ing.nx - 1));
                    const size_t x0 = std::min(ing.nx - 2, static_cast<size_t>(gx)), x1 = x0 + 1;
                    const double tx = gx - double(x0);
                    auto gc = [&](size_t cz, size_t cy, size_t cx) {
                        return u_c[(cz * ing.ny + cy) * ing.nx + cx];
                    };
                    const double v00 = gc(z0, y0, x0) * (1.0 - tx) + gc(z0, y0, x1) * tx;
                    const double v01 = gc(z0, y1, x0) * (1.0 - tx) + gc(z0, y1, x1) * tx;
                    const double v10 = gc(z1, y0, x0) * (1.0 - tx) + gc(z1, y0, x1) * tx;
                    const double v11 = gc(z1, y1, x0) * (1.0 - tx) + gc(z1, y1, x1) * tx;
                    pl[y * fnx + x] = (v00 * (1.0 - ty) + v01 * ty) * (1.0 - tz) +
                                      (v10 * (1.0 - ty) + v11 * ty) * tz;
                }
            }
            return pl;
        };
        auto pin_b0 = sample_c_plane(15);
        auto pin_b1 = sample_c_plane(8);
        auto b0 = solve_slab(0, 16, 2u, nullptr, &pin_b0, nullptr, "mixed", 1e-10);
        auto b1 = solve_slab(8, 24, 1u, &pin_b1, nullptr, nullptr, "mixed", 1e-10);
        for (int sw = 0; sw < 8; ++sw) {
            std::vector<double> p0(b1.begin() + 7 * fpl, b1.begin() + 8 * fpl);
            b0 = solve_slab(0, 16, 2u, nullptr, &p0, &b0, "mixed", 1e-10);
            std::vector<double> p1(b0.begin() + 8 * fpl, b0.begin() + 9 * fpl);
            b1 = solve_slab(8, 24, 1u, &p1, nullptr, &b1, "mixed", 1e-10);
        }
        double seam_err = 0.0, mean_diff = 0.0;
        for (size_t z = 8; z < 16; ++z)
            for (size_t i = 0; i < fpl; ++i)
                seam_err = std::max(seam_err, std::abs(b0[z * fpl + i] - b1[(z - 8) * fpl + i]));
        std::vector<double> stitched(fnodes, 0.0);
        for (size_t z = 0; z < 12; ++z)
            for (size_t i = 0; i < fpl; ++i) stitched[z * fpl + i] = b0[z * fpl + i];
        for (size_t z = 12; z < 24; ++z)
            for (size_t i = 0; i < fpl; ++i) stitched[z * fpl + i] = b1[(z - 8) * fpl + i];
        for (size_t i = 0; i < fnodes; ++i) mean_diff += stitched[i] - u_mono[i];
        mean_diff /= double(fnodes);
        double mono_err = 0.0;
        for (size_t i = 0; i < fnodes; ++i)
            mono_err = std::max(mono_err, std::abs((stitched[i] - mean_diff) - u_mono[i]));
        check(seam_err < 1e-4 && mono_err < 1e-4,
              "Control 11c 2-level Schwarz failed seam_err=" + std::to_string(seam_err) +
                  " mono_err=" + std::to_string(mono_err));
        std::cout << "  [11] dirichlet_schwarz symA=" << max_symA << " symM=" << max_symM
                  << " sub_err=" << max_sub_err << " seam_err=" << seam_err
                  << " mono_err=" << mono_err << " PASS\n";
    }

    // Control 12: Fixed coarse cW preservation, streaming slab parity, and 3-band Red-Black 2-Level Schwarz.
    {
        const size_t fnz = 28, fny = 16, fnx = 16, fpl = fny * fnx, fnodes = fnz * fpl;
        std::vector<float> fW(fnodes, 1e-4f), fTx(fnodes, 0.0f), fTy(fnodes, 0.0f), fTz(fnodes, 0.0f);
        std::vector<uint8_t> fO(fnodes, 0u);
        for (size_t z = 0; z < fnz; ++z) {
            for (size_t y = 0; y < fny; ++y) {
                for (size_t x = 0; x < fnx; ++x) {
                    const size_t i = z * fpl + y * fnx + x;
                    // Thin observed sheet (1/8 of 2x2x2 block) with weight 0.8 to verify cW is NOT diluted.
                    const bool thin = (z % 2 == 0 && y % 2 == 0 && x % 2 == 0);
                    if (thin) {
                        fO[i] = 1u;
                        fW[i] = 0.8f;
                        const double dx = double(x) - 7.5;
                        const double dy = double(y) - 7.5;
                        const double dz = double(z) - 13.5;
                        fTx[i] = static_cast<float>(0.08 + 0.004 * dy);
                        fTy[i] = static_cast<float>(0.05 - 0.004 * dx + 0.002 * dz);
                        fTz[i] = static_cast<float>(0.12 + 0.003 * dx);
                    }
                }
            }
        }
        wsm_ridge::BandIngestResult full_ing;
        full_ing.nz = fnz; full_ing.ny = fny; full_ing.nx = fnx; full_ing.sp = 1.0;
        full_ing.W = fW; full_ing.Tx = fTx; full_ing.Ty = fTy; full_ing.Tz = fTz; full_ing.O = fO;
        wsm_ridge::BandIngestResult full_ds = full_ing;
        wsm_ridge::downsample_band_inplace(full_ds, 2);
        check(full_ds.nz == 14 && full_ds.ny == 8 && full_ds.nx == 8, "Control 12 downsample dims mismatch");
        check(std::abs(double(full_ds.W[0]) - 0.8) < 1e-5,
              "Control 12 cW diluted against air: got=" + std::to_string(full_ds.W[0]));

        // Streaming slab parity against single-pass downsample_band_inplace.
        wsm_ridge::BandIngestResult stream_ds;
        stream_ds.nz = 14; stream_ds.ny = 8; stream_ds.nx = 8; stream_ds.sp = 2.0;
        const size_t cn = 14 * 8 * 8;
        stream_ds.Tx.assign(cn, 0.0f); stream_ds.Ty.assign(cn, 0.0f); stream_ds.Tz.assign(cn, 0.0f);
        stream_ds.W.assign(cn, 0.0f); stream_ds.O.assign(cn, 0u);
        for (size_t cz0 = 0; cz0 < 14; cz0 += 6) {
            const size_t cz_cnt = std::min<size_t>(6, 14 - cz0);
            const size_t fz0 = cz0 * 2;
            const size_t fz_cnt = cz_cnt * 2;
            wsm_ridge::BandIngestResult sub;
            sub.nz = fz_cnt; sub.ny = fny; sub.nx = fnx; sub.sp = 1.0;
            const size_t off = fz0 * fpl, len = fz_cnt * fpl;
            sub.W.assign(fW.begin() + off, fW.begin() + off + len);
            sub.Tx.assign(fTx.begin() + off, fTx.begin() + off + len);
            sub.Ty.assign(fTy.begin() + off, fTy.begin() + off + len);
            sub.Tz.assign(fTz.begin() + off, fTz.begin() + off + len);
            sub.O.assign(fO.begin() + off, fO.begin() + off + len);
            wsm_ridge::downsample_slab_to_coarse(sub, 0, fz_cnt, 2, 8, 8, cz0, stream_ds);
        }
        double ds_diff = 0.0;
        for (size_t i = 0; i < cn; ++i) {
            ds_diff = std::max(ds_diff, std::abs(double(stream_ds.W[i] - full_ds.W[i])));
            ds_diff = std::max(ds_diff, std::abs(double(stream_ds.Tx[i] - full_ds.Tx[i])));
            ds_diff = std::max(ds_diff, std::abs(double(stream_ds.Ty[i] - full_ds.Ty[i])));
            ds_diff = std::max(ds_diff, std::abs(double(stream_ds.Tz[i] - full_ds.Tz[i])));
            check(stream_ds.O[i] == full_ds.O[i], "Control 12 stream O mismatch");
        }
        check(ds_diff < 1e-6, "Control 12 stream downsample parity failed: " + std::to_string(ds_diff));

        // 3-band Red-Black 2-Level Schwarz: [0,12), [8,20), [16,28).
        auto solve_s12 = [&](size_t z0, size_t z1, uint8_t pf,
                             const std::vector<double>* p_lo, const std::vector<double>* p_hi,
                             const std::vector<double>* init_v, double sp_v,
                             const std::vector<float>& Wv, const std::vector<float>& Txv,
                             const std::vector<float>& Tyv, const std::vector<float>& Tzv,
                             size_t ny_v, size_t nx_v, double rtol_v) -> std::vector<double> {
            const size_t snz = z1 - z0, pl_v = ny_v * nx_v, sn = snz * pl_v;
            DevBuf<float> dW(sn), dTx(sn), dTy(sn), dTz(sn), dummy;
            CUDA_CHECK(cudaMemcpyAsync(dW.ptr, Wv.data() + z0 * pl_v, sn * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dTx.ptr, Txv.data() + z0 * pl_v, sn * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dTy.ptr, Tyv.data() + z0 * pl_v, sn * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dTz.ptr, Tzv.data() + z0 * pl_v, sn * sizeof(float), cudaMemcpyHostToDevice, stream));
            DevBuf<double> drhs(sn), dsol(sn);
            build_rhs_from_nodal_kernel<<<grid_planes(snz, ny_v, nx_v), dim3(BX, BY, 1), 0, stream>>>(
                snz, ny_v, nx_v, pl_v, sp_v, dW.ptr, dTx.ptr, dTy.ptr, dTz.ptr, drhs.ptr, pf);
            if (init_v) CUDA_CHECK(cudaMemcpyAsync(dsol.ptr, init_v->data(), sn * sizeof(double), cudaMemcpyHostToDevice, stream));
            else dsol.zero(stream);
            if (p_lo) CUDA_CHECK(cudaMemcpyAsync(dsol.ptr, p_lo->data(), pl_v * sizeof(double), cudaMemcpyHostToDevice, stream));
            if (p_hi) CUDA_CHECK(cudaMemcpyAsync(dsol.ptr + (snz - 1) * pl_v, p_hi->data(), pl_v * sizeof(double), cudaMemcpyHostToDevice, stream));
            SolverConfig tc = base_cfg;
            tc.precision = "mixed"; tc.smoother = "rbgs"; tc.coarsen = "arith";
            tc.sp = sp_v; tc.huber_wsm = 0.0; tc.huber_pairs = 0.0; tc.alpha_fib = 0.0;
            tc.rtol = rtol_v; tc.maxiter = 400; tc.coarse_max = 512;
            run_gpu_solve(tc, snz, ny_v, nx_v, dW, dummy, dummy, dummy, dummy, dummy, dummy,
                          drhs, dsol, {}, {}, stream, true, init_v != nullptr, pf);
            std::vector<double> out(sn);
            CUDA_CHECK(cudaMemcpyAsync(out.data(), dsol.ptr, sn * sizeof(double), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return out;
        };
        const auto u_mono = solve_s12(0, fnz, 0u, nullptr, nullptr, nullptr, 1.0, fW, fTx, fTy, fTz, fny, fnx, 1e-11);
        const auto u_c = solve_s12(0, 14, 0u, nullptr, nullptr, nullptr, 2.0,
                                   full_ds.W, full_ds.Tx, full_ds.Ty, full_ds.Tz, 8, 8, 1e-10);
        auto sample_c = [&](size_t fz) -> std::vector<double> {
            std::vector<double> pl(fpl, 0.0);
            const double gz = std::clamp((double(fz) - 0.5) * 0.5, 0.0, 13.0);
            const size_t z0 = std::min<size_t>(12, static_cast<size_t>(gz)), z1 = z0 + 1;
            const double tz = gz - double(z0);
            for (size_t y = 0; y < fny; ++y) {
                const double gy = std::clamp((double(y) - 0.5) * 0.5, 0.0, 7.0);
                const size_t y0 = std::min<size_t>(6, static_cast<size_t>(gy)), y1 = y0 + 1;
                const double ty = gy - double(y0);
                for (size_t x = 0; x < fnx; ++x) {
                    const double gx = std::clamp((double(x) - 0.5) * 0.5, 0.0, 7.0);
                    const size_t x0 = std::min<size_t>(6, static_cast<size_t>(gx)), x1 = x0 + 1;
                    const double tx = gx - double(x0);
                    auto gc = [&](size_t cz, size_t cy, size_t cx) { return u_c[(cz * 8 + cy) * 8 + cx]; };
                    const double v00 = gc(z0, y0, x0) * (1.0 - tx) + gc(z0, y0, x1) * tx;
                    const double v01 = gc(z0, y1, x0) * (1.0 - tx) + gc(z0, y1, x1) * tx;
                    const double v10 = gc(z1, y0, x0) * (1.0 - tx) + gc(z1, y0, x1) * tx;
                    const double v11 = gc(z1, y1, x0) * (1.0 - tx) + gc(z1, y1, x1) * tx;
                    pl[y * fnx + x] = (v00 * (1.0 - ty) + v01 * ty) * (1.0 - tz) +
                                      (v10 * (1.0 - ty) + v11 * ty) * tz;
                }
            }
            return pl;
        };
        auto c11 = sample_c(11), c8 = sample_c(8), c19 = sample_c(19), c16 = sample_c(16);
        auto b0 = solve_s12(0, 12, 2u, nullptr, &c11, nullptr, 1.0, fW, fTx, fTy, fTz, fny, fnx, 1e-10);
        auto b1 = solve_s12(8, 20, 3u, &c8, &c19, nullptr, 1.0, fW, fTx, fTy, fTz, fny, fnx, 1e-10);
        auto b2 = solve_s12(16, 28, 1u, &c16, nullptr, nullptr, 1.0, fW, fTx, fTy, fTz, fny, fnx, 1e-10);
        for (int sw = 0; sw < 20; ++sw) {
            std::vector<double> p0_hi(b1.begin() + 3 * fpl, b1.begin() + 4 * fpl);
            std::vector<double> p2_lo(b1.begin() + 8 * fpl, b1.begin() + 9 * fpl);
            b0 = solve_s12(0, 12, 2u, nullptr, &p0_hi, &b0, 1.0, fW, fTx, fTy, fTz, fny, fnx, 1e-10);
            b2 = solve_s12(16, 28, 1u, &p2_lo, nullptr, &b2, 1.0, fW, fTx, fTy, fTz, fny, fnx, 1e-10);
            std::vector<double> p1_lo(b0.begin() + 8 * fpl, b0.begin() + 9 * fpl);
            std::vector<double> p1_hi(b2.begin() + 3 * fpl, b2.begin() + 4 * fpl);
            b1 = solve_s12(8, 20, 3u, &p1_lo, &p1_hi, &b1, 1.0, fW, fTx, fTy, fTz, fny, fnx, 1e-10);
        }
        double seam_err = 0.0;
        for (size_t z = 8; z < 12; ++z)
            for (size_t i = 0; i < fpl; ++i)
                seam_err = std::max(seam_err, std::abs(b0[z * fpl + i] - b1[(z - 8) * fpl + i]));
        for (size_t z = 16; z < 20; ++z)
            for (size_t i = 0; i < fpl; ++i)
                seam_err = std::max(seam_err, std::abs(b1[(z - 8) * fpl + i] - b2[(z - 16) * fpl + i]));
        std::vector<double> st(fnodes, 0.0);
        for (size_t z = 0; z < 10; ++z)
            for (size_t i = 0; i < fpl; ++i) st[z * fpl + i] = b0[z * fpl + i];
        for (size_t z = 10; z < 18; ++z)
            for (size_t i = 0; i < fpl; ++i) st[z * fpl + i] = b1[(z - 8) * fpl + i];
        for (size_t z = 18; z < 28; ++z)
            for (size_t i = 0; i < fpl; ++i) st[z * fpl + i] = b2[(z - 16) * fpl + i];
        double mean_d = 0.0;
        for (size_t i = 0; i < fnodes; ++i) mean_d += st[i] - u_mono[i];
        mean_d /= double(fnodes);
        double mono_err = 0.0;
        for (size_t i = 0; i < fnodes; ++i)
            mono_err = std::max(mono_err, std::abs((st[i] - mean_d) - u_mono[i]));
        check(seam_err < 1e-4 && mono_err < 1e-4,
              "Control 12 3-band Schwarz failed seam_err=" + std::to_string(seam_err) +
                  " mono_err=" + std::to_string(mono_err));
        // Also verify cell-centered coarse-to-fine plane resampling on ds=2,4 non-divisible dims.
        double resample_err = 0.0;
        for (size_t cds : {size_t(2), size_t(4)}) {
            const size_t fz = 9, fy = 11, fx = 13;
            const size_t cz = (fz + cds - 1) / cds, cy = (fy + cds - 1) / cds, cx = (fx + cds - 1) / cds;
            const double c_sh = 0.5 * double(cds - 1);
            std::vector<double> carr(cz * cy * cx);
            for (size_t z = 0; z < cz; ++z)
                for (size_t y = 0; y < cy; ++y)
                    for (size_t x = 0; x < cx; ++x)
                        carr[(z * cy + y) * cx + x] =
                            3.0 * (c_sh + double(z * cds)) +
                            7.0 * (c_sh + double(y * cds)) +
                            11.0 * (c_sh + double(x * cds));
            const std::string tmp_c = "/tmp/wsm_c12_res_ds" + std::to_string(cds) + ".npy";
            wsm_ridge::save_npy_f64(tmp_c, {cz, cy, cx}, carr.data());
            const double tz = double(fz / 2);
            const auto pl = extract_plane_from_npy_resampled(
                tmp_c, c_sh, c_sh, c_sh, double(cds), tz, 0.0, 0.0, 1.0, fy, fx);
            std::remove(tmp_c.c_str());
            const size_t y_lo = (cds + 1) / 2, y_hi = (cy - 1) * cds + (cds - 1) / 2;
            const size_t x_lo = (cds + 1) / 2, x_hi = (cx - 1) * cds + (cds - 1) / 2;
            for (size_t y = y_lo; y <= std::min(fy - 1, y_hi); ++y)
                for (size_t x = x_lo; x <= std::min(fx - 1, x_hi); ++x) {
                    const double expect = 3.0 * tz + 7.0 * double(y) + 11.0 * double(x);
                    resample_err = std::max(resample_err, std::abs(pl[y * fx + x] - expect));
                }
        }
        check(resample_err < 1e-12,
              "Control 12 cell-centered resampling failed err=" + std::to_string(resample_err));
        std::cout << "  [12] streaming_coarse_3band_schwarz cW=" << full_ds.W[0]
                  << " ds_diff=" << ds_diff << " seam_err=" << seam_err
                  << " mono_err=" << mono_err << " res_err=" << resample_err << " PASS\n";
    }

    // [13] SPZOBS1 compact observed-only slab format + FP32 output round-trip.
    {
        const size_t cz = 28, cy = 12, cx = 14, cpl = cy * cx, cnodes = cz * cpl;
        wsm_ridge::BandIngestResult full;
        full.nz = cz; full.ny = cy; full.nx = cx;
        full.ox = 10.0; full.oy = 20.0; full.oz = 30.0; full.sp = 17.28;
        full.Tx.assign(cnodes, 0.0f); full.Ty.assign(cnodes, 0.0f); full.Tz.assign(cnodes, 0.0f);
        full.W.assign(cnodes, 1e-4f); full.O.assign(cnodes, 0u);
        std::vector<double> f64_ref(cnodes, 0.0);
        for (size_t z = 0; z < cz; ++z) {
            for (size_t y = 0; y < cy; ++y) {
                for (size_t x = 0; x < cx; ++x) {
                    const size_t i = z * cpl + y * cx + x;
                    f64_ref[i] = 0.25 * double(z) - 0.125 * double(y) + 0.0625 * double(x);
                    if ((z + y + x) % 3 == 0) {
                        full.O[i] = 1u;
                        full.Tx[i] = static_cast<float>(0.01 * double(x) - 0.05);
                        full.Ty[i] = static_cast<float>(0.02 * double(y) - 0.1);
                        full.Tz[i] = static_cast<float>(0.005 * double(z));
                        full.W[i] = static_cast<float>(0.4 + 0.03 * double((z + x) % 10));
                    }
                }
            }
        }
        const std::string tdir = "/tmp/wsm_c13_compact_" + std::to_string(::getpid());
        struct DirGuard {
            std::string p;
            ~DirGuard() { std::error_code ec; std::filesystem::remove_all(p, ec); }
        };
        std::filesystem::remove_all(tdir);
        std::filesystem::create_directories(tdir);
        DirGuard guard{tdir};
        // Edge-case IEEE-754 float16 round-trip checks.
        check(wsm_ridge::f16_to_f32(wsm_ridge::f32_to_f16(-0.0f)) == 0.0f, "f16 -0");
        check(wsm_ridge::f16_to_f32(wsm_ridge::f32_to_f16(1e5f)) == 65504.0f, "f16 overflow clamp");
        check(wsm_ridge::f16_to_f32(wsm_ridge::f32_to_f16(-1e5f)) == -65504.0f, "f16 neg overflow clamp");
        check(std::abs(wsm_ridge::f16_to_f32(wsm_ridge::f32_to_f16(1e-5f)) - 1e-5f) < 1e-6f, "f16 subnormal");
        check(wsm_ridge::f16_to_f32(wsm_ridge::f32_to_f16(std::numeric_limits<float>::infinity())) == 65504.0f, "f16 inf clamp");
        const std::string f32_p = tdir + "/out_f32.npy";
        wsm_ridge::save_npy_f32(f32_p, {cz, cy, cx}, f64_ref.data());
        double f32_err = 0.0;
        {
            MappedNpy mf(f32_p);
            check(mf.descr() == "<f4", "Control 13 expected <f4 descr");
            for (size_t i = 0; i < cnodes; ++i)
                f32_err = std::max(f32_err, std::abs(mf.as_double(i) - f64_ref[i]));
        }
        check(f32_err < 1e-6, "Control 13 save_npy_f32 round-trip err=" + std::to_string(f32_err));

        const uint64_t nnz0 = wsm_ridge::write_compact_slab_slice(
            tdir + "/slab_0_14.spzobs", 0, 14, cy, cx, full.ox, full.oy, full.oz, full.sp, 1e-4, full, 0);
        const uint64_t nnz1 = wsm_ridge::write_compact_slab_slice(
            tdir + "/slab_14_28.spzobs", 14, 28, cy, cx, full.ox, full.oy, full.oz + 14.0 * full.sp, full.sp, 1e-4, full, 14);
        wsm_ridge::CompactManifest cm;
        cm.full_nz = cz; cm.full_ny = cy; cm.full_nx = cx;
        cm.ox = full.ox; cm.oy = full.oy; cm.oz = full.oz; cm.sp = full.sp; cm.unobs_w = 1e-4;
        cm.prob_peaks = false;
        cm.slabs = {{0, 14, "slab_0_14.spzobs", nnz0}, {14, 28, "slab_14_28.spzobs", nnz1}};
        wsm_ridge::save_compact_manifest(tdir, cm);

        const auto sub = wsm_ridge::ingest_compact_manifest_band(tdir, 8, 20);
        double band_diff = 0.0;
        for (size_t z = 0; z < 12; ++z) {
            for (size_t xy = 0; xy < cpl; ++xy) {
                const size_t si = z * cpl + xy;
                const size_t fi = (8 + z) * cpl + xy;
                check(sub.O[si] == full.O[fi], "Control 13 compact mask mismatch");
                band_diff = std::max(band_diff, std::abs(double(sub.Tx[si]) - double(full.Tx[fi])));
                band_diff = std::max(band_diff, std::abs(double(sub.Ty[si]) - double(full.Ty[fi])));
                band_diff = std::max(band_diff, std::abs(double(sub.Tz[si]) - double(full.Tz[fi])));
                band_diff = std::max(band_diff, std::abs(double(sub.W[si]) - double(full.W[fi])));
            }
        }
        check(band_diff < 2e-3, "Control 13 compact band diff=" + std::to_string(band_diff));

        const auto cds_c = wsm_ridge::ingest_compact_manifest_downsampled(tdir, 0, cz, 2);
        auto ref_ds = full;
        wsm_ridge::downsample_band_inplace(ref_ds, 2);
        double ds_diff = 0.0;
        check(cds_c.O == ref_ds.O, "Control 13 compact downsample mask mismatch");
        for (size_t i = 0; i < ref_ds.W.size(); ++i) {
            ds_diff = std::max(ds_diff, std::abs(double(cds_c.W[i]) - double(ref_ds.W[i])));
            ds_diff = std::max(ds_diff, std::abs(double(cds_c.Tx[i]) - double(ref_ds.Tx[i])));
            ds_diff = std::max(ds_diff, std::abs(double(cds_c.Ty[i]) - double(ref_ds.Ty[i])));
            ds_diff = std::max(ds_diff, std::abs(double(cds_c.Tz[i]) - double(ref_ds.Tz[i])));
        }
        check(ds_diff < 2e-3, "Control 13 compact downsample diff=" + std::to_string(ds_diff));
        // Trailing 1-plane remainder check (ds=2, slab_cz=16, z=[0, 33) -> final slab [32, 33)).
        const size_t rz = 33;
        wsm_ridge::BandIngestResult rfull;
        rfull.nz = rz; rfull.ny = 4; rfull.nx = 4;
        rfull.ox = 0.0; rfull.oy = 0.0; rfull.oz = 0.0; rfull.sp = 10.0;
        rfull.Tx.assign(rz * 16, 0.0f); rfull.Ty.assign(rz * 16, 0.0f); rfull.Tz.assign(rz * 16, 0.0f);
        rfull.W.assign(rz * 16, 1e-4f); rfull.O.assign(rz * 16, 0u);
        rfull.O[32 * 16] = 1u; rfull.W[32 * 16] = 0.75f; rfull.Tz[32 * 16] = 0.1f;
        const std::string rdir = tdir + "/rem33";
        std::filesystem::create_directories(rdir);
        const uint64_t rnnz = wsm_ridge::write_compact_slab_slice(
            rdir + "/slab_0_33.spzobs", 0, 33, 4, 4, 0.0, 0.0, 0.0, 10.0, 1e-4, rfull, 0);
        wsm_ridge::CompactManifest rcm;
        rcm.full_nz = 33; rcm.full_ny = 4; rcm.full_nx = 4;
        rcm.sp = 10.0; rcm.unobs_w = 1e-4; rcm.slabs = {{0, 33, "slab_0_33.spzobs", rnnz}};
        wsm_ridge::save_compact_manifest(rdir, rcm);
        const auto rcds = wsm_ridge::ingest_compact_manifest_downsampled(rdir, 0, 33, 2);
        check(rcds.nz == 17 && rcds.O[16 * rcds.ny * rcds.nx] == 1u,
              "Control 13 trailing 1-plane compact downsample failed");

        // Verify streaming |b1 mask export and cosine-blended band stitching.
        const std::string mask_all_p = tdir + "/mask_all.npy";
        wsm_ridge::write_compact_mask_npy(tdir, 0, cz, mask_all_p);
        {
            MappedNpy ma(mask_all_p);
            check(ma.descr() == "|b1" && ma.shape() == std::vector<size_t>{cz, cy, cx},
                  "Control 13 stitch mask_all header mismatch");
            for (size_t i = 0; i < cnodes; ++i)
                check(ma.as_u8(i) == full.O[i], "Control 13 stitch mask_all mismatch");
        }
        const std::string mask_sub_p = tdir + "/mask_sub.npy";
        wsm_ridge::write_compact_mask_npy(tdir, 8, 20, mask_sub_p);
        {
            MappedNpy ms(mask_sub_p);
            check(ms.descr() == "|b1" && ms.shape() == std::vector<size_t>{12, cy, cx},
                  "Control 13 stitch mask_sub header mismatch");
            for (size_t z = 0; z < 12; ++z)
                for (size_t xy = 0; xy < cpl; ++xy)
                    check(ms.as_u8(z * cpl + xy) == full.O[(8 + z) * cpl + xy],
                          "Control 13 stitch mask_sub mismatch");
        }
        wsm_ridge::BandPlan sp;
        wsm_ridge::BandSpec sb0, sb1;
        sb0.band_id = 0; sb0.z0 = 0; sb0.z1 = 20; sb0.nz = 20;
        sb1.band_id = 1; sb1.z0 = 12; sb1.z1 = 32; sb1.nz = 20;
        sp.bands = {sb0, sb1};
        const std::string b0_p = tdir + "/sb0.npy", b1_p = tdir + "/sb1.npy";
        std::vector<double> v0(20 * cpl), v1(20 * cpl);
        for (size_t z = 0; z < 20; ++z) {
            for (size_t xy = 0; xy < cpl; ++xy) {
                v0[z * cpl + xy] = 0.5 * double(z) + 0.01 * double(xy);
                v1[z * cpl + xy] = 0.5 * double(12 + z) + 0.01 * double(xy) + (z < 8 ? 0.2 : 0.0);
            }
        }
        wsm_ridge::save_npy_f32(b0_p, {20, cy, cx}, v0.data());
        wsm_ridge::save_npy_f32(b1_p, {20, cy, cx}, v1.data());
        double st_err = 0.0;
        for (const std::string& dt : {std::string("fp32"), std::string("fp64")}) {
            const std::string st_p = tdir + "/stitched_" + dt + ".npy";
            stitch_schwarz_bands_npy(sp, {b0_p, b1_p}, 0, 32, cy, cx, dt, st_p);
            MappedNpy sm(st_p);
            check(sm.descr() == (dt == "fp32" ? "<f4" : "<f8") &&
                      sm.shape() == std::vector<size_t>{32, cy, cx},
                  "Control 13 stitched header mismatch for " + dt);
            for (size_t z = 0; z < 32; ++z) {
                for (size_t xy = 0; xy < cpl; ++xy) {
                    double exp_v = 0.0;
                    if (z < 12) exp_v = v0[z * cpl + xy];
                    else if (z >= 20) exp_v = v1[(z - 12) * cpl + xy];
                    else {
                        const double t = (double(z - 12) + 0.5) / 8.0;
                        const double a = 0.5 * (1.0 - std::cos(3.14159265358979323846 * t));
                        exp_v = (1.0 - a) * v0[z * cpl + xy] + a * v1[(z - 12) * cpl + xy];
                    }
                    st_err = std::max(st_err, std::abs(sm.as_double(z * cpl + xy) - exp_v));
                }
            }
        }
        check(st_err < 1e-5, "Control 13 stitched blend err=" + std::to_string(st_err));

        // Verify incremental super-band --compact-grid + --align-sign (with sign-inverted sb1 and XY inset).
        auto write_test_tile_npz = [&](const std::string& npz_p, size_t tz, size_t ty, size_t tx,
                                       const std::vector<float>& gxyz, const std::vector<float>& prob,
                                       const std::vector<float>& fth) {
            auto make_npy_bytes = [&](const std::vector<size_t>& shp, const float* data, size_t count) {
                std::ostringstream os;
                std::string s = "(";
                for (size_t i = 0; i < shp.size(); ++i) { if (i) s += ", "; s += std::to_string(shp[i]); }
                if (shp.size() == 1) s += ",";
                s += ")";
                std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': " + s + ", }";
                while ((10 + hdr.size() + 1) % 64 != 0) hdr.push_back(' ');
                hdr.push_back('\n');
                os.write("\x93NUMPY", 6);
                const uint8_t ver[2] = {1, 0};
                const uint16_t hl = static_cast<uint16_t>(hdr.size());
                os.write(reinterpret_cast<const char*>(ver), 2);
                os.write(reinterpret_cast<const char*>(&hl), 2);
                os.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
                os.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(float)));
                return os.str();
            };
            const size_t n = tz * ty * tx;
            std::vector<float> nxyz(3 * n, 0.0f);
            for (size_t i = 0; i < n; ++i) {
                const float gx = gxyz[3 * i + 0], gy = gxyz[3 * i + 1], gz = gxyz[3 * i + 2];
                const float nm = std::sqrt(gx * gx + gy * gy + gz * gz);
                if (nm > 1e-12f) { nxyz[3 * i + 0] = gx / nm; nxyz[3 * i + 1] = gy / nm; nxyz[3 * i + 2] = gz / nm; }
            }
            std::vector<std::pair<std::string, std::string>> entries = {
                {"grad_phi_xyz.npy", make_npy_bytes({tz, ty, tx, 3}, gxyz.data(), 3 * n)},
                {"normal_xyz.npy", make_npy_bytes({tz, ty, tx, 3}, nxyz.data(), 3 * n)},
                {"surface_prob.npy", make_npy_bytes({tz, ty, tx}, prob.data(), n)},
                {"feather.npy", make_npy_bytes({tz, ty, tx}, fth.data(), n)}
            };
            std::ofstream zf(npz_p, std::ios::binary | std::ios::trunc);
            check(bool(zf), "open test npz failed: " + npz_p);
            auto wr16 = [&](uint16_t v) { zf.write(reinterpret_cast<const char*>(&v), 2); };
            auto wr32 = [&](uint32_t v) { zf.write(reinterpret_cast<const char*>(&v), 4); };
            for (const auto& [name, body] : entries) {
                wr32(0x04034b50u); wr16(20); wr16(0); wr16(0); wr16(0); wr16(0);
                wr32(0); wr32(static_cast<uint32_t>(body.size())); wr32(static_cast<uint32_t>(body.size()));
                wr16(static_cast<uint16_t>(name.size())); wr16(0);
                zf.write(name.data(), static_cast<std::streamsize>(name.size()));
                zf.write(body.data(), static_cast<std::streamsize>(body.size()));
            }
            wr32(0x06054b50u); wr16(0); wr16(0); wr16(0); wr16(0); wr32(0); wr32(0); wr16(0);
            zf.close();
            check(bool(zf), "write test npz failed: " + npz_p);
        };
        const std::string sb_dir = tdir + "/superbands";
        const std::string sb_cdir = tdir + "/superbands_compact";
        std::filesystem::create_directories(sb_dir);
        auto emit_sb = [&](const std::string& tag, size_t z_off, size_t z_len,
                           size_t y_off, size_t y_len, size_t x_off, size_t x_len, float sgn) {
            const size_t n = z_len * y_len * x_len;
            std::vector<float> gxyz(3 * n, 0.0f), prob(n, 0.0f), fth(n, 1.0f);
            for (size_t z = 0; z < z_len; ++z) {
                for (size_t y = 0; y < y_len; ++y) {
                    for (size_t x = 0; x < x_len; ++x) {
                        const size_t fi = (z_off + z) * cpl + (y_off + y) * cx + (x_off + x);
                        const size_t li = (z * y_len + y) * x_len + x;
                        if (full.O[fi]) {
                            gxyz[3 * li + 0] = sgn * full.Tx[fi];
                            gxyz[3 * li + 1] = sgn * full.Ty[fi];
                            gxyz[3 * li + 2] = sgn * full.Tz[fi];
                            prob[li] = 0.95f;
                        }
                    }
                }
            }
            const std::string npz_name = tag + ".npz";
            write_test_tile_npz(sb_dir + "/" + npz_name, z_len, y_len, x_len, gxyz, prob, fth);
            std::ofstream mf(sb_dir + "/" + tag + ".json", std::ios::trunc);
            mf << std::setprecision(15) << "{\"schema\":\"winding-tiles-v1\",\"voxel_um\":" << full.sp
               << ",\"tile_signs\":[1],\"tiles\":[{\"id\":\"" << tag << "\",\"path\":\"" << npz_name
               << "\",\"origin_xyz\":[" << (full.ox + double(x_off) * full.sp) << ","
               << (full.oy + double(y_off) * full.sp) << "," << (full.oz + double(z_off) * full.sp)
               << "],\"shape_zyx\":[" << z_len << "," << y_len << "," << x_len << "]}]}\n";
            mf.close();
        };
        const size_t iy0 = 2, ix0 = 2, iyl = cy - 4, ixl = cx - 4;
        emit_sb("sb0", 0, 18, 0, cy, 0, cx, +1.0f);
        emit_sb("sb1", 10, 18, iy0, iyl, ix0, ixl, -1.0f);  // inverted global sign + XY inset + overlap z=[10, 14)
        wsm_ridge::CompactGridSpec gspec{true, cz, cy, cx, full.ox, full.oy, full.oz};
        const auto pk0 = wsm_ridge::pack_winding_manifest_to_compact(
            sb_dir + "/sb0.json", 0, 14, sb_cdir, true, 1e-4, 0.2, false, 128, gspec, true);
        const auto pk1 = wsm_ridge::pack_winding_manifest_to_compact(
            sb_dir + "/sb1.json", 0, 18, sb_cdir, true, 1e-4, 0.2, false, 128, gspec, true);
        check(pk0.sign_applied == 1 && !pk0.sign_aligned && pk0.global_z0 == 0 && pk0.global_z1 == 14,
              "Control 13 superband sb0 pack metadata mismatch");
        check(pk1.sign_applied == -1 && pk1.sign_aligned && pk1.overlap_cos < -0.99 &&
                  pk1.global_z0 == 14 && pk1.global_z1 == 28,
              "Control 13 superband sb1 sign alignment failed");
        const auto sb_all = wsm_ridge::ingest_compact_manifest_band(sb_cdir, 0, cz);
        double sb_diff = 0.0;
        for (size_t z = 0; z < cz; ++z) {
            for (size_t y = 0; y < cy; ++y) {
                for (size_t x = 0; x < cx; ++x) {
                    const size_t i = z * cpl + y * cx + x;
                    const bool in_cov = (z < 14) ||
                                        (y >= iy0 && y < iy0 + iyl && x >= ix0 && x < ix0 + ixl);
                    const uint8_t exp_o = in_cov ? full.O[i] : uint8_t(0);
                    check(sb_all.O[i] == exp_o, "Control 13 superband mask mismatch");
                    if (exp_o) {
                        sb_diff = std::max(sb_diff, std::abs(double(sb_all.Tx[i]) - double(full.Tx[i])));
                        sb_diff = std::max(sb_diff, std::abs(double(sb_all.Ty[i]) - double(full.Ty[i])));
                        sb_diff = std::max(sb_diff, std::abs(double(sb_all.Tz[i]) - double(full.Tz[i])));
                    }
                }
            }
        }
        check(sb_diff < 2e-3, "Control 13 superband sign-aligned diff=" + std::to_string(sb_diff));
        std::cout << "  [13] compact_spzobs_and_fp32_out f32_err=" << f32_err
                  << " band_diff=" << band_diff << " ds_diff=" << ds_diff
                  << " st_err=" << st_err << " sb_sign_cos=" << pk1.overlap_cos
                  << " sb_diff=" << sb_diff << " PASS\n";

        // [14] SPZPAIR1 streaming Z-histogram, band partitioning, and Z-range filtering parity.
        const std::string pbin = tdir + "/test_pairs.bin";
        {
            std::ofstream pf(pbin, std::ios::binary | std::ios::trunc);
            check(bool(pf), "open test pairs failed");
            pf.write("SPZPAIR1", 8);
            auto add_p = [&](float za, float zb, float w, uint32_t lag) {
                PairRec r{};
                r.a[0] = 4.0f; r.a[1] = 4.0f; r.a[2] = za;
                r.b[0] = 6.0f; r.b[1] = 4.0f; r.b[2] = zb;
                r.w = w;
                r.tag = (lag << 8);
                pf.write(reinterpret_cast<const char*>(&r), sizeof(r));
            };
            // src_sp = 9.6, field sp = 19.2 -> field plane z corresponds to src z = 2*z
            add_p(4.0f, 6.0f, 0.9f, 0);     // band 0 only: z=[2, 3]
            add_p(22.0f, 24.0f, 0.8f, 1);   // overlap band 0 & band 1: z=[11, 12]
            add_p(16.0f, 30.0f, 0.85f, 0);  // spans across band 0/1 boundary: z=[8, 15] -> fits neither band 0 [0,14) nor band 1 [10,22)
            add_p(30.0f, 34.0f, 0.7f, 0);   // band 1 only: z=[15, 17]
            add_p(50.0f, 52.0f, 0.6f, 2);   // band 3 only: z=[25, 26]
            add_p(100.0f, 102.0f, 0.9f, 0); // out of Z range (z=50..51)
            add_p(4.0f, 6.0f, 0.05f, 0);    // below min_w=0.1
            add_p(4.0f, 6.0f, 0.9f, 5);     // above max_lag=3
            pf.close();
        }
        std::vector<size_t> hist;
        size_t tot_in = 0;
        wsm_ridge::scan_pairs_bin_z_hist(pbin, 0.1, 3, 9.6, 0.0, 0.0, 19.2, 28, hist, tot_in);
        check(tot_in == 5 && hist[2] == 1 && hist[8] == 1 && hist[11] == 1 && hist[15] == 1 && hist[25] == 1,
              "Control 14 scan_pairs_bin_z_hist count mismatch");
        const std::vector<std::pair<size_t, size_t>> branges{{0, 14}, {10, 22}, {20, 24}, {22, 28}};
        std::vector<size_t> bcounts;
        const auto bfiles = wsm_ridge::partition_pairs_bin_for_bands(
            pbin, 0.1, 3, 9.6, 0.0, 0.0, 19.2, branges, tdir + "/part_pairs", bcounts);
        check(bcounts.size() == 4 && bcounts[0] == 2 && bcounts[1] == 2 && bcounts[2] == 0 && bcounts[3] == 1,
              "Control 14 partition_pairs_bin_for_bands count mismatch");
        check(bfiles[2] == "none", "Control 14 empty band should map to 'none'");
        for (size_t b = 0; b < branges.size(); ++b) {
            const double eps = 1e-4 * 19.2;
            const auto direct = wsm_ridge::load_pairs_bin_zrange(
                pbin, 0.1, 3, 9.6, 0.0, double(branges[b].first) * 19.2 - eps,
                double(branges[b].second - 1) * 19.2 + eps, true);
            const auto part = (bfiles[b] == "none") ? std::vector<PairRec>{}
                                                    : wsm_ridge::load_pairs_bin(bfiles[b], 0.1, 3);
            check(direct.size() == part.size() && part.size() == bcounts[b],
                  "Control 14 zrange vs partition parity mismatch on band " + std::to_string(b));
        }
        // Non-zero origin shift + empty 8-byte SPZPAIR1 regression checks.
        std::vector<size_t> hist_off;
        size_t tot_off = 0;
        wsm_ridge::scan_pairs_bin_z_hist(pbin, 0.1, 3, 9.6, 100.0, 100.0 + 10.0 * 19.2, 19.2, 18, hist_off, tot_off);
        check(tot_off == 3 && hist_off[1] == 1 && hist_off[5] == 1 && hist_off[15] == 1,
              "Control 14 shifted origin hist mismatch");
        const std::string pbin_empty = tdir + "/empty_pairs.bin";
        {
            std::ofstream epf(pbin_empty, std::ios::binary | std::ios::trunc);
            epf.write("SPZPAIR1", 8);
        }
        std::vector<size_t> ehist, ebcounts;
        size_t etot = 99;
        wsm_ridge::scan_pairs_bin_z_hist(pbin_empty, 0.0, 255, 9.6, 0.0, 0.0, 19.2, 28, ehist, etot);
        const auto ebfiles = wsm_ridge::partition_pairs_bin_for_bands(
            pbin_empty, 0.0, 255, 9.6, 0.0, 0.0, 19.2, branges, tdir + "/part_empty", ebcounts);
        check(etot == 0 && ebcounts == std::vector<size_t>({0, 0, 0, 0}) &&
                  ebfiles == std::vector<std::string>({"none", "none", "none", "none"}),
              "Control 14 empty SPZPAIR1 check failed");
        // Odd-node mixed-precision solve regression check (nodes = 14*15*17 = 3570, nodes % 4 == 2):
        // verifies 16-byte float4 alignment of d_work sub-slices and ThreadLocal CUDA graph capture.
        {
            const size_t oz_n = 14, oy_n = 15, ox_n = 17, opl = oy_n * ox_n, on = oz_n * opl;
            std::vector<float> ow(on, 1.0f);
            std::vector<double> oex(on, 0.0), orhs(on, 0.0);
            for (size_t z = 0; z < oz_n; ++z)
                for (size_t y = 0; y < oy_n; ++y)
                    for (size_t x = 0; x < ox_n; ++x) {
                        const size_t i = z * opl + y * ox_n + x;
                        oex[i] = 0.25 * double(x) + 0.1 * double(y) - 0.05 * double(z);
                    }
            for (size_t z = 0; z < oz_n; ++z)
                for (size_t y = 0; y < oy_n; ++y)
                    for (size_t x = 0; x < ox_n; ++x) {
                        const size_t i = z * opl + y * ox_n + x;
                        if (i == 0) continue;
                        double b = 0.0;
                        if (x + 1 < ox_n) b += oex[i] - oex[i + 1];
                        if (x > 0)        b += oex[i] - oex[i - 1];
                        if (y + 1 < oy_n) b += oex[i] - oex[i + ox_n];
                        if (y > 0)        b += oex[i] - oex[i - ox_n];
                        if (z + 1 < oz_n) b += oex[i] - oex[i + opl];
                        if (z > 0)        b += oex[i] - oex[i - opl];
                        orhs[i] = b;
                    }
            DevBuf<float> dw(on), dummy;
            DevBuf<double> drhs(on), dsol(on);
            CUDA_CHECK(cudaMemcpyAsync(dw.ptr, ow.data(), on * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(drhs.ptr, orhs.data(), on * sizeof(double), cudaMemcpyHostToDevice, stream));
            dsol.zero(stream);
            SolverConfig ocfg = base_cfg;
            ocfg.precision = "mixed"; ocfg.smoother = "rbgs"; ocfg.coarsen = "arith";
            ocfg.huber_wsm = 0.0; ocfg.huber_pairs = 0.0; ocfg.alpha_fib = 0.0;
            ocfg.rtol = 1e-10; ocfg.maxiter = 200; ocfg.coarse_max = 128; ocfg.cuda_graph = true;
            const auto ost = run_gpu_solve(ocfg, oz_n, oy_n, ox_n, dw, dummy, dummy, dummy, dummy, dummy, dummy,
                                           drhs, dsol, {}, {}, stream, true);
            std::vector<double> osol(on);
            CUDA_CHECK(cudaMemcpyAsync(osol.data(), dsol.ptr, on * sizeof(double), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            double oerr = 0.0;
            for (size_t i = 0; i < on; ++i) oerr = std::max(oerr, std::abs(osol[i] - oex[i]));
            check(ost.true_rel < 1e-8 && oerr < 1e-7,
                  "Control 14 odd-nodes mixed solve failed: rel=" + std::to_string(ost.true_rel) +
                      " err=" + std::to_string(oerr));
        }
        // Physical-coordinate sub-band init-sol resampling regression (Pass-1 coarse->band).
        {
            const size_t cnz = 16, cny = 6, cnx = 7;
            const double c_sp = 80.0, c_oz = 100.0, c_oy = 200.0, c_ox = 300.0;
            std::vector<double> cvol(cnz * cny * cnx, 0.0);
            for (size_t z = 0; z < cnz; ++z)
                for (size_t y = 0; y < cny; ++y)
                    for (size_t x = 0; x < cnx; ++x)
                        cvol[(z * cny + y) * cnx + x] =
                            0.03 * (c_oz + double(z) * c_sp) +
                            0.01 * (c_oy + double(y) * c_sp) -
                            0.005 * (c_ox + double(x) * c_sp);
            const std::string cpath = tdir + "/coarse_phys.npy";
            wsm_ridge::save_npy_f64(cpath, {cnz, cny, cnx}, cvol.data());
            const size_t bnz = 12, bny = 10, bnx = 11;
            const double b_sp = 20.0, b_oz = c_oz + 5.5 * c_sp, b_oy = c_oy + 1.25 * c_sp, b_ox = c_ox + 0.75 * c_sp;
            std::vector<double> binit;
            wsm_ridge::load_init_sol_into(cpath, bnz, bny, bnx, binit, false, true,
                                          c_oz, c_oy, c_ox, c_sp, b_oz, b_oy, b_ox, b_sp);
            double max_err = 0.0;
            for (size_t z = 0; z < bnz; ++z)
                for (size_t y = 0; y < bny; ++y)
                    for (size_t x = 0; x < bnx; ++x) {
                        const double exact =
                            0.03 * (b_oz + double(z) * b_sp) +
                            0.01 * (b_oy + double(y) * b_sp) -
                            0.005 * (b_ox + double(x) * b_sp);
                        max_err = std::max(max_err, std::abs(binit[(z * bny + y) * bnx + x] - exact));
                    }
            check(max_err < 1e-11, "Control 14 physical init-sol sub-band resampling error: " + std::to_string(max_err));
            // Also verify clamped boundary + zero_origin_pin + smaller-buffer reuse.
            wsm_ridge::load_init_sol_into(cpath, 4, 4, 4, binit, true, true,
                                          c_oz, c_oy, c_ox, c_sp, c_oz - c_sp, c_oy, c_ox, b_sp);
            check(binit.size() == 64 && binit[0] == 0.0, "Control 14 physical init-sol zero_origin_pin/shrink failed");
            const double clamped_exp = 0.03 * c_oz + 0.01 * c_oy - 0.005 * (c_ox + b_sp);
            check(std::abs(binit[1] - clamped_exp) < 1e-11, "Control 14 physical init-sol clamp mismatch");
        }
        std::cout << "  [14] spzpair_z_hist_and_partition tot=" << tot_in
                  << " bands=" << bcounts[0] << "," << bcounts[1] << "," << bcounts[2] << "," << bcounts[3]
                  << " odd_nodes=PASS phys_init=PASS PASS\n";
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::cout << "SELF_TEST=PASS\n";
    return 0;
}

// ============================================================================
// Synthetic Performance Benchmark (measures effective bandwidth & VRAM)
// ============================================================================

__global__ void init_bench_W_kernel(size_t nz, size_t ny, size_t nx, size_t plane, float* __restrict__ W) {
    const size_t x = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t y = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t z = size_t(blockIdx.z);
    if (x >= nx || y >= ny || z >= nz) return;
    const double dx = double(x) - 0.5 * double(nx - 1);
    const double dy = double(y) - 0.5 * double(ny - 1);
    const double r = hypot(dx, dy);
    const double phase = r / 7.0 + atan2(dy, dx) / 6.28318530717958647692 + 0.02 * double(z);
    W[z * plane + y * nx + x] = (fmod(phase + 100.0, 1.0) < 0.27) ? 1.0f : 1e-4f;
}

__global__ void init_bench_rhs_kernel(size_t nz, size_t ny, size_t nx, size_t plane,
                                      const float* __restrict__ W, double* __restrict__ rhs) {
    const size_t x = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t y = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t z = size_t(blockIdx.z);
    if (x >= nx || y >= ny || z >= nz) return;
    const size_t i = z * plane + y * nx + x;
    if (i == 0) { rhs[0] = 0.0; return; }
    const float wi = W[i];
    const double dx = double(x) - 0.5 * double(nx - 1);
    const double dy = double(y) - 0.5 * double(ny - 1);
    const double r = fmax(1.0, hypot(dx, dy));
    const double txc = double(static_cast<float>((dx / r) * 0.16));
    const double tyc = double(static_cast<float>((dy / r) * 0.16));
    const double dx_m = dx - 1.0;
    const double tx_l = double(static_cast<float>((dx_m / fmax(1.0, hypot(dx_m, dy))) * 0.16));
    const double dy_m = dy - 1.0;
    const double ty_l = double(static_cast<float>((dy_m / fmax(1.0, hypot(dx, dy_m))) * 0.16));
    double b = 0.0;
    if (x + 1 < nx) b -= double(edge_w_nodal(wi, W[i + 1])) * txc;
    if (x > 0)      b += double(edge_w_nodal(W[i - 1], wi)) * tx_l;
    if (y + 1 < ny) b -= double(edge_w_nodal(wi, W[i + nx])) * tyc;
    if (y > 0)      b += double(edge_w_nodal(W[i - nx], wi)) * ty_l;
    if (z + 1 < nz) b -= double(edge_w_nodal(wi, W[i + plane])) * double(0.005f);
    if (z > 0)      b += double(edge_w_nodal(W[i - plane], wi)) * double(0.005f);
    rhs[i] = b;
}

__global__ void stream_copy_f32_kernel(size_t n4, const float4* __restrict__ src, float4* __restrict__ dst) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += size_t(gridDim.x) * blockDim.x) {
        dst[i] = src[i];
    }
}

template <typename Real>
__global__ void fill_prof_vec_kernel(size_t n, Real* __restrict__ x) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = (i == 0) ? Real(0) : static_cast<Real>((i & 1) ? 0.5 : -0.25);
}

template <typename Real>
static void profile_pcg_phases(
    const SolverConfig& cfg, size_t nz, size_t ny, size_t nx,
    const DevBuf<float>& d_W, cudaStream_t stream) {
    const size_t plane = ny * nx, nodes = nz * plane;
    const size_t z_chunk = pick_z_chunk(nz, ny, nx);
    CudaMGHierarchy<Real> mg;
    mg.lvls.resize(1);
    mg.lvls[0].nz = nz; mg.lvls[0].ny = ny; mg.lvls[0].nx = nx;
    mg.lvls[0].plane = plane; mg.lvls[0].nodes = nodes;
    mg.lvls[0].z_chunk = z_chunk; mg.lvls[0].explicit_edges = false;
    mg.lvls[0].W_ext = d_W.ptr;
    mg.build_coarse_levels(cfg, {}, nullptr, stream);
    check(mg.lvls.size() >= 2, "profile requires at least 2 MG levels");
    const GpuLevel<Real>& L0 = mg.lvls[0];
    const GpuLevel<Real>& C = mg.lvls[1];

    DevBuf<Real> d_x(nodes), d_p(nodes), d_r(nodes), d_zap(nodes);
    d_x.zero(stream);
    fill_prof_vec_kernel<Real><<<grid_1d_full(nodes), 256, 0, stream>>>(nodes, d_p.ptr);
    fill_prof_vec_kernel<Real><<<grid_1d_full(nodes), 256, 0, stream>>>(nodes, d_r.ptr);
    d_zap.zero(stream);
    DevScalars sc;
    CUDA_CHECK(cudaMemsetAsync(sc.raw.ptr, 0, sc.raw.n, stream));
    const double init_alpha = 1e-6, init_beta = 0.5;
    CUDA_CHECK(cudaMemcpyAsync(sc.alpha, &init_alpha, sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(sc.beta, &init_beta, sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const unsigned g1 = grid_1d_cap(nodes);
    const dim3 gr = grid_3d(L0.nz, L0.ny, L0.nx, L0.z_chunk);
    const dim3 bl(BX, BY, 1);
    const Real sz = static_cast<Real>((L0.nz > 1) ? double(C.nz - 1) / double(L0.nz - 1) : 0.0);
    const Real sy = static_cast<Real>((L0.ny > 1) ? double(C.ny - 1) / double(L0.ny - 1) : 0.0);
    const Real sx = static_cast<Real>((L0.nx > 1) ? double(C.nx - 1) / double(L0.nx - 1) : 0.0);
    const bool use_rbgs = mg.use_rbgs;
    Real* work_x = (!use_rbgs) ? L0.tmp.ptr : d_zap.ptr;

    constexpr int kN = 5;
    cudaEvent_t ev[8];
    for (int i = 0; i < 8; ++i) CUDA_CHECK(cudaEventCreate(&ev[i]));
    double sums[7]{};

    auto run_step = [&](bool record) {
        if (record) CUDA_CHECK(cudaEventRecord(ev[0], stream));
        mg.launch_matvec(0, d_p.ptr, d_zap.ptr, sc.pAp);
        if (record) CUDA_CHECK(cudaEventRecord(ev[1], stream));
        axpy_norm2_kernel<Real><<<g1, 256, 0, stream>>>(nodes, sc.alpha, d_p.ptr, d_zap.ptr, d_x.ptr, d_r.ptr, sc.r2);
        if (record) CUDA_CHECK(cudaEventRecord(ev[2], stream));
        if (use_rbgs) {
            mg.template launch_rbgs_color<0, true, false>(0, d_r.ptr, d_zap.ptr, nullptr);
            mg.launch_rbgs_pre_black_from_red(0, d_r.ptr, d_zap.ptr);
        } else {
            jacobi_init_kernel<Real><<<grid_1d_full(nodes), 256, 0, stream>>>(nodes, plane, 0u, L0.inv_diag.ptr, d_r.ptr, work_x);
        }
        if (record) CUDA_CHECK(cudaEventRecord(ev[3], stream));
        CUDA_CHECK(cudaMemsetAsync(C.r.ptr, 0, C.nodes * sizeof(Real), stream));
        if (use_rbgs) {
            residual_restrict_kernel<Real, false, true><<<gr, bl, 0, stream>>>(
                L0.nz, L0.ny, L0.nx, L0.plane, L0.z_chunk, C.nz, C.ny, C.nx, C.plane, sz, sy, sx,
                L0.W_ext, nullptr, nullptr, nullptr, d_r.ptr, work_x, C.r.ptr);
        } else {
            residual_restrict_kernel<Real, false, false><<<gr, bl, 0, stream>>>(
                L0.nz, L0.ny, L0.nx, L0.plane, L0.z_chunk, C.nz, C.ny, C.nx, C.plane, sz, sy, sx,
                L0.W_ext, nullptr, nullptr, nullptr, d_r.ptr, work_x, C.r.ptr);
        }
        if (record) CUDA_CHECK(cudaEventRecord(ev[4], stream));
        mg.launch_vcycle(1, C.r.ptr, C.x.ptr, nullptr);
        if (record) CUDA_CHECK(cudaEventRecord(ev[5], stream));
        if (use_rbgs) {
            rbgs_prolong_black_delta_kernel<Real, false, true><<<gr, bl, 0, stream>>>(
                L0.nz, L0.ny, L0.nx, L0.plane, L0.z_chunk, C.nz, C.ny, C.nx, C.plane, sz, sy, sx,
                L0.W_ext, nullptr, nullptr, nullptr, C.x.ptr, d_r.ptr, d_zap.ptr, sc.rz_new);
            mg.template launch_rbgs_color<0, false, true>(0, d_r.ptr, d_zap.ptr, sc.rz_new);
        } else {
            const dim3 gp = grid_planes(L0.nz, L0.ny, L0.nx);
            prolong_add_trilin_kernel<Real, false><<<gp, bl, 0, stream>>>(
                L0.nz, L0.ny, L0.nx, L0.plane, C.nz, C.ny, C.nx, C.plane, sz, sy, sx, C.x.ptr, work_x);
            jacobi_post_kernel<Real, false, true><<<gr, bl, 0, stream>>>(
                L0.nz, L0.ny, L0.nx, L0.plane, L0.z_chunk,
                L0.W_ext, nullptr, nullptr, nullptr, L0.inv_diag.ptr, d_r.ptr, work_x, d_zap.ptr, sc.rz_new);
        }
        if (record) CUDA_CHECK(cudaEventRecord(ev[6], stream));
        p_update_kernel<Real><<<g1, 256, 0, stream>>>(nodes, sc.beta, d_zap.ptr, d_p.ptr);
        if (record) {
            CUDA_CHECK(cudaEventRecord(ev[7], stream));
            CUDA_CHECK(cudaEventSynchronize(ev[7]));
            for (int k = 0; k < 7; ++k) {
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev[k], ev[k + 1]));
                sums[k] += double(ms);
            }
        }
    };

    run_step(false);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int it = 0; it < kN; ++it) run_step(true);
    for (int i = 0; i < 8; ++i) CUDA_CHECK(cudaEventDestroy(ev[i]));

    const double inv = 1.0 / double(kN);
    const double tot = (sums[0] + sums[1] + sums[2] + sums[3] + sums[4] + sums[5] + sums[6]) * inv;
    std::cout << "PROFILE prec=" << cfg.precision << " smoother=" << cfg.smoother
              << " matvec_dot_ms=" << sums[0] * inv
              << " axpy_norm2_ms=" << sums[1] * inv
              << " pre_smooth_ms=" << sums[2] * inv
              << " res_restrict_ms=" << sums[3] * inv
              << " coarse_vcycle_ms=" << sums[4] * inv
              << " prolong_post_ms=" << sums[5] * inv
              << " p_update_ms=" << sums[6] * inv
              << " sum_ms=" << tot << std::endl;
}

static std::vector<wsm_ridge::GpuInfo> query_gpus(const SolverConfig& cfg) {
    if (!cfg.sim_gpus_spec.empty()) {
        return wsm_ridge::parse_sim_gpus(cfg.sim_gpus_spec);
    }
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    check(count > 0, "no CUDA devices detected");
    std::vector<int> ids;
    if (!cfg.devices_csv.empty()) {
        ids = wsm_ridge::parse_devices_csv(cfg.devices_csv);
    } else {
        ids.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) ids.push_back(i);
    }
    std::vector<wsm_ridge::GpuInfo> out;
    out.reserve(ids.size());
    for (int id : ids) {
        check(id >= 0 && id < count, "CUDA device ordinal out of range: " + std::to_string(id));
        CUDA_CHECK(cudaSetDevice(id));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        wsm_ridge::GpuInfo g;
        g.id = id;
        g.name = prop.name;
        g.free_bytes = free_b;
        g.total_bytes = total_b;
        g.sm_major = prop.major;
        g.sm_minor = prop.minor;
        out.push_back(std::move(g));
    }
    return out;
}

static void check_device_vram_or_throw(
    const SolverConfig& cfg,
    size_t nz, size_t ny, size_t nx,
    int inpaint_passes, size_t active_pairs) {
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const auto est = wsm_ridge::estimate_vram_bytes(
        nz, ny, nx, cfg.precision, cfg.smoother, cfg.coarse_max,
        cfg.huber_wsm, cfg.huber_pairs, inpaint_passes, active_pairs, cfg.coarsen);
    const size_t headroom = std::min<size_t>(128ULL << 20, free_b / 8);
    std::cout << std::fixed << std::setprecision(3)
              << "vram_check est_gb=" << (double(est.peak_bytes) / 1e9)
              << " free_gb=" << (double(free_b) / 1e9)
              << " total_gb=" << (double(total_b) / 1e9)
              << " b_per_node=" << est.bytes_per_node
              << " levels=" << est.num_levels
              << std::defaultfloat << std::endl;
    if (!cfg.skip_vram_check && est.peak_bytes + headroom > free_b) {
        const size_t budget = (free_b > headroom) ? (free_b - headroom) : 0;
        const size_t nz_max = wsm_ridge::find_max_feasible_nz(
            ny, nx, nz, budget, cfg.precision, cfg.smoother, cfg.coarse_max,
            cfg.huber_wsm, cfg.huber_pairs, inpaint_passes, active_pairs, cfg.coarsen);
        std::ostringstream msg;
        msg << std::fixed << std::setprecision(2)
            << "insufficient free VRAM on device " << cfg.device
            << ": estimated peak " << (double(est.peak_bytes) / 1e9) << " GB ("
            << est.bytes_per_node << " B/node) + headroom exceeds free "
            << (double(free_b) / 1e9) << " GB. Max feasible nz=" << nz_max
            << " for " << ny << "x" << nx
            << "; use --plan-bands to split Z or try --precision mixed --smoother rbgs";
        throw std::runtime_error(msg.str());
    }
}

static int run_plan_bands(const SolverConfig& cfg) {
    wsm_ridge::BandPlanRequest req;
    req.total_nz = cfg.plan_nz;
    req.ny = cfg.plan_ny;
    req.nx = cfg.plan_nx;
    req.z_begin = cfg.z_begin;
    req.overlap_z = cfg.overlap_z;
    req.align_z = cfg.align_z;
    req.min_band_z = cfg.min_band_z;
    req.max_band_z = cfg.max_band_z;
    req.band_z_override = cfg.band_z;
    req.num_bands_override = cfg.num_bands;
    req.vram_util = cfg.vram_util;
    req.reserve_mb = cfg.vram_reserve_mb;
    req.est_pairs_per_band = cfg.est_pairs;
    req.precision = cfg.precision;
    req.smoother = cfg.smoother;
    req.coarsen = cfg.coarsen;
    req.coarse_max = cfg.coarse_max;
    req.huber_wsm = cfg.huber_wsm;
    req.huber_pairs = cfg.huber_pairs;
    req.inpaint_passes = cfg.inpaint_passes;
    req.gpus = query_gpus(cfg);

    const auto plan = wsm_ridge::compute_band_plan(req);
    if (!cfg.plan_out_path.empty()) {
        wsm_ridge::write_band_plan_json(cfg.plan_out_path, plan);
    }
    if (cfg.output_json) {
        std::cout << wsm_ridge::format_band_plan_json(plan);
    } else {
        std::cout << wsm_ridge::format_band_plan_table(plan);
    }
    return 0;
}

static std::string fmt_double_exact(double v) {
    std::ostringstream os;
    os << std::setprecision(17) << v;
    return os.str();
}

struct BandSolveScratch {
    wsm_ridge::BandIngestResult ing;
    std::vector<double> sol;
    double last_solve_s = 0.0;
    double last_wall_s = 0.0;
    int last_iters = 0;
    double last_rel = 0.0;
};

static int solve_single_band_inproc(const SolverConfig& cfg, bool quiet_logs = false,
                                    BandSolveScratch* scratch = nullptr);

static int run_bands_multigpu(const SolverConfig& cfg, const char* argv0) {
    const auto plan = wsm_ridge::load_band_plan_json(cfg.run_plan_path);
    std::vector<int> gpu_ids;
    if (!cfg.devices_csv.empty()) {
        gpu_ids = wsm_ridge::parse_devices_csv(cfg.devices_csv);
    } else {
        for (const auto& g : plan.gpus) gpu_ids.push_back(g.id);
    }
    check(!gpu_ids.empty(), "no GPU IDs available for --run-bands");
    if (!cfg.dry_run) {
        int count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&count));
        for (int id : gpu_ids) {
            check(id >= 0 && id < count, "CUDA device ordinal out of range: " + std::to_string(id));
        }
    }

    std::string self_exe = argv0 ? std::string(argv0) : std::string();
    std::error_code ec;
    const auto self_canon = std::filesystem::canonical("/proc/self/exe", ec);
    if (!ec) self_exe = self_canon.string();
    check(!self_exe.empty(), "cannot resolve solver executable path");

    struct Job {
        wsm_ridge::BandSpec band;
        std::string band_dir;
        std::string out_dir;
        std::string out_npy;
        std::string log_path;
        std::string receipt_path;
        std::string pairs_arg;
        double oz_band = 0.0;
    };

    std::vector<Job> pending;
    size_t skipped = 0;
    for (const auto& b : plan.bands) {
        const std::string bid = wsm_ridge::format_band_id(b.band_id);
        Job job;
        job.band = b;
        job.band_dir = cfg.run_bands_root + "/" + bid;
        job.out_dir = cfg.run_out_root + "/" + bid;
        job.out_npy = job.out_dir + "/winding.npy";
        job.log_path = job.out_dir + "/solve.log";
        job.receipt_path = job.out_dir + "/RECEIPT.json";
        job.oz_band = cfg.oz + double(b.z0 - plan.z_begin) * cfg.sp;
        if (cfg.alpha_fib == 0.0 || cfg.pairs_file == "none") {
            job.pairs_arg = "none";
        } else {
            const std::string per_band = job.band_dir + "/" + cfg.pairs_file;
            if (std::filesystem::exists(per_band)) job.pairs_arg = per_band;
            else if (std::filesystem::exists(cfg.pairs_file)) job.pairs_arg = cfg.pairs_file;
            else if (cfg.dry_run) job.pairs_arg = per_band;
            else throw std::runtime_error("missing pairs file for " + bid + ": " + per_band);
        }
        if (!cfg.force && wsm_ridge::receipt_is_done(job.receipt_path, b, job.out_npy)) {
            ++skipped;
            std::cout << "[skip] " << bid << " z=[" << b.z0 << "," << b.z1 << ")" << std::endl;
            continue;
        }
        if (!cfg.dry_run) {
            check(std::filesystem::is_directory(job.band_dir), "missing band directory: " + job.band_dir);
        }
        pending.push_back(std::move(job));
    }

    auto build_argv = [&](const Job& job, int gpu_id) -> std::vector<std::string> {
        return {
            self_exe,
            job.band_dir, job.pairs_arg, job.out_npy,
            fmt_double_exact(cfg.alpha_fib), fmt_double_exact(cfg.min_w),
            fmt_double_exact(cfg.huber_wsm), std::to_string(cfg.irls_steps),
            std::to_string(cfg.inpaint_passes), std::to_string(cfg.max_lag),
            fmt_double_exact(cfg.huber_pairs),
            fmt_double_exact(cfg.ox), fmt_double_exact(cfg.oy),
            fmt_double_exact(job.oz_band), fmt_double_exact(cfg.sp),
            "--device", std::to_string(gpu_id),
            "--precision", cfg.precision,
            "--smoother", cfg.smoother,
            "--coarsen", cfg.coarsen,
            "--vcycle-sweeps", std::to_string(cfg.vcycle_sweeps),
            "--coarse-max", std::to_string(cfg.coarse_max),
            "--rtol", fmt_double_exact(cfg.rtol),
            "--maxiter", std::to_string(cfg.maxiter),
            "--check-every", std::to_string(cfg.check_every),
            "--cuda-graph", cfg.cuda_graph ? "1" : "0",
            "--src-sp", fmt_double_exact(cfg.src_sp),
            "--src-origin", fmt_double_exact(cfg.src_ox), fmt_double_exact(cfg.src_oy), fmt_double_exact(cfg.src_oz)
        };
    };

    if (cfg.dry_run) {
        for (size_t idx = 0; idx < pending.size(); ++idx) {
            const int gid = gpu_ids[idx % gpu_ids.size()];
            const auto args = build_argv(pending[idx], gid);
            std::cout << "[dry-run]";
            for (const auto& a : args) std::cout << " " << a;
            std::cout << "\n";
        }
        std::cout << "RUN_BANDS dry_run=1 total=" << plan.bands.size()
                  << " pending=" << pending.size() << " skipped=" << skipped << std::endl;
        return 0;
    }

    std::filesystem::create_directories(cfg.run_out_root);
    const auto t_run0 = std::chrono::steady_clock::now();
    size_t completed = 0;
    size_t failed = 0;

    if (cfg.persistent_bands) {
        std::atomic<size_t> next_job{0};
        std::atomic<size_t> ok_cnt{0};
        std::atomic<size_t> fail_cnt{0};
        std::mutex log_mu;
        std::vector<std::thread> workers;
        workers.reserve(gpu_ids.size());
        for (int gid : gpu_ids) {
            workers.emplace_back([&, gid]() {
                for (;;) {
                    const size_t ji = next_job.fetch_add(1);
                    if (ji >= pending.size()) break;
                    const Job& job = pending[ji];
                    const std::string bid = wsm_ridge::format_band_id(job.band.band_id);
                    std::filesystem::create_directories(job.out_dir);
                    {
                        std::lock_guard<std::mutex> lk(log_mu);
                        std::cout << "[start] " << bid << " z=[" << job.band.z0 << "," << job.band.z1 << ")"
                                  << " gpu=" << gid << " mode=persistent" << std::endl;
                    }
                    SolverConfig bcfg = cfg;
                    bcfg.run_bands = false;
                    bcfg.dir = job.band_dir;
                    bcfg.pairs_path = job.pairs_arg;
                    bcfg.out_path = job.out_npy;
                    bcfg.oz = job.oz_band;
                    bcfg.device = gid;
                    const auto tc0 = std::chrono::steady_clock::now();
                    int rc = 1;
                    std::string err_msg;
                    try {
                        rc = solve_single_band_inproc(bcfg, true);
                    } catch (const std::exception& e) {
                        err_msg = e.what();
                        rc = 1;
                    }
                    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
                    {
                        std::ofstream lf(job.log_path, std::ios::trunc);
                        lf << "band=" << bid << " gpu=" << gid << " rc=" << rc << " wall_s=" << dt << "\n";
                        if (!err_msg.empty()) lf << "ERROR: " << err_msg << "\n";
                    }
                    if (rc == 0) {
                        wsm_ridge::write_receipt_json_atomic(job.receipt_path, job.band, gid, dt, job.out_npy, "ok");
                        ok_cnt.fetch_add(1);
                        std::lock_guard<std::mutex> lk(log_mu);
                        std::cout << "[done] " << bid << " gpu=" << gid << " wall_s=" << dt << std::endl;
                    } else {
                        fail_cnt.fetch_add(1);
                        std::lock_guard<std::mutex> lk(log_mu);
                        std::cerr << "[fail] " << bid << " gpu=" << gid << " wall_s=" << dt
                                  << " log=" << job.log_path << std::endl;
                    }
                }
            });
        }
        for (auto& th : workers) th.join();
        completed = ok_cnt.load();
        failed = fail_cnt.load();
    } else {
        struct ActiveChild {
            Job job;
            int gpu_id = 0;
            std::chrono::steady_clock::time_point t0;
        };
        std::vector<int> free_gpus = gpu_ids;
        std::map<pid_t, ActiveChild> active;
        size_t next_idx = 0;

        while (next_idx < pending.size() || !active.empty()) {
            while (next_idx < pending.size() && !free_gpus.empty()) {
                const int gid = free_gpus.back();
                free_gpus.pop_back();
                Job job = pending[next_idx++];
                std::filesystem::create_directories(job.out_dir);
                const auto args = build_argv(job, gid);
                std::vector<char*> cargs;
                cargs.reserve(args.size() + 1);
                for (const auto& a : args) cargs.push_back(const_cast<char*>(a.c_str()));
                cargs.push_back(nullptr);

                const auto tc0 = std::chrono::steady_clock::now();
                const pid_t pid = ::fork();
                check(pid >= 0, "fork() failed in --run-bands");
                if (pid == 0) {
                    const int fd = ::open(job.log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
                    if (fd >= 0) {
                        ::dup2(fd, STDOUT_FILENO);
                        ::dup2(fd, STDERR_FILENO);
                        ::close(fd);
                    }
                    ::execv(self_exe.c_str(), cargs.data());
                    _exit(127);
                }
                std::cout << "[start] " << wsm_ridge::format_band_id(job.band.band_id)
                          << " z=[" << job.band.z0 << "," << job.band.z1 << ")"
                          << " gpu=" << gid << " pid=" << pid << std::endl;
                active.emplace(pid, ActiveChild{std::move(job), gid, tc0});
            }

            if (!active.empty()) {
                int status = 0;
                const pid_t done_pid = ::waitpid(-1, &status, 0);
                check(done_pid > 0, "waitpid() failed in --run-bands");
                const auto it = active.find(done_pid);
                if (it == active.end()) continue;
                const ActiveChild ac = std::move(it->second);
                active.erase(it);
                free_gpus.push_back(ac.gpu_id);
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - ac.t0).count();
                const bool ok = WIFEXITED(status) && (WEXITSTATUS(status) == 0);
                const std::string bid = wsm_ridge::format_band_id(ac.job.band.band_id);
                if (ok) {
                    wsm_ridge::write_receipt_json_atomic(ac.job.receipt_path, ac.job.band, ac.gpu_id, dt, ac.job.out_npy, "ok");
                    ++completed;
                    std::cout << "[done] " << bid << " gpu=" << ac.gpu_id << " wall_s=" << dt << std::endl;
                } else {
                    ++failed;
                    std::cerr << "[fail] " << bid << " gpu=" << ac.gpu_id << " wall_s=" << dt
                              << " log=" << ac.job.log_path << std::endl;
                }
            }
        }
    }

    const double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_run0).count();
    std::ostringstream sum;
    sum << std::setprecision(6)
        << "{\n"
        << "  \"schema\": \"wsm_band_run_summary_v1\",\n"
        << "  \"plan_path\": \"" << wsm_ridge::json_escape(cfg.run_plan_path) << "\",\n"
        << "  \"total_bands\": " << plan.bands.size() << ",\n"
        << "  \"completed\": " << completed << ",\n"
        << "  \"skipped\": " << skipped << ",\n"
        << "  \"failed\": " << failed << ",\n"
        << "  \"wall_s\": " << total_wall << "\n"
        << "}\n";
    wsm_ridge::write_text_file_atomic(cfg.run_out_root + "/RUN_SUMMARY.json", sum.str());
    std::cout << "RUN_BANDS total=" << plan.bands.size()
              << " completed=" << completed << " skipped=" << skipped
              << " failed=" << failed << " wall_s=" << total_wall << std::endl;
    return (failed == 0) ? 0 : 1;
}

static int run_benchmark(const SolverConfig& cfg) {
    CUDA_CHECK(cudaSetDevice(cfg.device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, cfg.device));
    const size_t nz = cfg.bench_nz, ny = cfg.bench_ny, nx = cfg.bench_nx;
    const size_t plane = ny * nx, nodes = nz * plane;
    check_device_vram_or_throw(cfg, nz, ny, nx, 0, 0);
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    DevBuf<float> d_W(nodes), dummy;
    DevBuf<double> d_rhs(nodes), d_sol(nodes);
    init_bench_W_kernel<<<grid_planes(nz, ny, nx), dim3(BX, BY, 1), 0, stream>>>(nz, ny, nx, plane, d_W.ptr);
    init_bench_rhs_kernel<<<grid_planes(nz, ny, nx), dim3(BX, BY, 1), 0, stream>>>(nz, ny, nx, plane, d_W.ptr, d_rhs.ptr);
    d_sol.zero(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    double stream_gbps = 0.0;
    {
        const size_t n4 = nodes >> 2;
        DevBuf<float> d_copy(nodes);
        const unsigned gs = grid_1d_cap(n4);
        for (int w = 0; w < 2; ++w) {
            stream_copy_f32_kernel<<<gs, 256, 0, stream>>>(
                n4, reinterpret_cast<const float4*>(d_W.ptr), reinterpret_cast<float4*>(d_copy.ptr));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int k = 0; k < 10; ++k) {
            stream_copy_f32_kernel<<<gs, 256, 0, stream>>>(
                n4, reinterpret_cast<const float4*>(d_W.ptr), reinterpret_cast<float4*>(d_copy.ptr));
        }
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        if (ms > 0.0f) {
            stream_gbps = (2.0 * double(n4 * 16) * 10.0) / (double(ms) * 1e6);
        }
    }

    SolverConfig tc = cfg;
    tc.huber_wsm = 0.0; tc.huber_pairs = 0.0; tc.alpha_fib = 0.0;
    auto st = run_gpu_solve(tc, nz, ny, nx, d_W, dummy, dummy, dummy, dummy, dummy, dummy,
                            d_rhs, d_sol, {}, {}, stream, false);

    // Effective compulsory DRAM traffic per PCG iteration (L0 + ~1/7 coarse levels):
    //   Mixed RBGS (sweeps=1, np=0, nodal W, Schur-delta): ~140 B/n (fp64: ~258 B/n)
    //   Mixed Jacobi (sweeps=1, np=0, nodal W, fused post): ~132 B/n (fp64: ~244 B/n)
    const double est_bytes_per_iter = double(nodes) * ((cfg.smoother == "rbgs")
        ? ((cfg.precision == "mixed") ? 140.0 : 258.0)
        : ((cfg.precision == "mixed") ? 132.0 : 244.0));
    const double gbps = (st.pcg_s > 0.0 && st.total_iters > 0)
        ? (est_bytes_per_iter * double(st.total_iters) / st.pcg_s / 1e9) : 0.0;
    const double b_per_node = double(st.peak_vram_est_bytes) / double(nodes);

    std::cout << "BENCH device=\"" << prop.name << "\" dims=" << nz << "x" << ny << "x" << nx
              << " nodes=" << nodes << " prec=" << cfg.precision << " smoother=" << cfg.smoother
              << " coarsen=" << cfg.coarsen
              << " graph=" << (cfg.cuda_graph ? 1 : 0)
              << " levels=" << st.num_levels << " M=" << st.coarsest_M
              << " iters=" << st.total_iters << " true_rel=" << st.true_rel
              << " setup_s=" << st.setup_s << " pcg_s=" << st.pcg_s << " total_s=" << st.total_s
              << " vram_gb=" << (double(st.peak_vram_est_bytes) / 1e9)
              << " b_per_node=" << b_per_node
              << " stream_gbps=" << stream_gbps
              << " est_eff_gbps=" << gbps << std::endl;

    if (cfg.profile) {
        if (cfg.coarsen == "galerkin" || cfg.precision == "bf16") {
            std::cout << "PROFILE skipped for coarsen=" << cfg.coarsen << " prec=" << cfg.precision << "\n";
        } else {
            d_rhs.reset();
            d_sol.reset();
            if (cfg.precision == "mixed") profile_pcg_phases<float>(tc, nz, ny, nx, d_W, stream);
            else profile_pcg_phases<double>(tc, nz, ny, nx, d_W, stream);
        }
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}

// Double-buffered OpenMP pinned-host upload helpers (overlap CPU conversion with PCIe H2D).
static void upload_f32_from_npy(const MappedNpy& arr, size_t n, DevBuf<float>& dst, cudaStream_t stream) {
    dst.alloc(n);
    constexpr size_t kChunk = 8ULL << 20;
    const size_t cap = std::min(n, kChunk);
    PinnedBuf<float> stage[2] = {PinnedBuf<float>(cap), PinnedBuf<float>(cap)};
    cudaEvent_t ev[2] = {nullptr, nullptr};
    CUDA_CHECK(cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming));
    bool launched[2] = {false, false};
    int slot = 0;
    const bool is_f8 = (arr.descr() == "<f8");
    for (size_t off = 0; off < n; off += kChunk, slot ^= 1) {
        if (launched[slot]) CUDA_CHECK(cudaEventSynchronize(ev[slot]));
        const size_t cnt = std::min(kChunk, n - off);
        if (is_f8) {
            const double* src = arr.data<double>() + off;
            float* dstp = stage[slot].ptr;
            #pragma omp parallel for schedule(static) if (cnt >= 65536)
            for (size_t i = 0; i < cnt; ++i) dstp[i] = static_cast<float>(src[i]);
        } else {
            const float* src = arr.data<float>() + off;
            std::memcpy(stage[slot].ptr, src, cnt * sizeof(float));
        }
        CUDA_CHECK(cudaMemcpyAsync(dst.ptr + off, stage[slot].ptr, cnt * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaEventRecord(ev[slot], stream));
        launched[slot] = true;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaEventDestroy(ev[0]));
    CUDA_CHECK(cudaEventDestroy(ev[1]));
}

static void upload_target_soa_from_npy(const MappedNpy& arr, size_t nodes,
                                       DevBuf<float>& d_Tx, DevBuf<float>& d_Ty, DevBuf<float>& d_Tz,
                                       cudaStream_t stream) {
    d_Tx.alloc(nodes);
    d_Ty.alloc(nodes);
    d_Tz.alloc(nodes);
    constexpr size_t kChunk = 4ULL << 20;
    const size_t cap = std::min(nodes, kChunk);
    PinnedBuf<float> sx[2] = {PinnedBuf<float>(cap), PinnedBuf<float>(cap)};
    PinnedBuf<float> sy[2] = {PinnedBuf<float>(cap), PinnedBuf<float>(cap)};
    PinnedBuf<float> sz[2] = {PinnedBuf<float>(cap), PinnedBuf<float>(cap)};
    cudaEvent_t ev[2] = {nullptr, nullptr};
    CUDA_CHECK(cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming));
    bool launched[2] = {false, false};
    int slot = 0;
    const bool is_f8 = (arr.descr() == "<f8");
    for (size_t off = 0; off < nodes; off += kChunk, slot ^= 1) {
        if (launched[slot]) CUDA_CHECK(cudaEventSynchronize(ev[slot]));
        const size_t cnt = std::min(kChunk, nodes - off);
        float* px = sx[slot].ptr;
        float* py = sy[slot].ptr;
        float* pz = sz[slot].ptr;
        if (is_f8) {
            const double* src = arr.data<double>() + 3 * off;
            #pragma omp parallel for schedule(static) if (cnt >= 32768)
            for (size_t i = 0; i < cnt; ++i) {
                px[i] = static_cast<float>(src[3 * i]);
                py[i] = static_cast<float>(src[3 * i + 1]);
                pz[i] = static_cast<float>(src[3 * i + 2]);
            }
        } else {
            const float* src = arr.data<float>() + 3 * off;
            #pragma omp parallel for schedule(static) if (cnt >= 32768)
            for (size_t i = 0; i < cnt; ++i) {
                px[i] = src[3 * i];
                py[i] = src[3 * i + 1];
                pz[i] = src[3 * i + 2];
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_Tx.ptr + off, px, cnt * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_Ty.ptr + off, py, cnt * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_Tz.ptr + off, pz, cnt * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaEventRecord(ev[slot], stream));
        launched[slot] = true;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaEventDestroy(ev[0]));
    CUDA_CHECK(cudaEventDestroy(ev[1]));
}

static void upload_u8_from_npy(const MappedNpy& arr, size_t n, DevBuf<uint8_t>& dst, cudaStream_t stream) {
    dst.alloc(n);
    constexpr size_t kChunk = 16ULL << 20;
    const uint8_t* src = arr.data<uint8_t>();
    for (size_t off = 0; off < n; off += kChunk) {
        const size_t cnt = std::min(kChunk, n - off);
        CUDA_CHECK(cudaMemcpyAsync(dst.ptr + off, src + off, cnt, cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

static int solve_single_band_inproc(const SolverConfig& cfg_in, bool quiet_logs,
                                    BandSolveScratch* scratch) {
    const auto t0 = std::chrono::steady_clock::now();
    SolverConfig cfg = cfg_in;
    CUDA_CHECK(cudaSetDevice(cfg.device));
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    size_t nz = 0, ny = 0, nx = 0;
    DevBuf<float> d_Tx, d_Ty, d_Tz, d_W;
    DevBuf<uint8_t> d_O;
    std::vector<PairRec> raw_pairs;
    std::vector<PairStencil64> l0_stencils;

    if (!cfg.from_winding_manifest.empty() || !cfg.from_compact_dir.empty()) {
        wsm_ridge::BandIngestResult local_ing;
        wsm_ridge::BandIngestResult& ing = scratch ? scratch->ing : local_ing;
        if (!cfg.from_compact_dir.empty()) {
            wsm_ridge::ingest_compact_manifest_band_into(cfg.from_compact_dir, cfg.from_z0, cfg.from_z1, ing);
        } else {
            ing = wsm_ridge::ingest_winding_manifest_band(
                cfg.from_winding_manifest, cfg.from_z0, cfg.from_z1,
                cfg.confidence_weights, cfg.unobserved_weight, 0.2, cfg.prob_peaks);
        }
        nz = ing.nz; ny = ing.ny; nx = ing.nx;
        cfg.ox = ing.ox; cfg.oy = ing.oy; cfg.oz = ing.oz; cfg.sp = ing.sp;
        const size_t nodes = nz * ny * nx;
        if (!quiet_logs) {
            std::cout << (!cfg.from_compact_dir.empty() ? "from_compact " : "from_winding ")
                      << "tiles_used=" << ing.tiles_used
                      << " air_skipped=" << ing.tiles_skipped_air
                      << " conf_w=" << (cfg.confidence_weights ? 1 : 0)
                      << " unobs_w=" << cfg.unobserved_weight
                      << " dims=" << nz << "x" << ny << "x" << nx << " sp=" << cfg.sp << std::endl;
        }
        if (cfg.prob_peaks && cfg.from_compact_dir.empty()) {
            wsm_ridge::ProbPeaksStats pst{};
            wsm_ridge::apply_prob_peaks_inplace(nz, ny, nx, cfg.sp, ing.P, ing.O, ing.Tx, ing.Ty, ing.Tz, &pst);
            ing.P.clear();
            ing.P.shrink_to_fit();
            if (!quiet_logs) {
                std::cout << "prob_peaks probes_valid=" << pst.probes_valid << "/" << pst.probes_total
                          << " raw_p10=" << pst.p10 << " p50=" << pst.p50 << " p90=" << pst.p90
                          << " mean_obs_scale=" << pst.mean_obs_scale << " n_obs=" << pst.n_obs << std::endl;
            }
        }
        if (cfg.downsample > 1) {
            wsm_ridge::downsample_band_inplace(ing, cfg.downsample);
            nz = ing.nz; ny = ing.ny; nx = ing.nx;
            cfg.ox = ing.ox; cfg.oy = ing.oy; cfg.oz = ing.oz; cfg.sp = ing.sp;
            if (!quiet_logs) {
                std::cout << "downsample factor=" << cfg.downsample
                          << " dims=" << nz << "x" << ny << "x" << nx
                          << " origin=[" << cfg.ox << "," << cfg.oy << "," << cfg.oz << "]"
                          << " sp=" << cfg.sp << std::endl;
            }
        }
        const size_t ds_nodes = nz * ny * nx;
        if (cfg.alpha_fib > 0.0 && cfg.pairs_path != "none") {
            const double z_eps = 1e-4 * cfg.sp;
            raw_pairs = wsm_ridge::load_pairs_bin_zrange(
                cfg.pairs_path, cfg.min_w, cfg.max_lag, cfg.src_sp, cfg.src_oz,
                cfg.oz - z_eps, cfg.oz + double(nz - 1) * cfg.sp + z_eps, true);
            l0_stencils.reserve(raw_pairs.size());
            for (const auto& rec : raw_pairs) {
                PairStencil64 ps{};
                if (wsm_ridge::build_trilin_pair(rec, cfg.src_sp, cfg.ox, cfg.oy, cfg.oz,
                                                 cfg.sp, cfg.sp, cfg.sp, nz, ny, nx, cfg.alpha_fib, ps,
                                                 cfg.src_ox, cfg.src_oy, cfg.src_oz)) {
                    l0_stencils.push_back(ps);
                }
            }
            if (quiet_logs) {
                std::cout << "[band] active_pairs=" << l0_stencils.size()
                          << " of " << raw_pairs.size() << " alpha_fib=" << cfg.alpha_fib << std::endl;
            }
        }
        check_device_vram_or_throw(cfg, nz, ny, nx, cfg.inpaint_passes, l0_stencils.size());
        d_Tx.alloc(ds_nodes); d_Ty.alloc(ds_nodes); d_Tz.alloc(ds_nodes); d_W.alloc(ds_nodes); d_O.alloc(ds_nodes);
        CUDA_CHECK(cudaMemcpyAsync(d_Tx.ptr, ing.Tx.data(), ds_nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_Ty.ptr, ing.Ty.data(), ds_nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_Tz.ptr, ing.Tz.data(), ds_nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_W.ptr, ing.W.data(), ds_nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_O.ptr, ing.O.data(), ds_nodes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        (void)nodes;
    } else {
        const MappedNpy T_arr(cfg.dir + "/target.npy");
        const MappedNpy W_arr(cfg.dir + "/weights.npy");
        const MappedNpy O_arr(cfg.dir + "/observed.npy");
        check(T_arr.shape().size() == 4 && T_arr.shape()[3] == 3 &&
                  W_arr.shape().size() == 3 && O_arr.shape().size() == 3,
              "bad shapes");
        nz = W_arr.shape()[0]; ny = W_arr.shape()[1]; nx = W_arr.shape()[2];
        check(T_arr.shape()[0] == nz && T_arr.shape()[1] == ny && T_arr.shape()[2] == nx &&
                  O_arr.shape()[0] == nz && O_arr.shape()[1] == ny && O_arr.shape()[2] == nx,
              "shape mismatch between target/weights/observed");
        const size_t nodes = nz * ny * nx;
        if (cfg.alpha_fib > 0.0 && cfg.pairs_path != "none") {
            const double z_eps = 1e-4 * cfg.sp;
            raw_pairs = wsm_ridge::load_pairs_bin_zrange(
                cfg.pairs_path, cfg.min_w, cfg.max_lag, cfg.src_sp, cfg.src_oz,
                cfg.oz - z_eps, cfg.oz + double(nz - 1) * cfg.sp + z_eps, true);
            l0_stencils.reserve(raw_pairs.size());
            for (const auto& rec : raw_pairs) {
                PairStencil64 ps{};
                if (wsm_ridge::build_trilin_pair(rec, cfg.src_sp, cfg.ox, cfg.oy, cfg.oz,
                                                 cfg.sp, cfg.sp, cfg.sp, nz, ny, nx, cfg.alpha_fib, ps,
                                                 cfg.src_ox, cfg.src_oy, cfg.src_oz)) {
                    l0_stencils.push_back(ps);
                }
            }
        }
        check_device_vram_or_throw(cfg, nz, ny, nx, cfg.inpaint_passes, l0_stencils.size());
        if (cfg.prob_peaks) {
            check(!cfg.prob_npy_path.empty(), "--prob-peaks without --from-winding requires --prob-npy");
            const MappedNpy P_arr(cfg.prob_npy_path);
            check(P_arr.shape().size() == 3 && P_arr.shape()[0] == nz &&
                  P_arr.shape()[1] == ny && P_arr.shape()[2] == nx, "--prob-npy shape mismatch");
            std::vector<float> h_Tx(nodes), h_Ty(nodes), h_Tz(nodes), h_P(nodes);
            std::vector<uint8_t> h_O(nodes);
            const bool t_f8 = (T_arr.descr() == "<f8");
            const bool p_f8 = (P_arr.descr() == "<f8");
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < nodes; ++i) {
                if (t_f8) {
                    const double* td = T_arr.data<double>() + 3 * i;
                    h_Tx[i] = static_cast<float>(td[0]);
                    h_Ty[i] = static_cast<float>(td[1]);
                    h_Tz[i] = static_cast<float>(td[2]);
                } else {
                    const float* tf = T_arr.data<float>() + 3 * i;
                    h_Tx[i] = tf[0]; h_Ty[i] = tf[1]; h_Tz[i] = tf[2];
                }
                h_P[i] = p_f8 ? static_cast<float>(P_arr.data<double>()[i]) : P_arr.data<float>()[i];
                h_O[i] = O_arr.data<uint8_t>()[i];
            }
            wsm_ridge::ProbPeaksStats pst{};
            wsm_ridge::apply_prob_peaks_inplace(nz, ny, nx, cfg.sp, h_P, h_O, h_Tx, h_Ty, h_Tz, &pst);
            if (!quiet_logs) {
                std::cout << "prob_peaks probes_valid=" << pst.probes_valid << "/" << pst.probes_total
                          << " raw_p10=" << pst.p10 << " p50=" << pst.p50 << " p90=" << pst.p90
                          << " mean_obs_scale=" << pst.mean_obs_scale << " n_obs=" << pst.n_obs << std::endl;
            }
            d_Tx.alloc(nodes); d_Ty.alloc(nodes); d_Tz.alloc(nodes);
            CUDA_CHECK(cudaMemcpyAsync(d_Tx.ptr, h_Tx.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_Ty.ptr, h_Ty.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_Tz.ptr, h_Tz.data(), nodes * sizeof(float), cudaMemcpyHostToDevice, stream));
        } else {
            upload_target_soa_from_npy(T_arr, nodes, d_Tx, d_Ty, d_Tz, stream);
        }
        upload_f32_from_npy(W_arr, nodes, d_W, stream);
        upload_u8_from_npy(O_arr, nodes, d_O, stream);
    }

    const size_t plane = ny * nx, nodes = nz * plane;
    const dim3 gp = grid_planes(nz, ny, nx);
    const dim3 bl(BX, BY, 1);

    if (!cfg.ct_pitch_path.empty()) {
        const MappedNpy ct_arr(cfg.ct_pitch_path);
        check(ct_arr.shape().size() == 3 && ct_arr.shape()[0] == nz &&
                  ct_arr.shape()[1] == ny && ct_arr.shape()[2] == nx,
              "--ct-pitch shape mismatch");
        DevBuf<uint8_t> d_ct;
        upload_u8_from_npy(ct_arr, nodes, d_ct, stream);
        wsm_ext::ct_pitch_scale_kernel<<<gp, bl, 0, stream>>>(
            nz, ny, nx, plane, cfg.sp, d_ct.ptr, d_O.ptr, d_Tx.ptr, d_Ty.ptr, d_Tz.ptr, 230.0, 0.5, 2.0);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    if (cfg.inpaint_passes > 0) {
        double vf = 0.0;
        run_gpu_inpaint(nz, ny, nx, cfg.inpaint_passes, d_Tx, d_Ty, d_Tz, d_O, stream, vf);
        if (!quiet_logs) {
            std::cout << "inpaint_target passes=" << cfg.inpaint_passes << " valid_frac=" << vf << std::endl;
        }
    }
    d_O.reset();

    const uint8_t pin_flags = cfg.pin_flags();
    DevBuf<float> d_wx, d_wy, d_wz, d_txe, d_tye, d_tze;
    DevBuf<double> d_rhs(nodes), d_sol(nodes);
    if (cfg.huber_wsm > 0.0) {
        d_wx.alloc(nodes); d_wy.alloc(nodes); d_wz.alloc(nodes);
        d_txe.alloc(nodes); d_tye.alloc(nodes); d_tze.alloc(nodes);
        build_edge_targets_and_weights_kernel<<<gp, bl, 0, stream>>>(
            nz, ny, nx, plane, cfg.sp, d_W.ptr, d_Tx.ptr, d_Ty.ptr, d_Tz.ptr,
            d_wx.ptr, d_wy.ptr, d_wz.ptr, d_txe.ptr, d_tye.ptr, d_tze.ptr);
        build_rhs_from_edges_kernel<<<gp, bl, 0, stream>>>(
            nz, ny, nx, plane, d_wx.ptr, d_wy.ptr, d_wz.ptr, d_txe.ptr, d_tye.ptr, d_tze.ptr, d_rhs.ptr, pin_flags);
    } else {
        build_rhs_from_nodal_kernel<<<gp, bl, 0, stream>>>(
            nz, ny, nx, plane, cfg.sp, d_W.ptr, d_Tx.ptr, d_Ty.ptr, d_Tz.ptr, d_rhs.ptr, pin_flags);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    d_Tx.reset();
    d_Ty.reset();
    d_Tz.reset();

    bool warm_start = false;
    std::vector<double> local_sol;
    std::vector<double>& sol = scratch ? scratch->sol : local_sol;
    if (!cfg.init_sol_path.empty()) {
        wsm_ridge::load_init_sol_into(
            cfg.init_sol_path, nz, ny, nx, sol, pin_flags == 0u,
            cfg.init_sol_phys,
            cfg.init_src_oz, cfg.init_src_oy, cfg.init_src_ox, cfg.init_src_sp,
            cfg.oz, cfg.oy, cfg.ox, cfg.sp);
        CUDA_CHECK(cudaMemcpyAsync(d_sol.ptr, sol.data(), nodes * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        warm_start = true;
    } else {
        d_sol.zero(stream);
    }
    if (!cfg.z_lo_pin_path.empty()) {
        const auto pin_lo = wsm_ridge::load_pin_plane_2d(cfg.z_lo_pin_path, ny, nx);
        CUDA_CHECK(cudaMemcpyAsync(d_sol.ptr, pin_lo.data(), plane * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    if (!cfg.z_hi_pin_path.empty()) {
        const auto pin_hi = wsm_ridge::load_pin_plane_2d(cfg.z_hi_pin_path, ny, nx);
        CUDA_CHECK(cudaMemcpyAsync(d_sol.ptr + (nz - 1) * plane, pin_hi.data(), plane * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    if (!quiet_logs) {
        std::cout << "loaded nodes=" << nodes << " raw_pairs=" << raw_pairs.size()
                  << " active_pairs=" << l0_stencils.size() << " alpha_fib=" << cfg.alpha_fib
                  << " huber_wsm=" << cfg.huber_wsm << " irls=" << cfg.irls_steps
                  << " prec=" << cfg.precision << " smoother=" << cfg.smoother
                  << " coarsen=" << cfg.coarsen << " fmg=" << (cfg.fmg ? 1 : 0)
                  << " pin_flags=" << int(pin_flags)
                  << " graph=" << (cfg.cuda_graph ? 1 : 0) << std::endl;
    }

    const auto st = run_gpu_solve(cfg, nz, ny, nx, d_W, d_wx, d_wy, d_wz, d_txe, d_tye, d_tze,
                                  d_rhs, d_sol, raw_pairs, l0_stencils, stream, quiet_logs, warm_start, pin_flags);

    if (sol.size() != nodes) sol.resize(nodes);
    CUDA_CHECK(cudaMemcpyAsync(sol.data(), d_sol.ptr, nodes * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double wmin = 0.0, wmax = 0.0;
    if (!quiet_logs && nodes > 0) {
        wmin = sol[0]; wmax = sol[0];
        #pragma omp parallel for reduction(min:wmin) reduction(max:wmax) schedule(static)
        for (size_t i = 0; i < nodes; ++i) {
            const double v = sol[i];
            if (v < wmin) wmin = v;
            if (v > wmax) wmax = v;
        }
    }
    if (cfg.out_dtype == "fp32") {
        wsm_ridge::save_npy_f32(cfg.out_path, {nz, ny, nx}, sol.data());
    } else {
        wsm_ridge::save_npy_f64(cfg.out_path, {nz, ny, nx}, sol.data());
    }
    const double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (scratch) {
        scratch->last_solve_s = st.total_s;
        scratch->last_wall_s = total_wall;
        scratch->last_iters = st.total_iters;
        scratch->last_rel = st.true_rel;
    }
    if (!quiet_logs) {
        std::cout << "DONE span=" << (wmax - wmin) << " [" << wmin << "," << wmax << "]"
                  << " vram_gb=" << (double(st.peak_vram_est_bytes) / 1e9)
                  << " b_per_node=" << (double(st.peak_vram_est_bytes) / double(nodes))
                  << " solve_s=" << st.total_s << " wall_s=" << total_wall << std::endl;
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}

static std::vector<double> extract_plane_from_npy_resampled(
    const std::string& npy_path, double src_oz, double src_oy, double src_ox, double src_sp,
    double target_z, double dst_oy, double dst_ox, double dst_sp,
    size_t dst_ny, size_t dst_nx) {
    MappedNpy arr(npy_path);
    check(arr.shape().size() == 3, "expected 3D npy for plane extraction: " + npy_path);
    const size_t sz = arr.shape()[0], sy = arr.shape()[1], sx = arr.shape()[2];
    const size_t spl = sy * sx;
    const double gz = std::clamp((target_z - src_oz) / src_sp, 0.0, double(sz - 1));
    const size_t z0 = (sz > 1) ? std::min(sz - 2, static_cast<size_t>(gz)) : 0;
    const size_t z1 = std::min(sz - 1, z0 + 1);
    const double tz = (z0 == z1) ? 0.0 : (gz - double(z0));
    std::vector<double> out(dst_ny * dst_nx, 0.0);
    #pragma omp parallel for schedule(static)
    for (size_t y = 0; y < dst_ny; ++y) {
        const double py = dst_oy + double(y) * dst_sp;
        const double gy = std::clamp((py - src_oy) / src_sp, 0.0, double(sy - 1));
        const size_t y0 = (sy > 1) ? std::min(sy - 2, static_cast<size_t>(gy)) : 0;
        const size_t y1 = std::min(sy - 1, y0 + 1);
        const double ty = (y0 == y1) ? 0.0 : (gy - double(y0));
        for (size_t x = 0; x < dst_nx; ++x) {
            const double px = dst_ox + double(x) * dst_sp;
            const double gx = std::clamp((px - src_ox) / src_sp, 0.0, double(sx - 1));
            const size_t x0 = (sx > 1) ? std::min(sx - 2, static_cast<size_t>(gx)) : 0;
            const size_t x1 = std::min(sx - 1, x0 + 1);
            const double tx = (x0 == x1) ? 0.0 : (gx - double(x0));
            auto g = [&](size_t cz, size_t cy, size_t cx) {
                return arr.as_double(cz * spl + cy * sx + cx);
            };
            const double v00 = g(z0, y0, x0) * (1.0 - tx) + g(z0, y0, x1) * tx;
            const double v01 = g(z0, y1, x0) * (1.0 - tx) + g(z0, y1, x1) * tx;
            const double v10 = g(z1, y0, x0) * (1.0 - tx) + g(z1, y0, x1) * tx;
            const double v11 = g(z1, y1, x0) * (1.0 - tx) + g(z1, y1, x1) * tx;
            const double v0 = v00 * (1.0 - ty) + v01 * ty;
            const double v1 = v10 * (1.0 - ty) + v11 * ty;
            out[y * dst_nx + x] = v0 * (1.0 - tz) + v1 * tz;
        }
    }
    return out;
}

static StitchStats stitch_schwarz_bands_npy(
    const wsm_ridge::BandPlan& plan, const std::vector<std::string>& band_npy,
    size_t z_begin, size_t total_nz, size_t ny, size_t nx,
    const std::string& out_dtype, const std::string& out_path,
    bool cleanup_stream) {
    const size_t nb = plan.bands.size();
    check(nb >= 1 && band_npy.size() == nb, "stitch_schwarz_bands_npy band count mismatch");
    const bool is_f32 = (out_dtype == "fp32");
    check(is_f32 || out_dtype == "fp64", "stitch_schwarz_bands_npy invalid dtype: " + out_dtype);
    check(ny == 0 || nx <= std::numeric_limits<size_t>::max() / ny,
          "stitch_schwarz_bands_npy plane overflow");
    const size_t pl = ny * nx;
    const size_t elem_sz = is_f32 ? sizeof(float) : sizeof(double);
    check(pl <= std::numeric_limits<size_t>::max() / elem_sz,
          "stitch_schwarz_bands_npy plane byte overflow");
    for (size_t i = 0; i < nb; ++i) {
        check(plan.bands[i].z1 > plan.bands[i].z0, "stitch_schwarz_bands_npy empty band");
        check(std::filesystem::absolute(out_path) != std::filesystem::absolute(band_npy[i]),
              "--stitch-out must not overwrite a band file: " + band_npy[i]);
        if (i + 1 < nb) {
            check(plan.bands[i].z0 <= plan.bands[i + 1].z0 &&
                      plan.bands[i].z1 <= plan.bands[i + 1].z1,
                  "stitch_schwarz_bands_npy bands must be ordered monotonically");
        }
    }
    const std::string tmp_path = out_path + ".tmp";
    struct TmpGuard {
        std::string p;
        bool active = true;
        ~TmpGuard() {
            if (active) {
                std::error_code ec;
                std::filesystem::remove(p, ec);
            }
        }
    } tmp_guard{tmp_path, true};
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    check(bool(out), "open --stitch-out tmp failed: " + tmp_path);
    wsm_ridge::write_npy_header_stream(out, is_f32 ? "<f4" : "<f8", {total_nz, ny, nx});

    std::vector<float> buf_f32(is_f32 ? pl : 0);
    std::vector<double> buf_f64(is_f32 ? 0 : pl);
    size_t open_a = nb, open_b = nb;
    std::unique_ptr<MappedNpy> map_a, map_b;
    auto ensure_map = [&](size_t idx, size_t& slot_idx, std::unique_ptr<MappedNpy>& slot) -> const MappedNpy& {
        if (slot_idx != idx) {
            slot = std::make_unique<MappedNpy>(band_npy[idx], true);
            const auto& shp = slot->shape();
            const size_t expected_z = plan.bands[idx].z1 - plan.bands[idx].z0;
            check(shp.size() == 3 && shp[0] == expected_z && shp[1] == ny && shp[2] == nx,
                  "stitch_schwarz_bands_npy band shape mismatch: " + band_npy[idx]);
            slot_idx = idx;
        }
        return *slot;
    };

    size_t b = 0;
    constexpr double kPi = 3.14159265358979323846;
    double g_min = std::numeric_limits<double>::infinity();
    double g_max = -std::numeric_limits<double>::infinity();
    for (size_t rz = 0; rz < total_nz; ++rz) {
        const size_t gz = z_begin + rz;
        while (b + 1 < nb && gz >= plan.bands[b].z1) {
            if (cleanup_stream) {
                if (open_a == b) { map_a.reset(); open_a = nb; }
                if (open_b == b) { map_b.reset(); open_b = nb; }
                std::error_code ec;
                std::filesystem::remove(band_npy[b], ec);
            }
            ++b;
        }
        check(gz >= plan.bands[b].z0 && gz < plan.bands[b].z1,
              "stitch_schwarz_bands_npy missing coverage at z=" + std::to_string(gz));
        const MappedNpy& ma = ensure_map(b, open_a, map_a);
        const size_t la = gz - plan.bands[b].z0;
        const bool in_ov = (b + 1 < nb) && (gz >= plan.bands[b + 1].z0);
        double p_min = std::numeric_limits<double>::infinity();
        double p_max = -std::numeric_limits<double>::infinity();
        if (!in_ov) {
            const size_t base_a = la * pl;
            if (is_f32) {
                #pragma omp parallel for reduction(min:p_min) reduction(max:p_max) schedule(static) if (pl >= 65536)
                for (size_t i = 0; i < pl; ++i) {
                    const float vf = static_cast<float>(ma.as_double(base_a + i));
                    buf_f32[i] = vf;
                    const double vd = double(vf);
                    if (std::isfinite(vd)) {
                        if (vd < p_min) p_min = vd;
                        if (vd > p_max) p_max = vd;
                    }
                }
                out.write(reinterpret_cast<const char*>(buf_f32.data()), static_cast<std::streamsize>(pl * sizeof(float)));
            } else {
                #pragma omp parallel for reduction(min:p_min) reduction(max:p_max) schedule(static) if (pl >= 65536)
                for (size_t i = 0; i < pl; ++i) {
                    const double vd = ma.as_double(base_a + i);
                    buf_f64[i] = vd;
                    if (std::isfinite(vd)) {
                        if (vd < p_min) p_min = vd;
                        if (vd > p_max) p_max = vd;
                    }
                }
                out.write(reinterpret_cast<const char*>(buf_f64.data()), static_cast<std::streamsize>(pl * sizeof(double)));
            }
        } else {
            const MappedNpy& mb = ensure_map(b + 1, open_b, map_b);
            const size_t ov0 = plan.bands[b + 1].z0;
            const size_t ov1 = plan.bands[b].z1;
            check(ov1 > ov0 && ov1 <= plan.bands[b + 1].z1, "invalid band overlap in stitch_schwarz_bands_npy");
            const double t = (double(gz - ov0) + 0.5) / double(ov1 - ov0);
            const double alpha = 0.5 * (1.0 - std::cos(kPi * t));
            const double one_m = 1.0 - alpha;
            const size_t base_a = la * pl;
            const size_t base_b = (gz - ov0) * pl;
            if (is_f32) {
                #pragma omp parallel for reduction(min:p_min) reduction(max:p_max) schedule(static) if (pl >= 65536)
                for (size_t i = 0; i < pl; ++i) {
                    const float vf = static_cast<float>(one_m * ma.as_double(base_a + i) + alpha * mb.as_double(base_b + i));
                    buf_f32[i] = vf;
                    const double vd = double(vf);
                    if (std::isfinite(vd)) {
                        if (vd < p_min) p_min = vd;
                        if (vd > p_max) p_max = vd;
                    }
                }
                out.write(reinterpret_cast<const char*>(buf_f32.data()), static_cast<std::streamsize>(pl * sizeof(float)));
            } else {
                #pragma omp parallel for reduction(min:p_min) reduction(max:p_max) schedule(static) if (pl >= 65536)
                for (size_t i = 0; i < pl; ++i) {
                    const double vd = one_m * ma.as_double(base_a + i) + alpha * mb.as_double(base_b + i);
                    buf_f64[i] = vd;
                    if (std::isfinite(vd)) {
                        if (vd < p_min) p_min = vd;
                        if (vd > p_max) p_max = vd;
                    }
                }
                out.write(reinterpret_cast<const char*>(buf_f64.data()), static_cast<std::streamsize>(pl * sizeof(double)));
            }
        }
        if (p_min < g_min) g_min = p_min;
        if (p_max > g_max) g_max = p_max;
        check(bool(out), "write --stitch-out plane failed: " + tmp_path);
    }
    out.flush();
    check(bool(out), "write --stitch-out failed: " + tmp_path);
    out.close();
    std::filesystem::rename(tmp_path, out_path);
    tmp_guard.active = false;
    if (cleanup_stream) {
        map_a.reset();
        map_b.reset();
        open_a = open_b = nb;
        for (size_t rem_b = b; rem_b < nb; ++rem_b) {
            std::error_code ec;
            std::filesystem::remove(band_npy[rem_b], ec);
        }
    }
    StitchStats st{};
    if (std::isfinite(g_min) && std::isfinite(g_max)) {
        st.min_val = g_min;
        st.max_val = g_max;
        st.valid = true;
    }
    return st;
}

static int run_schwarz_bands_multigpu(const SolverConfig& cfg) {
    const auto t_run0 = std::chrono::steady_clock::now();
    size_t full_nz = 0, full_ny = 0, full_nx = 0;
    double min_ox = 0.0, min_oy = 0.0, min_oz = 0.0, voxel_um = 0.0;
    const bool use_compact = !cfg.from_compact_dir.empty();
    if (use_compact) {
        wsm_ridge::query_compact_manifest_dims(cfg.from_compact_dir, full_nz, full_ny, full_nx,
                                               min_ox, min_oy, min_oz, voxel_um);
    } else {
        wsm_ridge::query_winding_manifest_dims(cfg.from_winding_manifest, full_nz, full_ny, full_nx,
                                               min_ox, min_oy, min_oz, voxel_um);
    }
    check(cfg.from_z1 >= cfg.from_z0 + 2 && cfg.from_z1 <= full_nz,
          "--schwarz-bands range exceeds manifest full_nz=" + std::to_string(full_nz));
    const size_t total_nz = cfg.from_z1 - cfg.from_z0;
    const auto gpus = query_gpus(cfg);
    check(!gpus.empty(), "no GPU IDs available for --schwarz-bands");
    const size_t vram_budget = static_cast<size_t>(double(gpus[0].free_bytes) * cfg.vram_util) >
                                       cfg.vram_reserve_mb * (1ULL << 20)
                                   ? static_cast<size_t>(double(gpus[0].free_bytes) * cfg.vram_util) -
                                         cfg.vram_reserve_mb * (1ULL << 20)
                                   : static_cast<size_t>(double(gpus[0].free_bytes) * cfg.vram_util);

    size_t ds = cfg.coarse_ds;
    if (ds == 0) {
        ds = 8;
        for (size_t cand : {size_t(1), size_t(2), size_t(4), size_t(8)}) {
            const size_t cnz = (total_nz + cand - 1) / cand;
            const size_t cny = (full_ny + cand - 1) / cand;
            const size_t cnx = (full_nx + cand - 1) / cand;
            if (cnz < 2 || cny < 2 || cnx < 2) continue;
            const auto est = wsm_ridge::estimate_vram_bytes(
                cnz, cny, cnx, cfg.precision, cfg.smoother, cfg.coarse_max,
                cfg.huber_wsm, cfg.huber_pairs, cfg.inpaint_passes, 0, cfg.coarsen);
            if (est.peak_bytes <= vram_budget) { ds = cand; break; }
        }
    }
    std::filesystem::create_directories(cfg.run_out_root);
    const std::string coarse_npy = cfg.run_out_root + "/coarse_ds" + std::to_string(ds) + ".npy";
    const std::string coarse_rc = cfg.run_out_root + "/coarse_RECEIPT.json";
    const double c_shift = 0.5 * double(ds - 1) * voxel_um;
    const double c_oz = min_oz + double(cfg.from_z0) * voxel_um + c_shift;
    const double c_oy = min_oy + c_shift;
    const double c_ox = min_ox + c_shift;
    const double c_sp = voxel_um * double(ds);
    const std::string coarse_src = use_compact ? cfg.from_compact_dir : cfg.from_winding_manifest;
    const bool eff_prob_peaks = use_compact
        ? wsm_ridge::load_compact_manifest(cfg.from_compact_dir).prob_peaks
        : cfg.prob_peaks;
    const std::string coarse_sig =
        "\"source\":\"" + wsm_ridge::json_escape_str(coarse_src) +
        "\",\"compact\":" + (use_compact ? "true" : "false") +
        ",\"z0\":" + std::to_string(cfg.from_z0) +
        ",\"z1\":" + std::to_string(cfg.from_z1) +
        ",\"coarse_ds\":" + std::to_string(ds) +
        ",\"prob_peaks\":" + (eff_prob_peaks ? "true" : "false");
    bool reuse_coarse = false;
    if (!cfg.force && std::filesystem::is_regular_file(coarse_npy) && std::filesystem::is_regular_file(coarse_rc)) {
        std::ifstream rcf(coarse_rc);
        std::string txt((std::istreambuf_iterator<char>(rcf)), std::istreambuf_iterator<char>());
        if (txt.find(coarse_sig) != std::string::npos) reuse_coarse = true;
    }

    if (!reuse_coarse) {
        std::cout << "[schwarz] solving global coarse ds=" << ds << " z=[" << cfg.from_z0 << "," << cfg.from_z1 << ")" << std::endl;
        auto c_ing = use_compact
            ? wsm_ridge::ingest_compact_manifest_downsampled(cfg.from_compact_dir, cfg.from_z0, cfg.from_z1, ds)
            : wsm_ridge::ingest_winding_manifest_downsampled(
                  cfg.from_winding_manifest, cfg.from_z0, cfg.from_z1, ds,
                  cfg.confidence_weights, cfg.unobserved_weight, 0.2, cfg.prob_peaks);
        SolverConfig ccfg = cfg;
        ccfg.schwarz_bands = false;
        ccfg.device = gpus[0].id;
        ccfg.out_path = coarse_npy;
        ccfg.fmg = true;
        ccfg.ox = c_ing.ox; ccfg.oy = c_ing.oy; ccfg.oz = c_ing.oz; ccfg.sp = c_ing.sp;
        ccfg.downsample = 1;
        ccfg.z_lo_pin_path.clear(); ccfg.z_hi_pin_path.clear();
        ccfg.from_winding_manifest.clear();
        CUDA_CHECK(cudaSetDevice(ccfg.device));
        cudaStream_t st = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        const size_t cn = c_ing.nz * c_ing.ny * c_ing.nx;
        const size_t cpl = c_ing.ny * c_ing.nx;
        DevBuf<float> dTx(cn), dTy(cn), dTz(cn), dW(cn);
        DevBuf<uint8_t> dO(cn);
        CUDA_CHECK(cudaMemcpyAsync(dTx.ptr, c_ing.Tx.data(), cn * sizeof(float), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(dTy.ptr, c_ing.Ty.data(), cn * sizeof(float), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(dTz.ptr, c_ing.Tz.data(), cn * sizeof(float), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(dW.ptr, c_ing.W.data(), cn * sizeof(float), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(dO.ptr, c_ing.O.data(), cn, cudaMemcpyHostToDevice, st));
        if (ccfg.inpaint_passes > 0) {
            double vf = 0.0;
            run_gpu_inpaint(c_ing.nz, c_ing.ny, c_ing.nx, ccfg.inpaint_passes, dTx, dTy, dTz, dO, st, vf);
        }
        dO.reset();
        DevBuf<float> dwx, dwy, dwz, dtxe, dtye, dtze;
        DevBuf<double> drhs(cn), dsol(cn);
        if (ccfg.huber_wsm > 0.0) {
            dwx.alloc(cn); dwy.alloc(cn); dwz.alloc(cn);
            dtxe.alloc(cn); dtye.alloc(cn); dtze.alloc(cn);
            build_edge_targets_and_weights_kernel<<<grid_planes(c_ing.nz, c_ing.ny, c_ing.nx), dim3(BX, BY, 1), 0, st>>>(
                c_ing.nz, c_ing.ny, c_ing.nx, cpl, ccfg.sp, dW.ptr, dTx.ptr, dTy.ptr, dTz.ptr,
                dwx.ptr, dwy.ptr, dwz.ptr, dtxe.ptr, dtye.ptr, dtze.ptr);
            build_rhs_from_edges_kernel<<<grid_planes(c_ing.nz, c_ing.ny, c_ing.nx), dim3(BX, BY, 1), 0, st>>>(
                c_ing.nz, c_ing.ny, c_ing.nx, cpl, dwx.ptr, dwy.ptr, dwz.ptr, dtxe.ptr, dtye.ptr, dtze.ptr, drhs.ptr, 0u);
        } else {
            build_rhs_from_nodal_kernel<<<grid_planes(c_ing.nz, c_ing.ny, c_ing.nx), dim3(BX, BY, 1), 0, st>>>(
                c_ing.nz, c_ing.ny, c_ing.nx, cpl, ccfg.sp, dW.ptr, dTx.ptr, dTy.ptr, dTz.ptr, drhs.ptr, 0u);
        }
        dsol.zero(st);
        dTx.reset(); dTy.reset(); dTz.reset();
        run_gpu_solve(ccfg, c_ing.nz, c_ing.ny, c_ing.nx, dW, dwx, dwy, dwz, dtxe, dtye, dtze,
                      drhs, dsol, {}, {}, st, false, false, 0u);
        std::vector<double> csol(cn);
        CUDA_CHECK(cudaMemcpyAsync(csol.data(), dsol.ptr, cn * sizeof(double), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        wsm_ridge::save_npy_f64(coarse_npy, {c_ing.nz, c_ing.ny, c_ing.nx}, csol.data());
        CUDA_CHECK(cudaStreamDestroy(st));
        std::ofstream rf(coarse_rc, std::ios::trunc);
        rf << "{\"status\":\"ok\"," << coarse_sig << ",\"shape\":["
           << c_ing.nz << "," << c_ing.ny << "," << c_ing.nx << "]}\n";
    }

    const bool use_pairs = (cfg.alpha_fib > 0.0 && !cfg.pairs_file.empty() && cfg.pairs_file != "none");
    size_t est_pairs_band = cfg.est_pairs;
    size_t eff_max_band_z = cfg.max_band_z;
    if (use_pairs) {
        check(std::filesystem::is_regular_file(cfg.pairs_file),
              "--schwarz-bands missing --pairs-file: " + cfg.pairs_file);
        if (est_pairs_band == 0) {
            std::vector<size_t> plane_counts;
            size_t total_in_range = 0;
            wsm_ridge::scan_pairs_bin_z_hist(
                cfg.pairs_file, cfg.min_w, cfg.max_lag, cfg.src_sp, cfg.src_oz,
                min_oz + double(cfg.from_z0) * voxel_um, voxel_um, total_nz,
                plane_counts, total_in_range);
            std::vector<size_t> pair_pref(total_nz + 1, 0);
            for (size_t z = 0; z < total_nz; ++z) pair_pref[z + 1] = pair_pref[z] + plane_counts[z];
            auto max_pairs_for_bz = [&](size_t bz) -> size_t {
                const size_t w = std::min(total_nz, std::max<size_t>(2, bz));
                size_t mx = 0;
                for (size_t z0 = 0; z0 + w <= total_nz; ++z0) {
                    mx = std::max(mx, pair_pref[z0 + w] - pair_pref[z0]);
                }
                return mx;
            };
            if (cfg.band_z > 0) {
                est_pairs_band = max_pairs_for_bz(cfg.band_z);
            } else if (cfg.num_bands > 0) {
                const size_t ov = std::max<size_t>(cfg.overlap_z, 8);
                const size_t K = cfg.num_bands;
                const size_t total_span = wsm_ridge::checked_add_sz(
                    total_nz, wsm_ridge::checked_mul_sz(K - 1, ov, "overlap_span"), "total_span");
                const size_t chosen_nz = (K == 1) ? total_nz : wsm_ridge::ceil_div_sz(total_span, K);
                est_pairs_band = max_pairs_for_bz(chosen_nz);
            } else {
                // Exact monotonic binary search coupling band height bz with worst-case pair count max_pairs_for_bz(bz).
                size_t v_min = gpus[0].free_bytes;
                for (const auto& g : gpus) v_min = std::min(v_min, g.free_bytes);
                const size_t eff_reserve = std::min<size_t>(cfg.vram_reserve_mb * (size_t(1) << 20), v_min / 6);
                const size_t scaled = static_cast<size_t>(std::floor(cfg.vram_util * double(v_min)));
                check(scaled > eff_reserve, "VRAM budget is non-positive after reserve");
                const size_t v_budget = scaled - eff_reserve;
                const size_t mp2 = max_pairs_for_bz(2);
                const auto e2 = wsm_ridge::estimate_vram_bytes(
                    2, full_ny, full_nx, cfg.precision, cfg.smoother, cfg.coarse_max,
                    cfg.huber_wsm, cfg.huber_pairs, cfg.inpaint_passes, mp2, cfg.coarsen);
                check(e2.peak_bytes <= v_budget,
                      "insufficient VRAM budget even for nz=2 with pairs (est_gb=" +
                          std::to_string(double(e2.peak_bytes) / 1e9) + ", budget_gb=" +
                          std::to_string(double(v_budget) / 1e9) + ")");
                const size_t hi_cap = (cfg.max_band_z > 0) ? std::min(total_nz, cfg.max_band_z) : total_nz;
                size_t lo = 2, hi = std::max<size_t>(2, hi_cap), best_bz = 2;
                while (lo <= hi) {
                    const size_t mid = lo + (hi - lo) / 2;
                    const size_t mp = max_pairs_for_bz(mid);
                    const auto em = wsm_ridge::estimate_vram_bytes(
                        mid, full_ny, full_nx, cfg.precision, cfg.smoother, cfg.coarse_max,
                        cfg.huber_wsm, cfg.huber_pairs, cfg.inpaint_passes, mp, cfg.coarsen);
                    if (em.peak_bytes <= v_budget) {
                        best_bz = mid;
                        lo = mid + 1;
                    } else {
                        if (mid == 2) break;
                        hi = mid - 1;
                    }
                }
                est_pairs_band = max_pairs_for_bz(best_bz);
                eff_max_band_z = (eff_max_band_z > 0) ? std::min(eff_max_band_z, best_bz) : best_bz;
            }
            std::cout << "[schwarz] scanned pairs.bin: in_range=" << total_in_range
                      << " est_per_band=" << est_pairs_band
                      << " eff_max_band_z=" << eff_max_band_z << std::endl;
        }
    }

    wsm_ridge::BandPlanRequest req;
    req.total_nz = total_nz; req.ny = full_ny; req.nx = full_nx;
    req.z_begin = cfg.from_z0;
    req.overlap_z = std::max<size_t>(cfg.overlap_z, 8);
    req.align_z = cfg.align_z; req.min_band_z = cfg.min_band_z; req.max_band_z = eff_max_band_z;
    req.band_z_override = cfg.band_z; req.num_bands_override = cfg.num_bands;
    req.vram_util = cfg.vram_util; req.reserve_mb = cfg.vram_reserve_mb;
    req.est_pairs_per_band = est_pairs_band;
    req.precision = cfg.precision; req.smoother = cfg.smoother; req.coarsen = cfg.coarsen;
    req.coarse_max = cfg.coarse_max; req.huber_wsm = cfg.huber_wsm; req.huber_pairs = cfg.huber_pairs;
    req.inpaint_passes = cfg.inpaint_passes; req.gpus = gpus;
    const auto plan = wsm_ridge::compute_band_plan(req);
    const size_t nb = plan.bands.size();
    std::vector<std::string> band_npy(nb);
    const std::string pins_dir = cfg.run_out_root + "/pins";
    std::filesystem::create_directories(pins_dir);
    for (size_t b = 0; b < nb; ++b) {
        const std::string bdir = cfg.run_out_root + "/" + wsm_ridge::format_band_id(b);
        std::filesystem::create_directories(bdir);
        band_npy[b] = bdir + "/winding.npy";
    }

    const std::string band_pairs_dir = pins_dir + "/band_pairs";
    struct BandPairsCleanup {
        std::string dir;
        bool active = false;
        ~BandPairsCleanup() {
            if (active) {
                std::error_code ec;
                std::filesystem::remove_all(dir, ec);
            }
        }
    } band_pairs_guard{band_pairs_dir, false};
    std::vector<std::string> band_pair_files(nb, "none");
    if (use_pairs) {
        std::vector<std::pair<size_t, size_t>> z_ranges;
        z_ranges.reserve(nb);
        for (const auto& bs : plan.bands) z_ranges.emplace_back(bs.z0, bs.z1);
        std::vector<size_t> bcounts;
        std::error_code rm_ec;
        std::filesystem::remove_all(band_pairs_dir, rm_ec);
        band_pairs_guard.active = true;
        band_pair_files = wsm_ridge::partition_pairs_bin_for_bands(
            cfg.pairs_file, cfg.min_w, cfg.max_lag, cfg.src_sp, cfg.src_oz,
            min_oz, voxel_um, z_ranges, band_pairs_dir, bcounts);
        size_t max_bc = 0, sum_bc = 0;
        for (size_t c : bcounts) { max_bc = std::max(max_bc, c); sum_bc += c; }
        std::cout << "[schwarz] partitioned pairs across " << nb << " bands: sum=" << sum_bc
                  << " max_band=" << max_bc << " (planned_est=" << plan.est_pairs_per_band << ")" << std::endl;
    }

    std::vector<BandSolveScratch> worker_scratches(gpus.size());
    auto run_group = [&](const std::vector<size_t>& idxs, int pass_idx, bool warm_self) {
        std::atomic<size_t> next_i{0};
        std::atomic<int> err_flag{0};
        std::string first_err;
        std::mutex mu;
        const size_t nworkers = std::min(gpus.size(), idxs.size());
#ifdef _OPENMP
        const int omp_per_worker = std::max(1, omp_get_max_threads() / std::max<int>(1, static_cast<int>(nworkers)));
#endif
        std::vector<std::thread> ths;
        for (size_t wi = 0; wi < nworkers; ++wi) {
            const int gid = gpus[wi].id;
            ths.emplace_back([&, wi, gid]() {
#ifdef _OPENMP
                if (nworkers > 1) omp_set_num_threads(omp_per_worker);
#endif
                BandSolveScratch& scratch = worker_scratches[wi];
                for (;;) {
                    const size_t k = next_i.fetch_add(1);
                    if (k >= idxs.size() || err_flag.load() != 0) break;
                    const size_t b = idxs[k];
                    const auto& spec = plan.bands[b];
                    try {
                        SolverConfig bcfg = cfg;
                        bcfg.schwarz_bands = false;
                        bcfg.pairs_path = use_pairs ? band_pair_files[b] : "none";
                        bcfg.device = gid;
                        bcfg.from_z0 = spec.z0;
                        bcfg.from_z1 = spec.z1;
                        bcfg.out_path = band_npy[b];
                        bcfg.init_sol_path = warm_self ? band_npy[b] : coarse_npy;
                        bcfg.init_sol_phys = !warm_self;
                        bcfg.init_src_ox = c_ox;
                        bcfg.init_src_oy = c_oy;
                        bcfg.init_src_oz = c_oz;
                        bcfg.init_src_sp = c_sp;
                        bcfg.z_lo_pin_path.clear();
                        bcfg.z_hi_pin_path.clear();
                        if (b > 0) {
                            const double tz = min_oz + double(spec.z0) * voxel_um;
                            const std::string p_lo = pins_dir + "/p" + std::to_string(pass_idx) + "_b" + std::to_string(b) + "_lo.npy";
                            std::vector<double> pl = (pass_idx == 1)
                                ? extract_plane_from_npy_resampled(coarse_npy, c_oz, c_oy, c_ox, c_sp, tz,
                                      min_oy, min_ox, voxel_um, full_ny, full_nx)
                                : extract_plane_from_npy_resampled(band_npy[b - 1],
                                      min_oz + double(plan.bands[b - 1].z0) * voxel_um, min_oy, min_ox, voxel_um,
                                      tz, min_oy, min_ox, voxel_um, full_ny, full_nx);
                            wsm_ridge::save_npy_f64(p_lo, {full_ny, full_nx}, pl.data());
                            bcfg.z_lo_pin_path = p_lo;
                        }
                        if (b + 1 < nb) {
                            const double tz = min_oz + double(spec.z1 - 1) * voxel_um;
                            const std::string p_hi = pins_dir + "/p" + std::to_string(pass_idx) + "_b" + std::to_string(b) + "_hi.npy";
                            std::vector<double> ph = (pass_idx == 1)
                                ? extract_plane_from_npy_resampled(coarse_npy, c_oz, c_oy, c_ox, c_sp, tz,
                                      min_oy, min_ox, voxel_um, full_ny, full_nx)
                                : extract_plane_from_npy_resampled(band_npy[b + 1],
                                      min_oz + double(plan.bands[b + 1].z0) * voxel_um, min_oy, min_ox, voxel_um,
                                      tz, min_oy, min_ox, voxel_um, full_ny, full_nx);
                            wsm_ridge::save_npy_f64(p_hi, {full_ny, full_nx}, ph.data());
                            bcfg.z_hi_pin_path = p_hi;
                        }
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            std::cout << "[schwarz] pass=" << pass_idx << " band=" << b
                                      << " z=[" << spec.z0 << "," << spec.z1 << ") gpu=" << gid << std::endl;
                        }
                        (void)solve_single_band_inproc(bcfg, true, &scratch);
                        if (cfg.cleanup_bands) {
                            std::error_code pec;
                            if (!bcfg.z_lo_pin_path.empty()) std::filesystem::remove(bcfg.z_lo_pin_path, pec);
                            if (!bcfg.z_hi_pin_path.empty()) std::filesystem::remove(bcfg.z_hi_pin_path, pec);
                        }
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            std::cout << "[schwarz] pass=" << pass_idx << " band=" << b
                                      << " done gpu=" << gid
                                      << " iters=" << scratch.last_iters
                                      << " rel=" << scratch.last_rel
                                      << " solve_s=" << scratch.last_solve_s
                                      << " wall_s=" << scratch.last_wall_s << std::endl;
                        }
                    } catch (const std::exception& e) {
                        std::lock_guard<std::mutex> lk(mu);
                        if (err_flag.exchange(1) == 0) first_err = e.what();
                    }
                }
            });
        }
        for (auto& t : ths) t.join();
        check(err_flag.load() == 0, "schwarz pass failed: " + first_err);
    };

    // Pass 1: coarse-pinned bands.
    std::vector<size_t> all_b(nb), even_b, odd_b;
    for (size_t b = 0; b < nb; ++b) {
        all_b[b] = b;
        if (b % 2 == 0) even_b.push_back(b);
        else odd_b.push_back(b);
    }
    run_group(all_b, 1, false);
    for (int sw = 0; sw < cfg.schwarz_sweeps && nb > 1; ++sw) {
        run_group(even_b, 2 + 2 * sw, true);
        if (!odd_b.empty()) run_group(odd_b, 3 + 2 * sw, true);
    }
    worker_scratches.clear();
    worker_scratches.shrink_to_fit();

    // Measure raw delta=0 seam residuals and emit SCHWARZ_SUMMARY.json.
    std::ostringstream js;
    js << std::setprecision(12) << "{\n  \"schema\": \"wsm_schwarz_summary_v1\",\n"
       << "  \"coarse_ds\": " << ds << ",\n  \"schwarz_sweeps\": " << cfg.schwarz_sweeps << ",\n"
       << "  \"num_bands\": " << nb << ",\n  \"seams\": [\n";
    for (size_t b = 0; b + 1 < nb; ++b) {
        const auto& ba = plan.bands[b];
        const auto& bb = plan.bands[b + 1];
        const size_t ov0 = bb.z0;
        const size_t ov1 = ba.z1;
        std::vector<double> abs_res;
        if (ov1 > ov0) {
            const MappedNpy ma(band_npy[b]);
            const MappedNpy mb(band_npy[b + 1]);
            const size_t pl = full_ny * full_nx;
            const size_t n_ov = (ov1 - ov0) * pl;
            const size_t step = std::max<size_t>(1, n_ov / 500000);
            abs_res.reserve(n_ov / step + 1);
            for (size_t k = 0; k < n_ov; k += step) {
                const size_t z = k / pl, rem = k % pl;
                const double va = ma.as_double((ov0 - ba.z0 + z) * pl + rem);
                const double vb = mb.as_double(z * pl + rem);
                abs_res.push_back(std::abs(va - vb));
            }
            std::sort(abs_res.begin(), abs_res.end());
        }
        const double med = abs_res.empty() ? 0.0 : abs_res[abs_res.size() / 2];
        const double p95 = abs_res.empty() ? 0.0 : abs_res[std::min(abs_res.size() - 1, (abs_res.size() * 95) / 100)];
        const double mx = abs_res.empty() ? 0.0 : abs_res.back();
        if (b > 0) js << ",\n";
        js << "    {\"pair\": \"" << b << "-" << (b + 1) << "\", \"z\": [" << ov0 << ", " << ov1
           << "], \"abs_med\": " << med << ", \"abs_p95\": " << p95 << ", \"abs_max\": " << mx << "}";
    }
    StitchStats stitch_stats{};
    if (!cfg.stitch_out_path.empty()) {
        if (cfg.cleanup_bands) {
            std::error_code pec;
            std::filesystem::remove_all(pins_dir, pec);
            if (!pec) band_pairs_guard.active = false;
        }
        stitch_stats = stitch_schwarz_bands_npy(plan, band_npy, cfg.from_z0, total_nz, full_ny, full_nx,
                                                cfg.out_dtype, cfg.stitch_out_path, cfg.cleanup_bands);
        std::cout << "STITCH_OUT=DONE path=" << cfg.stitch_out_path
                  << " dtype=" << cfg.out_dtype;
        if (stitch_stats.valid) {
            std::cout << " min=" << stitch_stats.min_val
                      << " max=" << stitch_stats.max_val
                      << " span=" << (stitch_stats.max_val - stitch_stats.min_val);
        }
        std::cout << std::endl;
    }
    if (!cfg.stitch_mask_path.empty()) {
        wsm_ridge::write_compact_mask_npy(cfg.from_compact_dir, cfg.from_z0, cfg.from_z1,
                                          cfg.stitch_mask_path);
        std::cout << "STITCH_MASK=DONE path=" << cfg.stitch_mask_path << std::endl;
        if (!cfg.stitch_out_path.empty()) {
            compute_observed_range(cfg.stitch_out_path, cfg.stitch_mask_path, stitch_stats);
        }
    }
    const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_run0).count();
    js << "\n  ]";
    if (stitch_stats.valid) {
        js << ",\n  \"stitched_min\": " << stitch_stats.min_val
           << ",\n  \"stitched_max\": " << stitch_stats.max_val
           << ",\n  \"stitched_span\": " << (stitch_stats.max_val - stitch_stats.min_val);
    }
    if (stitch_stats.obs_valid) {
        js << ",\n  \"observed_min\": " << stitch_stats.obs_min
           << ",\n  \"observed_p05\": " << stitch_stats.obs_p05
           << ",\n  \"observed_p50\": " << stitch_stats.obs_p50
           << ",\n  \"observed_p95\": " << stitch_stats.obs_p95
           << ",\n  \"observed_max\": " << stitch_stats.obs_max
           << ",\n  \"observed_span\": " << (stitch_stats.obs_max - stitch_stats.obs_min)
           << ",\n  \"observed_sampled_count\": " << stitch_stats.obs_count;
    }
    js << ",\n  \"wall_s\": " << wall_s << "\n}\n";
    std::ofstream sf(cfg.run_out_root + "/SCHWARZ_SUMMARY.json", std::ios::trunc);
    sf << js.str();
    sf.flush();
    check(bool(sf), "write SCHWARZ_SUMMARY.json failed");
    if (cfg.cleanup_bands) {
        std::error_code ec;
        for (const auto& bp : band_npy) {
            ec.clear();
            std::filesystem::remove(bp, ec);
            if (ec) std::cerr << "warning: cleanup-bands failed to remove " << bp << ": " << ec.message() << "\n";
        }
        ec.clear();
        std::filesystem::remove_all(pins_dir, ec);
        if (ec) std::cerr << "warning: cleanup-bands failed to remove " << pins_dir << ": " << ec.message() << "\n";
    }
    std::cout << "SCHWARZ_BANDS=DONE bands=" << nb << " coarse_ds=" << ds
              << " sweeps=" << cfg.schwarz_sweeps << " wall_s=" << wall_s << std::endl;
    return 0;
}

}  // namespace

int main(int argc, char** argv) try {
    const SolverConfig cfg = wsm_ridge::parse_cli(argc, argv);
    if (cfg.show_help) {
        std::cout << wsm_ridge::cli_usage();
        return 0;
    }
    if (cfg.self_test) return run_self_tests(cfg);
    if (!cfg.pack_compact_dir.empty()) {
        wsm_ridge::CompactGridSpec gspec{
            cfg.compact_grid_set, cfg.compact_grid_nz, cfg.compact_grid_ny, cfg.compact_grid_nx,
            cfg.compact_grid_ox, cfg.compact_grid_oy, cfg.compact_grid_oz};
        const auto res = wsm_ridge::pack_winding_manifest_to_compact(
            cfg.from_winding_manifest, cfg.from_z0, cfg.from_z1, cfg.pack_compact_dir,
            cfg.confidence_weights, cfg.unobserved_weight, 0.2, cfg.prob_peaks, 128,
            gspec, cfg.align_sign);
        std::cout << "PACK_COMPACT=DONE dir=" << cfg.pack_compact_dir
                  << " z=[" << res.global_z0 << "," << res.global_z1 << ")"
                  << " slabs=" << res.slabs_written << " bytes=" << res.bytes_written
                  << " sign=" << res.sign_applied;
        if (res.sign_aligned) {
            std::cout << " overlap_shared=" << res.overlap_shared
                      << " overlap_cos=" << res.overlap_cos;
        }
        std::cout << std::endl;
        return 0;
    }
    if (cfg.plan_bands) return run_plan_bands(cfg);
    if (cfg.run_bands) return run_bands_multigpu(cfg, argv[0]);
    if (cfg.schwarz_bands) return run_schwarz_bands_multigpu(cfg);
    if (cfg.benchmark) return run_benchmark(cfg);
    return solve_single_band_inproc(cfg, false);
} catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
}
