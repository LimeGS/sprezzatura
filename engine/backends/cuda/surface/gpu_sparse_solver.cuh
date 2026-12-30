#pragma once

// Unified GPU Sparse Direct Solver for libwf_surface_cuda.so:
//   - Dynamically loads libcudss.so (cuDSS 0.8+/1.x) at runtime when installed
//     on production H100 / A100 / RTX 5090 / RTX PRO 6000 nodes.
//   - Falls back automatically to CUDA Toolkit's built-in GPU cusolverSp
//     (with METIS Nested Dissection ordering via cusolverSpXcsrmetisndHost)
//     so every feature compiles and executes on ANY CUDA 12/13 GPU!
//   - Implements diagonal-scaled FP32-factor / FP64-refined Iterative Refinement
//     (bypassing the 1/64 FP64 throttle on RTX 5090 / PRO 6000 and 1/32 on Turing)
//     with automatic exact FP64 fallback, for BOTH Real SPD and Complex HPD!

#include "wf/surface_cuda.h"

#include <cuComplex.h>
#include <cuda_runtime.h>
#include <cusolverSp.h>
#include <cusolverSp_LOWLEVEL_PREVIEW.h>
#include <cusparse.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace wf::surface_cuda {

inline void cuda_chk(cudaError_t c, const char* what) {
    if (c != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(c));
}
inline void cusolver_chk(cusolverStatus_t c, const char* what) {
    if (c != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + " cuSOLVER error " + std::to_string(int(c)));
}
inline void cusparse_chk(cusparseStatus_t c, const char* what) {
    if (c != CUSPARSE_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + " cuSPARSE error " + std::to_string(int(c)));
}

template <class T>
struct GpuBuf {
    T* ptr = nullptr;
    size_t count = 0;
    GpuBuf() = default;
    explicit GpuBuf(size_t n) { alloc(n); }
    ~GpuBuf() { free(); }
    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;
    GpuBuf(GpuBuf&& o) noexcept : ptr(o.ptr), count(o.count) { o.ptr = nullptr; o.count = 0; }
    GpuBuf& operator=(GpuBuf&& o) noexcept {
        if (this != &o) { free(); ptr = o.ptr; count = o.count; o.ptr = nullptr; o.count = 0; }
        return *this;
    }
    void alloc(size_t n) {
        if (n <= count && ptr) return;
        free();
        if (n > 0) {
            cuda_chk(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)), "cudaMalloc");
            count = n;
        }
    }
    void free() {
        if (ptr) { cudaFree(ptr); ptr = nullptr; count = 0; }
    }
    void upload(const T* src, size_t n) {
        alloc(n);
        if (n > 0) cuda_chk(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    void download(T* dst, size_t n) const {
        if (n > 0) cuda_chk(cudaMemcpy(dst, ptr, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    }
    void zero(size_t n) {
        if (n > 0) cuda_chk(cudaMemset(ptr, 0, n * sizeof(T)), "cudaMemset");
    }
};

// ============================================================================
// Runtime dlopen wrapper for libcudss.so (zero build-time cuDSS dependency!)
// ============================================================================
struct CudssApi {
    using Handle = void*;
    using Config = void*;
    using Data = void*;
    using Matrix = void*;

    // Enum constants matching cuDSS 0.8+ / 1.x stable C ABI (cudss_data_types.h).
    static constexpr int kSuccess = 0;
    static constexpr int kConfigDeterministic = 24; // CUDSS_CONFIG_DETERMINISTIC_MODE
    static constexpr int kDataInfo = 0;             // CUDSS_DATA_INFO
    static constexpr int kMtypeSpd = 3;             // CUDSS_MTYPE_SPD
    static constexpr int kMtypeHpd = 4;             // CUDSS_MTYPE_HPD
    static constexpr int kMviewUpper = 2;           // CUDSS_MVIEW_UPPER
    static constexpr int kBaseZero = 0;             // CUDSS_BASE_ZERO
    static constexpr int kLayoutColMajor = 0;       // CUDSS_LAYOUT_COL_MAJOR
    static constexpr int kPhaseAnalysis = (1 << 0) | (1 << 1); // CUDSS_PHASE_ANALYSIS (3)
    static constexpr int kPhaseFactorization = (1 << 2);       // CUDSS_PHASE_FACTORIZATION (4)
    static constexpr int kPhaseSolve = (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9); // CUDSS_PHASE_SOLVE (1008)

    void* lib = nullptr;
    int (*get_property)(libraryPropertyType, int*) = nullptr;
    int (*create)(Handle*) = nullptr;
    int (*destroy)(Handle) = nullptr;
    int (*set_stream)(Handle, cudaStream_t) = nullptr;
    int (*config_create)(Config*) = nullptr;
    int (*config_destroy)(Config) = nullptr;
    int (*config_set)(Config, int, void*, size_t) = nullptr;
    int (*data_create)(Handle, Data*) = nullptr;
    int (*data_destroy)(Handle, Data) = nullptr;
    int (*data_get)(Handle, Data, int, void*, size_t, size_t*) = nullptr;
    int (*data_set)(Handle, Data, int, const void*, size_t) = nullptr;
    int (*mat_create_csr)(Matrix*, int64_t, int64_t, int64_t, void*, void*, void*, void*,
                          cudaDataType_t, cudaDataType_t, cudaDataType_t, int, int, int) = nullptr;
    int (*mat_create_dn)(Matrix*, int64_t, int64_t, int64_t, void*, cudaDataType_t, int) = nullptr;
    int (*mat_destroy)(Matrix) = nullptr;
    int (*execute)(Handle, int, Config, Data, Matrix, Matrix, Matrix) = nullptr;

    bool available() const noexcept { return lib != nullptr; }

    static const CudssApi& instance() {
        static const CudssApi api = []() {
            CudssApi a;
            if (const char* env = std::getenv("WF_DISABLE_CUDSS")) {
                if (std::strcmp(env, "1") == 0) return a;
            }
            const char* names[] = {"libcudss.so.1", "libcudss.so.0", "libcudss.so"};
            for (const char* nm : names) {
                a.lib = dlopen(nm, RTLD_NOW | RTLD_LOCAL);
                if (a.lib) break;
            }
            if (!a.lib) return a;
            auto load_sym = [&](auto& fn, const char* sym) -> bool {
                fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(a.lib, sym));
                return fn != nullptr;
            };
            const bool ok =
                load_sym(a.get_property, "cudssGetProperty") &&
                load_sym(a.create, "cudssCreate") &&
                load_sym(a.destroy, "cudssDestroy") &&
                load_sym(a.set_stream, "cudssSetStream") &&
                load_sym(a.config_create, "cudssConfigCreate") &&
                load_sym(a.config_destroy, "cudssConfigDestroy") &&
                load_sym(a.config_set, "cudssConfigSet") &&
                load_sym(a.data_create, "cudssDataCreate") &&
                load_sym(a.data_destroy, "cudssDataDestroy") &&
                load_sym(a.data_get, "cudssDataGet") &&
                load_sym(a.data_set, "cudssDataSet") &&
                load_sym(a.mat_create_csr, "cudssMatrixCreateCsr") &&
                load_sym(a.mat_create_dn, "cudssMatrixCreateDn") &&
                load_sym(a.mat_destroy, "cudssMatrixDestroy") &&
                load_sym(a.execute, "cudssExecute");
            int maj = 0, min = 0;
            const bool ver_ok =
                ok &&
                a.get_property(MAJOR_VERSION, &maj) == kSuccess &&
                a.get_property(MINOR_VERSION, &min) == kSuccess &&
                (maj > 0 || min >= 8);
            if (!ver_ok) {
                dlclose(a.lib);
                a.lib = nullptr;
            }
            return a;
        }();
        return api;
    }
};

inline void select_best_gpu(int requested_device) {
    if (requested_device >= 0) {
        cuda_chk(cudaSetDevice(requested_device), "cudaSetDevice");
    }
}

inline bool should_use_mixed_precision(int32_t requested_mode) {
    if (requested_mode == WF_SURFACE_PREC_FP64) return false;
    if (requested_mode == WF_SURFACE_PREC_MIXED_FP32_FP64) return true;
    if (const char* env = std::getenv("WF_SURFACE_PRECISION")) {
        if (std::strcmp(env, "fp64") == 0) return false;
        if (std::strcmp(env, "mixed") == 0) return true;
    }
    int dev = 0, ratio = 2;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, dev);
    }
    return ratio >= 16;
}

// ============================================================================
// GPU Kernels for Diagonal Equilibration, FP64<->FP32 Cast, & Exact FP64 SpMV
// ============================================================================
__global__ inline void k_extract_diag_real(int n, const int* ptr, const int* cols,
                                           const double* vals, double* inv_sqrt_d) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    double d = 1.0;
    for (int k = ptr[i]; k < ptr[i + 1]; ++k) {
        if (cols[k] == i) { d = vals[k]; break; }
    }
    inv_sqrt_d[i] = (d > 1e-30) ? rsqrt(d) : 1.0;
}

__global__ inline void k_scale_cast_csr_real(int n, const int* ptr, const int* cols,
                                             const double* v64, const double* s, float* v32) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    double si = s[i];
    for (int k = ptr[i]; k < ptr[i + 1]; ++k) {
        v32[k] = static_cast<float>(si * v64[k] * s[cols[k]]);
    }
}

__global__ inline void k_scale_vec_real_to_f32(int n, const double* src, const double* s, float* dst) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) dst[i] = static_cast<float>(src[i] * s[i]);
}

__global__ inline void k_accum_scaled_real(int n, const float* dx32, const double* s, double* x64) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) x64[i] += static_cast<double>(dx32[i]) * s[i];
}

__global__ inline void k_spmv_full_real(int n, const int* ptr, const int* cols,
                                        const double* vals, const double* x, double* y) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    double sum = 0.0;
    for (int k = ptr[i]; k < ptr[i + 1]; ++k) sum += vals[k] * x[cols[k]];
    y[i] = sum;
}

__global__ inline void k_res_norm_real(int n, const double* b, const double* ax,
                                       double* r, double* out_r2, double* out_b2) {
    __shared__ double sr[256], sb[256];
    int lane = threadIdx.x;
    int i = blockDim.x * blockIdx.x + lane;
    double rv = 0.0, bv = 0.0;
    if (i < n) {
        bv = b[i];
        rv = bv - ax[i];
        r[i] = rv;
    }
    sr[lane] = rv * rv;
    sb[lane] = bv * bv;
    __syncthreads();
    for (int sp = 128; sp > 0; sp >>= 1) {
        if (lane < sp) { sr[lane] += sr[lane + sp]; sb[lane] += sb[lane + sp]; }
        __syncthreads();
    }
    if (lane == 0) { atomicAdd(out_r2, sr[0]); atomicAdd(out_b2, sb[0]); }
}

// Complex Hermitian helpers (cuDoubleComplex / cuFloatComplex)
__global__ inline void k_extract_diag_cmplx(int n, const int* ptr, const int* cols,
                                            const cuDoubleComplex* vals, double* inv_sqrt_d) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    double d = 1.0;
    for (int k = ptr[i]; k < ptr[i + 1]; ++k) {
        if (cols[k] == i) { d = vals[k].x; break; }
    }
    inv_sqrt_d[i] = (d > 1e-30) ? rsqrt(d) : 1.0;
}

__global__ inline void k_scale_cast_csr_cmplx(int n, const int* ptr, const int* cols,
                                              const cuDoubleComplex* v64, const double* s,
                                              cuFloatComplex* v32) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    double si = s[i];
    for (int k = ptr[i]; k < ptr[i + 1]; ++k) {
        double sc = si * s[cols[k]];
        v32[k] = make_cuFloatComplex(static_cast<float>(v64[k].x * sc),
                                     static_cast<float>(v64[k].y * sc));
    }
}

__global__ inline void k_scale_vec_cmplx_to_f32(int n, const cuDoubleComplex* src, const double* s,
                                                cuFloatComplex* dst) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) dst[i] = make_cuFloatComplex(static_cast<float>(src[i].x * s[i]),
                                            static_cast<float>(src[i].y * s[i]));
}

__global__ inline void k_accum_scaled_cmplx(int n, const cuFloatComplex* dx32, const double* s,
                                            cuDoubleComplex* x64) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) {
        x64[i].x += static_cast<double>(dx32[i].x) * s[i];
        x64[i].y += static_cast<double>(dx32[i].y) * s[i];
    }
}

__global__ inline void k_spmv_full_cmplx(int n, const int* ptr, const int* cols,
                                         const cuDoubleComplex* vals,
                                         const cuDoubleComplex* x, cuDoubleComplex* y) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    double sr = 0.0, si = 0.0;
    for (int k = ptr[i]; k < ptr[i + 1]; ++k) {
        cuDoubleComplex a = vals[k];
        cuDoubleComplex xv = x[cols[k]];
        sr += a.x * xv.x - a.y * xv.y;
        si += a.x * xv.y + a.y * xv.x;
    }
    y[i] = make_cuDoubleComplex(sr, si);
}

__global__ inline void k_res_norm_cmplx(int n, const cuDoubleComplex* b, const cuDoubleComplex* ax,
                                        cuDoubleComplex* r, double* out_r2, double* out_b2) {
    __shared__ double sr[256], sb[256];
    int lane = threadIdx.x;
    int i = blockDim.x * blockIdx.x + lane;
    double r2 = 0.0, b2 = 0.0;
    if (i < n) {
        double br = b[i].x, bi = b[i].y;
        double rr = br - ax[i].x, ri = bi - ax[i].y;
        r[i] = make_cuDoubleComplex(rr, ri);
        r2 = rr * rr + ri * ri;
        b2 = br * br + bi * bi;
    }
    sr[lane] = r2;
    sb[lane] = b2;
    __syncthreads();
    for (int sp = 128; sp > 0; sp >>= 1) {
        if (lane < sp) { sr[lane] += sr[lane + sp]; sb[lane] += sb[lane + sp]; }
        __syncthreads();
    }
    if (lane == 0) { atomicAdd(out_r2, sr[0]); atomicAdd(out_b2, sb[0]); }
}

__global__ inline void k_permute_vec_real(int n, const int* perm, const double* in, double* out) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) out[i] = in[perm[i]];
}
__global__ inline void k_unpermute_vec_real(int n, const int* perm, const double* in, double* out) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) out[perm[i]] = in[i];
}
__global__ inline void k_permute_vec_cmplx(int n, const int* perm, const cuDoubleComplex* in, cuDoubleComplex* out) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) out[i] = in[perm[i]];
}
__global__ inline void k_unpermute_vec_cmplx(int n, const int* perm, const cuDoubleComplex* in, cuDoubleComplex* out) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) out[perm[i]] = in[i];
}
__global__ inline void k_gather_csr_vals_real(int nnz, const int* map, const double* src, double* dst) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k < nnz) dst[k] = src[map[k]];
}
__global__ inline void k_gather_csr_vals_cmplx(int nnz, const int* map, const cuDoubleComplex* src,
                                               cuDoubleComplex* dst) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k < nnz) dst[k] = src[map[k]];
}

// ============================================================================
// Low-VRAM FP64 GPU Block-2x2 / Scalar Jacobi PCG kernels (device-resident scalars)
// Enables 1M-2M+ vertex SLIM solves inside 6 GB VRAM (e.g. GTX 1660) with
// zero Cholesky fill-in, full FP64 A-conjugacy, and zero per-iteration syncs.
// ============================================================================
__global__ inline void k_dot_real(int n, const double* a, const double* b, double* out) {
    __shared__ double sh[256];
    int lane = threadIdx.x;
    int i = blockDim.x * blockIdx.x + lane;
    sh[lane] = (i < n) ? (a[i] * b[i]) : 0.0;
    __syncthreads();
    for (int sp = 128; sp > 0; sp >>= 1) {
        if (lane < sp) sh[lane] += sh[lane + sp];
        __syncthreads();
    }
    if (lane == 0) atomicAdd(out, sh[0]);
}

__global__ inline void k_build_jacobi_inv(int n, bool is_block2x2,
                                          const int* ptr, const int* cols,
                                          const double* vals, double* inv_d) {
    if (is_block2x2) {
        int v = blockDim.x * blockIdx.x + threadIdx.x;
        int nv = n / 2;
        if (v >= nv) return;
        int r0 = 2 * v, r1 = 2 * v + 1;
        double a00 = 1.0, a01 = 0.0, a11 = 1.0;
        for (int k = ptr[r0]; k < ptr[r0 + 1]; ++k) {
            if (cols[k] == r0) a00 = vals[k];
            else if (cols[k] == r1) a01 = vals[k];
        }
        for (int k = ptr[r1]; k < ptr[r1 + 1]; ++k) {
            if (cols[k] == r1) { a11 = vals[k]; break; }
        }
        double det = a00 * a11 - a01 * a01;
        if (a00 > 0.0 && a11 > 0.0 && isfinite(a00) && isfinite(a11) && isfinite(a01) &&
            isfinite(det) && det > 1e-12 * a00 * a11) {
            double id = 1.0 / det;
            inv_d[3 * v + 0] = a11 * id;
            inv_d[3 * v + 1] = -a01 * id;
            inv_d[3 * v + 2] = a00 * id;
        } else {
            inv_d[3 * v + 0] = (a00 > 0.0 && isfinite(a00)) ? (1.0 / a00) : 1.0;
            inv_d[3 * v + 1] = 0.0;
            inv_d[3 * v + 2] = (a11 > 0.0 && isfinite(a11)) ? (1.0 / a11) : 1.0;
        }
    } else {
        int i = blockDim.x * blockIdx.x + threadIdx.x;
        if (i >= n) return;
        double d = 1.0;
        for (int k = ptr[i]; k < ptr[i + 1]; ++k) {
            if (cols[k] == i) { d = vals[k]; break; }
        }
        inv_d[i] = (d > 0.0 && isfinite(d)) ? (1.0 / d) : 1.0;
    }
}

__global__ inline void k_pcg_init(int n, bool is_block2x2, const double* rhs,
                                  const double* inv_d, double* x, double* r,
                                  double* z, double* p,
                                  double* out_rz, double* out_b2) {
    __shared__ double s_rz[256], s_b2[256];
    int lane = threadIdx.x;
    double loc_rz = 0.0, loc_b2 = 0.0;
    if (is_block2x2) {
        int v = blockDim.x * blockIdx.x + lane;
        int nv = n / 2;
        if (v < nv) {
            int i0 = 2 * v, i1 = 2 * v + 1;
            double r0 = rhs[i0], r1 = rhs[i1];
            double z0 = inv_d[3 * v + 0] * r0 + inv_d[3 * v + 1] * r1;
            double z1 = inv_d[3 * v + 1] * r0 + inv_d[3 * v + 2] * r1;
            x[i0] = 0.0; x[i1] = 0.0;
            r[i0] = r0; r[i1] = r1;
            z[i0] = z0; z[i1] = z1;
            p[i0] = z0; p[i1] = z1;
            loc_rz = r0 * z0 + r1 * z1;
            loc_b2 = r0 * r0 + r1 * r1;
        }
    } else {
        int i = blockDim.x * blockIdx.x + lane;
        if (i < n) {
            double ri = rhs[i];
            double zi = inv_d[i] * ri;
            x[i] = 0.0; r[i] = ri; z[i] = zi; p[i] = zi;
            loc_rz = ri * zi;
            loc_b2 = ri * ri;
        }
    }
    s_rz[lane] = loc_rz;
    s_b2[lane] = loc_b2;
    __syncthreads();
    for (int sp = 128; sp > 0; sp >>= 1) {
        if (lane < sp) { s_rz[lane] += s_rz[lane + sp]; s_b2[lane] += s_b2[lane + sp]; }
        __syncthreads();
    }
    if (lane == 0) { atomicAdd(out_rz, s_rz[0]); atomicAdd(out_b2, s_b2[0]); }
}

__global__ inline void k_pcg_spmv_pap_f64(int n, const int* ptr, const int* cols,
                                          const double* vals, const double* p,
                                          double* ap, double* out_pap) {
    __shared__ double spap[256];
    int lane = threadIdx.x;
    int i = blockDim.x * blockIdx.x + lane;
    double loc = 0.0;
    if (i < n) {
        double sum = 0.0;
        for (int k = ptr[i]; k < ptr[i + 1]; ++k) sum += vals[k] * p[cols[k]];
        ap[i] = sum;
        loc = p[i] * sum;
    }
    spap[lane] = loc;
    __syncthreads();
    for (int sp = 128; sp > 0; sp >>= 1) {
        if (lane < sp) spap[lane] += spap[lane + sp];
        __syncthreads();
    }
    if (lane == 0) atomicAdd(out_pap, spap[0]);
}

// Updates x, r, z = M^-1 r and reduces rz_new and r2 in one fused pass.
__global__ inline void k_pcg_update_xrz(int n, bool is_block2x2, const double* inv_d,
                                        const double* p, const double* ap,
                                        const double* d_rz_old, const double* d_pap,
                                        double* x, double* r, double* z,
                                        double* out_rz_new, double* out_r2) {
    __shared__ double s_rz[256], s_r2[256];
    int lane = threadIdx.x;
    double pap = *d_pap;
    double rzo = *d_rz_old;
    double alpha = (pap > 0.0 && isfinite(pap) && isfinite(rzo)) ? (rzo / pap) : 0.0;
    if (!isfinite(alpha)) alpha = 0.0;
    double loc_rz = 0.0, loc_r2 = 0.0;
    if (is_block2x2) {
        int v = blockDim.x * blockIdx.x + lane;
        int nv = n / 2;
        if (v < nv) {
            int i0 = 2 * v, i1 = 2 * v + 1;
            x[i0] += alpha * p[i0];
            x[i1] += alpha * p[i1];
            double r0 = r[i0] - alpha * ap[i0];
            double r1 = r[i1] - alpha * ap[i1];
            r[i0] = r0; r[i1] = r1;
            double z0 = inv_d[3 * v + 0] * r0 + inv_d[3 * v + 1] * r1;
            double z1 = inv_d[3 * v + 1] * r0 + inv_d[3 * v + 2] * r1;
            z[i0] = z0; z[i1] = z1;
            loc_rz = r0 * z0 + r1 * z1;
            loc_r2 = r0 * r0 + r1 * r1;
        }
    } else {
        int i = blockDim.x * blockIdx.x + lane;
        if (i < n) {
            x[i] += alpha * p[i];
            double ri = r[i] - alpha * ap[i];
            r[i] = ri;
            double zi = inv_d[i] * ri;
            z[i] = zi;
            loc_rz = ri * zi;
            loc_r2 = ri * ri;
        }
    }
    s_rz[lane] = loc_rz;
    s_r2[lane] = loc_r2;
    __syncthreads();
    for (int sp = 128; sp > 0; sp >>= 1) {
        if (lane < sp) { s_rz[lane] += s_rz[lane + sp]; s_r2[lane] += s_r2[lane + sp]; }
        __syncthreads();
    }
    if (lane == 0) { atomicAdd(out_rz_new, s_rz[0]); atomicAdd(out_r2, s_r2[0]); }
}

__global__ inline void k_pcg_update_p(int n, const double* z, const double* d_rz_old,
                                      const double* d_rz_new, double* p) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    double rzo = *d_rz_old;
    double rzn = *d_rz_new;
    double beta = (rzo > 0.0 && isfinite(rzo) && isfinite(rzn)) ? (rzn / rzo) : 0.0;
    if (!isfinite(beta)) beta = 0.0;
    p[i] = z[i] + beta * p[i];
}

// ============================================================================
// GpuRealSpdSolver: Full-symmetric CSR input (sorted columns per row).
// Supports cuDSS (upper view extracted automatically), cusolverSp (METIS ND),
// and low-VRAM FP64 GPU Block-2x2 / Scalar Jacobi PCG (for 6 GB GPUs & large meshes).
// ============================================================================
class GpuRealSpdSolver {
public:
    GpuRealSpdSolver(int n, const std::vector<int>& h_full_ptr, const std::vector<int>& h_full_col,
                     int32_t precision_mode, bool is_block2x2 = false,
                     bool allow_pcg = true, bool accept_inexact_descent = false)
        : n_(n), nnz_full_(h_full_ptr.back()),
          try_mixed_(should_use_mixed_precision(precision_mode)),
          is_block2x2_(is_block2x2 && (n % 2 == 0)),
          allow_pcg_(allow_pcg),
          accept_inexact_descent_(accept_inexact_descent) {
        d_full_ptr_.upload(h_full_ptr.data(), h_full_ptr.size());
        d_full_col_.upload(h_full_col.data(), h_full_col.size());
        d_scale_.alloc(static_cast<size_t>(n_));
        d_res64_.alloc(static_cast<size_t>(n_));
        d_ax64_.alloc(static_cast<size_t>(n_));
        d_norms_.alloc(4);

        bool force_pcg = false;
        if (allow_pcg_) {
            if (const char* env = std::getenv("WF_GPU_SLIM_PCG")) {
                if (std::strcmp(env, "1") == 0) force_pcg = true;
            }
        }
        const auto& cudss = CudssApi::instance();
        if (force_pcg) {
            init_pcg();
        } else if (cudss.available()) {
            try {
                init_cudss(h_full_ptr, h_full_col);
            } catch (...) {
                cleanup_handles();
                if (allow_pcg_) init_pcg();
                else throw;
            }
        } else {
            // Without cuDSS, cusolverSp Cholesky fill-in exceeds 6 GB VRAM and stalls above ~30k verts.
            if (allow_pcg_ && n_ > 60'000) {
                init_pcg();
            } else {
                try {
                    init_cusolver(h_full_ptr, h_full_col);
                } catch (...) {
                    cleanup_handles();
                    if (allow_pcg_) init_pcg();
                    else throw;
                }
            }
        }
    }

    ~GpuRealSpdSolver() {
        cleanup_handles();
    }

    // Factor matrix (full CSR values on GPU) and solve A * x = b (both on GPU).
    bool factor_and_solve(const double* d_full_vals, const double* d_rhs, double* d_sol,
                          double rtol = 1e-10) {
        const unsigned grid_n = static_cast<unsigned>((n_ + 255) / 256);
        last_used_mixed_ = false;

        if (use_pcg_) {
            return solve_pcg(d_full_vals, d_rhs, d_sol, rtol);
        }

        try {
            if (use_cudss_) {
                // Gather upper-triangle values from full CSR
                const unsigned grid_u = static_cast<unsigned>((nnz_work_ + 255) / 256);
                k_gather_csr_vals_real<<<grid_u, 256>>>(nnz_work_, d_map_.ptr, d_full_vals, d_vals64_.ptr);
                if (try_mixed_ && solve_cudss_mixed(d_full_vals, d_rhs, d_sol, rtol)) {
                    last_used_mixed_ = true;
                    return true;
                }
                return solve_cudss_fp64(d_rhs, d_sol);
            }

            // cusolverSp path (permuted by METIS Nested Dissection!)
            const unsigned grid_nnz = static_cast<unsigned>((nnz_work_ + 255) / 256);
            k_gather_csr_vals_real<<<grid_nnz, 256>>>(nnz_work_, d_map_.ptr, d_full_vals, d_vals64_.ptr);
            k_permute_vec_real<<<grid_n, 256>>>(n_, d_perm_.ptr, d_rhs, d_prhs64_.ptr);

            if (try_mixed_ && solve_cusolver_mixed(d_full_vals, d_rhs, d_sol, rtol)) {
                last_used_mixed_ = true;
                return true;
            }
            return solve_cusolver_fp64(d_sol);
        } catch (...) {
            if (!allow_pcg_) throw;
            cleanup_handles();
            (void)cudaGetLastError();
            init_pcg();
            last_used_mixed_ = false;
            return solve_pcg(d_full_vals, d_rhs, d_sol, rtol);
        }
    }

    // Solve an additional RHS reusing the already-computed factors!
    bool solve_rhs(const double* d_full_vals, const double* d_rhs, double* d_sol,
                   double rtol = 1e-10) {
        const unsigned grid_n = static_cast<unsigned>((n_ + 255) / 256);
        if (use_pcg_) {
            return solve_pcg(d_full_vals, d_rhs, d_sol, rtol);
        }
        if (use_cudss_) {
            if (last_used_mixed_) {
                return refine_cudss_mixed(d_full_vals, d_rhs, d_sol, rtol);
            }
            cuda_chk(cudaMemcpy(d_prhs64_.ptr, d_rhs, static_cast<size_t>(n_) * sizeof(double), cudaMemcpyDeviceToDevice), "D2D");
            if (!exec_cudss(c_data64_, c_a64_, c_x64_, c_b64_, CudssApi::kPhaseSolve)) return false;
            cuda_chk(cudaMemcpy(d_sol, d_psol64_.ptr, static_cast<size_t>(n_) * sizeof(double), cudaMemcpyDeviceToDevice), "D2D");
            return true;
        }
        k_permute_vec_real<<<grid_n, 256>>>(n_, d_perm_.ptr, d_rhs, d_prhs64_.ptr);
        if (last_used_mixed_) {
            return refine_cusolver_mixed(d_full_vals, d_rhs, d_sol, rtol);
        }
        cusolver_chk(cusolverSpDcsrcholSolve(cs_handle_, n_, d_prhs64_.ptr, d_psol64_.ptr,
                                             cs_info_, d_ws_.ptr), "DcsrcholSolve");
        k_unpermute_vec_real<<<grid_n, 256>>>(n_, d_perm_.ptr, d_psol64_.ptr, d_sol);
        return true;
    }

    bool used_cudss() const noexcept { return use_cudss_; }
    bool used_mixed() const noexcept { return last_used_mixed_; }
    bool used_pcg() const noexcept { return use_pcg_; }

private:
    int n_ = 0;
    int nnz_full_ = 0;
    int nnz_work_ = 0;
    bool try_mixed_ = false;
    bool is_block2x2_ = false;
    bool allow_pcg_ = true;
    bool accept_inexact_descent_ = false;
    bool use_cudss_ = false;
    bool use_pcg_ = false;
    bool last_used_mixed_ = false;
    bool c_fp64_ready_ = false;

    GpuBuf<int> d_full_ptr_, d_full_col_;
    GpuBuf<int> d_wptr_, d_wcol_, d_map_, d_perm_;
    GpuBuf<double> d_vals64_, d_prhs64_, d_psol64_, d_scale_, d_res64_, d_ax64_, d_norms_;
    GpuBuf<double> d_pcg_inv_, d_pcg_z_, d_pcg_p_;
    GpuBuf<float> d_vals32_, d_rhs32_, d_sol32_;
    GpuBuf<uint8_t> d_ws_;

    // cuDSS handles
    CudssApi::Handle c_handle_ = nullptr;
    CudssApi::Config c_cfg_ = nullptr;
    CudssApi::Data c_data64_ = nullptr, c_data32_ = nullptr;
    CudssApi::Matrix c_a64_ = nullptr, c_x64_ = nullptr, c_b64_ = nullptr;
    CudssApi::Matrix c_a32_ = nullptr, c_x32_ = nullptr, c_b32_ = nullptr;

    // cusolverSp handles
    cusolverSpHandle_t cs_handle_ = nullptr;
    cusparseMatDescr_t cs_descr_ = nullptr;
    csrcholInfo_t cs_info_ = nullptr;

    void cleanup_handles() {
        const auto& cudss = CudssApi::instance();
        if (use_cudss_ && cudss.available()) {
            if (c_a64_) { cudss.mat_destroy(c_a64_); c_a64_ = nullptr; }
            if (c_x64_) { cudss.mat_destroy(c_x64_); c_x64_ = nullptr; }
            if (c_b64_) { cudss.mat_destroy(c_b64_); c_b64_ = nullptr; }
            if (c_data64_) { cudss.data_destroy(c_handle_, c_data64_); c_data64_ = nullptr; }
            if (c_a32_) { cudss.mat_destroy(c_a32_); c_a32_ = nullptr; }
            if (c_x32_) { cudss.mat_destroy(c_x32_); c_x32_ = nullptr; }
            if (c_b32_) { cudss.mat_destroy(c_b32_); c_b32_ = nullptr; }
            if (c_data32_) { cudss.data_destroy(c_handle_, c_data32_); c_data32_ = nullptr; }
            if (c_cfg_) { cudss.config_destroy(c_cfg_); c_cfg_ = nullptr; }
            if (c_handle_) { cudss.destroy(c_handle_); c_handle_ = nullptr; }
        }
        if (cs_info_) { cusolverSpDestroyCsrcholInfo(cs_info_); cs_info_ = nullptr; }
        if (cs_descr_) { cusparseDestroyMatDescr(cs_descr_); cs_descr_ = nullptr; }
        if (cs_handle_) { cusolverSpDestroy(cs_handle_); cs_handle_ = nullptr; }
        use_cudss_ = false;
        c_fp64_ready_ = false;
    }

    void init_pcg() {
        use_pcg_ = true;
        use_cudss_ = false;
        d_wptr_.free(); d_wcol_.free(); d_map_.free(); d_perm_.free();
        d_vals64_.free(); d_prhs64_.free(); d_psol64_.free(); d_scale_.free();
        d_vals32_.free(); d_rhs32_.free(); d_sol32_.free(); d_ws_.free();
        d_pcg_inv_.alloc(is_block2x2_ ? static_cast<size_t>(3 * (n_ / 2)) : static_cast<size_t>(n_));
        d_pcg_z_.alloc(static_cast<size_t>(n_));
        d_pcg_p_.alloc(static_cast<size_t>(n_));
    }

    bool solve_pcg(const double* d_full_vals, const double* d_rhs, double* d_sol, double rtol) {
        const unsigned grid_n = static_cast<unsigned>((n_ + 255) / 256);
        const unsigned grid_blk = is_block2x2_
                                      ? static_cast<unsigned>(((n_ / 2) + 255) / 256)
                                      : grid_n;

        k_build_jacobi_inv<<<grid_blk, 256>>>(n_, is_block2x2_, d_full_ptr_.ptr, d_full_col_.ptr,
                                              d_full_vals, d_pcg_inv_.ptr);

        // d_norms_[0]=rz_cur, [1]=rz_next, [2]=pap, [3]=r2 (and b2 at init)
        d_norms_.zero(4);
        k_pcg_init<<<grid_blk, 256>>>(n_, is_block2x2_, d_rhs, d_pcg_inv_.ptr, d_sol,
                                      d_res64_.ptr, d_pcg_z_.ptr, d_pcg_p_.ptr,
                                      d_norms_.ptr + 0, d_norms_.ptr + 3);
        double h0[4] = {};
        d_norms_.download(h0, 4);
        if (!std::isfinite(h0[0]) || !std::isfinite(h0[3])) return false;
        if (h0[3] == 0.0) return true;
        if (!(h0[0] > 0.0)) return false;

        const double eff_rtol = accept_inexact_descent_
                                    ? std::max(rtol, 5e-4)
                                    : std::max(rtol, 1e-8);
        const double target_r2 = h0[3] * eff_rtol * eff_rtol;
        const int max_iters = accept_inexact_descent_ ? 600 : 2000;
        const int check_stride = 20;
        double last_r2 = h0[3];

        for (int it = 0; it < max_iters; ++it) {
            const int rz_old_idx = (it & 1) ? 1 : 0;
            const int rz_new_idx = 1 - rz_old_idx;
            cuda_chk(cudaMemset(d_norms_.ptr + 2, 0, 2 * sizeof(double)), "zero pap/r2");
            cuda_chk(cudaMemset(d_norms_.ptr + rz_new_idx, 0, sizeof(double)), "zero rz_new");

            k_pcg_spmv_pap_f64<<<grid_n, 256>>>(n_, d_full_ptr_.ptr, d_full_col_.ptr,
                                                d_full_vals, d_pcg_p_.ptr,
                                                d_ax64_.ptr, d_norms_.ptr + 2);
            k_pcg_update_xrz<<<grid_blk, 256>>>(n_, is_block2x2_, d_pcg_inv_.ptr,
                                                d_pcg_p_.ptr, d_ax64_.ptr,
                                                d_norms_.ptr + rz_old_idx, d_norms_.ptr + 2,
                                                d_sol, d_res64_.ptr, d_pcg_z_.ptr,
                                                d_norms_.ptr + rz_new_idx, d_norms_.ptr + 3);
            k_pcg_update_p<<<grid_n, 256>>>(n_, d_pcg_z_.ptr, d_norms_.ptr + rz_old_idx,
                                            d_norms_.ptr + rz_new_idx, d_pcg_p_.ptr);

            if ((it + 1) % check_stride == 0 || it + 1 == max_iters) {
                double hc[4] = {};
                d_norms_.download(hc, 4);
                if (!std::isfinite(hc[3]) || !std::isfinite(hc[2]) || !std::isfinite(hc[rz_new_idx])) {
                    return false;
                }
                last_r2 = hc[3];
                if (hc[3] <= target_r2) return true;
                if (!(hc[2] > 0.0) || !(hc[rz_new_idx] > 0.0)) return false;
            }
        }
        if (!accept_inexact_descent_) return false;
        if (!(std::isfinite(last_r2) && last_r2 < h0[3])) return false;
        cuda_chk(cudaMemset(d_norms_.ptr + 2, 0, sizeof(double)), "zero dot_xb");
        k_dot_real<<<grid_n, 256>>>(n_, d_sol, d_rhs, d_norms_.ptr + 2);
        double dot_xb = 0.0;
        cuda_chk(cudaMemcpy(&dot_xb, d_norms_.ptr + 2, sizeof(double), cudaMemcpyDeviceToHost), "dl dot_xb");
        return std::isfinite(dot_xb) && dot_xb > 0.0;
    }

    bool exec_cudss(CudssApi::Data d, CudssApi::Matrix a, CudssApi::Matrix x, CudssApi::Matrix b, int phase) {
        const auto& cudss = CudssApi::instance();
        if (phase == CudssApi::kPhaseFactorization) {
            int zero = 0;
            if (cudss.data_set(c_handle_, d, CudssApi::kDataInfo, &zero, sizeof(zero)) != CudssApi::kSuccess)
                return false;
        }
        if (cudss.execute(c_handle_, phase, c_cfg_, d, a, x, b) != CudssApi::kSuccess) return false;
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) return false;
        int info = -1;
        size_t wr = 0;
        if (cudss.data_get(c_handle_, d, CudssApi::kDataInfo, &info, sizeof(info), &wr) != CudssApi::kSuccess)
            return false;
        return wr == sizeof(info) && info == 0;
    }

    void ensure_cudss_fp64() {
        if (c_fp64_ready_) return;
        const auto& cudss = CudssApi::instance();
        if (cudss.data_create(c_handle_, &c_data64_) != CudssApi::kSuccess ||
            cudss.mat_create_csr(&c_a64_, n_, n_, nnz_work_, d_wptr_.ptr, nullptr, d_wcol_.ptr, d_vals64_.ptr,
                                 CUDA_R_32I, CUDA_R_32I, CUDA_R_64F, CudssApi::kMtypeSpd,
                                 CudssApi::kMviewUpper, CudssApi::kBaseZero) != CudssApi::kSuccess ||
            cudss.mat_create_dn(&c_x64_, n_, 1, n_, d_psol64_.ptr, CUDA_R_64F, CudssApi::kLayoutColMajor) != CudssApi::kSuccess ||
            cudss.mat_create_dn(&c_b64_, n_, 1, n_, d_prhs64_.ptr, CUDA_R_64F, CudssApi::kLayoutColMajor) != CudssApi::kSuccess) {
            throw std::runtime_error("cuDSS FP64 handle creation failed");
        }
        if (!exec_cudss(c_data64_, c_a64_, c_x64_, c_b64_, CudssApi::kPhaseAnalysis))
            throw std::runtime_error("cuDSS FP64 symbolic analysis failed");
        c_fp64_ready_ = true;
    }

    void init_cudss(const std::vector<int>& fptr, const std::vector<int>& fcol) {
        use_cudss_ = true;
        // Extract upper triangle CSR + map to full CSR indices.
        std::vector<int> uptr(static_cast<size_t>(n_) + 1, 0), ucol, umap;
        ucol.reserve(static_cast<size_t>(nnz_full_ / 2 + n_));
        umap.reserve(static_cast<size_t>(nnz_full_ / 2 + n_));
        for (int i = 0; i < n_; ++i) {
            for (int k = fptr[static_cast<size_t>(i)]; k < fptr[static_cast<size_t>(i) + 1]; ++k) {
                if (fcol[static_cast<size_t>(k)] >= i) {
                    ucol.push_back(fcol[static_cast<size_t>(k)]);
                    umap.push_back(k);
                }
            }
            uptr[static_cast<size_t>(i) + 1] = static_cast<int>(ucol.size());
        }
        nnz_work_ = uptr.back();
        d_wptr_.upload(uptr.data(), uptr.size());
        d_wcol_.upload(ucol.data(), ucol.size());
        d_map_.upload(umap.data(), umap.size());
        d_vals64_.alloc(static_cast<size_t>(nnz_work_));
        d_prhs64_.alloc(static_cast<size_t>(n_));
        d_psol64_.alloc(static_cast<size_t>(n_));

        const auto& cudss = CudssApi::instance();
        if (cudss.create(&c_handle_) != CudssApi::kSuccess) throw std::runtime_error("cudssCreate failed");
        if (cudss.set_stream(c_handle_, nullptr) != CudssApi::kSuccess ||
            cudss.config_create(&c_cfg_) != CudssApi::kSuccess) {
            throw std::runtime_error("cuDSS config/stream init failed");
        }
        // Note: Do NOT enable CUDSS_CONFIG_DETERMINISTIC_MODE by default; on cuDSS 0.8.0
        // SPD factorization with deterministic mode deadlocks on non-positive pivots during
        // regularized retries. Allow opt-in via WF_CUDSS_DETERMINISTIC=1.
        if (const char* env = std::getenv("WF_CUDSS_DETERMINISTIC")) {
            if (std::strcmp(env, "1") == 0) {
                int det = 1;
                (void)cudss.config_set(c_cfg_, CudssApi::kConfigDeterministic, &det, sizeof(det));
            }
        }

        if (try_mixed_) {
            d_vals32_.alloc(static_cast<size_t>(nnz_work_));
            d_rhs32_.alloc(static_cast<size_t>(n_));
            d_sol32_.alloc(static_cast<size_t>(n_));
            const bool created32 =
                cudss.data_create(c_handle_, &c_data32_) == CudssApi::kSuccess &&
                cudss.mat_create_csr(&c_a32_, n_, n_, nnz_work_, d_wptr_.ptr, nullptr, d_wcol_.ptr, d_vals32_.ptr,
                                     CUDA_R_32I, CUDA_R_32I, CUDA_R_32F, CudssApi::kMtypeSpd,
                                     CudssApi::kMviewUpper, CudssApi::kBaseZero) == CudssApi::kSuccess &&
                cudss.mat_create_dn(&c_x32_, n_, 1, n_, d_sol32_.ptr, CUDA_R_32F, CudssApi::kLayoutColMajor) == CudssApi::kSuccess &&
                cudss.mat_create_dn(&c_b32_, n_, 1, n_, d_rhs32_.ptr, CUDA_R_32F, CudssApi::kLayoutColMajor) == CudssApi::kSuccess;
            if (!created32 || !exec_cudss(c_data32_, c_a32_, c_x32_, c_b32_, CudssApi::kPhaseAnalysis)) {
                try_mixed_ = false;
                ensure_cudss_fp64();
            }
        } else {
            ensure_cudss_fp64();
        }
    }

    void init_cusolver(const std::vector<int>& fptr, const std::vector<int>& fcol) {
        use_cudss_ = false;
        cusolver_chk(cusolverSpCreate(&cs_handle_), "cusolverSpCreate");
        cusparse_chk(cusparseCreateMatDescr(&cs_descr_), "createMatDescr");
        cusparseSetMatType(cs_descr_, CUSPARSE_MATRIX_TYPE_GENERAL);
        cusparseSetMatIndexBase(cs_descr_, CUSPARSE_INDEX_BASE_ZERO);

        // Compute METIS Nested Dissection permutation on host (1x per chart!).
        std::vector<int> perm(static_cast<size_t>(n_));
        if (cusolverSpXcsrmetisndHost(cs_handle_, n_, nnz_full_, cs_descr_,
                                         fptr.data(), fcol.data(), nullptr, perm.data()) != CUSOLVER_STATUS_SUCCESS) {
            for (int i = 0; i < n_; ++i) perm[static_cast<size_t>(i)] = i;
        }
        std::vector<int> inv_p(static_cast<size_t>(n_));
        for (int i = 0; i < n_; ++i) inv_p[static_cast<size_t>(perm[static_cast<size_t>(i)])] = i;

        // Permute full CSR structure: B(i, j) = A(perm[i], perm[j]), sorted cols per row.
        std::vector<int> pptr(static_cast<size_t>(n_) + 1, 0);
        std::vector<int> pcol(static_cast<size_t>(nnz_full_));
        std::vector<int> pmap(static_cast<size_t>(nnz_full_));
        std::vector<std::pair<int, int>> tmp;
        for (int new_i = 0; new_i < n_; ++new_i) {
            const int old_i = perm[static_cast<size_t>(new_i)];
            tmp.clear();
            for (int k = fptr[static_cast<size_t>(old_i)]; k < fptr[static_cast<size_t>(old_i) + 1]; ++k) {
                tmp.push_back({inv_p[static_cast<size_t>(fcol[static_cast<size_t>(k)])], k});
            }
            std::sort(tmp.begin(), tmp.end());
            int pos = pptr[static_cast<size_t>(new_i)];
            for (const auto& kv : tmp) {
                pcol[static_cast<size_t>(pos)] = kv.first;
                pmap[static_cast<size_t>(pos)] = kv.second;
                ++pos;
            }
            pptr[static_cast<size_t>(new_i) + 1] = pos;
        }
        nnz_work_ = nnz_full_;
        d_perm_.upload(perm.data(), perm.size());
        d_wptr_.upload(pptr.data(), pptr.size());
        d_wcol_.upload(pcol.data(), pcol.size());
        d_map_.upload(pmap.data(), pmap.size());
        d_vals64_.alloc(static_cast<size_t>(nnz_work_));
        d_prhs64_.alloc(static_cast<size_t>(n_));
        d_psol64_.alloc(static_cast<size_t>(n_));
        if (try_mixed_) {
            d_vals32_.alloc(static_cast<size_t>(nnz_work_));
            d_rhs32_.alloc(static_cast<size_t>(n_));
            d_sol32_.alloc(static_cast<size_t>(n_));
        }

        cusolver_chk(cusolverSpCreateCsrcholInfo(&cs_info_), "createCsrcholInfo");
        cusolver_chk(cusolverSpXcsrcholAnalysis(cs_handle_, n_, nnz_work_, cs_descr_,
                                                d_wptr_.ptr, d_wcol_.ptr, cs_info_), "XcsrcholAnalysis");
        // Size workspace for the max of FP32 and FP64 Cholesky buffers.
        size_t int_d = 0, ws_d = 0, int_s = 0, ws_s = 0;
        cusolver_chk(cusolverSpDcsrcholBufferInfo(cs_handle_, n_, nnz_work_, cs_descr_,
                                                  d_vals64_.ptr, d_wptr_.ptr, d_wcol_.ptr,
                                                  cs_info_, &int_d, &ws_d), "DcsrcholBufferInfo");
        if (try_mixed_) {
            cusolver_chk(cusolverSpScsrcholBufferInfo(cs_handle_, n_, nnz_work_, cs_descr_,
                                                      d_vals32_.ptr, d_wptr_.ptr, d_wcol_.ptr,
                                                      cs_info_, &int_s, &ws_s), "ScsrcholBufferInfo");
        }
        d_ws_.alloc(std::max<size_t>({ws_d, ws_s, 1024}));
    }

    double compute_residual_ratio(const double* d_full_vals, const double* d_rhs, const double* d_sol) {
        const unsigned grid_n = static_cast<unsigned>((n_ + 255) / 256);
        k_spmv_full_real<<<grid_n, 256>>>(n_, d_full_ptr_.ptr, d_full_col_.ptr, d_full_vals, d_sol, d_ax64_.ptr);
        d_norms_.zero(2);
        k_res_norm_real<<<grid_n, 256>>>(n_, d_rhs, d_ax64_.ptr, d_res64_.ptr, d_norms_.ptr, d_norms_.ptr + 1);
        double h[2] = {0.0, 0.0};
        d_norms_.download(h, 2);
        if (!std::isfinite(h[0]) || !std::isfinite(h[1])) return std::numeric_limits<double>::infinity();
        if (h[1] == 0.0) return 0.0;
        return std::sqrt(h[0] / h[1]);
    }

    bool solve_cudss_mixed(const double* d_full_vals, const double* d_rhs, double* d_sol, double rtol) {
        const unsigned grid_n = static_cast<unsigned>((n_ + 255) / 256);
        k_extract_diag_real<<<grid_n, 256>>>(n_, d_wptr_.ptr, d_wcol_.ptr, d_vals64_.ptr, d_scale_.ptr);
        k_scale_cast_csr_real<<<grid_n, 256>>>(n_, d_wptr_.ptr, d_wcol_.ptr, d_vals64_.ptr, d_scale_.ptr, d_vals32_.ptr);
        if (!exec_cudss(c_data32_, c_a32_, c_x32_, c_b32_, CudssApi::kPhaseFactorization)) return false;
        return refine_cudss_mixed(d_full_vals, d_rhs, d_sol, rtol);
    }

    bool refine_cudss_mixed(const double* d_full_vals, const double* d_rhs, double* d_sol, double rtol) {
        const unsigned grid_n = static_cast<unsigned>((n_ + 255) / 256);
        k_scale_vec_real_to_f32<<<grid_n, 256>>>(n_, d_rhs, d_scale_.ptr, d_rhs32_.ptr);
        if (!exec_cudss(c_data32_, c_a32_, c_x32_, c_b32_, CudssApi::kPhaseSolve)) return false;
        cuda_chk(cudaMemset(d_sol, 0, static_cast<size_t>(n_) * sizeof(double)), "zero sol");
        k_accum_scaled_real<<<grid_n, 256>>>(n_, d_sol32_.ptr, d_scale_.ptr, d_sol);

        for (int step = 0; step < 6; ++step) {
            const double rel = compute_residual_ratio(d_full_vals, d_rhs, d_sol);
            if (!std::isfinite(rel)) return false;
            if (rel <= rtol) return true;
            k_scale_vec_real_to_f32<<<grid_n, 256>>>(n_, d_res64_.ptr, d_scale_.ptr, d_rhs32_.ptr);
            if (!exec_cudss(c_data32_, c_a32_, c_x32_, c_b32_, CudssApi::kPhaseSolve)) return false;
            k_accum_scaled_real<<<grid_n, 256>>>(n_, d_sol32_.ptr, d_scale_.ptr, d_sol);
        }
        return compute_residual_ratio(d_full_vals, d_rhs, d_sol) <= rtol * 10.0;
    }

    bool solve_cudss_fp64(const double* d_rhs, double* d_sol) {
        ensure_cudss_fp64();
        cuda_chk(cudaMemcpy(d_prhs64_.ptr, d_rhs, static_cast<size_t>(n_) * sizeof(double), cudaMemcpyDeviceToDevice), "D2D");
        if (!exec_cudss(c_data64_, c_a64_, c_x64_, c_b64_, CudssApi::kPhaseFactorization)) return false;
        if (!exec_cudss(c_data64_, c_a64_, c_x64_, c_b64_, CudssApi::kPhaseSolve)) return false;
        cuda_chk(cudaMemcpy(d_sol, d_psol64_.ptr, static_cast<size_t>(n_) * sizeof(double), cudaMemcpyDeviceToDevice), "D2D");
        return true;
    }

    bool solve_cusolver_mixed(const double* d_full_vals, const double* d_rhs, double* d_sol, double rtol) {
        const unsigned grid_n = static_cast<unsigned>((n_ + 255) / 256);
        k_extract_diag_real<<<grid_n, 256>>>(n_, d_wptr_.ptr, d_wcol_.ptr, d_vals64_.ptr, d_scale_.ptr);
        k_scale_cast_csr_real<<<grid_n, 256>>>(n_, d_wptr_.ptr, d_wcol_.ptr, d_vals64_.ptr, d_scale_.ptr, d_vals32_.ptr);
        if (cusolverSpScsrcholFactor(cs_handle_, n_, nnz_work_, cs_descr_,
                                     d_vals32_.ptr, d_wptr_.ptr, d_wcol_.ptr,
                                     cs_info_, d_ws_.ptr) != CUSOLVER_STATUS_SUCCESS) return false;
        int sing = -1;
        cusolverSpScsrcholZeroPivot(cs_handle_, cs_info_, 1e-12f, &sing);
        if (sing >= 0) return false;
        return refine_cusolver_mixed(d_full_vals, d_rhs, d_sol, rtol);
    }

    bool refine_cusolver_mixed(const double* d_full_vals, const double* d_rhs, double* d_sol, double rtol) {
        const unsigned grid_n = static_cast<unsigned>((n_ + 255) / 256);
        k_scale_vec_real_to_f32<<<grid_n, 256>>>(n_, d_prhs64_.ptr, d_scale_.ptr, d_rhs32_.ptr);
        if (cusolverSpScsrcholSolve(cs_handle_, n_, d_rhs32_.ptr, d_sol32_.ptr,
                                    cs_info_, d_ws_.ptr) != CUSOLVER_STATUS_SUCCESS) return false;
        d_psol64_.zero(static_cast<size_t>(n_));
        k_accum_scaled_real<<<grid_n, 256>>>(n_, d_sol32_.ptr, d_scale_.ptr, d_psol64_.ptr);
        k_unpermute_vec_real<<<grid_n, 256>>>(n_, d_perm_.ptr, d_psol64_.ptr, d_sol);

        for (int step = 0; step < 6; ++step) {
            const double rel = compute_residual_ratio(d_full_vals, d_rhs, d_sol);
            if (!std::isfinite(rel)) return false;
            if (rel <= rtol) return true;
            k_permute_vec_real<<<grid_n, 256>>>(n_, d_perm_.ptr, d_res64_.ptr, d_prhs64_.ptr);
            k_scale_vec_real_to_f32<<<grid_n, 256>>>(n_, d_prhs64_.ptr, d_scale_.ptr, d_rhs32_.ptr);
            if (cusolverSpScsrcholSolve(cs_handle_, n_, d_rhs32_.ptr, d_sol32_.ptr,
                                        cs_info_, d_ws_.ptr) != CUSOLVER_STATUS_SUCCESS) return false;
            k_accum_scaled_real<<<grid_n, 256>>>(n_, d_sol32_.ptr, d_scale_.ptr, d_psol64_.ptr);
            k_unpermute_vec_real<<<grid_n, 256>>>(n_, d_perm_.ptr, d_psol64_.ptr, d_sol);
        }
        return compute_residual_ratio(d_full_vals, d_rhs, d_sol) <= rtol * 10.0;
    }

    bool solve_cusolver_fp64(double* d_sol) {
        const unsigned grid_n = static_cast<unsigned>((n_ + 255) / 256);
        if (cusolverSpDcsrcholFactor(cs_handle_, n_, nnz_work_, cs_descr_,
                                     d_vals64_.ptr, d_wptr_.ptr, d_wcol_.ptr,
                                     cs_info_, d_ws_.ptr) != CUSOLVER_STATUS_SUCCESS) return false;
        int sing = -1;
        cusolverSpDcsrcholZeroPivot(cs_handle_, cs_info_, 1e-18, &sing);
        if (sing >= 0) return false;
        if (cusolverSpDcsrcholSolve(cs_handle_, n_, d_prhs64_.ptr, d_psol64_.ptr,
                                    cs_info_, d_ws_.ptr) != CUSOLVER_STATUS_SUCCESS) return false;
        k_unpermute_vec_real<<<grid_n, 256>>>(n_, d_perm_.ptr, d_psol64_.ptr, d_sol);
        return true;
    }
};

// ============================================================================
// GpuHermitianSpdSolver: Complex HPD solver for GPU seed_lscm (cuDSS + cusolverSp)
// with Diagonal-Scaled FP32-Factor + FP64 Iterative Refinement & FP64 fallback!
// ============================================================================
class GpuHermitianSpdSolver {
public:
    GpuHermitianSpdSolver(int n, const std::vector<int>& h_full_ptr, const std::vector<int>& h_full_col,
                          int32_t precision_mode)
        : n_(n), nnz_full_(h_full_ptr.back()),
          try_mixed_(should_use_mixed_precision(precision_mode)) {
        d_full_ptr_.upload(h_full_ptr.data(), h_full_ptr.size());
        d_full_col_.upload(h_full_col.data(), h_full_col.size());
        d_scale_.alloc(static_cast<size_t>(n_));
        d_res64_.alloc(static_cast<size_t>(n_));
        d_ax64_.alloc(static_cast<size_t>(n_));
        d_norms_.alloc(2);

        const auto& cudss = CudssApi::instance();
        try {
            if (cudss.available()) {
                init_cudss(h_full_ptr, h_full_col);
            } else {
                init_cusolver(h_full_ptr, h_full_col);
            }
        } catch (...) {
            cleanup_handles();
            throw;
        }
    }

    ~GpuHermitianSpdSolver() {
        cleanup_handles();
    }

    bool factor_and_solve(const cuDoubleComplex* d_full_vals, const cuDoubleComplex* d_rhs,
                          cuDoubleComplex* d_sol, double rtol, double& out_rel_res) {
        const unsigned grid_n = static_cast<unsigned>((n_ + 255) / 256);
        last_used_mixed_ = false;

        if (use_cudss_) {
            const unsigned grid_u = static_cast<unsigned>((nnz_work_ + 255) / 256);
            k_gather_csr_vals_cmplx<<<grid_u, 256>>>(nnz_work_, d_map_.ptr, d_full_vals, d_vals64_.ptr);
            if (try_mixed_ && solve_cudss_mixed(d_full_vals, d_rhs, d_sol, rtol, out_rel_res)) {
                last_used_mixed_ = true;
                return true;
            }
            if (!solve_cudss_fp64(d_rhs, d_sol)) return false;
            out_rel_res = compute_residual_ratio(d_full_vals, d_rhs, d_sol);
            return std::isfinite(out_rel_res);
        }

        const unsigned grid_nnz = static_cast<unsigned>((nnz_work_ + 255) / 256);
        k_gather_csr_vals_cmplx<<<grid_nnz, 256>>>(nnz_work_, d_map_.ptr, d_full_vals, d_vals64_.ptr);
        k_permute_vec_cmplx<<<grid_n, 256>>>(n_, d_perm_.ptr, d_rhs, d_prhs64_.ptr);

        if (try_mixed_ && solve_cusolver_mixed(d_full_vals, d_rhs, d_sol, rtol, out_rel_res)) {
            last_used_mixed_ = true;
            return true;
        }
        if (!solve_cusolver_fp64(d_sol)) return false;
        // Up to 2 FP64 iterative refinement passes for ill-conditioned LSCM meshes!
        out_rel_res = compute_residual_ratio(d_full_vals, d_rhs, d_sol);
        for (int ref = 0; ref < 2 && std::isfinite(out_rel_res) && out_rel_res > rtol; ++ref) {
            k_permute_vec_cmplx<<<grid_n, 256>>>(n_, d_perm_.ptr, d_res64_.ptr, d_prhs64_.ptr);
            if (cusolverSpZcsrcholSolve(cs_handle_, n_, d_prhs64_.ptr, d_psol64_.ptr,
                                        cs_info_, d_ws_.ptr) != CUSOLVER_STATUS_SUCCESS) break;
            k_unpermute_vec_cmplx<<<grid_n, 256>>>(n_, d_perm_.ptr, d_psol64_.ptr, d_ax64_.ptr);
            // d_sol += d_ax64_
            std::vector<cuDoubleComplex> hx(static_cast<size_t>(n_)), hdx(static_cast<size_t>(n_));
            cuda_chk(cudaMemcpy(hx.data(), d_sol, static_cast<size_t>(n_) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost), "D2H");
            d_ax64_.download(hdx.data(), static_cast<size_t>(n_));
            for (int i = 0; i < n_; ++i) { hx[static_cast<size_t>(i)].x += hdx[static_cast<size_t>(i)].x; hx[static_cast<size_t>(i)].y += hdx[static_cast<size_t>(i)].y; }
            cuda_chk(cudaMemcpy(d_sol, hx.data(), static_cast<size_t>(n_) * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice), "H2D");
            out_rel_res = compute_residual_ratio(d_full_vals, d_rhs, d_sol);
        }
        return std::isfinite(out_rel_res);
    }

    bool used_cudss() const noexcept { return use_cudss_; }
    bool used_mixed() const noexcept { return last_used_mixed_; }

private:
    int n_ = 0;
    int nnz_full_ = 0;
    int nnz_work_ = 0;
    bool try_mixed_ = false;
    bool use_cudss_ = false;
    bool last_used_mixed_ = false;
    bool c_fp64_ready_ = false;

    GpuBuf<int> d_full_ptr_, d_full_col_;
    GpuBuf<int> d_wptr_, d_wcol_, d_map_, d_perm_;
    GpuBuf<cuDoubleComplex> d_vals64_, d_prhs64_, d_psol64_, d_res64_, d_ax64_;
    GpuBuf<cuFloatComplex> d_vals32_, d_rhs32_, d_sol32_;
    GpuBuf<double> d_scale_, d_norms_;
    GpuBuf<uint8_t> d_ws_;

    CudssApi::Handle c_handle_ = nullptr;
    CudssApi::Config c_cfg_ = nullptr;
    CudssApi::Data c_data64_ = nullptr, c_data32_ = nullptr;
    CudssApi::Matrix c_a64_ = nullptr, c_x64_ = nullptr, c_b64_ = nullptr;
    CudssApi::Matrix c_a32_ = nullptr, c_x32_ = nullptr, c_b32_ = nullptr;

    cusolverSpHandle_t cs_handle_ = nullptr;
    cusparseMatDescr_t cs_descr_ = nullptr;
    csrcholInfo_t cs_info_ = nullptr;

    void cleanup_handles() {
        const auto& cudss = CudssApi::instance();
        if (use_cudss_ && cudss.available()) {
            if (c_a64_) { cudss.mat_destroy(c_a64_); c_a64_ = nullptr; }
            if (c_x64_) { cudss.mat_destroy(c_x64_); c_x64_ = nullptr; }
            if (c_b64_) { cudss.mat_destroy(c_b64_); c_b64_ = nullptr; }
            if (c_data64_) { cudss.data_destroy(c_handle_, c_data64_); c_data64_ = nullptr; }
            if (c_a32_) { cudss.mat_destroy(c_a32_); c_a32_ = nullptr; }
            if (c_x32_) { cudss.mat_destroy(c_x32_); c_x32_ = nullptr; }
            if (c_b32_) { cudss.mat_destroy(c_b32_); c_b32_ = nullptr; }
            if (c_data32_) { cudss.data_destroy(c_handle_, c_data32_); c_data32_ = nullptr; }
            if (c_cfg_) { cudss.config_destroy(c_cfg_); c_cfg_ = nullptr; }
            if (c_handle_) { cudss.destroy(c_handle_); c_handle_ = nullptr; }
        }
        if (cs_info_) { cusolverSpDestroyCsrcholInfo(cs_info_); cs_info_ = nullptr; }
        if (cs_descr_) { cusparseDestroyMatDescr(cs_descr_); cs_descr_ = nullptr; }
        if (cs_handle_) { cusolverSpDestroy(cs_handle_); cs_handle_ = nullptr; }
        use_cudss_ = false;
        c_fp64_ready_ = false;
    }

    bool exec_cudss(CudssApi::Data d, CudssApi::Matrix a, CudssApi::Matrix x, CudssApi::Matrix b, int phase) {
        const auto& cudss = CudssApi::instance();
        if (phase == CudssApi::kPhaseFactorization) {
            int zero = 0;
            if (cudss.data_set(c_handle_, d, CudssApi::kDataInfo, &zero, sizeof(zero)) != CudssApi::kSuccess)
                return false;
        }
        if (cudss.execute(c_handle_, phase, c_cfg_, d, a, x, b) != CudssApi::kSuccess) return false;
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) return false;
        int info = -1;
        size_t wr = 0;
        if (cudss.data_get(c_handle_, d, CudssApi::kDataInfo, &info, sizeof(info), &wr) != CudssApi::kSuccess)
            return false;
        return wr == sizeof(info) && info == 0;
    }

    void ensure_cudss_fp64() {
        if (c_fp64_ready_) return;
        const auto& cudss = CudssApi::instance();
        if (cudss.data_create(c_handle_, &c_data64_) != CudssApi::kSuccess ||
            cudss.mat_create_csr(&c_a64_, n_, n_, nnz_work_, d_wptr_.ptr, nullptr, d_wcol_.ptr, d_vals64_.ptr,
                                 CUDA_R_32I, CUDA_R_32I, CUDA_C_64F, CudssApi::kMtypeHpd,
                                 CudssApi::kMviewUpper, CudssApi::kBaseZero) != CudssApi::kSuccess ||
            cudss.mat_create_dn(&c_x64_, n_, 1, n_, d_psol64_.ptr, CUDA_C_64F, CudssApi::kLayoutColMajor) != CudssApi::kSuccess ||
            cudss.mat_create_dn(&c_b64_, n_, 1, n_, d_prhs64_.ptr, CUDA_C_64F, CudssApi::kLayoutColMajor) != CudssApi::kSuccess) {
            throw std::runtime_error("cuDSS HPD FP64 handle creation failed");
        }
        if (!exec_cudss(c_data64_, c_a64_, c_x64_, c_b64_, CudssApi::kPhaseAnalysis))
            throw std::runtime_error("cuDSS HPD FP64 analysis failed");
        c_fp64_ready_ = true;
    }

    void init_cudss(const std::vector<int>& fptr, const std::vector<int>& fcol) {
        use_cudss_ = true;
        std::vector<int> uptr(static_cast<size_t>(n_) + 1, 0), ucol, umap;
        ucol.reserve(static_cast<size_t>(nnz_full_ / 2 + n_));
        umap.reserve(static_cast<size_t>(nnz_full_ / 2 + n_));
        for (int i = 0; i < n_; ++i) {
            for (int k = fptr[static_cast<size_t>(i)]; k < fptr[static_cast<size_t>(i) + 1]; ++k) {
                if (fcol[static_cast<size_t>(k)] >= i) {
                    ucol.push_back(fcol[static_cast<size_t>(k)]);
                    umap.push_back(k);
                }
            }
            uptr[static_cast<size_t>(i) + 1] = static_cast<int>(ucol.size());
        }
        nnz_work_ = uptr.back();
        d_wptr_.upload(uptr.data(), uptr.size());
        d_wcol_.upload(ucol.data(), ucol.size());
        d_map_.upload(umap.data(), umap.size());
        d_vals64_.alloc(static_cast<size_t>(nnz_work_));
        d_prhs64_.alloc(static_cast<size_t>(n_));
        d_psol64_.alloc(static_cast<size_t>(n_));

        const auto& cudss = CudssApi::instance();
        if (cudss.create(&c_handle_) != CudssApi::kSuccess) throw std::runtime_error("cudssCreate failed");
        if (cudss.set_stream(c_handle_, nullptr) != CudssApi::kSuccess ||
            cudss.config_create(&c_cfg_) != CudssApi::kSuccess) {
            throw std::runtime_error("cuDSS HPD config/stream init failed");
        }
        if (const char* env = std::getenv("WF_CUDSS_DETERMINISTIC")) {
            if (std::strcmp(env, "1") == 0) {
                int det = 1;
                (void)cudss.config_set(c_cfg_, CudssApi::kConfigDeterministic, &det, sizeof(det));
            }
        }

        if (try_mixed_) {
            d_vals32_.alloc(static_cast<size_t>(nnz_work_));
            d_rhs32_.alloc(static_cast<size_t>(n_));
            d_sol32_.alloc(static_cast<size_t>(n_));
            const bool created32 =
                cudss.data_create(c_handle_, &c_data32_) == CudssApi::kSuccess &&
                cudss.mat_create_csr(&c_a32_, n_, n_, nnz_work_, d_wptr_.ptr, nullptr, d_wcol_.ptr, d_vals32_.ptr,
                                     CUDA_R_32I, CUDA_R_32I, CUDA_C_32F, CudssApi::kMtypeHpd,
                                     CudssApi::kMviewUpper, CudssApi::kBaseZero) == CudssApi::kSuccess &&
                cudss.mat_create_dn(&c_x32_, n_, 1, n_, d_sol32_.ptr, CUDA_C_32F, CudssApi::kLayoutColMajor) == CudssApi::kSuccess &&
                cudss.mat_create_dn(&c_b32_, n_, 1, n_, d_rhs32_.ptr, CUDA_C_32F, CudssApi::kLayoutColMajor) == CudssApi::kSuccess;
            if (!created32 || !exec_cudss(c_data32_, c_a32_, c_x32_, c_b32_, CudssApi::kPhaseAnalysis)) {
                try_mixed_ = false;
                ensure_cudss_fp64();
            }
        } else {
            ensure_cudss_fp64();
        }
    }

    void init_cusolver(const std::vector<int>& fptr, const std::vector<int>& fcol) {
        use_cudss_ = false;
        cusolver_chk(cusolverSpCreate(&cs_handle_), "cusolverSpCreate");
        cusparse_chk(cusparseCreateMatDescr(&cs_descr_), "createMatDescr");
        cusparseSetMatType(cs_descr_, CUSPARSE_MATRIX_TYPE_GENERAL);
        cusparseSetMatIndexBase(cs_descr_, CUSPARSE_INDEX_BASE_ZERO);

        std::vector<int> perm(static_cast<size_t>(n_));
        if (cusolverSpXcsrmetisndHost(cs_handle_, n_, nnz_full_, cs_descr_,
                                         fptr.data(), fcol.data(), nullptr, perm.data()) != CUSOLVER_STATUS_SUCCESS) {
            for (int i = 0; i < n_; ++i) perm[static_cast<size_t>(i)] = i;
        }
        std::vector<int> inv_p(static_cast<size_t>(n_));
        for (int i = 0; i < n_; ++i) inv_p[static_cast<size_t>(perm[static_cast<size_t>(i)])] = i;

        std::vector<int> pptr(static_cast<size_t>(n_) + 1, 0);
        std::vector<int> pcol(static_cast<size_t>(nnz_full_));
        std::vector<int> pmap(static_cast<size_t>(nnz_full_));
        std::vector<std::pair<int, int>> tmp;
        for (int new_i = 0; new_i < n_; ++new_i) {
            const int old_i = perm[static_cast<size_t>(new_i)];
            tmp.clear();
            for (int k = fptr[static_cast<size_t>(old_i)]; k < fptr[static_cast<size_t>(old_i) + 1]; ++k) {
                tmp.push_back({inv_p[static_cast<size_t>(fcol[static_cast<size_t>(k)])], k});
            }
            std::sort(tmp.begin(), tmp.end());
            int pos = pptr[static_cast<size_t>(new_i)];
            for (const auto& kv : tmp) {
                pcol[static_cast<size_t>(pos)] = kv.first;
                pmap[static_cast<size_t>(pos)] = kv.second;
                ++pos;
            }
            pptr[static_cast<size_t>(new_i) + 1] = pos;
        }
        nnz_work_ = nnz_full_;
        d_perm_.upload(perm.data(), perm.size());
        d_wptr_.upload(pptr.data(), pptr.size());
        d_wcol_.upload(pcol.data(), pcol.size());
        d_map_.upload(pmap.data(), pmap.size());
        d_vals64_.alloc(static_cast<size_t>(nnz_work_));
        d_prhs64_.alloc(static_cast<size_t>(n_));
        d_psol64_.alloc(static_cast<size_t>(n_));
        if (try_mixed_) {
            d_vals32_.alloc(static_cast<size_t>(nnz_work_));
            d_rhs32_.alloc(static_cast<size_t>(n_));
            d_sol32_.alloc(static_cast<size_t>(n_));
        }

        cusolver_chk(cusolverSpCreateCsrcholInfo(&cs_info_), "createCsrcholInfo");
        cusolver_chk(cusolverSpXcsrcholAnalysis(cs_handle_, n_, nnz_work_, cs_descr_,
                                                d_wptr_.ptr, d_wcol_.ptr, cs_info_), "XcsrcholAnalysis");
        size_t int_z = 0, ws_z = 0, int_c = 0, ws_c = 0;
        cusolver_chk(cusolverSpZcsrcholBufferInfo(cs_handle_, n_, nnz_work_, cs_descr_,
                                                  d_vals64_.ptr, d_wptr_.ptr, d_wcol_.ptr,
                                                  cs_info_, &int_z, &ws_z), "ZcsrcholBufferInfo");
        if (try_mixed_) {
            cusolver_chk(cusolverSpCcsrcholBufferInfo(cs_handle_, n_, nnz_work_, cs_descr_,
                                                      d_vals32_.ptr, d_wptr_.ptr, d_wcol_.ptr,
                                                      cs_info_, &int_c, &ws_c), "CcsrcholBufferInfo");
        }
        d_ws_.alloc(std::max<size_t>({ws_z, ws_c, 1024}));
    }

    double compute_residual_ratio(const cuDoubleComplex* d_full_vals, const cuDoubleComplex* d_rhs,
                                  const cuDoubleComplex* d_sol) {
        const unsigned grid_n = static_cast<unsigned>((n_ + 255) / 256);
        k_spmv_full_cmplx<<<grid_n, 256>>>(n_, d_full_ptr_.ptr, d_full_col_.ptr, d_full_vals, d_sol, d_ax64_.ptr);
        d_norms_.zero(2);
        k_res_norm_cmplx<<<grid_n, 256>>>(n_, d_rhs, d_ax64_.ptr, d_res64_.ptr, d_norms_.ptr, d_norms_.ptr + 1);
        double h[2] = {0.0, 0.0};
        d_norms_.download(h, 2);
        if (!std::isfinite(h[0]) || !std::isfinite(h[1])) return std::numeric_limits<double>::infinity();
        if (h[1] == 0.0) return 0.0;
        return std::sqrt(h[0] / h[1]);
    }

    bool solve_cudss_mixed(const cuDoubleComplex* d_full_vals, const cuDoubleComplex* d_rhs,
                           cuDoubleComplex* d_sol, double rtol, double& out_rel) {
        const unsigned grid_n = static_cast<unsigned>((n_ + 255) / 256);
        k_extract_diag_cmplx<<<grid_n, 256>>>(n_, d_wptr_.ptr, d_wcol_.ptr, d_vals64_.ptr, d_scale_.ptr);
        k_scale_cast_csr_cmplx<<<grid_n, 256>>>(n_, d_wptr_.ptr, d_wcol_.ptr, d_vals64_.ptr, d_scale_.ptr, d_vals32_.ptr);
        if (!exec_cudss(c_data32_, c_a32_, c_x32_, c_b32_, CudssApi::kPhaseFactorization)) return false;
        k_scale_vec_cmplx_to_f32<<<grid_n, 256>>>(n_, d_rhs, d_scale_.ptr, d_rhs32_.ptr);
        if (!exec_cudss(c_data32_, c_a32_, c_x32_, c_b32_, CudssApi::kPhaseSolve)) return false;
        cuda_chk(cudaMemset(d_sol, 0, static_cast<size_t>(n_) * sizeof(cuDoubleComplex)), "zero");
        k_accum_scaled_cmplx<<<grid_n, 256>>>(n_, d_sol32_.ptr, d_scale_.ptr, d_sol);
        for (int step = 0; step < 12; ++step) {
            out_rel = compute_residual_ratio(d_full_vals, d_rhs, d_sol);
            if (!std::isfinite(out_rel)) return false;
            if (out_rel <= rtol) return true;
            k_scale_vec_cmplx_to_f32<<<grid_n, 256>>>(n_, d_res64_.ptr, d_scale_.ptr, d_rhs32_.ptr);
            if (!exec_cudss(c_data32_, c_a32_, c_x32_, c_b32_, CudssApi::kPhaseSolve)) return false;
            k_accum_scaled_cmplx<<<grid_n, 256>>>(n_, d_sol32_.ptr, d_scale_.ptr, d_sol);
        }
        out_rel = compute_residual_ratio(d_full_vals, d_rhs, d_sol);
        return std::isfinite(out_rel) && out_rel <= rtol;
    }

    bool solve_cudss_fp64(const cuDoubleComplex* d_rhs, cuDoubleComplex* d_sol) {
        ensure_cudss_fp64();
        cuda_chk(cudaMemcpy(d_prhs64_.ptr, d_rhs, static_cast<size_t>(n_) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToDevice), "D2D");
        if (!exec_cudss(c_data64_, c_a64_, c_x64_, c_b64_, CudssApi::kPhaseFactorization)) return false;
        if (!exec_cudss(c_data64_, c_a64_, c_x64_, c_b64_, CudssApi::kPhaseSolve)) return false;
        cuda_chk(cudaMemcpy(d_sol, d_psol64_.ptr, static_cast<size_t>(n_) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToDevice), "D2D");
        return true;
    }

    bool solve_cusolver_mixed(const cuDoubleComplex* d_full_vals, const cuDoubleComplex* d_rhs,
                              cuDoubleComplex* d_sol, double rtol, double& out_rel) {
        const unsigned grid_n = static_cast<unsigned>((n_ + 255) / 256);
        k_extract_diag_cmplx<<<grid_n, 256>>>(n_, d_wptr_.ptr, d_wcol_.ptr, d_vals64_.ptr, d_scale_.ptr);
        k_scale_cast_csr_cmplx<<<grid_n, 256>>>(n_, d_wptr_.ptr, d_wcol_.ptr, d_vals64_.ptr, d_scale_.ptr, d_vals32_.ptr);
        if (cusolverSpCcsrcholFactor(cs_handle_, n_, nnz_work_, cs_descr_,
                                     d_vals32_.ptr, d_wptr_.ptr, d_wcol_.ptr,
                                     cs_info_, d_ws_.ptr) != CUSOLVER_STATUS_SUCCESS) return false;
        int sing = -1;
        cusolverSpCcsrcholZeroPivot(cs_handle_, cs_info_, 1e-12f, &sing);
        if (sing >= 0) return false;

        k_scale_vec_cmplx_to_f32<<<grid_n, 256>>>(n_, d_prhs64_.ptr, d_scale_.ptr, d_rhs32_.ptr);
        if (cusolverSpCcsrcholSolve(cs_handle_, n_, d_rhs32_.ptr, d_sol32_.ptr,
                                    cs_info_, d_ws_.ptr) != CUSOLVER_STATUS_SUCCESS) return false;
        d_psol64_.zero(static_cast<size_t>(n_));
        k_accum_scaled_cmplx<<<grid_n, 256>>>(n_, d_sol32_.ptr, d_scale_.ptr, d_psol64_.ptr);
        k_unpermute_vec_cmplx<<<grid_n, 256>>>(n_, d_perm_.ptr, d_psol64_.ptr, d_sol);

        for (int step = 0; step < 12; ++step) {
            out_rel = compute_residual_ratio(d_full_vals, d_rhs, d_sol);
            if (!std::isfinite(out_rel)) return false;
            if (out_rel <= rtol) return true;
            k_permute_vec_cmplx<<<grid_n, 256>>>(n_, d_perm_.ptr, d_res64_.ptr, d_prhs64_.ptr);
            k_scale_vec_cmplx_to_f32<<<grid_n, 256>>>(n_, d_prhs64_.ptr, d_scale_.ptr, d_rhs32_.ptr);
            if (cusolverSpCcsrcholSolve(cs_handle_, n_, d_rhs32_.ptr, d_sol32_.ptr,
                                        cs_info_, d_ws_.ptr) != CUSOLVER_STATUS_SUCCESS) return false;
            k_accum_scaled_cmplx<<<grid_n, 256>>>(n_, d_sol32_.ptr, d_scale_.ptr, d_psol64_.ptr);
            k_unpermute_vec_cmplx<<<grid_n, 256>>>(n_, d_perm_.ptr, d_psol64_.ptr, d_sol);
        }
        out_rel = compute_residual_ratio(d_full_vals, d_rhs, d_sol);
        return std::isfinite(out_rel) && out_rel <= rtol;
    }

    bool solve_cusolver_fp64(cuDoubleComplex* d_sol) {
        const unsigned grid_n = static_cast<unsigned>((n_ + 255) / 256);
        if (cusolverSpZcsrcholFactor(cs_handle_, n_, nnz_work_, cs_descr_,
                                     d_vals64_.ptr, d_wptr_.ptr, d_wcol_.ptr,
                                     cs_info_, d_ws_.ptr) != CUSOLVER_STATUS_SUCCESS) return false;
        int sing = -1;
        cusolverSpZcsrcholZeroPivot(cs_handle_, cs_info_, 1e-18, &sing);
        if (sing >= 0) return false;
        if (cusolverSpZcsrcholSolve(cs_handle_, n_, d_prhs64_.ptr, d_psol64_.ptr,
                                    cs_info_, d_ws_.ptr) != CUSOLVER_STATUS_SUCCESS) return false;
        k_unpermute_vec_cmplx<<<grid_n, 256>>>(n_, d_perm_.ptr, d_psol64_.ptr, d_sol);
        return true;
    }
};

}  // namespace wf::surface_cuda
