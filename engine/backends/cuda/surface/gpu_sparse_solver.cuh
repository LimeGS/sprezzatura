#pragma once

// Unified GPU Sparse Direct Solver for libwf_surface_cuda.so:
//   - Dynamically loads libcudss.so (cuDSS 0.5+/1.x) at runtime when installed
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

    // Enum constants matching cuDSS 0.5+ / 1.x stable C ABI.
    static constexpr int kSuccess = 0;
    static constexpr int kConfigDeterministic = 8;
    static constexpr int kDataInfo = 0;
    static constexpr int kMtypeSpd = 2;
    static constexpr int kMtypeHpd = 4;
    static constexpr int kMviewUpper = 1;
    static constexpr int kBaseZero = 0;
    static constexpr int kLayoutColMajor = 0;
    static constexpr int kPhaseAnalysis = 1;
    static constexpr int kPhaseFactorization = 2;
    static constexpr int kPhaseSolve = 4;

    void* lib = nullptr;
    int (*create)(Handle*) = nullptr;
    int (*destroy)(Handle) = nullptr;
    int (*set_stream)(Handle, cudaStream_t) = nullptr;
    int (*config_create)(Config*) = nullptr;
    int (*config_destroy)(Config) = nullptr;
    int (*config_set)(Config, int, void*, size_t) = nullptr;
    int (*data_create)(Handle, Data*) = nullptr;
    int (*data_destroy)(Handle, Data) = nullptr;
    int (*data_get)(Handle, Data, int, void*, size_t, size_t*) = nullptr;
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
                load_sym(a.create, "cudssCreate") &&
                load_sym(a.destroy, "cudssDestroy") &&
                load_sym(a.set_stream, "cudssSetStream") &&
                load_sym(a.config_create, "cudssConfigCreate") &&
                load_sym(a.config_destroy, "cudssConfigDestroy") &&
                load_sym(a.config_set, "cudssConfigSet") &&
                load_sym(a.data_create, "cudssDataCreate") &&
                load_sym(a.data_destroy, "cudssDataDestroy") &&
                load_sym(a.data_get, "cudssDataGet") &&
                load_sym(a.mat_create_csr, "cudssMatrixCreateCsr") &&
                load_sym(a.mat_create_dn, "cudssMatrixCreateDn") &&
                load_sym(a.mat_destroy, "cudssMatrixDestroy") &&
                load_sym(a.execute, "cudssExecute");
            if (!ok) {
                dlclose(a.lib);
                a.lib = nullptr;
            }
            return a;
        }();
        return api;
    }
};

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
// GpuRealSpdSolver: Full-symmetric CSR input (sorted columns per row).
// Supports cuDSS (upper view extracted automatically) + cusolverSp (METIS ND)
// with FP32-factor + FP64-IR and automatic exact FP64 fallback!
// ============================================================================
class GpuRealSpdSolver {
public:
    GpuRealSpdSolver(int n, const std::vector<int>& h_full_ptr, const std::vector<int>& h_full_col,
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
        if (cudss.available()) {
            init_cudss(h_full_ptr, h_full_col);
        } else {
            init_cusolver(h_full_ptr, h_full_col);
        }
    }

    ~GpuRealSpdSolver() {
        const auto& cudss = CudssApi::instance();
        if (use_cudss_ && cudss.available()) {
            if (c_a64_) cudss.mat_destroy(c_a64_);
            if (c_x64_) cudss.mat_destroy(c_x64_);
            if (c_b64_) cudss.mat_destroy(c_b64_);
            if (c_data64_) cudss.data_destroy(c_handle_, c_data64_);
            if (c_a32_) cudss.mat_destroy(c_a32_);
            if (c_x32_) cudss.mat_destroy(c_x32_);
            if (c_b32_) cudss.mat_destroy(c_b32_);
            if (c_data32_) cudss.data_destroy(c_handle_, c_data32_);
            if (c_cfg_) cudss.config_destroy(c_cfg_);
            if (c_handle_) cudss.destroy(c_handle_);
        }
        if (cs_info_) cusolverSpDestroyCsrcholInfo(cs_info_);
        if (cs_descr_) cusparseDestroyMatDescr(cs_descr_);
        if (cs_handle_) cusolverSpDestroy(cs_handle_);
    }

    // Factor matrix (full CSR values on GPU) and solve A * x = b (both on GPU).
    bool factor_and_solve(const double* d_full_vals, const double* d_rhs, double* d_sol,
                          double rtol = 1e-10) {
        const unsigned grid_n = static_cast<unsigned>((n_ + 255) / 256);
        last_used_mixed_ = false;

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
    }

    // Solve an additional RHS reusing the already-computed factors!
    bool solve_rhs(const double* d_full_vals, const double* d_rhs, double* d_sol,
                   double rtol = 1e-10) {
        const unsigned grid_n = static_cast<unsigned>((n_ + 255) / 256);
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
    GpuBuf<double> d_vals64_, d_prhs64_, d_psol64_, d_scale_, d_res64_, d_ax64_, d_norms_;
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

    bool exec_cudss(CudssApi::Data d, CudssApi::Matrix a, CudssApi::Matrix x, CudssApi::Matrix b, int phase) {
        const auto& cudss = CudssApi::instance();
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
        cudss.data_create(c_handle_, &c_data64_);
        cudss.mat_create_csr(&c_a64_, n_, n_, nnz_work_, d_wptr_.ptr, nullptr, d_wcol_.ptr, d_vals64_.ptr,
                             CUDA_R_32I, CUDA_R_32I, CUDA_R_64F, CudssApi::kMtypeSpd,
                             CudssApi::kMviewUpper, CudssApi::kBaseZero);
        cudss.mat_create_dn(&c_x64_, n_, 1, n_, d_psol64_.ptr, CUDA_R_64F, CudssApi::kLayoutColMajor);
        cudss.mat_create_dn(&c_b64_, n_, 1, n_, d_prhs64_.ptr, CUDA_R_64F, CudssApi::kLayoutColMajor);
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
        cudss.set_stream(c_handle_, nullptr);
        cudss.config_create(&c_cfg_);
        int det = 1;
        cudss.config_set(c_cfg_, CudssApi::kConfigDeterministic, &det, sizeof(det));

        if (try_mixed_) {
            d_vals32_.alloc(static_cast<size_t>(nnz_work_));
            d_rhs32_.alloc(static_cast<size_t>(n_));
            d_sol32_.alloc(static_cast<size_t>(n_));
            cudss.data_create(c_handle_, &c_data32_);
            cudss.mat_create_csr(&c_a32_, n_, n_, nnz_work_, d_wptr_.ptr, nullptr, d_wcol_.ptr, d_vals32_.ptr,
                                 CUDA_R_32I, CUDA_R_32I, CUDA_R_32F, CudssApi::kMtypeSpd,
                                 CudssApi::kMviewUpper, CudssApi::kBaseZero);
            cudss.mat_create_dn(&c_x32_, n_, 1, n_, d_sol32_.ptr, CUDA_R_32F, CudssApi::kLayoutColMajor);
            cudss.mat_create_dn(&c_b32_, n_, 1, n_, d_rhs32_.ptr, CUDA_R_32F, CudssApi::kLayoutColMajor);
            if (!exec_cudss(c_data32_, c_a32_, c_x32_, c_b32_, CudssApi::kPhaseAnalysis)) {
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
        if (cudss.available()) {
            init_cudss(h_full_ptr, h_full_col);
        } else {
            init_cusolver(h_full_ptr, h_full_col);
        }
    }

    ~GpuHermitianSpdSolver() {
        const auto& cudss = CudssApi::instance();
        if (use_cudss_ && cudss.available()) {
            if (c_a64_) cudss.mat_destroy(c_a64_);
            if (c_x64_) cudss.mat_destroy(c_x64_);
            if (c_b64_) cudss.mat_destroy(c_b64_);
            if (c_data64_) cudss.data_destroy(c_handle_, c_data64_);
            if (c_a32_) cudss.mat_destroy(c_a32_);
            if (c_x32_) cudss.mat_destroy(c_x32_);
            if (c_b32_) cudss.mat_destroy(c_b32_);
            if (c_data32_) cudss.data_destroy(c_handle_, c_data32_);
            if (c_cfg_) cudss.config_destroy(c_cfg_);
            if (c_handle_) cudss.destroy(c_handle_);
        }
        if (cs_info_) cusolverSpDestroyCsrcholInfo(cs_info_);
        if (cs_descr_) cusparseDestroyMatDescr(cs_descr_);
        if (cs_handle_) cusolverSpDestroy(cs_handle_);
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

    bool exec_cudss(CudssApi::Data d, CudssApi::Matrix a, CudssApi::Matrix x, CudssApi::Matrix b, int phase) {
        const auto& cudss = CudssApi::instance();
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
        cudss.data_create(c_handle_, &c_data64_);
        cudss.mat_create_csr(&c_a64_, n_, n_, nnz_work_, d_wptr_.ptr, nullptr, d_wcol_.ptr, d_vals64_.ptr,
                             CUDA_R_32I, CUDA_R_32I, CUDA_C_64F, CudssApi::kMtypeHpd,
                             CudssApi::kMviewUpper, CudssApi::kBaseZero);
        cudss.mat_create_dn(&c_x64_, n_, 1, n_, d_psol64_.ptr, CUDA_C_64F, CudssApi::kLayoutColMajor);
        cudss.mat_create_dn(&c_b64_, n_, 1, n_, d_prhs64_.ptr, CUDA_C_64F, CudssApi::kLayoutColMajor);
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
        cudss.set_stream(c_handle_, nullptr);
        cudss.config_create(&c_cfg_);
        int det = 1;
        cudss.config_set(c_cfg_, CudssApi::kConfigDeterministic, &det, sizeof(det));

        if (try_mixed_) {
            d_vals32_.alloc(static_cast<size_t>(nnz_work_));
            d_rhs32_.alloc(static_cast<size_t>(n_));
            d_sol32_.alloc(static_cast<size_t>(n_));
            cudss.data_create(c_handle_, &c_data32_);
            cudss.mat_create_csr(&c_a32_, n_, n_, nnz_work_, d_wptr_.ptr, nullptr, d_wcol_.ptr, d_vals32_.ptr,
                                 CUDA_R_32I, CUDA_R_32I, CUDA_C_32F, CudssApi::kMtypeHpd,
                                 CudssApi::kMviewUpper, CudssApi::kBaseZero);
            cudss.mat_create_dn(&c_x32_, n_, 1, n_, d_sol32_.ptr, CUDA_C_32F, CudssApi::kLayoutColMajor);
            cudss.mat_create_dn(&c_b32_, n_, 1, n_, d_rhs32_.ptr, CUDA_C_32F, CudssApi::kLayoutColMajor);
            if (!exec_cudss(c_data32_, c_a32_, c_x32_, c_b32_, CudssApi::kPhaseAnalysis)) {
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
