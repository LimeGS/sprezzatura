#include "factor.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cudss.h>
#include <nvrtc.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace wf::slim_probe {
namespace {

void check(cudssStatus_t status, const char* name) {
    if (status != CUDSS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(name) + " failed with cuDSS status " + std::to_string(int(status)));
}
void check_cuda(cudaError_t code, const char* name) {
    if (code != cudaSuccess)
        throw std::runtime_error(std::string(name) + " CUDA error: " + cudaGetErrorString(code));
}
void check_cu(CUresult code, const char* name) {
    if (code != CUDA_SUCCESS)
        throw std::runtime_error(std::string(name) + " driver error " + std::to_string(int(code)));
}
void check_nvrtc(nvrtcResult code, const char* name) {
    if (code != NVRTC_SUCCESS)
        throw std::runtime_error(std::string(name) + " NVRTC error: " + nvrtcGetErrorString(code));
}

constexpr char kMixedIrKernels[] = R"wf_ir(
extern "C" {

// Extract inverse square-root diagonal scaling s[i] = 1 / sqrt(max(A_ii, 1e-30)).
// In upper-triangular CSR, A_ii is the first entry of row i (cols[ptr[i]] == i).
__global__ void ir_extract_diag_scale(int n, const int* ptr, const int* cols,
                                      const double* vals, double* inv_sqrt_d) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    double d = 1.0;
    for (int k = ptr[i]; k < ptr[i + 1]; ++k) {
        if (cols[k] == i) { d = vals[k]; break; }
    }
    inv_sqrt_d[i] = (d > 1e-30) ? rsqrt(d) : 1.0;
}

// Compute diagonally scaled FP32 upper-CSR values: A_s(i, j) = float(s[i] * A(i, j) * s[j]).
__global__ void ir_scale_cast_csr(int n, const int* ptr, const int* cols,
                                  const double* vals64, const double* s, float* vals32) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    double si = s[i];
    for (int k = ptr[i]; k < ptr[i + 1]; ++k) {
        vals32[k] = static_cast<float>(si * vals64[k] * s[cols[k]]);
    }
}

__global__ void ir_scale_vec_to_f32(int n, const double* src, const double* s, float* dst) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) dst[i] = static_cast<float>(src[i] * s[i]);
}

__global__ void ir_accum_scaled_f32_to_f64(int n, const float* dx32, const double* s, double* x64) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) x64[i] += static_cast<double>(dx32[i]) * s[i];
}

__global__ void ir_zero_f64(int n, double* v) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) v[i] = 0.0;
}

// Exact FP64 symmetric upper-CSR SpMV: y = A * x (accumulates both upper and strict lower).
__global__ void ir_spmv_sym_upper_f64(int n, const int* ptr, const int* cols,
                                      const double* vals, const double* x, double* y) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    double xi = x[i];
    double sum = 0.0;
    for (int k = ptr[i]; k < ptr[i + 1]; ++k) {
        int j = cols[k];
        double aij = vals[k];
        sum += aij * x[j];
        if (j > i) atomicAdd(&y[j], aij * xi);
    }
    atomicAdd(&y[i], sum);
}

// r = b - y, and block-reduce ||r||^2 and ||b||^2.
__global__ void ir_residual_and_norm(int n, const double* b, const double* y,
                                     double* r, double* out_r2, double* out_b2) {
    __shared__ double sr[256];
    __shared__ double sb[256];
    int lane = threadIdx.x;
    int i = blockDim.x * blockIdx.x + lane;
    double rv = 0.0, bv = 0.0;
    if (i < n) {
        bv = b[i];
        rv = bv - y[i];
        r[i] = rv;
    }
    sr[lane] = rv * rv;
    sb[lane] = bv * bv;
    __syncthreads();
    for (int sp = 128; sp > 0; sp >>= 1) {
        if (lane < sp) {
            sr[lane] += sr[lane + sp];
            sb[lane] += sb[lane + sp];
        }
        __syncthreads();
    }
    if (lane == 0) {
        atomicAdd(out_r2, sr[0]);
        atomicAdd(out_b2, sb[0]);
    }
}

} // extern "C"
)wf_ir";

struct IrModule {
    CUmodule mod = nullptr;
    CUfunction extract_diag{}, scale_cast{}, scale_vec{}, accum_dx{}, zero_f64{}, spmv_sym{}, res_norm{};

    ~IrModule() {
        if (mod) cuModuleUnload(mod);
    }

    void load() {
        int dev = 0;
        cudaDeviceProp props{};
        check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
        check_cuda(cudaGetDeviceProperties(&props, dev), "cudaGetDeviceProperties");
        const int sm = 10 * props.major + props.minor;

        static std::mutex mtx;
        static std::map<int, std::shared_ptr<const std::vector<char>>> cache;
        std::shared_ptr<const std::vector<char>> cubin;
        {
            std::lock_guard<std::mutex> lock(mtx);
            auto& slot = cache[sm];
            if (!slot) {
                nvrtcProgram prog = nullptr;
                check_nvrtc(nvrtcCreateProgram(&prog, kMixedIrKernels, "ir_kernels.cu", 0, nullptr, nullptr),
                            "nvrtcCreateProgram");
                const std::string arch = "--gpu-architecture=sm_" + std::to_string(sm);
                const char* opts[] = {"--std=c++11", "--fmad=false", arch.c_str()};
                const nvrtcResult res = nvrtcCompileProgram(prog, 3, opts);
                if (res != NVRTC_SUCCESS) {
                    size_t sz = 0;
                    nvrtcGetProgramLogSize(prog, &sz);
                    std::vector<char> log(sz + 1, '\0');
                    nvrtcGetProgramLog(prog, log.data());
                    nvrtcDestroyProgram(&prog);
                    throw std::runtime_error(std::string("IR NVRTC compile failed: ") + log.data());
                }
                size_t sz = 0;
                check_nvrtc(nvrtcGetCUBINSize(prog, &sz), "nvrtcGetCUBINSize");
                auto blob = std::make_shared<std::vector<char>>(sz);
                check_nvrtc(nvrtcGetCUBIN(prog, blob->data()), "nvrtcGetCUBIN");
                nvrtcDestroyProgram(&prog);
                slot = std::move(blob);
            }
            cubin = slot;
        }
        check_cu(cuModuleLoadData(&mod, cubin->data()), "cuModuleLoadData");
        check_cu(cuModuleGetFunction(&extract_diag, mod, "ir_extract_diag_scale"), "get ir_extract_diag_scale");
        check_cu(cuModuleGetFunction(&scale_cast, mod, "ir_scale_cast_csr"), "get ir_scale_cast_csr");
        check_cu(cuModuleGetFunction(&scale_vec, mod, "ir_scale_vec_to_f32"), "get ir_scale_vec_to_f32");
        check_cu(cuModuleGetFunction(&accum_dx, mod, "ir_accum_scaled_f32_to_f64"), "get ir_accum_scaled_f32_to_f64");
        check_cu(cuModuleGetFunction(&zero_f64, mod, "ir_zero_f64"), "get ir_zero_f64");
        check_cu(cuModuleGetFunction(&spmv_sym, mod, "ir_spmv_sym_upper_f64"), "get ir_spmv_sym_upper_f64");
        check_cu(cuModuleGetFunction(&res_norm, mod, "ir_residual_and_norm"), "get ir_residual_and_norm");
    }

    template <class... Args>
    void launch(CUfunction fn, int count, Args... args) {
        if (count <= 0) return;
        const unsigned grid = static_cast<unsigned>((count + 255) / 256);
        void* params[] = {&count, &args...};
        check_cu(cuLaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr), "cuLaunchKernel");
    }
};

bool resolve_use_mixed(FactorPrecision requested) {
    if (requested == FactorPrecision::FP64) return false;
    if (requested == FactorPrecision::MixedFP32FP64) return true;
    if (const char* env = std::getenv("WF_CUDSS_PRECISION")) {
        if (std::strcmp(env, "fp64") == 0) return false;
        if (std::strcmp(env, "mixed") == 0) return true;
    }
    // Auto: use FP32-factor + FP64-IR on consumer/workstation GPUs with >=16x FP32:FP64 ratio
    // (e.g. RTX 5090 / RTX PRO 6000 Blackwell 1:64, RTX 4090 1:64, GTX 1660 1:32),
    // and pure FP64 on datacenter 1:2 FP64 GPUs (A100, H100, B200).
    int dev = 0;
    int ratio = 2;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, dev);
    }
    return ratio >= 16;
}

}  // namespace

struct Factor::State {
    int n = 0;
    int nnz = 0;
    int* d_ptr = nullptr;
    int* d_cols = nullptr;
    double* d_vals64 = nullptr;
    double* d_rhs64 = nullptr;
    double* d_sol64 = nullptr;

    bool try_mixed = false;
    bool last_used_mixed = false;
    bool fp64_analyzed = false;

    // FP64 cuDSS path
    cudssHandle_t handle = nullptr;
    cudssConfig_t config = nullptr;
    cudssData_t data64 = nullptr;
    cudssMatrix_t a64 = nullptr, x64 = nullptr, b64 = nullptr;

    // Mixed FP32-factor / FP64-IR path
    cudssData_t data32 = nullptr;
    cudssMatrix_t a32 = nullptr, x32 = nullptr, b32 = nullptr;
    float* d_vals32 = nullptr;
    float* d_rhs32 = nullptr;
    float* d_sol32 = nullptr;
    double* d_scale = nullptr;
    double* d_res64 = nullptr;
    double* d_ax64 = nullptr;
    double* d_norms = nullptr; // [r2, b2]
    IrModule ir;

    ~State() {
        if (a64) cudssMatrixDestroy(a64);
        if (x64) cudssMatrixDestroy(x64);
        if (b64) cudssMatrixDestroy(b64);
        if (data64) cudssDataDestroy(handle, data64);
        if (a32) cudssMatrixDestroy(a32);
        if (x32) cudssMatrixDestroy(x32);
        if (b32) cudssMatrixDestroy(b32);
        if (data32) cudssDataDestroy(handle, data32);
        if (config) cudssConfigDestroy(config);
        if (handle) cudssDestroy(handle);
        if (d_vals32) cudaFree(d_vals32);
        if (d_rhs32) cudaFree(d_rhs32);
        if (d_sol32) cudaFree(d_sol32);
        if (d_scale) cudaFree(d_scale);
        if (d_res64) cudaFree(d_res64);
        if (d_ax64) cudaFree(d_ax64);
        if (d_norms) cudaFree(d_norms);
    }

    bool execute_checked(cudssData_t d, cudssMatrix_t a, cudssMatrix_t x, cudssMatrix_t b,
                         cudssPhase_t phase, bool throw_on_fail) {
        const cudssStatus_t st = cudssExecute(handle, phase, config, d, a, x, b);
        if (st != CUDSS_STATUS_SUCCESS) {
            if (throw_on_fail) check(st, "execute");
            return false;
        }
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
            if (throw_on_fail) throw std::runtime_error("cuDSS stream failed");
            return false;
        }
        int info = -1;
        size_t written = 0;
        const cudssStatus_t st2 = cudssDataGet(handle, d, CUDSS_DATA_INFO, &info, sizeof(info), &written);
        if (st2 != CUDSS_STATUS_SUCCESS || written != sizeof(info) || info != 0) {
            if (throw_on_fail)
                throw std::runtime_error("cuDSS numerical failure at phase " + std::to_string(int(phase)));
            return false;
        }
        return true;
    }

    void ensure_fp64_ready() {
        if (fp64_analyzed) return;
        check(cudssDataCreate(handle, &data64), "data64");
        check(cudssMatrixCreateCsr(&a64, n, n, nnz, d_ptr, nullptr, d_cols, d_vals64,
                                   CUDA_R_32I, CUDA_R_32I, CUDA_R_64F, CUDSS_MTYPE_SPD,
                                   CUDSS_MVIEW_UPPER, CUDSS_BASE_ZERO), "matrix64");
        check(cudssMatrixCreateDn(&x64, n, 1, n, d_sol64, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR), "sol64");
        check(cudssMatrixCreateDn(&b64, n, 1, n, d_rhs64, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR), "rhs64");
        execute_checked(data64, a64, x64, b64, CUDSS_PHASE_ANALYSIS, true);
        fp64_analyzed = true;
    }

    bool solve_mixed_ir() {
        // 1. Symmetric diagonal equilibration s[i] = 1/sqrt(A_ii) + cast scaled A to FP32.
        ir.launch(ir.extract_diag, n, d_ptr, d_cols, d_vals64, d_scale);
        ir.launch(ir.scale_cast, n, d_ptr, d_cols, d_vals64, d_scale, d_vals32);
        ir.launch(ir.scale_vec, n, d_rhs64, d_scale, d_rhs32);

        // 2. FP32 factorization & initial solve (up to 64x faster on RTX 5090 / PRO 6000!).
        if (!execute_checked(data32, a32, x32, b32, CUDSS_PHASE_FACTORIZATION, false)) return false;
        if (!execute_checked(data32, a32, x32, b32, CUDSS_PHASE_SOLVE, false)) return false;

        // 3. Accumulate initial solution in FP64: x64 = s * float64(x32).
        ir.launch(ir.zero_f64, n, d_sol64);
        ir.launch(ir.accum_dx, n, d_sol32, d_scale, d_sol64);

        // 4. FP64 Iterative Refinement: converge to exact ||b - A*x||_2 <= 1e-11 * ||b||_2!
        constexpr int kMaxIrSteps = 6;
        for (int step = 0; step < kMaxIrSteps; ++step) {
            ir.launch(ir.zero_f64, n, d_ax64);
            ir.launch(ir.spmv_sym, n, d_ptr, d_cols, d_vals64, d_sol64, d_ax64);
            check_cuda(cudaMemset(d_norms, 0, 2 * sizeof(double)), "memset norms");
            ir.launch(ir.res_norm, n, d_rhs64, d_ax64, d_res64, d_norms, d_norms + 1);
            double h_norms[2] = {0.0, 0.0};
            check_cuda(cudaMemcpy(h_norms, d_norms, 2 * sizeof(double), cudaMemcpyDeviceToHost), "copy norms");
            const double r2 = h_norms[0];
            const double b2 = h_norms[1];
            if (!std::isfinite(r2) || !std::isfinite(b2)) return false;
            if (b2 == 0.0 || r2 <= 1e-22 * b2) return true;

            // Cast scaled FP64 residual -> FP32, triangular solve with cached FP32 factors, accumulate in FP64.
            ir.launch(ir.scale_vec, n, d_res64, d_scale, d_rhs32);
            if (!execute_checked(data32, a32, x32, b32, CUDSS_PHASE_SOLVE, false)) return false;
            ir.launch(ir.accum_dx, n, d_sol32, d_scale, d_sol64);
        }
        // Final residual verification after last correction.
        ir.launch(ir.zero_f64, n, d_ax64);
        ir.launch(ir.spmv_sym, n, d_ptr, d_cols, d_vals64, d_sol64, d_ax64);
        check_cuda(cudaMemset(d_norms, 0, 2 * sizeof(double)), "memset norms");
        ir.launch(ir.res_norm, n, d_rhs64, d_ax64, d_res64, d_norms, d_norms + 1);
        double h_norms[2] = {0.0, 0.0};
        check_cuda(cudaMemcpy(h_norms, d_norms, 2 * sizeof(double), cudaMemcpyDeviceToHost), "copy norms");
        return std::isfinite(h_norms[0]) && std::isfinite(h_norms[1]) &&
               (h_norms[1] == 0.0 || h_norms[0] <= 1e-20 * h_norms[1]);
    }
};

Factor::Factor(int n, int nnz, int* ptr, int* cols, double* values, double* rhs, double* solution,
               FactorPrecision precision)
    : state(std::make_unique<State>()) {
    auto& f = *state;
    f.n = n;
    f.nnz = nnz;
    f.d_ptr = ptr;
    f.d_cols = cols;
    f.d_vals64 = values;
    f.d_rhs64 = rhs;
    f.d_sol64 = solution;
    f.try_mixed = resolve_use_mixed(precision);

    check(cudssCreate(&f.handle), "create");
    check(cudssSetStream(f.handle, nullptr), "stream");
    check(cudssConfigCreate(&f.config), "config");
    int deterministic = 1;
    check(cudssConfigSet(f.config, CUDSS_CONFIG_DETERMINISTIC_MODE, &deterministic, sizeof(deterministic)),
          "deterministic mode");

    if (f.try_mixed) {
        f.ir.load();
        check_cuda(cudaMalloc(&f.d_vals32, static_cast<size_t>(nnz) * sizeof(float)), "malloc vals32");
        check_cuda(cudaMalloc(&f.d_rhs32, static_cast<size_t>(n) * sizeof(float)), "malloc rhs32");
        check_cuda(cudaMalloc(&f.d_sol32, static_cast<size_t>(n) * sizeof(float)), "malloc sol32");
        check_cuda(cudaMalloc(&f.d_scale, static_cast<size_t>(n) * sizeof(double)), "malloc scale");
        check_cuda(cudaMalloc(&f.d_res64, static_cast<size_t>(n) * sizeof(double)), "malloc res64");
        check_cuda(cudaMalloc(&f.d_ax64, static_cast<size_t>(n) * sizeof(double)), "malloc ax64");
        check_cuda(cudaMalloc(&f.d_norms, 2 * sizeof(double)), "malloc norms");

        check(cudssDataCreate(f.handle, &f.data32), "data32");
        check(cudssMatrixCreateCsr(&f.a32, n, n, nnz, ptr, nullptr, cols, f.d_vals32,
                                   CUDA_R_32I, CUDA_R_32I, CUDA_R_32F, CUDSS_MTYPE_SPD,
                                   CUDSS_MVIEW_UPPER, CUDSS_BASE_ZERO), "matrix32");
        check(cudssMatrixCreateDn(&f.x32, n, 1, n, f.d_sol32, CUDA_R_32F, CUDSS_LAYOUT_COL_MAJOR), "sol32");
        check(cudssMatrixCreateDn(&f.b32, n, 1, n, f.d_rhs32, CUDA_R_32F, CUDSS_LAYOUT_COL_MAJOR), "rhs32");
        if (!f.execute_checked(f.data32, f.a32, f.x32, f.b32, CUDSS_PHASE_ANALYSIS, false)) {
            f.try_mixed = false;
            f.ensure_fp64_ready();
        }
    } else {
        f.ensure_fp64_ready();
    }
}

Factor::~Factor() = default;

void Factor::solve() {
    if (state->try_mixed && state->solve_mixed_ir()) {
        state->last_used_mixed = true;
        return;
    }
    state->last_used_mixed = false;
    state->ensure_fp64_ready();
    state->execute_checked(state->data64, state->a64, state->x64, state->b64, CUDSS_PHASE_FACTORIZATION, true);
    state->execute_checked(state->data64, state->a64, state->x64, state->b64, CUDSS_PHASE_SOLVE, true);
}

bool Factor::used_mixed_precision() const noexcept {
    return state && state->last_used_mixed;
}

}  // namespace wf::slim_probe
