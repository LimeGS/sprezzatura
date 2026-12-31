// Fibre-Aligned SLIM + Real Poisson seed on cuDSS (reuses wf_cudss Factor with
// optional diagonal-scaled FP32-factor / FP64-refined iterative refinement).
#include "factor.hpp"
#include "fibre_stop.hpp"
#include "wf/surface_cuda.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <nvrtc.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void chk_cuda(cudaError_t c, const char* what) {
    if (c != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(c));
}
void chk_cu(CUresult c, const char* what) {
    if (c != CUDA_SUCCESS) throw std::runtime_error(std::string(what) + " driver err " + std::to_string(int(c)));
}
void chk_nvrtc(nvrtcResult c, const char* what) {
    if (c != NVRTC_SUCCESS) throw std::runtime_error(std::string(what) + ": " + nvrtcGetErrorString(c));
}

constexpr char kFibreSlimKernels[] = R"wf_fa(
#define WF_INF (__longlong_as_double(0x7ff0000000000000LL))
extern "C" {

__device__ void fa_jac(int f, const int* faces, const double* grad, const double* uv,
                       double& a, double& b, double& c, double& d) {
    a = b = c = d = 0.0;
    for (int k = 0; k < 3; ++k) {
        int v = faces[3 * f + k];
        double gx = grad[6 * f + 2 * k];
        double gy = grad[6 * f + 2 * k + 1];
        double ux = uv[2 * v];
        double uy = uv[2 * v + 1];
        a += gx * ux; b += gy * ux;
        c += gx * uy; d += gy * uy;
    }
}

__device__ double fa_sd_weight(double s) {
    if (fabs(s - 1.0) < 1e-8) return 4.0;
    double r = 1.0 / s;
    return fmin(1e8, fmax(1e-12, 1.0 + r + r * r + r * r * r));
}

__global__ void fa_energy_faces(int nf, const int* faces, const double* grad,
                                const double* area2, const double* uv, double lam,
                                double* out_e, double* out_min_sv) {
    int f = blockDim.x * blockIdx.x + threadIdx.x;
    if (f >= nf) return;
    double a, b, c, d;
    fa_jac(f, faces, grad, uv, a, b, c, d);
    double det = a * d - b * c;
    if (!(det > 0.0) || !isfinite(det)) {
        out_e[f] = WF_INF;
        if (out_min_sv) out_min_sv[f] = -1.0;
        return;
    }
    double p = a * a + b * b;
    double s = c * c + d * d;
    double r = a * c + b * d;
    double gap = hypot(p - s, 2.0 * r);
    double major = sqrt(fmax(0.0, 0.5 * (p + s + gap)));
    double minor = (major > 0.0) ? (det / major) : 0.0;
    if (out_min_sv) out_min_sv[f] = minor;
    double frob2 = p + s;
    double align2 = (a - 1.0) * (a - 1.0) + b * b + c * c + (d - 1.0) * (d - 1.0);
    out_e[f] = area2[f] * (frob2 * (1.0 + 1.0 / (det * det)) + lam * align2);
}

// Compute per-face q = [qxx, qxy, qyy] (3 doubles) and per-face rhs_grad = [r0x, r1x, r0y, r1y] (4 doubles).
__global__ void fa_local_step(int nf, const int* faces, const double* grad,
                              const double* uv, double lam, double* terms) {
    int f = blockDim.x * blockIdx.x + threadIdx.x;
    if (f >= nf) return;
    double a, b, c, d;
    fa_jac(f, faces, grad, uv, a, b, c, d);
    double p = a * a + b * b;
    double s = c * c + d * d;
    double r = a * c + b * d;
    double gap = hypot(p - s, 2.0 * r);
    double major = sqrt(fmax(0.0, 0.5 * (p + s + gap)));
    double minor = (a * d - b * c) / major;
    double w1 = fa_sd_weight(major);
    double w2 = fa_sd_weight(minor);
    double mid = 0.5 * (w1 + w2);
    double half = 0.5 * (w1 - w2);
    double xx = (gap > 0.0) ? ((p - s) / gap) : 1.0;
    double xy = (gap > 0.0) ? (2.0 * r / gap) : 0.0;
    double qxx = mid + half * xx;
    double qxy = half * xy;
    double qyy = mid - half * xx;

    double nrot = hypot(a + d, c - b);
    double co = (nrot > 0.0) ? ((a + d) / nrot) : 1.0;
    double si = (nrot > 0.0) ? ((c - b) / nrot) : 0.0;
    double d00 = co - a, d01 = -si - b, d10 = si - c, d11 = co - d;
    double r0x = qxx * d00 + qxy * d10 + lam * (1.0 - a);
    double r0y = qxy * d00 + qyy * d10 + lam * (-c);
    double r1x = qxx * d01 + qxy * d11 + lam * (-b);
    double r1y = qxy * d01 + qyy * d11 + lam * (1.0 - d);

    terms[7 * f + 0] = qxx + lam;
    terms[7 * f + 1] = qxy;
    terms[7 * f + 2] = qyy + lam;
    terms[7 * f + 3] = r0x;
    terms[7 * f + 4] = r1x;
    terms[7 * f + 5] = r0y;
    terms[7 * f + 6] = r1y;
}

__global__ void fa_assemble_mat(int nnz, const int* offsets, const int* refs,
                                const int* rows, const int* cols,
                                const double* grad, const double* area2,
                                const double* terms, double prox, double reg_mult,
                                double* values) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= nnz) return;
    int r = rows[k], c = cols[k];
    int comp = (r & 1) + (c & 1);
    double total = 0.0;
    double vtr = 0.0;
    for (int t = offsets[k]; t < offsets[k + 1]; ++t) {
        int ref = refs[t];
        if (ref < 0) continue;
        int f = ref / 9, i = (ref % 9) / 3, j = ref % 3;
        double dot = grad[6 * f + 2 * i] * grad[6 * f + 2 * j] +
                     grad[6 * f + 2 * i + 1] * grad[6 * f + 2 * j + 1];
        double s = area2[f] * dot;
        total += s * terms[7 * f + comp];
        if (r == c) vtr += s * (terms[7 * f + 0] + terms[7 * f + 2]);
    }
    if (r == c) total += prox + reg_mult * vtr;
    values[k] = total;
}

__global__ void fa_assemble_rhs(int n, const int* offsets, const int* refs,
                                const double* grad, const double* area2,
                                const double* terms, double* rhs) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= 2 * n) return;
    int v = k >> 1;
    int c = k & 1;
    double total = 0.0;
    for (int t = offsets[v]; t < offsets[v + 1]; ++t) {
        int ref = refs[t], f = ref / 3, i = ref % 3;
        double gx = grad[6 * f + 2 * i];
        double gy = grad[6 * f + 2 * i + 1];
        total += area2[f] * (terms[7 * f + 3 + 2 * c] * gx + terms[7 * f + 4 + 2 * c] * gy);
    }
    rhs[k] = total;
}

__device__ double fa_pos_root(double a, double b, double c) {
    if (fabs(a) <= 1e-12) {
        if (b < -1e-18) {
            double r = -c / b;
            return (r > 0.0) ? r : WF_INF;
        }
        return WF_INF;
    }
    double disc = b * b - 4.0 * a * c;
    if (disc < 0.0) return WF_INF;
    double sd = sqrt(fmax(0.0, disc));
    double r1 = (-b - sd) / (2.0 * a);
    double r2 = (-b + sd) / (2.0 * a);
    double res = WF_INF;
    if (r1 > 0.0) res = r1;
    if (r2 > 0.0 && r2 < res) res = r2;
    return res;
}

__global__ void fa_flip_step(int nf, const int* faces, const double* uv,
                             const double* du, double* steps) {
    int f = blockDim.x * blockIdx.x + threadIdx.x;
    if (f >= nf) return;
    int i = faces[3 * f], j = faces[3 * f + 1], k = faces[3 * f + 2];
    double ux = uv[2 * j] - uv[2 * i], uy = uv[2 * j + 1] - uv[2 * i + 1];
    double vx = uv[2 * k] - uv[2 * i], vy = uv[2 * k + 1] - uv[2 * i + 1];
    double dx = du[2 * j] - du[2 * i], dy = du[2 * j + 1] - du[2 * i + 1];
    double ex = du[2 * k] - du[2 * i], ey = du[2 * k + 1] - du[2 * i + 1];
    double a = dx * ey - dy * ex;
    double b = dx * vy + ux * ey - dy * vx - uy * ex;
    double c = ux * vy - uy * vx;
    double root = fa_pos_root(a, b, c);
    steps[f] = isfinite(root) ? fmin(1.0, 0.8 * root) : 1.0;
}

__global__ void fa_trial_uv(int n, const double* uv, const double* du, double step, double* cand) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k < 2 * n) cand[k] = uv[k] + step * du[k];
}

__global__ void fa_reduce(int count, const double* in, double* out, int mode) {
    // mode: 0 = sum, 1 = min
    __shared__ double sh[256];
    unsigned lane = threadIdx.x;
    unsigned idx = blockIdx.x * blockDim.x + lane;
    double v = (idx < static_cast<unsigned>(count)) ? in[idx] : (mode ? WF_INF : 0.0);
    sh[lane] = v;
    __syncthreads();
    for (unsigned sp = 128; sp; sp >>= 1) {
        if (lane < sp) {
            sh[lane] = mode ? fmin(sh[lane], sh[lane + sp]) : (sh[lane] + sh[lane + sp]);
        }
        __syncthreads();
    }
    if (lane == 0) out[blockIdx.x] = sh[0];
}

__global__ void fa_aa_sub(int n, const double* a, const double* b, double* out) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) out[i] = a[i] - b[i];
}

__global__ void fa_aa_axpy_sub(int n, double alpha, const double* b, double* out) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) out[i] -= alpha * b[i];
}

__global__ void fa_aa_mul(int n, const double* a, const double* b, double* out) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) out[i] = a[i] * b[i];
}

} // extern "C"
)wf_fa";

static bool fa_solve_small_spd(int p, double* A, double* b, double* x) {
    double M[5][6]{};
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j < p; ++j) M[i][j] = A[i * p + j];
        M[i][p] = b[i];
    }
    for (int col = 0; col < p; ++col) {
        int piv = col;
        double best = std::abs(M[col][col]);
        for (int r = col + 1; r < p; ++r) {
            if (std::abs(M[r][col]) > best) { best = std::abs(M[r][col]); piv = r; }
        }
        if (!(best > 1e-30 && std::isfinite(best))) return false;
        if (piv != col) {
            for (int c = col; c <= p; ++c) std::swap(M[col][c], M[piv][c]);
        }
        const double inv = 1.0 / M[col][col];
        for (int r = col + 1; r < p; ++r) {
            const double fac = M[r][col] * inv;
            for (int c = col; c <= p; ++c) M[r][c] -= fac * M[col][c];
        }
    }
    for (int i = p - 1; i >= 0; --i) {
        double sum = M[i][p];
        for (int c = i + 1; c < p; ++c) sum -= M[i][c] * x[c];
        x[i] = sum / M[i][i];
        if (!std::isfinite(x[i])) return false;
    }
    return true;
}

struct FaModule {
    CUmodule mod = nullptr;
    CUfunction energy{}, local{}, mat{}, rhs{}, flip{}, trial{}, reduce{}, aa_sub{}, aa_axpy_sub{}, aa_mul{};
    ~FaModule() { if (mod) cuModuleUnload(mod); }
    void load() {
        int dev = 0;
        cudaDeviceProp props{};
        chk_cuda(cudaGetDevice(&dev), "cudaGetDevice");
        chk_cuda(cudaGetDeviceProperties(&props, dev), "cudaGetDeviceProperties");
        const int sm = 10 * props.major + props.minor;
        static std::mutex mtx;
        static std::map<int, std::shared_ptr<const std::vector<char>>> cache;
        std::shared_ptr<const std::vector<char>> cubin;
        {
            std::lock_guard<std::mutex> lk(mtx);
            auto& slot = cache[sm];
            if (!slot) {
                nvrtcProgram prog = nullptr;
                chk_nvrtc(nvrtcCreateProgram(&prog, kFibreSlimKernels, "fibre_slim.cu", 0, nullptr, nullptr), "create");
                const std::string arch = "--gpu-architecture=sm_" + std::to_string(sm);
                const char* opts[] = {"--std=c++11", "--fmad=false", arch.c_str()};
                if (nvrtcCompileProgram(prog, 3, opts) != NVRTC_SUCCESS) {
                    size_t sz = 0;
                    nvrtcGetProgramLogSize(prog, &sz);
                    std::vector<char> log(sz + 1, '\0');
                    nvrtcGetProgramLog(prog, log.data());
                    nvrtcDestroyProgram(&prog);
                    throw std::runtime_error(std::string("fibre-slim NVRTC compile failed: ") + log.data());
                }
                size_t sz = 0;
                chk_nvrtc(nvrtcGetCUBINSize(prog, &sz), "cubin size");
                auto blob = std::make_shared<std::vector<char>>(sz);
                chk_nvrtc(nvrtcGetCUBIN(prog, blob->data()), "cubin");
                nvrtcDestroyProgram(&prog);
                slot = std::move(blob);
            }
            cubin = slot;
        }
        chk_cu(cuModuleLoadData(&mod, cubin->data()), "load");
        chk_cu(cuModuleGetFunction(&energy, mod, "fa_energy_faces"), "energy");
        chk_cu(cuModuleGetFunction(&local, mod, "fa_local_step"), "local");
        chk_cu(cuModuleGetFunction(&mat, mod, "fa_assemble_mat"), "mat");
        chk_cu(cuModuleGetFunction(&rhs, mod, "fa_assemble_rhs"), "rhs");
        chk_cu(cuModuleGetFunction(&flip, mod, "fa_flip_step"), "flip");
        chk_cu(cuModuleGetFunction(&trial, mod, "fa_trial_uv"), "trial");
        chk_cu(cuModuleGetFunction(&reduce, mod, "fa_reduce"), "reduce");
        chk_cu(cuModuleGetFunction(&aa_sub, mod, "fa_aa_sub"), "aa_sub");
        chk_cu(cuModuleGetFunction(&aa_axpy_sub, mod, "fa_aa_axpy_sub"), "aa_axpy_sub");
        chk_cu(cuModuleGetFunction(&aa_mul, mod, "fa_aa_mul"), "aa_mul");
    }
    template <class... Args>
    void call(CUfunction fn, int count, Args... args) {
        if (count <= 0) return;
        const unsigned grid = static_cast<unsigned>((count + 255) / 256);
        void* params[] = {&count, &args...};
        chk_cu(cuLaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr), "launch");
    }
    template <class... Args>
    void call_pairs(CUfunction fn, int n, Args... args) {
        if (n <= 0) return;
        const unsigned grid = static_cast<unsigned>((2 * n + 255) / 256);
        void* params[] = {&n, &args...};
        chk_cu(cuLaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr), "launch_pairs");
    }
};

template <class T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n = 0) : count(n) {
        if (n > 0) chk_cuda(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)), "cudaMalloc");
    }
    ~DevBuf() { if (ptr) cudaFree(ptr); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), count(o.count) { o.ptr = nullptr; o.count = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            if (ptr) cudaFree(ptr);
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }
    void reset() noexcept {
        if (ptr) { cudaFree(ptr); ptr = nullptr; }
        count = 0;
    }
    void upload(const T* src) {
        if (count > 0) chk_cuda(cudaMemcpy(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    void download(T* dst) const {
        if (count > 0) chk_cuda(cudaMemcpy(dst, ptr, count * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    }
};

wf::slim_probe::FactorPrecision map_prec(int32_t m) {
    if (m == WF_SURFACE_PREC_FP64) return wf::slim_probe::FactorPrecision::FP64;
    if (m == WF_SURFACE_PREC_MIXED_FP32_FP64) return wf::slim_probe::FactorPrecision::MixedFP32FP64;
    return wf::slim_probe::FactorPrecision::Auto;
}

void run_fibre_slim_cudss(const wf_cuda_fibre_slim_in_v1& in, wf_cuda_fibre_slim_out_v1& out) {
    const auto t0 = Clock::now();
    if (in.device >= 0) chk_cuda(cudaSetDevice(in.device), "cudaSetDevice");
    if (in.nv == 0 || in.nf == 0 || !in.faces || !in.grad || !in.area2 || !out.out_uv)
        throw std::invalid_argument("invalid fibre-slim input");
    const int n = static_cast<int>(in.nv);
    const int nf = static_cast<int>(in.nf);
    const auto prec = map_prec(in.precision_mode);

    // Build vertex-to-face CSR & upper-triangular CSR topologies on host (fast O(n + nf)).
    std::vector<int> vf_off(static_cast<size_t>(n) + 1, 0);
    for (int i = 0; i < 3 * nf; ++i) ++vf_off[static_cast<size_t>(in.faces[i]) + 1];
    std::partial_sum(vf_off.begin(), vf_off.end(), vf_off.begin());
    std::vector<int> vf_refs(static_cast<size_t>(3 * nf));
    {
        std::vector<int> cur = vf_off;
        for (int i = 0; i < 3 * nf; ++i) vf_refs[static_cast<size_t>(cur[static_cast<size_t>(in.faces[i])]++)] = i;
    }

    // Step 1: Optional GPU Real Poisson seed (pinned vertex 0 -> u=0, v=0) via cuDSS Factor!
    std::vector<double> h_uv(static_cast<size_t>(2 * n), 0.0);
    bool used_poisson = false;
    bool any_mixed = false;
    if (in.seed_uv) {
        std::copy(in.seed_uv, in.seed_uv + 2 * n, h_uv.begin());
    } else {
        // Assemble scalar upper CSR for pinned Poisson matrix (v=0 isolated with diag=1).
        std::vector<int> p_csr(static_cast<size_t>(n) + 1, 0);
        std::vector<int> p_cols;
        std::vector<double> p_vals;
        std::vector<double> p_ru(static_cast<size_t>(n), 0.0), p_rv(static_cast<size_t>(n), 0.0);
        p_cols.reserve(static_cast<size_t>(4 * n));
        p_vals.reserve(static_cast<size_t>(4 * n));

        p_csr[0] = 0;
        p_cols.push_back(0);
        p_vals.push_back(1.0);
        p_csr[1] = 1;

        std::vector<std::pair<int, double>> row_terms;
        for (int v = 1; v < n; ++v) {
            row_terms.clear();
            double su = 0.0, sv = 0.0;
            for (int p = vf_off[static_cast<size_t>(v)]; p < vf_off[static_cast<size_t>(v) + 1]; ++p) {
                const int ref = vf_refs[static_cast<size_t>(p)];
                const int f = ref / 3, ci = ref % 3;
                const double a2 = in.area2[f];
                const double gix = in.grad[6 * f + 2 * ci];
                const double giy = in.grad[6 * f + 2 * ci + 1];
                su += a2 * gix;
                sv += a2 * giy;
                for (int cj = 0; cj < 3; ++cj) {
                    const int w = in.faces[3 * f + cj];
                    if (w == 0 || w < v) continue;
                    const double gjx = in.grad[6 * f + 2 * cj];
                    const double gjy = in.grad[6 * f + 2 * cj + 1];
                    row_terms.push_back({w, a2 * (gix * gjx + giy * gjy)});
                }
            }
            p_ru[static_cast<size_t>(v)] = su;
            p_rv[static_cast<size_t>(v)] = sv;
            std::sort(row_terms.begin(), row_terms.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < row_terms.size();) {
                const int w = row_terms[i].first;
                double sum = 0.0;
                while (i < row_terms.size() && row_terms[i].first == w) sum += row_terms[i++].second;
                p_cols.push_back(w);
                p_vals.push_back(sum);
            }
            p_csr[static_cast<size_t>(v) + 1] = static_cast<int>(p_cols.size());
        }
        const int p_nnz = p_csr.back();
        DevBuf<int> d_pptr(static_cast<size_t>(n) + 1), d_pcol(static_cast<size_t>(p_nnz));
        DevBuf<double> d_pval(static_cast<size_t>(p_nnz)), d_prhs(static_cast<size_t>(n)), d_psol(static_cast<size_t>(n));
        d_pptr.upload(p_csr.data());
        d_pcol.upload(p_cols.data());
        d_pval.upload(p_vals.data());
        wf::slim_probe::Factor p_fac(n, p_nnz, d_pptr.ptr, d_pcol.ptr, d_pval.ptr, d_prhs.ptr, d_psol.ptr, prec);
        std::vector<double> sol_u(static_cast<size_t>(n)), sol_v(static_cast<size_t>(n));
        d_prhs.upload(p_ru.data());
        p_fac.solve();
        d_psol.download(sol_u.data());
        d_prhs.upload(p_rv.data());
        p_fac.solve();
        d_psol.download(sol_v.data());
        any_mixed = any_mixed || p_fac.used_mixed_precision();
        for (int i = 0; i < n; ++i) {
            h_uv[static_cast<size_t>(2 * i)] = sol_u[static_cast<size_t>(i)];
            h_uv[static_cast<size_t>(2 * i + 1)] = sol_v[static_cast<size_t>(i)];
        }
        used_poisson = true;
    }

    // Build 2x2-block upper CSR mapping for Fibre-Aligned SLIM (identical structure to wf_cudss slim!).
    std::vector<int> csr(static_cast<size_t>(2 * n) + 1, 0);
    std::vector<int> seen(static_cast<size_t>(n), -1);
    std::vector<int> next_ref(static_cast<size_t>(n) + 1, 0);
    int total_refs = 0;
    for (int v = 0; v < n; ++v) {
        next_ref[static_cast<size_t>(v)] = total_refs;
        total_refs += 2;
        int nbrs = 0;
        const int beg = vf_off[static_cast<size_t>(v)], end = vf_off[static_cast<size_t>(v) + 1];
        for (int p = beg; p < end; ++p) {
            const int base = 3 * (vf_refs[static_cast<size_t>(p)] / 3);
            total_refs += 3;
            for (int j = 0; j < 3; ++j) {
                const int w = in.faces[base + j];
                if (w <= v) continue;
                total_refs += 4;
                if (seen[static_cast<size_t>(w)] != v) { seen[static_cast<size_t>(w)] = v; ++nbrs; }
            }
        }
        csr[static_cast<size_t>(2 * v + 1)] = csr[static_cast<size_t>(2 * v)] + 1 + (end != beg) + 2 * nbrs;
        csr[static_cast<size_t>(2 * v + 2)] = csr[static_cast<size_t>(2 * v + 1)] + 1 + 2 * nbrs;
    }
    next_ref[static_cast<size_t>(n)] = total_refs;
    const int nnz = csr.back();
    std::vector<int> rows(static_cast<size_t>(nnz)), cols(static_cast<size_t>(nnz));
    std::vector<int> offsets(static_cast<size_t>(nnz) + 1, 0);
    std::vector<int> refs(static_cast<size_t>(total_refs));
    offsets.back() = total_refs;

    constexpr int kBits = 27;
    std::vector<uint64_t> blocks;
    for (int v = 0; v < n; ++v) {
        blocks.clear();
        for (int p = vf_off[static_cast<size_t>(v)]; p < vf_off[static_cast<size_t>(v) + 1]; ++p) {
            const int corner = vf_refs[static_cast<size_t>(p)], f = corner / 3;
            for (int j = 0; j < 3; ++j) {
                const int w = in.faces[3 * f + j];
                const int loc = 3 * (corner % 3) + j;
                if (w >= v) blocks.push_back((uint64_t(w) << 32) | (uint64_t(loc) << kBits) | uint64_t(f));
            }
        }
        std::sort(blocks.begin(), blocks.end());
        int k = csr[static_cast<size_t>(2 * v)], t = next_ref[static_cast<size_t>(v)];
        for (int row = 2 * v; row < 2 * v + 2; ++row) {
            auto add_entry = [&](int col) {
                rows[static_cast<size_t>(k)] = row;
                cols[static_cast<size_t>(k)] = col;
                offsets[static_cast<size_t>(k++)] = t;
            };
            if (blocks.empty()) { add_entry(row); refs[static_cast<size_t>(t++)] = -1; }
            for (size_t i = 0; i < blocks.size();) {
                const int w = static_cast<int>(blocks[i] >> 32);
                size_t e = i + 1;
                while (e < blocks.size() && static_cast<int>(blocks[e] >> 32) == w) ++e;
                for (int col = std::max(row, 2 * w); col < 2 * w + 2; ++col) {
                    add_entry(col);
                    for (size_t p = i; p < e; ++p) {
                        const uint32_t val = static_cast<uint32_t>(blocks[p]);
                        refs[static_cast<size_t>(t++)] =
                            static_cast<int>(9 * (val & ((1u << kBits) - 1)) + (val >> kBits));
                    }
                    if (row == col) refs[static_cast<size_t>(t++)] = -1;
                }
                i = e;
            }
        }
    }

    // Upload resident arrays & load NVRTC fibre-slim module.
    DevBuf<int> d_faces(static_cast<size_t>(3 * nf)), d_off(static_cast<size_t>(nnz) + 1),
                d_refs(refs.size()), d_rows(static_cast<size_t>(nnz)), d_cols(static_cast<size_t>(nnz)),
                d_ptr(static_cast<size_t>(2 * n) + 1), d_vfoff(static_cast<size_t>(n) + 1),
                d_vfrefs(vf_refs.size());
    DevBuf<double> d_grad(static_cast<size_t>(6 * nf)), d_area2(static_cast<size_t>(nf)),
                   d_uv(static_cast<size_t>(2 * n)), d_cand(static_cast<size_t>(2 * n)),
                   d_terms(static_cast<size_t>(7 * nf)), d_vals(static_cast<size_t>(nnz)),
                   d_rhs(static_cast<size_t>(2 * n)), d_du(static_cast<size_t>(2 * n)),
                   d_ef(static_cast<size_t>(nf)), d_sv(static_cast<size_t>(nf)),
                   d_steps(static_cast<size_t>(nf)),
                   d_red0(static_cast<size_t>((nf + 255) / 256)),
                   d_red1(static_cast<size_t>((nf + 255) / 256));
    d_faces.upload(in.faces);
    d_off.upload(offsets.data());
    d_refs.upload(refs.data());
    d_rows.upload(rows.data());
    d_cols.upload(cols.data());
    d_ptr.upload(csr.data());
    d_vfoff.upload(vf_off.data());
    d_vfrefs.upload(vf_refs.data());
    d_grad.upload(in.grad);
    d_area2.upload(in.area2);
    d_uv.upload(h_uv.data());

    FaModule mod;
    mod.load();

    auto gpu_reduce = [&](double* d_in, int mode) -> double {
        double* src = d_in;
        double* dst = d_red0.ptr;
        int cnt = nf;
        while (cnt > 1) {
            mod.call(mod.reduce, cnt, src, dst, mode);
            cnt = (cnt + 255) / 256;
            src = dst;
            dst = (src == d_red0.ptr) ? d_red1.ptr : d_red0.ptr;
        }
        double res = 0.0;
        chk_cuda(cudaMemcpy(&res, src, sizeof(double), cudaMemcpyDeviceToHost), "red D2H");
        return res;
    };

    auto eval_energy = [&](double* uv_ptr, double* sv_out) -> double {
        double* sv_p = sv_out ? d_sv.ptr : nullptr;
        mod.call(mod.energy, nf, d_faces.ptr, d_grad.ptr, d_area2.ptr, uv_ptr, in.align_weight, d_ef.ptr, sv_p);
        if (sv_out) *sv_out = gpu_reduce(d_sv.ptr, 1);
        return gpu_reduce(d_ef.ptr, 0);
    };

    double min_sv = 0.0;
    double e_cur = eval_energy(d_uv.ptr, &min_sv);
    const double sv_floor = in.seed_uv ? 0.0 : 1e-6;
    if (!std::isfinite(e_cur) || !(min_sv > sv_floor)) {
        throw std::runtime_error("fibre-slim GPU seed contains flipped or singular faces");
    }
    out.initial_energy = e_cur;
    out.used_poisson_seed = used_poisson ? 1 : 0;

    // One symbolic analysis reused across all SLIM iterations!
    wf::slim_probe::Factor s_fac(2 * n, nnz, d_ptr.ptr, d_cols.ptr, d_vals.ptr, d_rhs.ptr, d_du.ptr, prec);
    constexpr int kAaM = 5;
    bool use_aa = false;
    std::vector<DevBuf<double>> d_dg(kAaM), d_dt(kAaM);
    DevBuf<double> d_g_prev, d_t_prev, d_g_cur, d_aa_prod, d_aa_r0, d_aa_r1;
    {
        size_t free_b = 0, tot_b = 0;
        const size_t n2_cnt = static_cast<size_t>(2 * n);
        const size_t aa_need = (static_cast<size_t>(2 * kAaM + 4) * n2_cnt + static_cast<size_t>((2 * n + 255) / 256) * 2) * sizeof(double);
        if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b > aa_need + (512ULL << 20)) {
            try {
                for (int i = 0; i < kAaM; ++i) {
                    d_dg[i] = DevBuf<double>(n2_cnt);
                    d_dt[i] = DevBuf<double>(n2_cnt);
                }
                d_g_prev = DevBuf<double>(n2_cnt);
                d_t_prev = DevBuf<double>(n2_cnt);
                d_g_cur = DevBuf<double>(n2_cnt);
                d_aa_prod = DevBuf<double>(n2_cnt);
                d_aa_r0 = DevBuf<double>(static_cast<size_t>((2 * n + 255) / 256));
                d_aa_r1 = DevBuf<double>(static_cast<size_t>((2 * n + 255) / 256));
                use_aa = true;
            } catch (...) {
                for (int i = 0; i < kAaM; ++i) {
                    d_dg[i].reset();
                    d_dt[i].reset();
                }
                d_g_prev.reset();
                d_t_prev.reset();
                d_g_cur.reset();
                d_aa_prod.reset();
                d_aa_r0.reset();
                d_aa_r1.reset();
                use_aa = false;
            }
        }
    }
    bool aa_has_prev = false;
    int aa_p = 0, aa_head = 0, aa_rejects = 0;
    auto aa_dot = [&](double* a, double* b) -> double {
        mod.call(mod.aa_mul, 2 * n, a, b, d_aa_prod.ptr);
        double* src = d_aa_prod.ptr;
        double* dst = d_aa_r0.ptr;
        int cnt = 2 * n;
        while (cnt > 1) {
            mod.call(mod.reduce, cnt, src, dst, 0);
            cnt = (cnt + 255) / 256;
            src = dst;
            dst = (src == d_aa_r0.ptr) ? d_aa_r1.ptr : d_aa_r0.ptr;
        }
        double res = 0.0;
        chk_cuda(cudaMemcpy(&res, src, sizeof(double), cudaMemcpyDeviceToHost), "aa dot D2H");
        return res;
    };
    constexpr double kProx = 1e-5;
    wf::slim_probe::FibreStop stop(in.area2, nf);
    const double ideal_e = 4.0 * std::max(std::accumulate(in.area2, in.area2 + nf, 0.0), 1e-12);
    int small_rel_streak = 0;
    uint32_t iters_done = 0;
    bool converged = false;

    for (uint32_t iter = 0; iter < in.max_iterations; ++iter) {
        mod.call(mod.local, nf, d_faces.ptr, d_grad.ptr, d_uv.ptr, in.align_weight, d_terms.ptr);
        mod.call_pairs(mod.rhs, n, d_vfoff.ptr, d_vfrefs.ptr, d_grad.ptr, d_area2.ptr, d_terms.ptr, d_rhs.ptr);
        bool solved = false;
        for (double mult : {1e-8, 1e-6, 1e-4, 1e-2}) {
            mod.call(mod.mat, nnz, d_off.ptr, d_refs.ptr, d_rows.ptr, d_cols.ptr,
                     d_grad.ptr, d_area2.ptr, d_terms.ptr, kProx, mult, d_vals.ptr);
            try {
                s_fac.solve();
                any_mixed = any_mixed || s_fac.used_mixed_precision();
                solved = true;
                break;
            } catch (...) {
                continue;
            }
        }
        if (!solved) throw std::runtime_error("cuDSS fibre-slim factorization failed");

        mod.call(mod.flip, nf, d_faces.ptr, d_uv.ptr, d_du.ptr, d_steps.ptr);
        double step = gpu_reduce(d_steps.ptr, 1);
        if (!(step > 0.0 && step <= 1.0)) step = 1.0;

        double e_next = e_cur;
        double accepted_step = 0.0;
        bool accepted = false;
        for (int bt = 0; bt < 24 && step > 1e-12; ++bt) {
            mod.call_pairs(mod.trial, n, d_uv.ptr, d_du.ptr, step, d_cand.ptr);
            e_next = eval_energy(d_cand.ptr, nullptr);
            if (std::isfinite(e_next) && e_next < e_cur) {
                if (use_aa) mod.call(mod.aa_sub, 2 * n, d_cand.ptr, d_uv.ptr, d_g_cur.ptr);
                std::swap(d_uv.ptr, d_cand.ptr);
                accepted_step = step;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        iters_done = iter + 1;
        if (!accepted) {
            // Reuse the host seed buffer only on the final failed line search.
            d_rhs.download(h_uv.data());
            const double g2 = std::inner_product(h_uv.begin(), h_uv.end(), h_uv.begin(), 0.0);
            converged = stop.stationary(g2, e_cur);
            break;
        }
        if (use_aa) {
            const size_t n2_bytes = static_cast<size_t>(2 * n) * sizeof(double);
            const bool had_prev = aa_has_prev;
            if (had_prev) {
                const int slot = aa_head;
                mod.call(mod.aa_sub, 2 * n, d_g_cur.ptr, d_g_prev.ptr, d_dg[slot].ptr);
                mod.call(mod.aa_sub, 2 * n, d_uv.ptr, d_t_prev.ptr, d_dt[slot].ptr);
                aa_head = (aa_head + 1) % kAaM;
                if (aa_p < kAaM) ++aa_p;
            }
            // Save G(x_k) BEFORE any AA swap so d_t_prev is never contaminated with x_AA.
            chk_cuda(cudaMemcpy(d_g_prev.ptr, d_g_cur.ptr, n2_bytes, cudaMemcpyDeviceToDevice), "AA save g");
            chk_cuda(cudaMemcpy(d_t_prev.ptr, d_uv.ptr, n2_bytes, cudaMemcpyDeviceToDevice), "AA save t");
            aa_has_prev = true;
            if (had_prev && aa_p >= 1) {
                double G[kAaM * kAaM]{}, rhs_aa[kAaM]{}, gamma[kAaM]{}, tr = 0.0;
                bool ok = true;
                for (int i = 0; i < aa_p && ok; ++i) {
                    const int si = (aa_head - aa_p + i + kAaM) % kAaM;
                    rhs_aa[i] = aa_dot(d_dg[si].ptr, d_g_cur.ptr);
                    if (!std::isfinite(rhs_aa[i])) ok = false;
                    for (int j = i; j < aa_p && ok; ++j) {
                        const int sj = (aa_head - aa_p + j + kAaM) % kAaM;
                        const double d = aa_dot(d_dg[si].ptr, d_dg[sj].ptr);
                        if (!std::isfinite(d)) { ok = false; break; }
                        G[i * aa_p + j] = G[j * aa_p + i] = d;
                    }
                    tr += G[i * aa_p + i];
                }
                bool aa_accepted = false;
                if (ok && tr > 0.0 && std::isfinite(tr)) {
                    const double reg = 1e-10 * (tr / aa_p) + 1e-14;
                    for (int i = 0; i < aa_p; ++i) G[i * aa_p + i] += reg;
                    if (fa_solve_small_spd(aa_p, G, rhs_aa, gamma)) {
                        double l1 = 0.0;
                        for (int i = 0; i < aa_p; ++i) l1 += std::abs(gamma[i]);
                        if (std::isfinite(l1) && l1 <= 20.0) {
                            chk_cuda(cudaMemcpy(d_cand.ptr, d_uv.ptr, n2_bytes, cudaMemcpyDeviceToDevice), "AA D2D");
                            for (int i = 0; i < aa_p; ++i) {
                                const int si = (aa_head - aa_p + i + kAaM) % kAaM;
                                mod.call(mod.aa_axpy_sub, 2 * n, gamma[i], d_dt[si].ptr, d_cand.ptr);
                            }
                            mod.call(mod.aa_sub, 2 * n, d_cand.ptr, d_uv.ptr, d_du.ptr);
                            mod.call(mod.flip, nf, d_faces.ptr, d_uv.ptr, d_du.ptr, d_steps.ptr);
                            const double aa_flip = gpu_reduce(d_steps.ptr, 1);
                            if (aa_flip >= 1.0) {
                                double aa_sv = 0.0;
                                const double e_aa = eval_energy(d_cand.ptr, &aa_sv);
                                if (aa_sv > 0.0 && std::isfinite(e_aa) && e_aa < e_next) {
                                    std::swap(d_uv.ptr, d_cand.ptr);
                                    e_next = e_aa;
                                    aa_rejects = 0;
                                    aa_accepted = true;
                                }
                            }
                        }
                    }
                }
                if (!aa_accepted && ++aa_rejects >= 3) {
                    aa_p = aa_head = aa_rejects = 0;
                    aa_has_prev = false;
                }
            }
        }
        const double rel = (e_cur - e_next) / std::max(e_cur, 1.0);
        if (rel <= in.rtol) ++small_rel_streak;
        else small_rel_streak = 0;
        converged = (e_next <= 16.0 * ideal_e && small_rel_streak >= 5 && accepted_step >= 0.05) ||
                    (iter >= 200 && small_rel_streak >= 12 && accepted_step >= 0.05);
        e_cur = e_next;
        if (converged) break;
    }

    d_uv.download(out.out_uv);
    out.iterations = iters_done;
    out.converged = converged ? 1 : 0;
    out.used_cudss = 1;
    out.used_mixed_precision = any_mixed ? 1 : 0;
    out.final_energy = e_cur;
    out.kernel_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

}  // namespace

extern "C" int wf_cuda_fibre_slim_v1(const wf_cuda_fibre_slim_in_v1* in,
                                     wf_cuda_fibre_slim_out_v1* out,
                                     char* error, size_t error_bytes) {
    if (error && error_bytes) error[0] = '\0';
    try {
        if (!in || !out || in->struct_size != sizeof(*in) || out->struct_size != sizeof(*out))
            throw std::invalid_argument("invalid wf_cuda_fibre_slim_v1 ABI");
        run_fibre_slim_cudss(*in, *out);
        return 0;
    } catch (const std::exception& e) {
        if (error && error_bytes) std::snprintf(error, error_bytes, "%s", e.what());
    } catch (...) {
        if (error && error_bytes) std::snprintf(error, error_bytes, "unknown cuDSS fibre-slim failure");
    }
    return 1;
}
