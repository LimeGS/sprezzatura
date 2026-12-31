// GPU Flattening Engines in libwf_surface_cuda.so:
//   - wf_surface_cuda_info     (device FP64 ratio + cuDSS availability query)
//   - wf_cuda_lscm_v1          (GPU LSCM Hermitian SPD solve w/ cuDSS or cuSOLVER + FP32/FP64 IR)
//   - wf_cuda_fibre_slim_v1    (GPU Real Poisson seed + GPU Fibre-Aligned SLIM w/ cuDSS or cuSOLVER + FP32/FP64 IR)
//   - wf_cuda_slim_v2          (GPU Symmetric Dirichlet SLIM w/ FP32-factor / FP64-IR or FP64)
#include "gpu_sparse_solver.cuh"
#include "../slim/fibre_stop.hpp"
#include "wf/surface_cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace wf::surface_cuda {
namespace {

using Clock = std::chrono::steady_clock;

#define WF_DEV_INF (__longlong_as_double(0x7ff0000000000000LL))

// ============================================================================
// Device kernels shared by GPU Fibre-SLIM & GPU Mixed-Precision SLIM
// ============================================================================
__device__ inline void dev_jac(int f, const int32_t* faces, const double* grad, const double* uv,
                               double& a, double& b, double& c, double& d) {
    a = b = c = d = 0.0;
    for (int k = 0; k < 3; ++k) {
        int v = faces[3 * f + k];
        double gx = grad[6 * f + 2 * k], gy = grad[6 * f + 2 * k + 1];
        double ux = uv[2 * v], uy = uv[2 * v + 1];
        a += gx * ux; b += gy * ux;
        c += gx * uy; d += gy * uy;
    }
}

__device__ inline double dev_fa_weight(double s) {
    if (fabs(s - 1.0) < 1e-8) return 4.0;
    double r = 1.0 / s;
    return fmin(1e8, fmax(1e-12, 1.0 + r + r * r + r * r * r));
}

__global__ void k_aa_sub(int n, const double* a, const double* b, double* out) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) out[i] = a[i] - b[i];
}

__global__ void k_aa_axpy_sub(int n, double alpha, const double* b, double* out) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) out[i] -= alpha * b[i];
}

static bool solve_small_spd_host(int p, double* A, double* b, double* x) {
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

__device__ inline double dev_sd_weight(double s) {
    if (fabs(s - 1.0) < 1e-8) return 1.0;
    double inv = 1.0 / s;
    return fmin(1e16, fmax(1e-16, 1.0 + inv + inv * inv + inv * inv * inv));
}

__global__ void k_fa_energy(int nf, const int32_t* faces, const double* grad,
                            const double* area2, const double* uv, double lam,
                            double* out_e, double* out_sv) {
    int f = blockDim.x * blockIdx.x + threadIdx.x;
    if (f >= nf) return;
    double a, b, c, d;
    dev_jac(f, faces, grad, uv, a, b, c, d);
    double det = a * d - b * c;
    if (!(det > 0.0) || !isfinite(det)) {
        out_e[f] = WF_DEV_INF;
        if (out_sv) out_sv[f] = -1.0;
        return;
    }
    double p = a * a + b * b, s = c * c + d * d, r = a * c + b * d;
    double gap = hypot(p - s, 2.0 * r);
    double major = sqrt(fmax(0.0, 0.5 * (p + s + gap)));
    double minor = (major > 0.0) ? (det / major) : 0.0;
    if (out_sv) out_sv[f] = minor;
    double align2 = (a - 1.0) * (a - 1.0) + b * b + c * c + (d - 1.0) * (d - 1.0);
    out_e[f] = area2[f] * ((p + s) * (1.0 + 1.0 / (det * det)) + lam * align2);
}

__global__ void k_fa_local(int nf, const int32_t* faces, const double* grad,
                           const double* uv, double lam, double* terms) {
    int f = blockDim.x * blockIdx.x + threadIdx.x;
    if (f >= nf) return;
    double a, b, c, d;
    dev_jac(f, faces, grad, uv, a, b, c, d);
    double p = a * a + b * b, s = c * c + d * d, r = a * c + b * d;
    double gap = hypot(p - s, 2.0 * r);
    double major = sqrt(fmax(0.0, 0.5 * (p + s + gap)));
    double minor = (a * d - b * c) / major;
    double w1 = dev_fa_weight(major), w2 = dev_fa_weight(minor);
    double mid = 0.5 * (w1 + w2), half = 0.5 * (w1 - w2);
    double xx = (gap > 0.0) ? ((p - s) / gap) : 1.0;
    double xy = (gap > 0.0) ? (2.0 * r / gap) : 0.0;
    double qxx = mid + half * xx, qxy = half * xy, qyy = mid - half * xx;
    double nrot = hypot(a + d, c - b);
    double co = (nrot > 0.0) ? ((a + d) / nrot) : 1.0;
    double si = (nrot > 0.0) ? ((c - b) / nrot) : 0.0;
    double d00 = co - a, d01 = -si - b, d10 = si - c, d11 = co - d;
    terms[7 * f + 0] = qxx + lam;
    terms[7 * f + 1] = qxy;
    terms[7 * f + 2] = qyy + lam;
    terms[7 * f + 3] = qxx * d00 + qxy * d10 + lam * (1.0 - a);
    terms[7 * f + 4] = qxx * d01 + qxy * d11 + lam * (-b);
    terms[7 * f + 5] = qxy * d00 + qyy * d10 + lam * (-c);
    terms[7 * f + 6] = qxy * d01 + qyy * d11 + lam * (1.0 - d);
}

__global__ void k_sd_local(int nf, const int32_t* faces, const double* grad,
                           const double* uv, double* terms) {
    int f = blockDim.x * blockIdx.x + threadIdx.x;
    if (f >= nf) return;
    double a, b, c, d;
    dev_jac(f, faces, grad, uv, a, b, c, d);
    double p = a * a + b * b, q = c * c + d * d, r = a * c + b * d;
    double diff = hypot(p - q, 2.0 * r);
    double s1 = sqrt(fmax(0.0, 0.5 * (p + q + diff)));
    double s2 = fabs(a * d - b * c) / s1;
    double w1 = dev_sd_weight(s1), w2 = dev_sd_weight(s2);
    double avg = 0.5 * (w1 + w2), delta = 0.5 * (w1 - w2);
    double xx = (diff > 0.0) ? ((p - q) / diff) : 1.0;
    double xy = (diff > 0.0) ? (2.0 * r / diff) : 0.0;
    double q00 = avg + delta * xx, q01 = delta * xy, q11 = avg - delta * xx;
    double nrm = hypot(a + d, c - b);
    double co = (nrm > 0.0) ? ((a + d) / nrm) : 1.0;
    double si = (nrm > 0.0) ? ((c - b) / nrm) : 0.0;
    terms[7 * f + 0] = q00;
    terms[7 * f + 1] = q01;
    terms[7 * f + 2] = q11;
    terms[7 * f + 3] = q00 * co + q01 * si;
    terms[7 * f + 4] = -q00 * si + q01 * co;
    terms[7 * f + 5] = q01 * co + q11 * si;
    terms[7 * f + 6] = -q01 * si + q11 * co;
}

__global__ void k_sd_energy(int nf, const int32_t* faces, const double* grad,
                            const double* area2, const double* uv, double* out_e) {
    int f = blockDim.x * blockIdx.x + threadIdx.x;
    if (f >= nf) return;
    double a, b, c, d;
    dev_jac(f, faces, grad, uv, a, b, c, d);
    double det = a * d - b * c;
    double frob = a * a + b * b + c * c + d * d;
    out_e[f] = (det > 0.0 && isfinite(det)) ? (area2[f] * frob * (1.0 + 1.0 / (det * det))) : WF_DEV_INF;
}

__global__ void k_assemble_full_2x2(int nnz, const int* offsets, const int* refs,
                                    const int* rows, const int* cols,
                                    const double* grad, const double* area2,
                                    const double* terms, double prox, double reg_mult,
                                    double* values) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= nnz) return;
    int r = rows[k], c = cols[k];
    int comp = (r & 1) + (c & 1);
    double total = 0.0, vtr = 0.0;
    for (int t = offsets[k]; t < offsets[k + 1]; ++t) {
        int ref = refs[t];
        int f = ref / 9, i = (ref % 9) / 3, j = ref % 3;
        double dot = grad[6 * f + 2 * i] * grad[6 * f + 2 * j] +
                     grad[6 * f + 2 * i + 1] * grad[6 * f + 2 * j + 1];
        double s = area2[f] * dot;
        total += s * terms[7 * f + comp];
        if (r == c && reg_mult > 0.0) vtr += s * (terms[7 * f + 0] + terms[7 * f + 2]);
    }
    if (r == c) total += prox + reg_mult * vtr;
    values[k] = total;
}

__global__ void k_assemble_rhs_2x2(int n, const int* vf_off, const int* vf_refs,
                                   const double* grad, const double* area2,
                                   const double* terms, const double* uv_prox, double prox_rhs,
                                   double* rhs) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= 2 * n) return;
    int v = k >> 1, c = k & 1;
    double total = (uv_prox != nullptr) ? (prox_rhs * uv_prox[k]) : 0.0;
    for (int t = vf_off[v]; t < vf_off[v + 1]; ++t) {
        int ref = vf_refs[t], f = ref / 3, i = ref % 3;
        double gx = grad[6 * f + 2 * i], gy = grad[6 * f + 2 * i + 1];
        total += area2[f] * (terms[7 * f + 3 + 2 * c] * gx + terms[7 * f + 4 + 2 * c] * gy);
    }
    rhs[k] = total;
}

__device__ inline double dev_pos_root(double a, double b, double c) {
    if (fabs(a) <= 1e-12) {
        if (b < -1e-18) { double r = -c / b; return (r > 0.0) ? r : WF_DEV_INF; }
        return WF_DEV_INF;
    }
    double disc = b * b - 4.0 * a * c;
    if (disc < 0.0) return WF_DEV_INF;
    double sd = sqrt(fmax(0.0, disc));
    double r1 = (-b - sd) / (2.0 * a);
    double r2 = (-b + sd) / (2.0 * a);
    double res = WF_DEV_INF;
    if (r1 > 0.0) res = r1;
    if (r2 > 0.0 && r2 < res) res = r2;
    return res;
}

__global__ void k_flip_bound_du(int nf, const int32_t* faces, const double* uv,
                                const double* du, int is_absolute_target, double* steps) {
    int f = blockDim.x * blockIdx.x + threadIdx.x;
    if (f >= nf) return;
    int i = faces[3 * f], j = faces[3 * f + 1], k = faces[3 * f + 2];
    double ux = uv[2 * j] - uv[2 * i], uy = uv[2 * j + 1] - uv[2 * i + 1];
    double vx = uv[2 * k] - uv[2 * i], vy = uv[2 * k + 1] - uv[2 * i + 1];
    double dx = du[2 * j] - du[2 * i], dy = du[2 * j + 1] - du[2 * i + 1];
    double ex = du[2 * k] - du[2 * i], ey = du[2 * k + 1] - du[2 * i + 1];
    if (is_absolute_target) { dx -= ux; dy -= uy; ex -= vx; ey -= vy; }
    double r = dev_pos_root(dx * ey - dy * ex, dx * vy + ux * ey - dy * vx - uy * ex, ux * vy - uy * vx);
    steps[f] = isfinite(r) ? fmin(1.0, 0.8 * r) : 1.0;
}

__global__ void k_trial_uv(int n, const double* uv, const double* dir,
                           double step, int is_absolute_target, double* cand) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k < 2 * n) {
        double d = is_absolute_target ? (dir[k] - uv[k]) : dir[k];
        cand[k] = uv[k] + step * d;
    }
}

__global__ void k_reduce_f64(int count, const double* in, double* out, int mode) {
    __shared__ double sh[256];
    unsigned lane = threadIdx.x;
    unsigned idx = blockIdx.x * blockDim.x + lane;
    double v = (idx < static_cast<unsigned>(count)) ? in[idx] : (mode ? WF_DEV_INF : 0.0);
    sh[lane] = v;
    __syncthreads();
    for (unsigned sp = 128; sp; sp >>= 1) {
        if (lane < sp) sh[lane] = mode ? fmin(sh[lane], sh[lane + sp]) : (sh[lane] + sh[lane + sp]);
        __syncthreads();
    }
    if (lane == 0) out[blockIdx.x] = sh[0];
}

double run_reduce(int count, const double* d_in, GpuBuf<double>& r0, GpuBuf<double>& r1, int mode) {
    const double* src = d_in;
    double* dst = r0.ptr;
    int cnt = count;
    while (cnt > 1) {
        const unsigned grid = static_cast<unsigned>((cnt + 255) / 256);
        k_reduce_f64<<<grid, 256>>>(cnt, src, dst, mode);
        cnt = static_cast<int>(grid);
        src = dst;
        dst = (src == r0.ptr) ? r1.ptr : r0.ptr;
    }
    double out = 0.0;
    cuda_chk(cudaMemcpy(&out, src, sizeof(double), cudaMemcpyDeviceToHost), "reduce D2H");
    return out;
}

// Build full symmetric 2x2-block CSR topology (sorted columns per row) + face-ref gather map.
struct Full2x2Topology {
    std::vector<int> vf_off, vf_refs;
    std::vector<int> csr, rows, cols, offsets, refs;
};

Full2x2Topology build_full_2x2_topology(int n, int nf, const int32_t* faces) {
    Full2x2Topology t;
    t.vf_off.assign(static_cast<size_t>(n) + 1, 0);
    for (int i = 0; i < 3 * nf; ++i) ++t.vf_off[static_cast<size_t>(faces[i]) + 1];
    std::partial_sum(t.vf_off.begin(), t.vf_off.end(), t.vf_off.begin());
    t.vf_refs.resize(static_cast<size_t>(3 * nf));
    {
        std::vector<int> cur = t.vf_off;
        for (int i = 0; i < 3 * nf; ++i) t.vf_refs[static_cast<size_t>(cur[static_cast<size_t>(faces[i])]++)] = i;
    }

    t.csr.assign(static_cast<size_t>(2 * n) + 1, 0);
    t.rows.reserve(static_cast<size_t>(28 * n));
    t.cols.reserve(static_cast<size_t>(28 * n));
    t.offsets.reserve(static_cast<size_t>(28 * n) + 1);
    t.refs.reserve(static_cast<size_t>(42 * nf));

    constexpr int kBits = 27;
    std::vector<uint64_t> blks;
    for (int v = 0; v < n; ++v) {
        blks.clear();
        for (int p = t.vf_off[static_cast<size_t>(v)]; p < t.vf_off[static_cast<size_t>(v) + 1]; ++p) {
            const int corner = t.vf_refs[static_cast<size_t>(p)], f = corner / 3;
            for (int j = 0; j < 3; ++j) {
                const int w = faces[3 * f + j];
                const int loc = 3 * (corner % 3) + j;
                blks.push_back((uint64_t(w) << 32) | (uint64_t(loc) << kBits) | uint64_t(f));
            }
        }
        std::sort(blks.begin(), blks.end());
        for (int row = 2 * v; row < 2 * v + 2; ++row) {
            t.csr[static_cast<size_t>(row)] = static_cast<int>(t.cols.size());
            if (blks.empty()) {
                t.rows.push_back(row);
                t.cols.push_back(row);
                t.offsets.push_back(static_cast<int>(t.refs.size()));
                continue;
            }
            for (size_t i = 0; i < blks.size();) {
                const int w = static_cast<int>(blks[i] >> 32);
                size_t e = i + 1;
                while (e < blks.size() && static_cast<int>(blks[e] >> 32) == w) ++e;
                for (int col = 2 * w; col < 2 * w + 2; ++col) {
                    t.rows.push_back(row);
                    t.cols.push_back(col);
                    t.offsets.push_back(static_cast<int>(t.refs.size()));
                    for (size_t q = i; q < e; ++q) {
                        const uint32_t val = static_cast<uint32_t>(blks[q]);
                        t.refs.push_back(static_cast<int>(9 * (val & ((1u << kBits) - 1)) + (val >> kBits)));
                    }
                }
                i = e;
            }
        }
    }
    t.csr[static_cast<size_t>(2 * n)] = static_cast<int>(t.cols.size());
    t.offsets.push_back(static_cast<int>(t.refs.size()));
    return t;
}

}  // namespace
}  // namespace wf::surface_cuda

extern "C" int wf_surface_cuda_info(int device, wf_surface_cuda_info_v1* out,
                                    char* error, size_t error_bytes) {
    if (error && error_bytes) error[0] = '\0';
    try {
        if (!out || out->struct_size != sizeof(*out))
            throw std::invalid_argument("invalid wf_surface_cuda_info ABI");
        int count = 0;
        wf::surface_cuda::cuda_chk(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (count <= 0) throw std::runtime_error("no CUDA devices available");
        const int dev = (device >= 0) ? device : 0;
        if (dev >= count) throw std::invalid_argument("invalid CUDA device ordinal");
        cudaDeviceProp props{};
        wf::surface_cuda::cuda_chk(cudaGetDeviceProperties(&props, dev), "cudaGetDeviceProperties");
        int ratio = 2;
        cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, dev);
        out->device = dev;
        out->cc_major = props.major;
        out->cc_minor = props.minor;
        out->fp32_to_fp64_ratio = ratio;
        out->has_cudss = wf::surface_cuda::CudssApi::instance().available() ? 1 : 0;
        out->recommended_precision =
            (ratio >= 16) ? WF_SURFACE_PREC_MIXED_FP32_FP64 : WF_SURFACE_PREC_FP64;
        std::strncpy(out->device_name, props.name, sizeof(out->device_name) - 1);
        out->device_name[sizeof(out->device_name) - 1] = '\0';
        return 0;
    } catch (const std::exception& e) {
        if (error && error_bytes) std::snprintf(error, error_bytes, "%s", e.what());
    } catch (...) {
        if (error && error_bytes) std::snprintf(error, error_bytes, "unknown CUDA info error");
    }
    return 1;
}

extern "C" int wf_cuda_lscm_v1(const wf_cuda_lscm_in_v1* in,
                               wf_cuda_lscm_out_v1* out,
                               char* error, size_t error_bytes) {
    if (error && error_bytes) error[0] = '\0';
    try {
        if (!in || !out || in->struct_size != sizeof(*in) || out->struct_size != sizeof(*out))
            throw std::invalid_argument("invalid wf_cuda_lscm_v1 ABI");
        using namespace wf::surface_cuda;
        const auto t0 = Clock::now();
        select_best_gpu(in->device);
        const int n = static_cast<int>(in->nv);
        const int nf = static_cast<int>(in->nf);
        if (n == 0 || nf == 0 || !in->vertices || !in->faces || !out->out_uv)
            throw std::invalid_argument("empty LSCM input");

        std::vector<uint8_t> fixed(static_cast<size_t>(n), 0);
        std::vector<double> uv(static_cast<size_t>(2 * n), 0.0);
        for (uint32_t k = 0; k < in->num_pins; ++k) {
            const int pv = in->pin_vertices[k];
            if (pv < 0 || pv >= n) throw std::invalid_argument("invalid LSCM pin vertex");
            fixed[static_cast<size_t>(pv)] = 1;
            uv[static_cast<size_t>(2 * pv)] = in->pin_uv[2 * k];
            uv[static_cast<size_t>(2 * pv + 1)] = in->pin_uv[2 * k + 1];
        }
        std::vector<int> free_id(static_cast<size_t>(n), -1);
        std::vector<int> free_verts;
        free_verts.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            if (!fixed[static_cast<size_t>(i)]) {
                free_id[static_cast<size_t>(i)] = static_cast<int>(free_verts.size());
                free_verts.push_back(i);
            }
        }
        const int n_free = static_cast<int>(free_verts.size());
        if (n_free == 0) {
            std::copy(uv.begin(), uv.end(), out->out_uv);
            out->used_cudss = 0;
            out->used_mixed_precision = 0;
            out->relative_residual = 0.0;
            out->kernel_ms = 0.0;
            return 0;
        }

        // Compute LSCM complex triangle coefficients c[f][3] matching mesh.cpp::Equation!
        struct EqCoeff { double x[3], y[3]; };
        std::vector<EqCoeff> eqs(static_cast<size_t>(nf));
        for (int f = 0; f < nf; ++f) {
            const int i0 = in->faces[3 * f + 0], i1 = in->faces[3 * f + 1], i2 = in->faces[3 * f + 2];
            const double* p0 = in->vertices + 3 * i0;
            const double* p1 = in->vertices + 3 * i1;
            const double* p2 = in->vertices + 3 * i2;
            const double e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
            const double e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
            const double len = std::sqrt(e1x * e1x + e1y * e1y + e1z * e1z);
            const double cx = e1y * e2z - e1z * e2y;
            const double cy = e1z * e2x - e1x * e2z;
            const double cz = e1x * e2y - e1y * e2x;
            const double area2 = std::sqrt(cx * cx + cy * cy + cz * cz);
            if (!(len > 0.0 && area2 > 0.0 && std::isfinite(len) && std::isfinite(area2)))
                throw std::runtime_error("degenerate LSCM triangle");
            const double y2 = area2 / len;
            const double x2 = (e1x * e2x + e1y * e2y + e1z * e2z) / len;
            const double scale = 1.0 / std::sqrt(area2);
            // Exact match to mesh.cpp::Equation:
            //   c = {(x2-len)*scale + i*y2*scale, -x2*scale - i*y2*scale, len*scale + 0i}
            eqs[static_cast<size_t>(f)].x[0] = (x2 - len) * scale;
            eqs[static_cast<size_t>(f)].y[0] = y2 * scale;
            eqs[static_cast<size_t>(f)].x[1] = -x2 * scale;
            eqs[static_cast<size_t>(f)].y[1] = -y2 * scale;
            eqs[static_cast<size_t>(f)].x[2] = len * scale;
            eqs[static_cast<size_t>(f)].y[2] = 0.0;
        }

        // Build full Hermitian CSR (sorted cols) and RHS for free vertices.
        struct HEntry { int col; double re, im; };
        std::vector<int> row_cnt(static_cast<size_t>(n_free) + 1, 0);
        for (int f = 0; f < nf; ++f) {
            for (int j = 0; j < 3; ++j) {
                const int fj = free_id[static_cast<size_t>(in->faces[3 * f + j])];
                if (fj < 0) continue;
                for (int k = 0; k < 3; ++k) {
                    if (free_id[static_cast<size_t>(in->faces[3 * f + k])] >= 0)
                        ++row_cnt[static_cast<size_t>(fj) + 1];
                }
            }
        }
        std::partial_sum(row_cnt.begin(), row_cnt.end(), row_cnt.begin());
        std::vector<int> cur = row_cnt;
        std::vector<HEntry> raw(static_cast<size_t>(row_cnt.back()));
        std::vector<cuDoubleComplex> h_rhs(static_cast<size_t>(n_free), make_cuDoubleComplex(0.0, 0.0));

        for (int f = 0; f < nf; ++f) {
            const EqCoeff& eq = eqs[static_cast<size_t>(f)];
            // Contribution from pinned vertices to RHS: -A_fp * z_p
            double pr = 0.0, pi = 0.0;
            for (int k = 0; k < 3; ++k) {
                const int vk = in->faces[3 * f + k];
                if (!fixed[static_cast<size_t>(vk)]) continue;
                const double uk = uv[static_cast<size_t>(2 * vk)];
                const double vk_im = uv[static_cast<size_t>(2 * vk + 1)];
                pr += eq.x[k] * uk - eq.y[k] * vk_im;
                pi += eq.y[k] * uk + eq.x[k] * vk_im;
            }
            for (int j = 0; j < 3; ++j) {
                const int fj = free_id[static_cast<size_t>(in->faces[3 * f + j])];
                if (fj < 0) continue;
                const double xj = eq.x[j], yj = eq.y[j];
                if (pr != 0.0 || pi != 0.0) {
                    h_rhs[static_cast<size_t>(fj)].x -= (xj * pr + yj * pi);
                    h_rhs[static_cast<size_t>(fj)].y -= (xj * pi - yj * pr);
                }
                for (int k = 0; k < 3; ++k) {
                    const int fk = free_id[static_cast<size_t>(in->faces[3 * f + k])];
                    if (fk < 0) continue;
                    const double xk = eq.x[k], yk = eq.y[k];
                    // H(fj, fk) = conj(c_j) * c_k = (xj*xk + yj*yk) + i*(xj*yk - yj*xk)
                    raw[static_cast<size_t>(cur[static_cast<size_t>(fj)]++)] = {
                        fk, xj * xk + yj * yk, xj * yk - yj * xk
                    };
                }
            }
        }

        std::vector<int> h_ptr(static_cast<size_t>(n_free) + 1, 0);
        std::vector<int> h_col;
        std::vector<cuDoubleComplex> h_val;
        h_col.reserve(static_cast<size_t>(7 * n_free));
        h_val.reserve(static_cast<size_t>(7 * n_free));
        for (int i = 0; i < n_free; ++i) {
            const int b = row_cnt[static_cast<size_t>(i)], e = row_cnt[static_cast<size_t>(i) + 1];
            std::sort(raw.begin() + b, raw.begin() + e,
                      [](const HEntry& a, const HEntry& b_e) { return a.col < b_e.col; });
            for (int p = b; p < e;) {
                const int col = raw[static_cast<size_t>(p)].col;
                double sr = 0.0, si = 0.0;
                while (p < e && raw[static_cast<size_t>(p)].col == col) {
                    sr += raw[static_cast<size_t>(p)].re;
                    si += raw[static_cast<size_t>(p)].im;
                    ++p;
                }
                if (col == i) si = 0.0;
                h_col.push_back(col);
                h_val.push_back(make_cuDoubleComplex(sr, si));
            }
            h_ptr[static_cast<size_t>(i) + 1] = static_cast<int>(h_col.size());
        }

        GpuHermitianSpdSolver solver(n_free, h_ptr, h_col, in->precision_mode);
        GpuBuf<cuDoubleComplex> d_val, d_rhs, d_sol(static_cast<size_t>(n_free));
        d_val.upload(h_val.data(), h_val.size());
        d_rhs.upload(h_rhs.data(), h_rhs.size());

        double rel_res = 0.0;
        if (!solver.factor_and_solve(d_val.ptr, d_rhs.ptr, d_sol.ptr, 1e-13, rel_res))
            throw std::runtime_error("GPU LSCM Hermitian factorization failed");

        std::vector<cuDoubleComplex> h_sol(static_cast<size_t>(n_free));
        d_sol.download(h_sol.data(), static_cast<size_t>(n_free));
        for (int fi = 0; fi < n_free; ++fi) {
            const int v = free_verts[static_cast<size_t>(fi)];
            uv[static_cast<size_t>(2 * v)] = h_sol[static_cast<size_t>(fi)].x;
            uv[static_cast<size_t>(2 * v + 1)] = h_sol[static_cast<size_t>(fi)].y;
        }
        std::copy(uv.begin(), uv.end(), out->out_uv);
        out->used_cudss = solver.used_cudss() ? 1 : 0;
        out->used_mixed_precision = solver.used_mixed() ? 1 : 0;
        out->relative_residual = rel_res;
        out->kernel_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return 0;
    } catch (const std::exception& e) {
        if (error && error_bytes) std::snprintf(error, error_bytes, "%s", e.what());
    } catch (...) {
        if (error && error_bytes) std::snprintf(error, error_bytes, "unknown GPU LSCM failure");
    }
    return 1;
}

extern "C" int wf_cuda_fibre_slim_v1(const wf_cuda_fibre_slim_in_v1* in,
                                     wf_cuda_fibre_slim_out_v1* out,
                                     char* error, size_t error_bytes) {
    if (error && error_bytes) error[0] = '\0';
    try {
        if (!in || !out || in->struct_size != sizeof(*in) || out->struct_size != sizeof(*out))
            throw std::invalid_argument("invalid wf_cuda_fibre_slim_v1 ABI");
        using namespace wf::surface_cuda;
        const auto t0 = Clock::now();
        select_best_gpu(in->device);
        const int n = static_cast<int>(in->nv);
        const int nf = static_cast<int>(in->nf);
        if (n == 0 || nf == 0 || !in->faces || !in->grad || !in->area2 || !out->out_uv)
            throw std::invalid_argument("invalid GPU fibre-slim input");

        const auto topo = build_full_2x2_topology(n, nf, in->faces);
        std::vector<double> h_uv(static_cast<size_t>(2 * n), 0.0);
        bool used_poisson = false;
        bool any_cudss = false;
        bool any_mixed = false;

        // Step 1: Optional GPU Real Poisson seed (vertex 0 pinned = 0).
        if (in->seed_uv) {
            std::copy(in->seed_uv, in->seed_uv + 2 * n, h_uv.begin());
        } else {
            std::vector<int> p_ptr(static_cast<size_t>(n) + 1, 0), p_col;
            std::vector<double> p_val, p_ru(static_cast<size_t>(n), 0.0), p_rv(static_cast<size_t>(n), 0.0);
            p_col.reserve(static_cast<size_t>(7 * n));
            p_val.reserve(static_cast<size_t>(7 * n));
            p_col.push_back(0);
            p_val.push_back(1.0);
            p_ptr[1] = 1;
            std::vector<std::pair<int, double>> row_t;
            for (int v = 1; v < n; ++v) {
                row_t.clear();
                double su = 0.0, sv = 0.0;
                for (int p = topo.vf_off[static_cast<size_t>(v)]; p < topo.vf_off[static_cast<size_t>(v) + 1]; ++p) {
                    const int ref = topo.vf_refs[static_cast<size_t>(p)];
                    const int f = ref / 3, ci = ref % 3;
                    const double a2 = in->area2[f];
                    const double gix = in->grad[6 * f + 2 * ci], giy = in->grad[6 * f + 2 * ci + 1];
                    su += a2 * gix;
                    sv += a2 * giy;
                    for (int cj = 0; cj < 3; ++cj) {
                        const int w = in->faces[3 * f + cj];
                        if (w == 0) continue;
                        const double gjx = in->grad[6 * f + 2 * cj], gjy = in->grad[6 * f + 2 * cj + 1];
                        row_t.push_back({w, a2 * (gix * gjx + giy * gjy)});
                    }
                }
                p_ru[static_cast<size_t>(v)] = su;
                p_rv[static_cast<size_t>(v)] = sv;
                std::sort(row_t.begin(), row_t.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
                for (size_t i = 0; i < row_t.size();) {
                    const int w = row_t[i].first;
                    double sum = 0.0;
                    while (i < row_t.size() && row_t[i].first == w) sum += row_t[i++].second;
                    p_col.push_back(w);
                    p_val.push_back(sum);
                }
                p_ptr[static_cast<size_t>(v) + 1] = static_cast<int>(p_col.size());
            }
            GpuRealSpdSolver p_solver(n, p_ptr, p_col, in->precision_mode);
            GpuBuf<double> d_pval, d_prhs, d_psol(static_cast<size_t>(n));
            d_pval.upload(p_val.data(), p_val.size());
            d_prhs.upload(p_ru.data(), p_ru.size());
            if (!p_solver.factor_and_solve(d_pval.ptr, d_prhs.ptr, d_psol.ptr, 1e-10))
                throw std::runtime_error("GPU Poisson seed factorization failed");
            std::vector<double> sol_u(static_cast<size_t>(n)), sol_v(static_cast<size_t>(n));
            d_psol.download(sol_u.data(), static_cast<size_t>(n));
            d_prhs.upload(p_rv.data(), p_rv.size());
            if (!p_solver.solve_rhs(d_pval.ptr, d_prhs.ptr, d_psol.ptr, 1e-10))
                throw std::runtime_error("GPU Poisson seed V-solve failed");
            d_psol.download(sol_v.data(), static_cast<size_t>(n));
            any_cudss = any_cudss || p_solver.used_cudss();
            any_mixed = any_mixed || p_solver.used_mixed();
            for (int i = 0; i < n; ++i) {
                h_uv[static_cast<size_t>(2 * i)] = sol_u[static_cast<size_t>(i)];
                h_uv[static_cast<size_t>(2 * i + 1)] = sol_v[static_cast<size_t>(i)];
            }
            used_poisson = true;
        }

        // Step 2: Resident GPU Fibre-Aligned SLIM loop!
        const int nnz = topo.csr.back();
        GpuBuf<int32_t> d_faces; d_faces.upload(in->faces, static_cast<size_t>(3 * nf));
        GpuBuf<int> d_off, d_refs, d_rows, d_cols, d_vfoff, d_vfrefs;
        d_off.upload(topo.offsets.data(), topo.offsets.size());
        d_refs.upload(topo.refs.data(), topo.refs.size());
        d_rows.upload(topo.rows.data(), topo.rows.size());
        d_cols.upload(topo.cols.data(), topo.cols.size());
        d_vfoff.upload(topo.vf_off.data(), topo.vf_off.size());
        d_vfrefs.upload(topo.vf_refs.data(), topo.vf_refs.size());

        GpuBuf<double> d_grad, d_area2, d_uv, d_cand(static_cast<size_t>(2 * n)),
                       d_terms(static_cast<size_t>(7 * nf)), d_vals(static_cast<size_t>(nnz)),
                       d_rhs(static_cast<size_t>(2 * n)), d_du(static_cast<size_t>(2 * n)),
                       d_ef(static_cast<size_t>(nf)), d_sv(static_cast<size_t>(nf)),
                       d_steps(static_cast<size_t>(nf)),
                       d_r0(static_cast<size_t>((nf + 255) / 256)),
                       d_r1(static_cast<size_t>((nf + 255) / 256));
        d_grad.upload(in->grad, static_cast<size_t>(6 * nf));
        d_area2.upload(in->area2, static_cast<size_t>(nf));
        d_uv.upload(h_uv.data(), static_cast<size_t>(2 * n));

        const unsigned grid_f = static_cast<unsigned>((nf + 255) / 256);
        const unsigned grid_2n = static_cast<unsigned>((2 * n + 255) / 256);
        const unsigned grid_nnz = static_cast<unsigned>((nnz + 255) / 256);

        k_fa_energy<<<grid_f, 256>>>(nf, d_faces.ptr, d_grad.ptr, d_area2.ptr, d_uv.ptr,
                                     in->align_weight, d_ef.ptr, d_sv.ptr);
        const double min_sv = run_reduce(nf, d_sv.ptr, d_r0, d_r1, 1);
        double e_cur = run_reduce(nf, d_ef.ptr, d_r0, d_r1, 0);
        const double sv_floor = in->seed_uv ? 0.0 : 1e-6;
        if (!std::isfinite(e_cur) || !(min_sv > sv_floor))
            throw std::runtime_error("GPU fibre-slim seed contains flipped or singular faces");
        out->initial_energy = e_cur;
        out->used_poisson_seed = used_poisson ? 1 : 0;

        GpuRealSpdSolver s_solver(2 * n, topo.csr, topo.cols, in->precision_mode, true, true, true);
        GpuBuf<double> d_grad_n2(1);
        constexpr int kAaM = 5;
        bool use_aa = false;
        std::vector<GpuBuf<double>> d_dg(kAaM), d_dt(kAaM);
        GpuBuf<double> d_g_prev, d_t_prev, d_g_cur;
        {
            size_t free_b = 0, tot_b = 0;
            const size_t n2_bytes = static_cast<size_t>(2 * n) * sizeof(double);
            const size_t aa_need = static_cast<size_t>(2 * kAaM + 3) * n2_bytes;
            if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b > aa_need + (256ULL << 20)) {
                try {
                    for (int i = 0; i < kAaM; ++i) {
                        d_dg[i].alloc(static_cast<size_t>(2 * n));
                        d_dt[i].alloc(static_cast<size_t>(2 * n));
                    }
                    d_g_prev.alloc(static_cast<size_t>(2 * n));
                    d_t_prev.alloc(static_cast<size_t>(2 * n));
                    d_g_cur.alloc(static_cast<size_t>(2 * n));
                    use_aa = true;
                } catch (...) {
                    for (int i = 0; i < kAaM; ++i) {
                        d_dg[i] = GpuBuf<double>{};
                        d_dt[i] = GpuBuf<double>{};
                    }
                    d_g_prev = GpuBuf<double>{};
                    d_t_prev = GpuBuf<double>{};
                    d_g_cur = GpuBuf<double>{};
                    use_aa = false;
                }
            }
        }
        bool aa_has_prev = false;
        int aa_p = 0;
        int aa_head = 0;
        int aa_rejects = 0;
        auto gpu_dot_2n = [&](const double* a, const double* b) -> double {
            d_grad_n2.zero(1);
            k_dot_real<<<grid_2n, 256>>>(2 * n, a, b, d_grad_n2.ptr);
            double v = 0.0;
            d_grad_n2.download(&v, 1);
            return v;
        };
        constexpr double kProx = 1e-5;
        const double ideal_e = 4.0 * std::max(std::accumulate(in->area2, in->area2 + nf, 0.0), 1e-12);
        wf::slim_probe::FibreStop stop(in->area2, nf);
        int small_rel_streak = 0;
        uint32_t iters_done = 0;
        bool converged = false;

        for (uint32_t iter = 0; iter < in->max_iterations; ++iter) {
            k_fa_local<<<grid_f, 256>>>(nf, d_faces.ptr, d_grad.ptr, d_uv.ptr, in->align_weight, d_terms.ptr);
            k_assemble_rhs_2x2<<<grid_2n, 256>>>(n, d_vfoff.ptr, d_vfrefs.ptr, d_grad.ptr, d_area2.ptr,
                                                 d_terms.ptr, nullptr, 0.0, d_rhs.ptr);
            bool solved = false;
            for (double mult : {1e-8, 1e-6, 1e-4, 1e-2}) {
                k_assemble_full_2x2<<<grid_nnz, 256>>>(nnz, d_off.ptr, d_refs.ptr, d_rows.ptr, d_cols.ptr,
                                                       d_grad.ptr, d_area2.ptr, d_terms.ptr, kProx, mult, d_vals.ptr);
                if (s_solver.factor_and_solve(d_vals.ptr, d_rhs.ptr, d_du.ptr, 1e-10)) {
                    any_cudss = any_cudss || s_solver.used_cudss();
                    any_mixed = any_mixed || s_solver.used_mixed();
                    solved = true;
                    break;
                }
            }
            if (!solved) throw std::runtime_error("GPU fibre-slim factorization failed");

            k_flip_bound_du<<<grid_f, 256>>>(nf, d_faces.ptr, d_uv.ptr, d_du.ptr, 0, d_steps.ptr);
            double step = run_reduce(nf, d_steps.ptr, d_r0, d_r1, 1);
            if (!(step > 0.0 && step <= 1.0)) step = 1.0;

            double e_next = e_cur;
            double accepted_step = 0.0;
            bool accepted = false;
            for (int bt = 0; bt < 24 && step > 1e-12; ++bt) {
                k_trial_uv<<<grid_2n, 256>>>(n, d_uv.ptr, d_du.ptr, step, 0, d_cand.ptr);
                k_fa_energy<<<grid_f, 256>>>(nf, d_faces.ptr, d_grad.ptr, d_area2.ptr, d_cand.ptr,
                                             in->align_weight, d_ef.ptr, nullptr);
                e_next = run_reduce(nf, d_ef.ptr, d_r0, d_r1, 0);
                if (std::isfinite(e_next) && e_next < e_cur) {
                    if (use_aa) {
                        k_aa_sub<<<grid_2n, 256>>>(2 * n, d_cand.ptr, d_uv.ptr, d_g_cur.ptr);
                    }
                    std::swap(d_uv.ptr, d_cand.ptr);
                    accepted_step = step;
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            iters_done = iter + 1;
            if (!accepted) {
                d_grad_n2.zero(1);
                k_dot_real<<<grid_2n, 256>>>(2 * n, d_rhs.ptr, d_rhs.ptr, d_grad_n2.ptr);
                double g2 = 0.0;
                d_grad_n2.download(&g2, 1);
                converged = stop.stationary(g2, e_cur);
                break;
            }
            if (use_aa) {
                const size_t n2_bytes = static_cast<size_t>(2 * n) * sizeof(double);
                const bool had_prev = aa_has_prev;
                if (had_prev) {
                    const int slot = aa_head;
                    k_aa_sub<<<grid_2n, 256>>>(2 * n, d_g_cur.ptr, d_g_prev.ptr, d_dg[slot].ptr);
                    k_aa_sub<<<grid_2n, 256>>>(2 * n, d_uv.ptr, d_t_prev.ptr, d_dt[slot].ptr);
                    aa_head = (aa_head + 1) % kAaM;
                    if (aa_p < kAaM) ++aa_p;
                }
                // Save G(x_k) BEFORE any AA swap so d_t_prev is never contaminated with x_AA.
                cuda_chk(cudaMemcpy(d_g_prev.ptr, d_g_cur.ptr, n2_bytes, cudaMemcpyDeviceToDevice), "AA save g");
                cuda_chk(cudaMemcpy(d_t_prev.ptr, d_uv.ptr, n2_bytes, cudaMemcpyDeviceToDevice), "AA save t");
                aa_has_prev = true;
                if (had_prev && aa_p >= 1) {
                    double G[kAaM * kAaM]{};
                    double rhs_aa[kAaM]{};
                    double gamma[kAaM]{};
                    double tr = 0.0;
                    bool dots_ok = true;
                    for (int i = 0; i < aa_p && dots_ok; ++i) {
                        const int si = (aa_head - aa_p + i + kAaM) % kAaM;
                        rhs_aa[i] = gpu_dot_2n(d_dg[si].ptr, d_g_cur.ptr);
                        if (!std::isfinite(rhs_aa[i])) dots_ok = false;
                        for (int j = i; j < aa_p && dots_ok; ++j) {
                            const int sj = (aa_head - aa_p + j + kAaM) % kAaM;
                            const double d = gpu_dot_2n(d_dg[si].ptr, d_dg[sj].ptr);
                            if (!std::isfinite(d)) { dots_ok = false; break; }
                            G[i * aa_p + j] = d;
                            G[j * aa_p + i] = d;
                        }
                        tr += G[i * aa_p + i];
                    }
                    bool aa_accepted = false;
                    if (dots_ok && tr > 0.0 && std::isfinite(tr)) {
                        const double reg = 1e-10 * (tr / aa_p) + 1e-14;
                        for (int i = 0; i < aa_p; ++i) G[i * aa_p + i] += reg;
                        if (solve_small_spd_host(aa_p, G, rhs_aa, gamma)) {
                            double l1 = 0.0;
                            for (int i = 0; i < aa_p; ++i) l1 += std::abs(gamma[i]);
                            if (std::isfinite(l1) && l1 <= 20.0) {
                                cuda_chk(cudaMemcpy(d_cand.ptr, d_uv.ptr, n2_bytes, cudaMemcpyDeviceToDevice), "AA D2D");
                                for (int i = 0; i < aa_p; ++i) {
                                    const int si = (aa_head - aa_p + i + kAaM) % kAaM;
                                    k_aa_axpy_sub<<<grid_2n, 256>>>(2 * n, gamma[i], d_dt[si].ptr, d_cand.ptr);
                                }
                                k_aa_sub<<<grid_2n, 256>>>(2 * n, d_cand.ptr, d_uv.ptr, d_du.ptr);
                                k_flip_bound_du<<<grid_f, 256>>>(nf, d_faces.ptr, d_uv.ptr, d_du.ptr, 0, d_steps.ptr);
                                const double aa_flip = run_reduce(nf, d_steps.ptr, d_r0, d_r1, 1);
                                if (aa_flip >= 1.0) {
                                    k_fa_energy<<<grid_f, 256>>>(nf, d_faces.ptr, d_grad.ptr, d_area2.ptr, d_cand.ptr,
                                                                 in->align_weight, d_ef.ptr, d_sv.ptr);
                                    const double aa_sv = run_reduce(nf, d_sv.ptr, d_r0, d_r1, 1);
                                    const double e_aa = run_reduce(nf, d_ef.ptr, d_r0, d_r1, 0);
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
                        aa_p = 0;
                        aa_head = 0;
                        aa_has_prev = false;
                        aa_rejects = 0;
                    }
                }
            }
            const double rel = (e_cur - e_next) / std::max(e_cur, 1.0);
            if (rel <= in->rtol) ++small_rel_streak;
            else small_rel_streak = 0;
            converged = (e_next <= 16.0 * ideal_e && small_rel_streak >= 5 && accepted_step >= 0.05) ||
                        (iter >= 200 && small_rel_streak >= 12 && accepted_step >= 0.05);
            e_cur = e_next;
            if (converged) break;
        }

        d_uv.download(out->out_uv, static_cast<size_t>(2 * n));
        out->iterations = iters_done;
        out->converged = converged ? 1 : 0;
        out->used_cudss = any_cudss ? 1 : 0;
        out->used_mixed_precision = any_mixed ? 1 : 0;
        out->final_energy = e_cur;
        out->kernel_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return 0;
    } catch (const std::exception& e) {
        if (error && error_bytes) std::snprintf(error, error_bytes, "%s", e.what());
    } catch (...) {
        if (error && error_bytes) std::snprintf(error, error_bytes, "unknown GPU fibre-slim failure");
    }
    return 1;
}

extern "C" int wf_cuda_slim_v2(const wf_cuda_slim_in_v2* in,
                               wf_cuda_slim_out_v2* out,
                               char* error, size_t error_bytes) {
    if (error && error_bytes) error[0] = '\0';
    try {
        if (!in || !out || in->struct_size != sizeof(*in) || out->struct_size != sizeof(*out))
            throw std::invalid_argument("invalid wf_cuda_slim_v2 ABI");
        using namespace wf::surface_cuda;
        const auto t0 = Clock::now();
        select_best_gpu(in->device);
        const int n = static_cast<int>(in->xyz_count / 3);
        const int nf = static_cast<int>(in->face_index_count / 3);
        if (n <= 0 || nf <= 0 || in->max_iterations <= 0 || !out->uv || !out->history)
            throw std::invalid_argument("invalid wf_cuda_slim_v2 inputs");

        std::vector<double> grad(static_cast<size_t>(6 * nf)), area2(static_cast<size_t>(nf));
        double total_area = 0.0;
        for (int f = 0; f < nf; ++f) {
            const int* tri = in->faces + 3 * f;
            const double* p0 = in->xyz + 3 * tri[0];
            const double* p1 = in->xyz + 3 * tri[1];
            const double* p2 = in->xyz + 3 * tri[2];
            const double x = p1[0] - p0[0], y = p1[1] - p0[1], z = p1[2] - p0[2];
            const double u = p2[0] - p0[0], v = p2[1] - p0[1], w = p2[2] - p0[2];
            const double a = y * w - z * v, b = z * u - x * w, c = x * v - y * u;
            const double len = std::sqrt(x * x + y * y + z * z);
            const double ar = std::sqrt(a * a + b * b + c * c);
            if (!(ar > 0.0 && len > 0.0 && std::isfinite(ar) && std::isfinite(len)))
                throw std::runtime_error("degenerate triangle in slim_v2");
            const double h = ar / len, proj = (x * u + y * v + z * w) / len;
            grad[static_cast<size_t>(6 * f + 0)] = -1.0 / len;
            grad[static_cast<size_t>(6 * f + 1)] = (proj - len) / (len * h);
            grad[static_cast<size_t>(6 * f + 2)] = 1.0 / len;
            grad[static_cast<size_t>(6 * f + 3)] = -proj / (len * h);
            grad[static_cast<size_t>(6 * f + 4)] = 0.0;
            grad[static_cast<size_t>(6 * f + 5)] = 1.0 / h;
            area2[static_cast<size_t>(f)] = ar;
            total_area += 0.5 * ar;
        }

        const auto topo = build_full_2x2_topology(n, nf, in->faces);
        const int nnz = topo.csr.back();
        GpuBuf<int32_t> d_faces; d_faces.upload(in->faces, static_cast<size_t>(3 * nf));
        GpuBuf<int> d_off, d_refs, d_rows, d_cols, d_vfoff, d_vfrefs;
        d_off.upload(topo.offsets.data(), topo.offsets.size());
        d_refs.upload(topo.refs.data(), topo.refs.size());
        d_rows.upload(topo.rows.data(), topo.rows.size());
        d_cols.upload(topo.cols.data(), topo.cols.size());
        d_vfoff.upload(topo.vf_off.data(), topo.vf_off.size());
        d_vfrefs.upload(topo.vf_refs.data(), topo.vf_refs.size());

        GpuBuf<double> d_grad, d_area2, d_uv, d_cand(static_cast<size_t>(2 * n)),
                       d_terms(static_cast<size_t>(7 * nf)), d_vals(static_cast<size_t>(nnz)),
                       d_rhs(static_cast<size_t>(2 * n)), d_sol(static_cast<size_t>(2 * n)),
                       d_ef(static_cast<size_t>(nf)), d_steps(static_cast<size_t>(nf)),
                       d_r0(static_cast<size_t>((nf + 255) / 256)),
                       d_r1(static_cast<size_t>((nf + 255) / 256));
        d_grad.upload(grad.data(), grad.size());
        d_area2.upload(area2.data(), area2.size());
        d_uv.upload(in->seed, static_cast<size_t>(2 * n));

        const unsigned grid_f = static_cast<unsigned>((nf + 255) / 256);
        const unsigned grid_2n = static_cast<unsigned>((2 * n + 255) / 256);
        const unsigned grid_nnz = static_cast<unsigned>((nnz + 255) / 256);

        k_sd_energy<<<grid_f, 256>>>(nf, d_faces.ptr, d_grad.ptr, d_area2.ptr, d_uv.ptr, d_ef.ptr);
        const double init_e = run_reduce(nf, d_ef.ptr, d_r0, d_r1, 0) / total_area;
        if (!(init_e > 0.0 && std::isfinite(init_e))) throw std::runtime_error("invalid slim_v2 initial energy");
        out->history[0] = init_e;

        GpuRealSpdSolver solver(2 * n, topo.csr, topo.cols, in->precision_mode, true, true, false);
        out->iterations = 0;
        out->converged = 0;
        out->nnz = nnz;
        out->accepted = 0;
        out->clipped = 0;
        out->backtracks = 0;
        bool any_mixed = false;

        for (int iter = 0; iter < in->max_iterations; ++iter) {
            const double before = out->history[iter];
            k_sd_local<<<grid_f, 256>>>(nf, d_faces.ptr, d_grad.ptr, d_uv.ptr, d_terms.ptr);
            k_assemble_full_2x2<<<grid_nnz, 256>>>(nnz, d_off.ptr, d_refs.ptr, d_rows.ptr, d_cols.ptr,
                                                   d_grad.ptr, d_area2.ptr, d_terms.ptr, 1e-4, 0.0, d_vals.ptr);
            k_assemble_rhs_2x2<<<grid_2n, 256>>>(n, d_vfoff.ptr, d_vfrefs.ptr, d_grad.ptr, d_area2.ptr,
                                                 d_terms.ptr, d_uv.ptr, 1e-4, d_rhs.ptr);
            if (!solver.factor_and_solve(d_vals.ptr, d_rhs.ptr, d_sol.ptr, 1e-11))
                throw std::runtime_error("GPU slim_v2 factorization failed");
            any_mixed = any_mixed || solver.used_mixed();

            k_flip_bound_du<<<grid_f, 256>>>(nf, d_faces.ptr, d_uv.ptr, d_sol.ptr, 1, d_steps.ptr);
            double step = run_reduce(nf, d_steps.ptr, d_r0, d_r1, 1);
            if (!(step > 0.0 && step <= 1.0)) throw std::runtime_error("invalid GPU slim_v2 flip bound");
            if (step < 1.0) ++out->clipped;

            double after = before;
            for (int att = 0; att < 12; ++att) {
                k_trial_uv<<<grid_2n, 256>>>(n, d_uv.ptr, d_sol.ptr, step, 1, d_cand.ptr);
                k_sd_energy<<<grid_f, 256>>>(nf, d_faces.ptr, d_grad.ptr, d_area2.ptr, d_cand.ptr, d_ef.ptr);
                const double cand_e = run_reduce(nf, d_ef.ptr, d_r0, d_r1, 0) / total_area;
                if (cand_e > 0.0 && cand_e < before) {
                    std::swap(d_uv.ptr, d_cand.ptr);
                    ++out->accepted;
                    after = cand_e;
                    break;
                }
                step *= 0.5;
                ++out->backtracks;
            }
            out->history[++out->iterations] = after;
            if (iter >= 1 && (before - after) / before < in->tolerance) {
                out->converged = 1;
                break;
            }
        }

        d_uv.download(out->uv, static_cast<size_t>(2 * n));
        for (int axis = 0; axis < 2; ++axis) {
            double mn = out->uv[axis];
            for (int i = 1; i < n; ++i) mn = std::min(mn, out->uv[2 * i + axis]);
            for (int i = 0; i < n; ++i) out->uv[2 * i + axis] -= mn;
        }
        out->used_cudss = solver.used_cudss() ? 1 : 0;
        out->used_mixed_precision = any_mixed ? 1 : 0;
        out->seconds = std::chrono::duration<double>(Clock::now() - t0).count();
        return 0;
    } catch (const std::exception& e) {
        if (error && error_bytes) std::snprintf(error, error_bytes, "%s", e.what());
    } catch (...) {
        if (error && error_bytes) std::snprintf(error, error_bytes, "unknown GPU slim_v2 failure");
    }
    return 1;
}
