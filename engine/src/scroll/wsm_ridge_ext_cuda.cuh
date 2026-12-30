#pragma once
// Included once inside wsm_ridge_global_cuda.cu (shares DevBuf, CUDA_CHECK, BX, BY, etc.).
// Adds:
//   - C1: Atomic-free PairTransposedCsr kernels (matvec, RBGS correction, residual-restrict)
//   - C2: Exact 27-point Galerkin Multigrid hierarchy (L1..Lmax) + 8-color symmetric GS
//   - C3: Bf16 V-cycle precision + Polak-Ribiere Flexible PCG (FP64 outer defect)
//   - GPU blind CT-guided local pitch autocorrelation scaling (--ct-pitch)

#include <cuda_bf16.h>

namespace wsm_ext {

// Compact BF16 storage wrapper with FP32 compute semantics.
struct Bf16 {
    uint16_t bits;
    __host__ __device__ Bf16() : bits(0) {}
    __host__ __device__ explicit Bf16(float f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        __nv_bfloat16 b = __float2bfloat16_rn(f);
        bits = *reinterpret_cast<uint16_t*>(&b);
#else
        uint32_t u = 0;
        memcpy(&u, &f, 4);
        if ((u & 0x7fffffffu) > 0x7f800000u) bits = 0x7fc0u;
        else { u += 0x7fffu + ((u >> 16) & 1u); bits = uint16_t(u >> 16); }
#endif
    }
    __host__ __device__ float to_float() const {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
#else
        uint32_t u = uint32_t(bits) << 16;
        float f = 0.0f;
        memcpy(&f, &u, 4);
        return f;
#endif
    }
};

__host__ __device__ __forceinline__ float to_f32(float x) { return x; }
__host__ __device__ __forceinline__ float to_f32(Bf16 x) { return x.to_float(); }
__host__ __device__ __forceinline__ double to_f32(double x) { return x; }

template <typename T>
__host__ __device__ __forceinline__ T from_f32(float x) { return static_cast<T>(x); }
template <>
__host__ __device__ __forceinline__ Bf16 from_f32<Bf16>(float x) { return Bf16(x); }

// ============================================================================
// C1: Atomic-free Node-to-Pair Transposed CSR kernels
// ============================================================================

template <typename Real>
__global__ void pair_csr_gather_add_dot_kernel(
    size_t nt,
    const uint64_t* __restrict__ touched_nodes,
    const uint32_t* __restrict__ node_ptr,
    const uint32_t* __restrict__ pair_id,
    const float* __restrict__ pair_coeff,
    const Real* __restrict__ dots,
    const Real* __restrict__ x,
    Real* __restrict__ y,
    double* __restrict__ dot_out) {
    double local_dot = 0.0;
    for (size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         t < nt; t += size_t(gridDim.x) * blockDim.x) {
        const uint32_t beg = node_ptr[t], end = node_ptr[t + 1];
        Real acc = Real(0);
        for (uint32_t j = beg; j < end; ++j) {
            acc += static_cast<Real>(pair_coeff[j]) * dots[pair_id[j]];
        }
        const uint64_t node = touched_nodes[t];
        y[node] += acc;
        if (dot_out) local_dot += double(x[node]) * double(acc);
    }
    if (dot_out) block_atomic_add_d_1d(dot_out, local_dot);
}

template <typename Real, bool ExplicitEdges>
__global__ void pair_csr_build_inv_d_kernel(
    size_t nt, size_t nz, size_t ny, size_t nx, size_t plane,
    const uint64_t* __restrict__ touched_nodes,
    const float* __restrict__ W,
    const float* __restrict__ wx, const float* __restrict__ wy, const float* __restrict__ wz,
    const Real* __restrict__ pair_diag,
    Real* __restrict__ inv_d_touched) {
    const size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= nt) return;
    const size_t col = touched_nodes[t];
    const size_t z = col / plane;
    const size_t rem = col - z * plane;
    const size_t y = rem / nx;
    const size_t cx = rem - y * nx;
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
    inv_d_touched[t] = (d > Real(0)) ? (Real(1) / d) : Real(0);
}

template <typename Real>
__global__ void pair_csr_rbgs_add_kernel(
    size_t n_color,
    const uint32_t* __restrict__ color_tids,
    const uint64_t* __restrict__ touched_nodes,
    const uint32_t* __restrict__ node_ptr,
    const uint32_t* __restrict__ pair_id,
    const float* __restrict__ pair_coeff,
    const Real* __restrict__ dots,
    const Real* __restrict__ inv_d_touched,
    const Real* __restrict__ b,
    Real* __restrict__ x,
    double* __restrict__ rz_out) {
    double local_rz = 0.0;
    for (size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         k < n_color; k += size_t(gridDim.x) * blockDim.x) {
        const uint32_t t = color_tids[k];
        const uint32_t beg = node_ptr[t], end = node_ptr[t + 1];
        Real ap = Real(0);
        for (uint32_t j = beg; j < end; ++j) {
            ap += static_cast<Real>(pair_coeff[j]) * dots[pair_id[j]];
        }
        const Real dx = -ap * inv_d_touched[t];
        const uint64_t node = touched_nodes[t];
        x[node] += dx;
        if (rz_out) local_rz += double(b[node]) * double(dx);
    }
    if (rz_out) block_atomic_add_d_1d(rz_out, local_rz);
}

// ============================================================================
// C2: Exact 27-point Galerkin Multigrid (stride-2 dyadic prolongation)
// ============================================================================

__host__ __device__ __forceinline__ size_t gal_coarse_dim(size_t n) {
    return (n > 2) ? (n / 2 + 1) : 2;
}

__host__ __device__ __forceinline__ void gal_parent_1d(size_t f, size_t fn, size_t cn,
                                                       size_t& c0, float& w0,
                                                       size_t& c1, float& w1, int& cnt) {
    if (fn == cn) {
        c0 = f; w0 = 1.0f; c1 = f; w1 = 0.0f; cnt = 1;
        return;
    }
    const size_t k = f >> 1;
    if ((f & 1u) == 0u) {
        c0 = k; w0 = 1.0f; c1 = k; w1 = 0.0f; cnt = 1;
    } else if (k + 1 < cn) {
        c0 = k; w0 = 0.5f; c1 = k + 1; w1 = 0.5f; cnt = 2;
    } else {
        c0 = k; w0 = 1.0f; c1 = k; w1 = 0.0f; cnt = 1;
    }
}

// 13 positive half-space offsets (dz, dy, dx) > (0, 0, 0) in lex order.
__device__ __constant__ int8_t GAL_DZ[13] = {0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1};
__device__ __constant__ int8_t GAL_DY[13] = {0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1};
__device__ __constant__ int8_t GAL_DX[13] = {1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1};

static constexpr int8_t GAL_DZ_H[13] = {0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static constexpr int8_t GAL_DY_H[13] = {0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1};
static constexpr int8_t GAL_DX_H[13] = {1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1};

__device__ __forceinline__ int gal_dir_from_delta(int dz, int dy, int dx) {
    // Assumes (dz, dy, dx) > (0, 0, 0) and each in [-1, 1].
    return (dz + 1) * 9 + (dy + 1) * 3 + (dx + 1) - 14;
}

__device__ __forceinline__ void gal_add_entry(
    size_t cnx, size_t cpl, size_t cnodes,
    size_t iz, size_t iy, size_t ix,
    size_t jz, size_t jy, size_t jx,
    float val, float* __restrict__ cdiag, float* __restrict__ coff) {
    if (val == 0.0f) return;
    const size_t i = iz * cpl + iy * cnx + ix;
    const size_t j = jz * cpl + jy * cnx + jx;
    if (i == 0 || j == 0) return;
    if (i == j) {
        atomicAdd(&cdiag[i], val);
    } else if (i < j) {
        const int d = gal_dir_from_delta(int(jz) - int(iz), int(jy) - int(iy), int(jx) - int(ix));
        atomicAdd(&coff[size_t(d) * cnodes + i], val);
    } else {
        const int d = gal_dir_from_delta(int(iz) - int(jz), int(iy) - int(jy), int(ix) - int(jx));
        atomicAdd(&coff[size_t(d) * cnodes + j], val);
    }
}

__device__ __forceinline__ void gal_add_rank1_edge(
    size_t fnz, size_t fny, size_t fnx,
    size_t cnz, size_t cny, size_t cnx, size_t cpl, size_t cnodes,
    size_t uz, size_t uy, size_t ux,
    size_t vz, size_t vy, size_t vx,
    float w, float* __restrict__ cdiag, float* __restrict__ coff) {
    if (w <= 0.0f) return;
    // Build sparse q = P[u, :] - P[v, :] (up to 16 entries, deduped in small local array).
    size_t cz_l[16], cy_l[16], cx_l[16];
    float qw[16];
    int nq = 0;
    auto push = [&](size_t cz, size_t cy, size_t cx, float v) {
        if (v == 0.0f || cz >= cnz || cy >= cny || cx >= cnx) return;
        for (int t = 0; t < nq; ++t) {
            if (cz_l[t] == cz && cy_l[t] == cy && cx_l[t] == cx) { qw[t] += v; return; }
        }
        cz_l[nq] = cz; cy_l[nq] = cy; cx_l[nq] = cx; qw[nq] = v; ++nq;
    };
    auto add_node = [&](size_t fz, size_t fy, size_t fx, float sgn) {
        size_t z0, z1, y0, y1, x0, x1; float wz0, wz1, wy0, wy1, wx0, wx1; int nz_, ny_, nx_;
        gal_parent_1d(fz, fnz, cnz, z0, wz0, z1, wz1, nz_);
        gal_parent_1d(fy, fny, cny, y0, wy0, y1, wy1, ny_);
        gal_parent_1d(fx, fnx, cnx, x0, wx0, x1, wx1, nx_);
        for (int az = 0; az < nz_; ++az) {
            const size_t cz = az ? z1 : z0; const float wz = az ? wz1 : wz0;
            for (int ay = 0; ay < ny_; ++ay) {
                const size_t cy = ay ? y1 : y0; const float wy = ay ? wy1 : wy0;
                for (int ax = 0; ax < nx_; ++ax) {
                    const size_t cx = ax ? x1 : x0; const float wx = ax ? wx1 : wx0;
                    push(cz, cy, cx, sgn * wz * wy * wx);
                }
            }
        }
    };
    add_node(uz, uy, ux, 1.0f);
    add_node(vz, vy, vx, -1.0f);
    for (int a = 0; a < nq; ++a) {
        if (qw[a] == 0.0f) continue;
        const size_t ia = cz_l[a] * cpl + cy_l[a] * cnx + cx_l[a];
        if (ia == 0) continue;
        for (int b = a; b < nq; ++b) {
            if (qw[b] == 0.0f) continue;
            const size_t ib = cz_l[b] * cpl + cy_l[b] * cnx + cx_l[b];
            if (ib == 0) continue;
            const float val = w * qw[a] * qw[b];
            if (a == b) atomicAdd(&cdiag[ia], val);
            else gal_add_entry(cnx, cpl, cnodes, cz_l[a], cy_l[a], cx_l[a], cz_l[b], cy_l[b], cx_l[b], val, cdiag, coff);
        }
    }
}

template <bool ExplicitEdges>
__global__ void galerkin_7to27_kernel(
    size_t fnz, size_t fny, size_t fnx, size_t fpl,
    size_t cnz, size_t cny, size_t cnx, size_t cpl, size_t cnodes,
    const float* __restrict__ W,
    const float* __restrict__ wx, const float* __restrict__ wy, const float* __restrict__ wz,
    float* __restrict__ cdiag, float* __restrict__ coff) {
    const size_t x = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t y = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t z = size_t(blockIdx.z);
    if (x >= fnx || y >= fny || z >= fnz) return;
    const size_t fi = z * fpl + y * fnx + x;
    const float wi = ExplicitEdges ? 0.0f : W[fi];
    if (x + 1 < fnx) {
        const float w = ExplicitEdges ? wx[fi] : edge_w_nodal(wi, W[fi + 1]);
        gal_add_rank1_edge(fnz, fny, fnx, cnz, cny, cnx, cpl, cnodes, z, y, x, z, y, x + 1, w, cdiag, coff);
    }
    if (y + 1 < fny) {
        const float w = ExplicitEdges ? wy[fi] : edge_w_nodal(wi, W[fi + fnx]);
        gal_add_rank1_edge(fnz, fny, fnx, cnz, cny, cnx, cpl, cnodes, z, y, x, z, y + 1, x, w, cdiag, coff);
    }
    if (z + 1 < fnz) {
        const float w = ExplicitEdges ? wz[fi] : edge_w_nodal(wi, W[fi + fpl]);
        gal_add_rank1_edge(fnz, fny, fnx, cnz, cny, cnx, cpl, cnodes, z, y, x, z + 1, y, x, w, cdiag, coff);
    }
}

__global__ void galerkin_27to27_kernel(
    size_t fnz, size_t fny, size_t fnx, size_t fpl, size_t fnodes,
    size_t cnz, size_t cny, size_t cnx, size_t cpl, size_t cnodes,
    const float* __restrict__ fdiag, const float* __restrict__ foff,
    float* __restrict__ cdiag, float* __restrict__ coff) {
    const size_t x = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t y = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t z = size_t(blockIdx.z);
    if (x >= fnx || y >= fny || z >= fnz) return;
    const size_t fi = z * fpl + y * fnx + x;

    auto scatter_prod = [&](size_t uz, size_t uy, size_t ux, size_t vz, size_t vy, size_t vx, float val, bool sym_pair) {
        if (val == 0.0f) return;
        size_t uz0, uz1, uy0, uy1, ux0, ux1; float uwz0, uwz1, uwy0, uwy1, uwx0, uwx1; int unz, uny, unx;
        gal_parent_1d(uz, fnz, cnz, uz0, uwz0, uz1, uwz1, unz);
        gal_parent_1d(uy, fny, cny, uy0, uwy0, uy1, uwy1, uny);
        gal_parent_1d(ux, fnx, cnx, ux0, uwx0, ux1, uwx1, unx);
        size_t vz0, vz1, vy0, vy1, vx0, vx1; float vwz0, vwz1, vwy0, vwy1, vwx0, vwx1; int vnz, vny, vnx;
        gal_parent_1d(vz, fnz, cnz, vz0, vwz0, vz1, vwz1, vnz);
        gal_parent_1d(vy, fny, cny, vy0, vwy0, vy1, vwy1, vny);
        gal_parent_1d(vx, fnx, cnx, vx0, vwx0, vx1, vwx1, vnx);
        for (int az = 0; az < unz; ++az) {
            const size_t icz = az ? uz1 : uz0; const float iwz = az ? uwz1 : uwz0;
            for (int ay = 0; ay < uny; ++ay) {
                const size_t icy = ay ? uy1 : uy0; const float iwy = ay ? uwy1 : uwy0;
                for (int ax = 0; ax < unx; ++ax) {
                    const size_t icx = ax ? ux1 : ux0; const float pi = iwz * iwy * (ax ? uwx1 : uwx0);
                    const size_t ci = icz * cpl + icy * cnx + icx;
                    if (ci == 0) continue;
                    for (int bz = 0; bz < vnz; ++bz) {
                        const size_t jcz = bz ? vz1 : vz0; const float jwz = bz ? vwz1 : vwz0;
                        for (int by = 0; by < vny; ++by) {
                            const size_t jcy = by ? vy1 : vy0; const float jwy = by ? vwy1 : vwy0;
                            for (int bx = 0; bx < vnx; ++bx) {
                                const size_t jcx = bx ? vx1 : vx0; const float pj = jwz * jwy * (bx ? vwx1 : vwx0);
                                const size_t cj = jcz * cpl + jcy * cnx + jcx;
                                if (cj == 0) continue;
                                if (!sym_pair && ci > cj) continue;
                                const float contrib = val * pi * pj;
                                if (ci == cj) {
                                    atomicAdd(&cdiag[ci], sym_pair ? (2.0f * contrib) : contrib);
                                } else {
                                    gal_add_entry(cnx, cpl, cnodes, icz, icy, icx, jcz, jcy, jcx, contrib, cdiag, coff);
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    if (fi != 0) scatter_prod(z, y, x, z, y, x, fdiag[fi], false);
    for (int d = 0; d < 13; ++d) {
        const int nz_i = int(z) + GAL_DZ[d], ny_i = int(y) + GAL_DY[d], nx_i = int(x) + GAL_DX[d];
        if (nz_i < 0 || nz_i >= int(fnz) || ny_i < 0 || ny_i >= int(fny) || nx_i < 0 || nx_i >= int(fnx)) continue;
        const float val = foff[size_t(d) * fnodes + fi];
        if (val != 0.0f) {
            scatter_prod(z, y, x, size_t(nz_i), size_t(ny_i), size_t(nx_i), val, true);
        }
    }
}

// 8-color symmetric Gauss-Seidel smoother for 27-point Galerkin coarse levels.
// Color in [0, 7]: (x&1) | ((y&1)<<1) | ((z&1)<<2). Zero atomics, guaranteed symmetric!
template <typename Real, bool ZeroInit>
__global__ void galerkin_8color_gs_kernel(
    size_t nz, size_t ny, size_t nx, size_t plane, size_t nodes, int color,
    const float* __restrict__ diag, const float* __restrict__ off,
    const Real* __restrict__ pair_diag,
    const Real* __restrict__ b, Real* __restrict__ x) {
    const size_t gx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t gy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t gz = size_t(blockIdx.z);
    if (gx >= nx || gy >= ny || gz >= nz) return;
    const int c = int((gx & 1u) | ((gy & 1u) << 1) | ((gz & 1u) << 2));
    const size_t i = gz * plane + gy * nx + gx;
    if (c != color) {
        if constexpr (ZeroInit) { if (color == 0) x[i] = Real(0); }
        return;
    }
    if (i == 0) { x[0] = Real(0); return; }
    Real d = static_cast<Real>(diag[i]);
    if (pair_diag) d += pair_diag[i];
    if (!(d > Real(0))) { x[i] = Real(0); return; }
    Real s = b[i];
    if constexpr (!ZeroInit) {
        for (int dir = 0; dir < 13; ++dir) {
            const int px = int(gx) + GAL_DX[dir], py = int(gy) + GAL_DY[dir], pz = int(gz) + GAL_DZ[dir];
            if (px >= 0 && px < int(nx) && py >= 0 && py < int(ny) && pz >= 0 && pz < int(nz)) {
                const size_t j = size_t(pz) * plane + size_t(py) * nx + size_t(px);
                s -= static_cast<Real>(off[size_t(dir) * nodes + i]) * x[j];
            }
            const int mx = int(gx) - GAL_DX[dir], my = int(gy) - GAL_DY[dir], mz = int(gz) - GAL_DZ[dir];
            if (mx >= 0 && mx < int(nx) && my >= 0 && my < int(ny) && mz >= 0 && mz < int(nz)) {
                const size_t j = size_t(mz) * plane + size_t(my) * nx + size_t(mx);
                s -= static_cast<Real>(off[size_t(dir) * nodes + j]) * x[j];
            }
        }
    }
    x[i] = s / d;
}

// Residual of 7-pt fine level restricted via exact dyadic P^T into coarse cr.
template <typename Real, bool ExplicitEdges>
__global__ void galerkin_res_restrict_7pt_kernel(
    size_t fnz, size_t fny, size_t fnx, size_t fpl,
    size_t cnz, size_t cny, size_t cnx, size_t cpl,
    const float* __restrict__ W,
    const float* __restrict__ wx, const float* __restrict__ wy, const float* __restrict__ wz,
    const Real* __restrict__ b, const Real* __restrict__ x, Real* __restrict__ cr) {
    const size_t fx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t fy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t fz = size_t(blockIdx.z);
    if (fx >= fnx || fy >= fny || fz >= fnz) return;
    const size_t fi = fz * fpl + fy * fnx + fx;
    if (fi == 0) return;
    const Real xi = x[fi];
    Real ax = Real(0);
    if constexpr (ExplicitEdges) {
        if (fx + 1 < fnx) ax += static_cast<Real>(wx[fi]) * (xi - x[fi + 1]);
        if (fx > 0)       ax += static_cast<Real>(wx[fi - 1]) * (xi - x[fi - 1]);
        if (fy + 1 < fny) ax += static_cast<Real>(wy[fi]) * (xi - x[fi + fnx]);
        if (fy > 0)       ax += static_cast<Real>(wy[fi - fnx]) * (xi - x[fi - fnx]);
        if (fz + 1 < fnz) ax += static_cast<Real>(wz[fi]) * (xi - x[fi + fpl]);
        if (fz > 0)       ax += static_cast<Real>(wz[fi - fpl]) * (xi - x[fi - fpl]);
    } else {
        const float wi = W[fi];
        if (fx + 1 < fnx) ax += static_cast<Real>(edge_w_nodal(wi, W[fi + 1])) * (xi - x[fi + 1]);
        if (fx > 0)       ax += static_cast<Real>(edge_w_nodal(W[fi - 1], wi)) * (xi - x[fi - 1]);
        if (fy + 1 < fny) ax += static_cast<Real>(edge_w_nodal(wi, W[fi + fnx])) * (xi - x[fi + fnx]);
        if (fy > 0)       ax += static_cast<Real>(edge_w_nodal(W[fi - fnx], wi)) * (xi - x[fi - fnx]);
        if (fz + 1 < fnz) ax += static_cast<Real>(edge_w_nodal(wi, W[fi + fpl])) * (xi - x[fi + fpl]);
        if (fz > 0)       ax += static_cast<Real>(edge_w_nodal(W[fi - fpl], wi)) * (xi - x[fi - fpl]);
    }
    const Real rf = b[fi] - ax;
    if (rf == Real(0)) return;
    size_t z0, z1, y0, y1, x0, x1; float wz0, wz1, wy0, wy1, wx0, wx1; int nz_, ny_, nx_;
    gal_parent_1d(fz, fnz, cnz, z0, wz0, z1, wz1, nz_);
    gal_parent_1d(fy, fny, cny, y0, wy0, y1, wy1, ny_);
    gal_parent_1d(fx, fnx, cnx, x0, wx0, x1, wx1, nx_);
    for (int az = 0; az < nz_; ++az) {
        const size_t cz = az ? z1 : z0; const Real wzv = static_cast<Real>(az ? wz1 : wz0);
        for (int ay = 0; ay < ny_; ++ay) {
            const size_t cy = ay ? y1 : y0; const Real wyv = static_cast<Real>(ay ? wy1 : wy0);
            for (int ax_i = 0; ax_i < nx_; ++ax_i) {
                const size_t cx = ax_i ? x1 : x0; const Real wxv = static_cast<Real>(ax_i ? wx1 : wx0);
                const size_t ci = cz * cpl + cy * cnx + cx;
                if (ci != 0) atomicAdd(&cr[ci], rf * wzv * wyv * wxv);
            }
        }
    }
}

template <typename Real>
__global__ void galerkin_res_restrict_27pt_kernel(
    size_t fnz, size_t fny, size_t fnx, size_t fpl, size_t fnodes,
    size_t cnz, size_t cny, size_t cnx, size_t cpl,
    const float* __restrict__ fdiag, const float* __restrict__ foff,
    const Real* __restrict__ b, const Real* __restrict__ x, Real* __restrict__ cr) {
    const size_t fx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t fy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t fz = size_t(blockIdx.z);
    if (fx >= fnx || fy >= fny || fz >= fnz) return;
    const size_t fi = fz * fpl + fy * fnx + fx;
    if (fi == 0) return;
    Real ax = static_cast<Real>(fdiag[fi]) * x[fi];
    for (int dir = 0; dir < 13; ++dir) {
        const int px = int(fx) + GAL_DX[dir], py = int(fy) + GAL_DY[dir], pz = int(fz) + GAL_DZ[dir];
        if (px >= 0 && px < int(fnx) && py >= 0 && py < int(fny) && pz >= 0 && pz < int(fnz))
            ax += static_cast<Real>(foff[size_t(dir) * fnodes + fi]) * x[size_t(pz) * fpl + size_t(py) * fnx + size_t(px)];
        const int mx = int(fx) - GAL_DX[dir], my = int(fy) - GAL_DY[dir], mz = int(fz) - GAL_DZ[dir];
        if (mx >= 0 && mx < int(fnx) && my >= 0 && my < int(fny) && mz >= 0 && mz < int(fnz)) {
            const size_t j = size_t(mz) * fpl + size_t(my) * fnx + size_t(mx);
            ax += static_cast<Real>(foff[size_t(dir) * fnodes + j]) * x[j];
        }
    }
    const Real rf = b[fi] - ax;
    if (rf == Real(0)) return;
    size_t z0, z1, y0, y1, x0, x1; float wz0, wz1, wy0, wy1, wx0, wx1; int nz_, ny_, nx_;
    gal_parent_1d(fz, fnz, cnz, z0, wz0, z1, wz1, nz_);
    gal_parent_1d(fy, fny, cny, y0, wy0, y1, wy1, ny_);
    gal_parent_1d(fx, fnx, cnx, x0, wx0, x1, wx1, nx_);
    for (int az = 0; az < nz_; ++az) {
        const size_t cz = az ? z1 : z0; const Real wzv = static_cast<Real>(az ? wz1 : wz0);
        for (int ay = 0; ay < ny_; ++ay) {
            const size_t cy = ay ? y1 : y0; const Real wyv = static_cast<Real>(ay ? wy1 : wy0);
            for (int ax_i = 0; ax_i < nx_; ++ax_i) {
                const size_t cx = ax_i ? x1 : x0; const Real wxv = static_cast<Real>(ax_i ? wx1 : wx0);
                const size_t ci = cz * cpl + cy * cnx + cx;
                if (ci != 0) atomicAdd(&cr[ci], rf * wzv * wyv * wxv);
            }
        }
    }
}

template <typename Real>
__global__ void galerkin_prolong_add_kernel(
    size_t fnz, size_t fny, size_t fnx, size_t fpl,
    size_t cnz, size_t cny, size_t cnx, size_t cpl,
    const Real* __restrict__ xc, Real* __restrict__ xf) {
    const size_t fx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t fy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t fz = size_t(blockIdx.z);
    if (fx >= fnx || fy >= fny || fz >= fnz) return;
    const size_t fi = fz * fpl + fy * fnx + fx;
    if (fi == 0) return;
    size_t z0, z1, y0, y1, x0, x1; float wz0, wz1, wy0, wy1, wx0, wx1; int nz_, ny_, nx_;
    gal_parent_1d(fz, fnz, cnz, z0, wz0, z1, wz1, nz_);
    gal_parent_1d(fy, fny, cny, y0, wy0, y1, wy1, ny_);
    gal_parent_1d(fx, fnx, cnx, x0, wx0, x1, wx1, nx_);
    Real sum = Real(0);
    for (int az = 0; az < nz_; ++az) {
        const size_t cz = az ? z1 : z0; const Real wzv = static_cast<Real>(az ? wz1 : wz0);
        for (int ay = 0; ay < ny_; ++ay) {
            const size_t cy = ay ? y1 : y0; const Real wyv = static_cast<Real>(ay ? wy1 : wy0);
            for (int ax_i = 0; ax_i < nx_; ++ax_i) {
                const size_t cx = ax_i ? x1 : x0; const Real wxv = static_cast<Real>(ax_i ? wx1 : wx0);
                sum += wzv * wyv * wxv * xc[cz * cpl + cy * cnx + cx];
            }
        }
    }
    xf[fi] += sum;
}

// Restrict arbitrary vector b (used for FMG RHS projection).
template <typename Real>
__global__ void restrict_vec_gal_kernel(
    size_t fnz, size_t fny, size_t fnx, size_t fpl,
    size_t cnz, size_t cny, size_t cnx, size_t cpl,
    const Real* __restrict__ bf, Real* __restrict__ bc) {
    const size_t fx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t fy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t fz = size_t(blockIdx.z);
    if (fx >= fnx || fy >= fny || fz >= fnz) return;
    const size_t fi = fz * fpl + fy * fnx + fx;
    if (fi == 0) return;
    const float v = float(bf[fi]);
    if (v == 0.0f) return;
    size_t z0, z1, y0, y1, x0, x1; float wz0, wz1, wy0, wy1, wx0, wx1; int nz_, ny_, nx_;
    gal_parent_1d(fz, fnz, cnz, z0, wz0, z1, wz1, nz_);
    gal_parent_1d(fy, fny, cny, y0, wy0, y1, wy1, ny_);
    gal_parent_1d(fx, fnx, cnx, x0, wx0, x1, wx1, nx_);
    for (int az = 0; az < nz_; ++az) {
        const size_t cz = az ? z1 : z0; const float wzv = az ? wz1 : wz0;
        for (int ay = 0; ay < ny_; ++ay) {
            const size_t cy = ay ? y1 : y0; const float wyv = ay ? wy1 : wy0;
            for (int ax_i = 0; ax_i < nx_; ++ax_i) {
                const size_t cx = ax_i ? x1 : x0; const float wxv = ax_i ? wx1 : wx0;
                const size_t ci = cz * cpl + cy * cnx + cx;
                if (ci != 0) atomicAdd(&bc[ci], static_cast<Real>(v * wzv * wyv * wxv));
            }
        }
    }
}

template <typename Real>
static std::vector<double> build_and_factor_coarsest_chol_27pt(
    size_t nz, size_t ny, size_t nx,
    const std::vector<float>& diag, const std::vector<float>& off,
    const std::vector<uint64_t>& p_idx, const std::vector<float>& p_c, const std::vector<float>& p_w, size_t np,
    int& out_M) {
    (void)sizeof(Real);
    const size_t plane = ny * nx, nodes = nz * plane;
    check(nodes >= 2 && nodes <= 4096, "27pt coarsest level node count out of range");
    const int M = static_cast<int>(nodes - 1);
    out_M = M;
    std::vector<double> A(size_t(M) * size_t(M), 0.0);
    for (size_t z = 0; z < nz; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            for (size_t x = 0; x < nx; ++x) {
                const size_t i = z * plane + y * nx + x;
                if (i > 0) A[size_t(i - 1) * M + (i - 1)] += double(diag[i]);
                for (int d = 0; d < 13; ++d) {
                    const int nz_i = int(z) + GAL_DZ_H[d], ny_i = int(y) + GAL_DY_H[d], nx_i = int(x) + GAL_DX_H[d];
                    if (nz_i < 0 || nz_i >= int(nz) || ny_i < 0 || ny_i >= int(ny) || nx_i < 0 || nx_i >= int(nx)) continue;
                    const size_t j = size_t(nz_i) * plane + size_t(ny_i) * nx + size_t(nx_i);
                    const double v = double(off[size_t(d) * nodes + i]);
                    if (i > 0 && j > 0 && v != 0.0) {
                        A[size_t(i - 1) * M + (j - 1)] += v;
                        A[size_t(j - 1) * M + (i - 1)] += v;
                    }
                }
            }
        }
    }
    for (size_t pi = 0; pi < np; ++pi) {
        const double wp = double(p_w[pi]);
        for (int a = 0; a < 16; ++a) {
            const uint64_t ia = p_idx[size_t(a) * np + pi];
            const double ca = double(p_c[size_t(a) * np + pi]);
            if (ia == 0 || ca == 0.0) continue;
            for (int b = 0; b < 16; ++b) {
                const uint64_t ib = p_idx[size_t(b) * np + pi];
                const double cb = double(p_c[size_t(b) * np + pi]);
                if (ib == 0 || cb == 0.0) continue;
                A[size_t(ia - 1) * M + (ib - 1)] += wp * ca * cb;
            }
        }
    }
    std::vector<double> L(size_t(M) * size_t(M), 0.0);
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[size_t(i) * M + j];
            for (int k = 0; k < j; ++k) s -= L[size_t(i) * M + k] * L[size_t(j) * M + k];
            if (i == j) {
                check(s > 0.0 && std::isfinite(s), "27pt coarsest matrix is not SPD in Cholesky");
                L[size_t(i) * M + j] = std::sqrt(s);
            } else {
                L[size_t(i) * M + j] = s / L[size_t(j) * M + j];
            }
        }
    }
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

// ============================================================================
// C3: BF16 inner V-cycle + Polak-Ribiere Flexible PCG helpers
// ============================================================================

__global__ void f32_to_bf16_kernel(size_t n, const float* __restrict__ src, Bf16* __restrict__ dst) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = Bf16(src[i]);
}

__global__ void rbgs_bf16_sweep_kernel(
    size_t nz, size_t ny, size_t nx, size_t plane, int color, bool zero_init,
    const Bf16* __restrict__ W, const Bf16* __restrict__ b, Bf16* __restrict__ x) {
    const size_t gx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t gy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t gz = size_t(blockIdx.z);
    if (gx >= nx || gy >= ny || gz >= nz) return;
    const size_t i = gz * plane + gy * nx + gx;
    const bool is_c = (((gx + gy + gz) & 1u) == unsigned(color));
    if (!is_c) { if (zero_init) x[i] = Bf16(0.0f); return; }
    if (i == 0) { x[0] = Bf16(0.0f); return; }
    const float wi = W[i].to_float();
    float d = 0.0f, s = b[i].to_float();
    auto step = [&](size_t j) {
        const float w = 0.5f * (wi + W[j].to_float());
        d += w;
        if (!zero_init) s += w * x[j].to_float();
    };
    if (gx + 1 < nx) step(i + 1);
    if (gx > 0)      step(i - 1);
    if (gy + 1 < ny) step(i + nx);
    if (gy > 0)      step(i - nx);
    if (gz + 1 < nz) step(i + plane);
    if (gz > 0)      step(i - plane);
    x[i] = Bf16((d > 0.0f) ? (s / d) : 0.0f);
}

__global__ void rbgs_bf16_edges_sweep_kernel(
    size_t nz, size_t ny, size_t nx, size_t plane, int color, bool zero_init,
    const Bf16* __restrict__ wx, const Bf16* __restrict__ wy, const Bf16* __restrict__ wz,
    const Bf16* __restrict__ b, Bf16* __restrict__ x) {
    const size_t gx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t gy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t gz = size_t(blockIdx.z);
    if (gx >= nx || gy >= ny || gz >= nz) return;
    const size_t i = gz * plane + gy * nx + gx;
    const bool is_c = (((gx + gy + gz) & 1u) == unsigned(color));
    if (!is_c) { if (zero_init) x[i] = Bf16(0.0f); return; }
    if (i == 0) { x[0] = Bf16(0.0f); return; }
    float d = 0.0f, s = b[i].to_float();
    if (gx + 1 < nx) { const float w = wx[i].to_float(); d += w; if (!zero_init) s += w * x[i + 1].to_float(); }
    if (gx > 0)      { const float w = wx[i - 1].to_float(); d += w; if (!zero_init) s += w * x[i - 1].to_float(); }
    if (gy + 1 < ny) { const float w = wy[i].to_float(); d += w; if (!zero_init) s += w * x[i + nx].to_float(); }
    if (gy > 0)      { const float w = wy[i - nx].to_float(); d += w; if (!zero_init) s += w * x[i - nx].to_float(); }
    if (gz + 1 < nz) { const float w = wz[i].to_float(); d += w; if (!zero_init) s += w * x[i + plane].to_float(); }
    if (gz > 0)      { const float w = wz[i - plane].to_float(); d += w; if (!zero_init) s += w * x[i - plane].to_float(); }
    x[i] = Bf16((d > 0.0f) ? (s / d) : 0.0f);
}

__global__ void rbgs_bf16_l0_to_f32_kernel(
    size_t nz, size_t ny, size_t nx, size_t plane,
    const Bf16* __restrict__ W, const float* __restrict__ b,
    const Bf16* __restrict__ x_b, float* __restrict__ z_out) {
    const size_t gx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t gy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t gz = size_t(blockIdx.z);
    if (gx >= nx || gy >= ny || gz >= nz) return;
    const size_t i = gz * plane + gy * nx + gx;
    const bool is_red = (((gx + gy + gz) & 1u) == 0u);
    if (!is_red) { z_out[i] = x_b[i].to_float(); return; }
    if (i == 0) { z_out[0] = 0.0f; return; }
    const float wi = W[i].to_float();
    float d = 0.0f, s = b[i];
    auto step = [&](size_t j) {
        const float w = 0.5f * (wi + W[j].to_float());
        d += w;
        s += w * x_b[j].to_float();
    };
    if (gx + 1 < nx) step(i + 1);
    if (gx > 0)      step(i - 1);
    if (gy + 1 < ny) step(i + nx);
    if (gy > 0)      step(i - nx);
    if (gz + 1 < nz) step(i + plane);
    if (gz > 0)      step(i - plane);
    z_out[i] = (d > 0.0f) ? (s / d) : 0.0f;
}

__global__ void bf16_res_restrict_l0_kernel(
    size_t fnz, size_t fny, size_t fnx, size_t fpl,
    size_t cnz, size_t cny, size_t cnx, size_t cpl,
    const Bf16* __restrict__ W, const float* __restrict__ b,
    const Bf16* __restrict__ x, float* __restrict__ cr_f32) {
    const size_t fx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t fy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t fz = size_t(blockIdx.z);
    if (fx >= fnx || fy >= fny || fz >= fnz) return;
    const size_t fi = fz * fpl + fy * fnx + fx;
    if (fi == 0) return;
    const float wi = W[fi].to_float();
    const float xi = x[fi].to_float();
    float ax = 0.0f;
    if (fx + 1 < fnx) ax += 0.5f * (wi + W[fi + 1].to_float()) * (xi - x[fi + 1].to_float());
    if (fx > 0)       ax += 0.5f * (W[fi - 1].to_float() + wi) * (xi - x[fi - 1].to_float());
    if (fy + 1 < fny) ax += 0.5f * (wi + W[fi + fnx].to_float()) * (xi - x[fi + fnx].to_float());
    if (fy > 0)       ax += 0.5f * (W[fi - fnx].to_float() + wi) * (xi - x[fi - fnx].to_float());
    if (fz + 1 < fnz) ax += 0.5f * (wi + W[fi + fpl].to_float()) * (xi - x[fi + fpl].to_float());
    if (fz > 0)       ax += 0.5f * (W[fi - fpl].to_float() + wi) * (xi - x[fi - fpl].to_float());
    const float rf = b[fi] - ax;
    if (rf == 0.0f) return;
    const double sz = (fnz > 1) ? double(cnz - 1) / double(fnz - 1) : 0.0;
    const double sy = (fny > 1) ? double(cny - 1) / double(fny - 1) : 0.0;
    const double sx = (fnx > 1) ? double(cnx - 1) / double(fnx - 1) : 0.0;
    const double gz = double(fz) * sz, gy = double(fy) * sy, gx = double(fx) * sx;
    const size_t z0 = (cnz > 1) ? min(cnz - 2, size_t(gz)) : 0, z1 = min(cnz - 1, z0 + 1);
    const size_t y0 = (cny > 1) ? min(cny - 2, size_t(gy)) : 0, y1 = min(cny - 1, y0 + 1);
    const size_t x0 = (cnx > 1) ? min(cnx - 2, size_t(gx)) : 0, x1 = min(cnx - 1, x0 + 1);
    const float tz = (z0 == z1) ? 0.0f : float(gz - double(z0));
    const float ty = (y0 == y1) ? 0.0f : float(gy - double(y0));
    const float tx = (x0 == x1) ? 0.0f : float(gx - double(x0));
    auto add_c = [&](size_t cz, size_t cy, size_t cx, float wt) {
        const size_t ci = cz * cpl + cy * cnx + cx;
        if (ci != 0) atomicAdd(&cr_f32[ci], rf * wt);
    };
    add_c(z0, y0, x0, (1-tz)*(1-ty)*(1-tx));
    if (x1 != x0) add_c(z0, y0, x1, (1-tz)*(1-ty)*tx);
    if (y1 != y0) {
        add_c(z0, y1, x0, (1-tz)*ty*(1-tx));
        if (x1 != x0) add_c(z0, y1, x1, (1-tz)*ty*tx);
    }
    if (z1 != z0) {
        add_c(z1, y0, x0, tz*(1-ty)*(1-tx));
        if (x1 != x0) add_c(z1, y0, x1, tz*(1-ty)*tx);
        if (y1 != y0) {
            add_c(z1, y1, x0, tz*ty*(1-tx));
            if (x1 != x0) add_c(z1, y1, x1, tz*ty*tx);
        }
    }
}

__global__ void bf16_prolong_add_kernel(
    size_t fnz, size_t fny, size_t fnx, size_t fpl,
    size_t cnz, size_t cny, size_t cnx, size_t cpl,
    const Bf16* __restrict__ xc, Bf16* __restrict__ xf) {
    const size_t fx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t fy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t fz = size_t(blockIdx.z);
    if (fx >= fnx || fy >= fny || fz >= fnz) return;
    const size_t fi = fz * fpl + fy * fnx + fx;
    if (fi == 0) return;
    const double sz = (fnz > 1) ? double(cnz - 1) / double(fnz - 1) : 0.0;
    const double sy = (fny > 1) ? double(cny - 1) / double(fny - 1) : 0.0;
    const double sx = (fnx > 1) ? double(cnx - 1) / double(fnx - 1) : 0.0;
    const double gz = double(fz) * sz, gy = double(fy) * sy, gx = double(fx) * sx;
    const size_t z0 = (cnz > 1) ? min(cnz - 2, size_t(gz)) : 0, z1 = min(cnz - 1, z0 + 1);
    const size_t y0 = (cny > 1) ? min(cny - 2, size_t(gy)) : 0, y1 = min(cny - 1, y0 + 1);
    const size_t x0 = (cnx > 1) ? min(cnx - 2, size_t(gx)) : 0, x1 = min(cnx - 1, x0 + 1);
    const float tz = (z0 == z1) ? 0.0f : float(gz - double(z0));
    const float ty = (y0 == y1) ? 0.0f : float(gy - double(y0));
    const float tx = (x0 == x1) ? 0.0f : float(gx - double(x0));
    auto g = [&](size_t cz, size_t cy, size_t cx) { return xc[cz * cpl + cy * cnx + cx].to_float(); };
    const float v00 = g(z0, y0, x0) * (1-tx) + g(z0, y0, x1) * tx;
    const float v01 = g(z0, y1, x0) * (1-tx) + g(z0, y1, x1) * tx;
    const float v10 = g(z1, y0, x0) * (1-tx) + g(z1, y0, x1) * tx;
    const float v11 = g(z1, y1, x0) * (1-tx) + g(z1, y1, x1) * tx;
    const float val = (v00*(1-ty) + v01*ty)*(1-tz) + (v10*(1-ty) + v11*ty)*tz;
    xf[fi] = Bf16(xf[fi].to_float() + val);
}

__global__ void bf16_res_restrict_coarse_kernel(
    size_t fnz, size_t fny, size_t fnx, size_t fpl,
    size_t cnz, size_t cny, size_t cnx, size_t cpl,
    const Bf16* __restrict__ wx, const Bf16* __restrict__ wy, const Bf16* __restrict__ wz,
    const Bf16* __restrict__ b, const Bf16* __restrict__ x, float* __restrict__ cr_f32) {
    const size_t fx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t fy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t fz = size_t(blockIdx.z);
    if (fx >= fnx || fy >= fny || fz >= fnz) return;
    const size_t fi = fz * fpl + fy * fnx + fx;
    if (fi == 0) return;
    const float xi = x[fi].to_float();
    float ax = 0.0f;
    if (fx + 1 < fnx) ax += wx[fi].to_float() * (xi - x[fi + 1].to_float());
    if (fx > 0)       ax += wx[fi - 1].to_float() * (xi - x[fi - 1].to_float());
    if (fy + 1 < fny) ax += wy[fi].to_float() * (xi - x[fi + fnx].to_float());
    if (fy > 0)       ax += wy[fi - fnx].to_float() * (xi - x[fi - fnx].to_float());
    if (fz + 1 < fnz) ax += wz[fi].to_float() * (xi - x[fi + fpl].to_float());
    if (fz > 0)       ax += wz[fi - fpl].to_float() * (xi - x[fi - fpl].to_float());
    const float rf = b[fi].to_float() - ax;
    if (rf == 0.0f) return;
    const double sz = (fnz > 1) ? double(cnz - 1) / double(fnz - 1) : 0.0;
    const double sy = (fny > 1) ? double(cny - 1) / double(fny - 1) : 0.0;
    const double sx = (fnx > 1) ? double(cnx - 1) / double(fnx - 1) : 0.0;
    const double gz = double(fz) * sz, gy = double(fy) * sy, gx = double(fx) * sx;
    const size_t z0 = (cnz > 1) ? min(cnz - 2, size_t(gz)) : 0, z1 = min(cnz - 1, z0 + 1);
    const size_t y0 = (cny > 1) ? min(cny - 2, size_t(gy)) : 0, y1 = min(cny - 1, y0 + 1);
    const size_t x0 = (cnx > 1) ? min(cnx - 2, size_t(gx)) : 0, x1 = min(cnx - 1, x0 + 1);
    const float tz = (z0 == z1) ? 0.0f : float(gz - double(z0));
    const float ty = (y0 == y1) ? 0.0f : float(gy - double(y0));
    const float tx = (x0 == x1) ? 0.0f : float(gx - double(x0));
    auto add_c = [&](size_t cz, size_t cy, size_t cx, float wt) {
        const size_t ci = cz * cpl + cy * cnx + cx;
        if (ci != 0) atomicAdd(&cr_f32[ci], rf * wt);
    };
    add_c(z0, y0, x0, (1-tz)*(1-ty)*(1-tx));
    if (x1 != x0) add_c(z0, y0, x1, (1-tz)*(1-ty)*tx);
    if (y1 != y0) {
        add_c(z0, y1, x0, (1-tz)*ty*(1-tx));
        if (x1 != x0) add_c(z0, y1, x1, (1-tz)*ty*tx);
    }
    if (z1 != z0) {
        add_c(z1, y0, x0, tz*(1-ty)*(1-tx));
        if (x1 != x0) add_c(z1, y0, x1, tz*(1-ty)*tx);
        if (y1 != y0) {
            add_c(z1, y1, x0, tz*ty*(1-tx));
            if (x1 != x0) add_c(z1, y1, x1, tz*ty*tx);
        }
    }
}

__global__ void bf16_coarsest_chol_solve_kernel(
    int M, const double* __restrict__ S, const Bf16* __restrict__ rhs, Bf16* __restrict__ x) {
    extern __shared__ double sh[];
    double* sx = sh;
    double* s_val = sh + M;
    const int tid = threadIdx.x;
    for (int i = tid; i < M; i += blockDim.x) sx[i] = double(rhs[i + 1].to_float());
    __syncthreads();
    for (int k = 0; k < M; ++k) {
        if (tid == 0) { const double yk = sx[k] * S[size_t(k) * M + k]; sx[k] = yk; *s_val = yk; }
        __syncthreads();
        const double yk = *s_val;
        const double* col = S + size_t(k) * M;
        for (int i = k + 1 + tid; i < M; i += blockDim.x) sx[i] -= col[i] * yk;
        __syncthreads();
    }
    for (int k = M - 1; k >= 0; --k) {
        if (tid == 0) { const double xk = sx[k] * S[size_t(k) * M + k]; sx[k] = xk; *s_val = xk; }
        __syncthreads();
        const double xk = *s_val;
        const double* row = S + size_t(k) * M;
        for (int i = tid; i < k; i += blockDim.x) sx[i] -= row[i] * xk;
        __syncthreads();
    }
    if (tid == 0) x[0] = Bf16(0.0f);
    for (int i = tid; i < M; i += blockDim.x) x[i + 1] = Bf16(float(sx[i]));
}

// Polak-Ribiere beta = max(0, (r_new - r_old) . z_new / (r_old . z_old)).
__global__ void fpcg_dot_rz_pr_kernel(
    size_t n, const float* __restrict__ r_new, const float* __restrict__ r_old,
    const float* __restrict__ z_new, double* __restrict__ rz_out, double* __restrict__ pr_out) {
    double s_rz = 0.0, s_pr = 0.0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += size_t(gridDim.x) * blockDim.x) {
        const double rn = double(r_new[i]);
        const double zn = double(z_new[i]);
        s_rz += rn * zn;
        s_pr += (rn - double(r_old[i])) * zn;
    }
    __shared__ double w_rz[8], w_pr[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    s_rz = warp_reduce_sum_d(s_rz);
    s_pr = warp_reduce_sum_d(s_pr);
    if (lane == 0) { w_rz[wid] = s_rz; w_pr[wid] = s_pr; }
    __syncthreads();
    if (wid == 0) {
        double v_rz = (lane < nwarps) ? w_rz[lane] : 0.0;
        double v_pr = (lane < nwarps) ? w_pr[lane] : 0.0;
        v_rz = warp_reduce_sum_d(v_rz);
        v_pr = warp_reduce_sum_d(v_pr);
        if (lane == 0) {
            if (v_rz != 0.0) atomicAdd(rz_out, v_rz);
            if (v_pr != 0.0) atomicAdd(pr_out, v_pr);
        }
    }
}

__global__ void fpcg_compute_beta_kernel(double* rz, const double* rz_new, const double* pr_num,
                                         int* converged, int* status, double* beta) {
    if (*converged || *status != 0) { *beta = 0.0; return; }
    const double den = *rz;
    const double num = *rz_new;
    if (!isfinite(den) || den <= 0.0 || !isfinite(num)) {
        *status = 3; *converged = 1; *beta = 0.0; return;
    }
    const double b = fmax(0.0, *pr_num / den);
    *beta = isfinite(b) ? b : 0.0;
    *rz = num;
}

// ============================================================================
// GPU blind CT-guided local pitch scaling (--ct-pitch)
// ============================================================================

__global__ void ct_pitch_scale_kernel(
    size_t nz, size_t ny, size_t nx, size_t plane, double sp,
    const uint8_t* __restrict__ ct, const uint8_t* __restrict__ obs,
    float* __restrict__ Tx, float* __restrict__ Ty, float* __restrict__ Tz,
    double target_pitch_um, double min_scale, double max_scale) {
    const size_t x = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t y = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t z = size_t(blockIdx.z);
    if (x >= nx || y >= ny || z >= nz) return;
    const size_t i = z * plane + y * nx + x;
    if (!obs[i]) return;
    const float tx = Tx[i], ty = Ty[i], tz = Tz[i];
    const float mag = sqrtf(tx * tx + ty * ty + tz * tz);
    if (!(mag > 1e-6f)) return;
    // Sample 1D CT intensity profile along the local normal for autocorrelation pitch detection.
    const float dx = tx / mag, dy = ty / mag, dz = tz / mag;
    constexpr int R = 16;
    float prof[2 * R + 1];
    float mean = 0.0f;
    int valid = 0;
    for (int k = -R; k <= R; ++k) {
        const float px = float(x) + float(k) * dx;
        const float py = float(y) + float(k) * dy;
        const float pz = float(z) + float(k) * dz;
        if (px >= 0.0f && px <= float(nx - 1) && py >= 0.0f && py <= float(ny - 1) &&
            pz >= 0.0f && pz <= float(nz - 1)) {
            const size_t ix = size_t(px + 0.5f), iy = size_t(py + 0.5f), iz = size_t(pz + 0.5f);
            const float v = float(ct[iz * plane + iy * nx + ix]);
            prof[k + R] = v;
            mean += v;
            ++valid;
        } else {
            prof[k + R] = 0.0f;
        }
    }
    if (valid < 16) return;
    mean /= float(valid);
    for (int k = 0; k <= 2 * R; ++k) prof[k] -= mean;
    float best_ac = 0.0f;
    int best_lag = 0;
    float ac0 = 0.0f;
    for (int k = 0; k <= 2 * R; ++k) ac0 += prof[k] * prof[k];
    if (!(ac0 > 1e-3f)) return;
    const int min_lag = max(2, int(floor(60.0 / sp)));
    const int max_lag = min(R - 1, int(ceil(420.0 / sp)));
    for (int lag = min_lag; lag <= max_lag; ++lag) {
        float ac = 0.0f;
        for (int k = 0; k <= 2 * R - lag; ++k) ac += prof[k] * prof[k + lag];
        ac /= ac0;
        if (ac > best_ac) { best_ac = ac; best_lag = lag; }
    }
    if (best_lag >= min_lag && best_ac > 0.25f) {
        const double pitch_um = double(best_lag) * sp;
        const double wsm_pitch = 1.0 / double(mag);
        const double s = fmin(max_scale, fmax(min_scale, wsm_pitch / fmax(pitch_um, target_pitch_um * 0.2)));
        Tx[i] = float(double(tx) * s);
        Ty[i] = float(double(ty) * s);
        Tz[i] = float(double(tz) * s);
    }
}

}  // namespace wsm_ext
