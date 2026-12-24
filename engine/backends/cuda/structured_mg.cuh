#pragma once
// Matrix-free FP64 3D Geometric Multigrid V-cycle for structured 7-pt weighted
// Laplacians (rows == 0, pair_count == 0, reference == nullptr, arbitrary fixed mask).
// Included inside engine/backends/cuda/field.cu under --fmad=false / IEEE FP64.

namespace structured_mg {

__host__ __device__ __forceinline__ size_t coarse_dim(size_t n) {
    return (n + 1) / 2;
}

__host__ __device__ __forceinline__ void parent_1d(size_t f, size_t fn, size_t cn,
                                                   size_t& c0, double& w0,
                                                   size_t& c1, double& w1, int& cnt) {
    if (fn == cn) {
        c0 = f; w0 = 1.0; c1 = f; w1 = 0.0; cnt = 1;
        return;
    }
    const size_t k = f >> 1;
    if ((f & 1u) == 0u) {
        c0 = k; w0 = 1.0; c1 = k; w1 = 0.0; cnt = 1;
    } else if (k + 1 < cn) {
        c0 = k; w0 = 0.5; c1 = k + 1; w1 = 0.5; cnt = 2;
    } else {
        c0 = k; w0 = 1.0; c1 = k; w1 = 0.0; cnt = 1;
    }
}

__device__ __constant__ int8_t DZ[13] = {0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1};
__device__ __constant__ int8_t DY[13] = {0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1};
__device__ __constant__ int8_t DX[13] = {1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1};

static constexpr int8_t DZ_H[13] = {0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static constexpr int8_t DY_H[13] = {0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1};
static constexpr int8_t DX_H[13] = {1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1};

__device__ __forceinline__ double atomic_add_f64(double* addr, double val) {
#if __CUDA_ARCH__ >= 600
    return atomicAdd(addr, val);
#else
    unsigned long long* p = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *p, assumed;
    do {
        assumed = old;
        old = atomicCAS(p, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
#endif
}

__device__ __forceinline__ int dir_from_delta(int dz, int dy, int dx) {
    return (dz + 1) * 9 + (dy + 1) * 3 + (dx + 1) - 14;
}

__device__ __forceinline__ void add_entry(
    size_t cnx, size_t cpl, size_t cnodes,
    size_t iz, size_t iy, size_t ix,
    size_t jz, size_t jy, size_t jx,
    double val, double* __restrict__ cdiag, double* __restrict__ coff) {
    if (val == 0.0) return;
    const size_t i = iz * cpl + iy * cnx + ix;
    const size_t j = jz * cpl + jy * cnx + jx;
    if (i == j) {
        atomic_add_f64(&cdiag[i], val);
    } else if (i < j) {
        const int d = dir_from_delta(int(jz) - int(iz), int(jy) - int(iy), int(jx) - int(ix));
        atomic_add_f64(&coff[size_t(d) * cnodes + i], val);
    } else {
        const int d = dir_from_delta(int(iz) - int(jz), int(iy) - int(jy), int(ix) - int(jx));
        atomic_add_f64(&coff[size_t(d) * cnodes + j], val);
    }
}

__device__ __forceinline__ void add_rank1_edge(
    size_t fnz, size_t fny, size_t fnx,
    size_t cnz, size_t cny, size_t cnx, size_t cpl, size_t cnodes,
    size_t uz, size_t uy, size_t ux, bool u_free,
    size_t vz, size_t vy, size_t vx, bool v_free,
    double w, const uint8_t* __restrict__ c_active,
    double* __restrict__ cdiag, double* __restrict__ coff) {
    if (!(w > 0.0) || (!u_free && !v_free)) return;
    size_t cz_l[16], cy_l[16], cx_l[16];
    double qw[16];
    int nq = 0;
    auto push = [&](size_t cz, size_t cy, size_t cx, double v) {
        if (v == 0.0 || cz >= cnz || cy >= cny || cx >= cnx || !c_active[cz * cpl + cy * cnx + cx]) return;
        for (int t = 0; t < nq; ++t) {
            if (cz_l[t] == cz && cy_l[t] == cy && cx_l[t] == cx) { qw[t] += v; return; }
        }
        cz_l[nq] = cz; cy_l[nq] = cy; cx_l[nq] = cx; qw[nq] = v; ++nq;
    };
    auto add_node = [&](size_t fz, size_t fy, size_t fx, double sgn) {
        size_t z0, z1, y0, y1, x0, x1; double wz0, wz1, wy0, wy1, wx0, wx1; int nz_, ny_, nx_;
        parent_1d(fz, fnz, cnz, z0, wz0, z1, wz1, nz_);
        parent_1d(fy, fny, cny, y0, wy0, y1, wy1, ny_);
        parent_1d(fx, fnx, cnx, x0, wx0, x1, wx1, nx_);
        for (int az = 0; az < nz_; ++az) {
            const size_t cz = az ? z1 : z0; const double wz = az ? wz1 : wz0;
            for (int ay = 0; ay < ny_; ++ay) {
                const size_t cy = ay ? y1 : y0; const double wy = ay ? wy1 : wy0;
                for (int ax = 0; ax < nx_; ++ax) {
                    const size_t cx = ax ? x1 : x0; const double wx = ax ? wx1 : wx0;
                    push(cz, cy, cx, sgn * wz * wy * wx);
                }
            }
        }
    };
    if (u_free) add_node(uz, uy, ux, 1.0);
    if (v_free) add_node(vz, vy, vx, -1.0);
    for (int a = 0; a < nq; ++a) {
        if (qw[a] == 0.0) continue;
        for (int b = a; b < nq; ++b) {
            if (qw[b] == 0.0) continue;
            const double val = w * qw[a] * qw[b];
            if (a == b) {
                const size_t ia = cz_l[a] * cpl + cy_l[a] * cnx + cx_l[a];
                atomic_add_f64(&cdiag[ia], val);
            } else {
                add_entry(cnx, cpl, cnodes, cz_l[a], cy_l[a], cx_l[a], cz_l[b], cy_l[b], cx_l[b], val, cdiag, coff);
            }
        }
    }
}

__global__ void galerkin_7to27_kernel(
    size_t fnz, size_t fny, size_t fnx, size_t fpl,
    size_t cnz, size_t cny, size_t cnx, size_t cpl, size_t cnodes,
    const double* __restrict__ weights, const uint8_t* __restrict__ fixed,
    const uint8_t* __restrict__ c_active,
    double* __restrict__ cdiag, double* __restrict__ coff) {
    const size_t x = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t y = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t z = size_t(blockIdx.z);
    if (x >= fnx || y >= fny || z >= fnz) return;
    const size_t fi = z * fpl + y * fnx + x;
    const double wi = weights[fi];
    const bool uf = (fixed[fi] == 0);
    if (x + 1 < fnx)
        add_rank1_edge(fnz, fny, fnx, cnz, cny, cnx, cpl, cnodes, z, y, x, uf, z, y, x + 1, fixed[fi + 1] == 0,
                       0.5 * wi + 0.5 * weights[fi + 1], c_active, cdiag, coff);
    if (y + 1 < fny)
        add_rank1_edge(fnz, fny, fnx, cnz, cny, cnx, cpl, cnodes, z, y, x, uf, z, y + 1, x, fixed[fi + fnx] == 0,
                       0.5 * wi + 0.5 * weights[fi + fnx], c_active, cdiag, coff);
    if (z + 1 < fnz)
        add_rank1_edge(fnz, fny, fnx, cnz, cny, cnx, cpl, cnodes, z, y, x, uf, z + 1, y, x, fixed[fi + fpl] == 0,
                       0.5 * wi + 0.5 * weights[fi + fpl], c_active, cdiag, coff);
}

__global__ void galerkin_27to27_kernel(
    size_t fnz, size_t fny, size_t fnx, size_t fpl, size_t fnodes,
    size_t cnz, size_t cny, size_t cnx, size_t cpl, size_t cnodes,
    const uint8_t* __restrict__ f_active, const uint8_t* __restrict__ c_active,
    const double* __restrict__ fdiag, const double* __restrict__ foff,
    double* __restrict__ cdiag, double* __restrict__ coff) {
    const size_t x = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t y = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t z = size_t(blockIdx.z);
    if (x >= fnx || y >= fny || z >= fnz) return;
    const size_t fi = z * fpl + y * fnx + x;
    if (!f_active[fi]) return;

    auto scatter_prod = [&](size_t uz, size_t uy, size_t ux, size_t vz, size_t vy, size_t vx, double val, bool sym_pair) {
        if (val == 0.0) return;
        size_t uz0, uz1, uy0, uy1, ux0, ux1; double uwz0, uwz1, uwy0, uwy1, uwx0, uwx1; int unz, uny, unx;
        parent_1d(uz, fnz, cnz, uz0, uwz0, uz1, uwz1, unz);
        parent_1d(uy, fny, cny, uy0, uwy0, uy1, uwy1, uny);
        parent_1d(ux, fnx, cnx, ux0, uwx0, ux1, uwx1, unx);
        size_t vz0, vz1, vy0, vy1, vx0, vx1; double vwz0, vwz1, vwy0, vwy1, vwx0, vwx1; int vnz, vny, vnx;
        parent_1d(vz, fnz, cnz, vz0, vwz0, vz1, vwz1, vnz);
        parent_1d(vy, fny, cny, vy0, vwy0, vy1, vwy1, vny);
        parent_1d(vx, fnx, cnx, vx0, vwx0, vx1, vwx1, vnx);
        for (int az = 0; az < unz; ++az) {
            const size_t icz = az ? uz1 : uz0; const double iwz = az ? uwz1 : uwz0;
            for (int ay = 0; ay < uny; ++ay) {
                const size_t icy = ay ? uy1 : uy0; const double iwy = ay ? uwy1 : uwy0;
                for (int ax = 0; ax < unx; ++ax) {
                    const size_t icx = ax ? ux1 : ux0; const double pi = iwz * iwy * (ax ? uwx1 : uwx0);
                    const size_t ci = icz * cpl + icy * cnx + icx;
                    if (!c_active[ci]) continue;
                    for (int bz = 0; bz < vnz; ++bz) {
                        const size_t jcz = bz ? vz1 : vz0; const double jwz = bz ? vwz1 : vwz0;
                        for (int by = 0; by < vny; ++by) {
                            const size_t jcy = by ? vy1 : vy0; const double jwy = by ? vwy1 : vwy0;
                            for (int bx = 0; bx < vnx; ++bx) {
                                const size_t jcx = bx ? vx1 : vx0; const double pj = jwz * jwy * (bx ? vwx1 : vwx0);
                                const size_t cj = jcz * cpl + jcy * cnx + jcx;
                                if (!c_active[cj]) continue;
                                if (!sym_pair && ci > cj) continue;
                                const double contrib = val * pi * pj;
                                if (ci == cj) {
                                    atomic_add_f64(&cdiag[ci], sym_pair ? (2.0 * contrib) : contrib);
                                } else {
                                    add_entry(cnx, cpl, cnodes, icz, icy, icx, jcz, jcy, jcx, contrib, cdiag, coff);
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    if (fdiag[fi] != 0.0) scatter_prod(z, y, x, z, y, x, fdiag[fi], false);
    for (int d = 0; d < 13; ++d) {
        const int nz_i = int(z) + DZ[d], ny_i = int(y) + DY[d], nx_i = int(x) + DX[d];
        if (nz_i < 0 || nz_i >= int(fnz) || ny_i < 0 || ny_i >= int(fny) || nx_i < 0 || nx_i >= int(fnx)) continue;
        const size_t nj = size_t(nz_i) * fpl + size_t(ny_i) * fnx + size_t(nx_i);
        if (!f_active[nj]) continue;
        const double val = foff[size_t(d) * fnodes + fi];
        if (val != 0.0) scatter_prod(z, y, x, size_t(nz_i), size_t(ny_i), size_t(nx_i), val, true);
    }
}

template <int Color, bool ZeroInit>
__global__ void rbgs_7pt_kernel(
    size_t nz, size_t ny, size_t nx, size_t plane,
    const double* __restrict__ weights, const uint8_t* __restrict__ fixed,
    const double* __restrict__ b, double* __restrict__ x) {
    const size_t gx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t gy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t gz = size_t(blockIdx.z);
    if (gx >= nx || gy >= ny || gz >= nz) return;
    const size_t i = gz * plane + gy * nx + gx;
    const bool is_color = (((gx + gy + gz) & 1u) == unsigned(Color));
    if (!is_color) {
        if constexpr (ZeroInit) x[i] = 0.0;
        return;
    }
    if (fixed[i] != 0) { x[i] = 0.0; return; }
    const double wi = weights[i];
    double d = 0.0, s = b[i];
    if (gx + 1 < nx) { const double w = 0.5 * wi + 0.5 * weights[i + 1]; d += w; if constexpr (!ZeroInit) s += w * x[i + 1]; }
    if (gx > 0)      { const double w = 0.5 * weights[i - 1] + 0.5 * wi; d += w; if constexpr (!ZeroInit) s += w * x[i - 1]; }
    if (gy + 1 < ny) { const double w = 0.5 * wi + 0.5 * weights[i + nx]; d += w; if constexpr (!ZeroInit) s += w * x[i + nx]; }
    if (gy > 0)      { const double w = 0.5 * weights[i - nx] + 0.5 * wi; d += w; if constexpr (!ZeroInit) s += w * x[i - nx]; }
    if (gz + 1 < nz) { const double w = 0.5 * wi + 0.5 * weights[i + plane]; d += w; if constexpr (!ZeroInit) s += w * x[i + plane]; }
    if (gz > 0)      { const double w = 0.5 * weights[i - plane] + 0.5 * wi; d += w; if constexpr (!ZeroInit) s += w * x[i - plane]; }
    x[i] = (d > 0.0) ? (s / d) : 0.0;
}

__global__ void res_restrict_7pt_kernel(
    size_t fnz, size_t fny, size_t fnx, size_t fpl,
    size_t cnz, size_t cny, size_t cnx, size_t cpl,
    const double* __restrict__ weights, const uint8_t* __restrict__ fixed,
    const uint8_t* __restrict__ c_active,
    const double* __restrict__ b, const double* __restrict__ x, double* __restrict__ cr) {
    const size_t fx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t fy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t fz = size_t(blockIdx.z);
    if (fx >= fnx || fy >= fny || fz >= fnz) return;
    const size_t fi = fz * fpl + fy * fnx + fx;
    if (fixed[fi] != 0) return;
    const double wi = weights[fi];
    const double xi = x[fi];
    double ax = 0.0;
    if (fx + 1 < fnx) ax += (0.5 * wi + 0.5 * weights[fi + 1]) * (xi - x[fi + 1]);
    if (fx > 0)       ax += (0.5 * weights[fi - 1] + 0.5 * wi) * (xi - x[fi - 1]);
    if (fy + 1 < fny) ax += (0.5 * wi + 0.5 * weights[fi + fnx]) * (xi - x[fi + fnx]);
    if (fy > 0)       ax += (0.5 * weights[fi - fnx] + 0.5 * wi) * (xi - x[fi - fnx]);
    if (fz + 1 < fnz) ax += (0.5 * wi + 0.5 * weights[fi + fpl]) * (xi - x[fi + fpl]);
    if (fz > 0)       ax += (0.5 * weights[fi - fpl] + 0.5 * wi) * (xi - x[fi - fpl]);
    const double rf = b[fi] - ax;
    if (rf == 0.0) return;
    size_t z0, z1, y0, y1, x0, x1; double wz0, wz1, wy0, wy1, wx0, wx1; int nz_, ny_, nx_;
    parent_1d(fz, fnz, cnz, z0, wz0, z1, wz1, nz_);
    parent_1d(fy, fny, cny, y0, wy0, y1, wy1, ny_);
    parent_1d(fx, fnx, cnx, x0, wx0, x1, wx1, nx_);
    for (int az = 0; az < nz_; ++az) {
        const size_t cz = az ? z1 : z0; const double wzv = az ? wz1 : wz0;
        for (int ay = 0; ay < ny_; ++ay) {
            const size_t cy = ay ? y1 : y0; const double wyv = ay ? wy1 : wy0;
            for (int ax_i = 0; ax_i < nx_; ++ax_i) {
                const size_t cx = ax_i ? x1 : x0; const double wxv = ax_i ? wx1 : wx0;
                const size_t ci = cz * cpl + cy * cnx + cx;
                if (c_active[ci]) atomic_add_f64(&cr[ci], rf * wzv * wyv * wxv);
            }
        }
    }
}

__global__ void prolong_add_7pt_kernel(
    size_t fnz, size_t fny, size_t fnx, size_t fpl,
    size_t cnz, size_t cny, size_t cnx, size_t cpl,
    const uint8_t* __restrict__ fixed, const uint8_t* __restrict__ c_active,
    const double* __restrict__ xc, double* __restrict__ xf) {
    const size_t fx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t fy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t fz = size_t(blockIdx.z);
    if (fx >= fnx || fy >= fny || fz >= fnz) return;
    const size_t fi = fz * fpl + fy * fnx + fx;
    if (fixed[fi] != 0) return;
    size_t z0, z1, y0, y1, x0, x1; double wz0, wz1, wy0, wy1, wx0, wx1; int nz_, ny_, nx_;
    parent_1d(fz, fnz, cnz, z0, wz0, z1, wz1, nz_);
    parent_1d(fy, fny, cny, y0, wy0, y1, wy1, ny_);
    parent_1d(fx, fnx, cnx, x0, wx0, x1, wx1, nx_);
    double sum = 0.0;
    for (int az = 0; az < nz_; ++az) {
        const size_t cz = az ? z1 : z0; const double wzv = az ? wz1 : wz0;
        for (int ay = 0; ay < ny_; ++ay) {
            const size_t cy = ay ? y1 : y0; const double wyv = ay ? wy1 : wy0;
            for (int ax_i = 0; ax_i < nx_; ++ax_i) {
                const size_t cx = ax_i ? x1 : x0; const double wxv = ax_i ? wx1 : wx0;
                const size_t ci = cz * cpl + cy * cnx + cx;
                if (c_active[ci]) sum += wzv * wyv * wxv * xc[ci];
            }
        }
    }
    xf[fi] += sum;
}

template <bool ZeroInit>
__global__ void gs_8color_27pt_kernel(
    size_t nz, size_t ny, size_t nx, size_t plane, size_t nodes, int color,
    const double* __restrict__ diag, const double* __restrict__ off,
    const double* __restrict__ b, double* __restrict__ x) {
    const size_t gx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t gy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t gz = size_t(blockIdx.z);
    if (gx >= nx || gy >= ny || gz >= nz) return;
    const int c = int((gx & 1u) | ((gy & 1u) << 1) | ((gz & 1u) << 2));
    const size_t i = gz * plane + gy * nx + gx;
    if (c != color) {
        if constexpr (ZeroInit) { if (color == 0) x[i] = 0.0; }
        return;
    }
    const double d = diag[i];
    if (!(d > 0.0)) { x[i] = 0.0; return; }
    double s = b[i];
    if constexpr (!ZeroInit) {
        for (int dir = 0; dir < 13; ++dir) {
            const int px = int(gx) + DX[dir], py = int(gy) + DY[dir], pz = int(gz) + DZ[dir];
            if (px >= 0 && px < int(nx) && py >= 0 && py < int(ny) && pz >= 0 && pz < int(nz))
                s -= off[size_t(dir) * nodes + i] * x[size_t(pz) * plane + size_t(py) * nx + size_t(px)];
            const int mx = int(gx) - DX[dir], my = int(gy) - DY[dir], mz = int(gz) - DZ[dir];
            if (mx >= 0 && mx < int(nx) && my >= 0 && my < int(ny) && mz >= 0 && mz < int(nz)) {
                const size_t j = size_t(mz) * plane + size_t(my) * nx + size_t(mx);
                s -= off[size_t(dir) * nodes + j] * x[j];
            }
        }
    }
    x[i] = s / d;
}

__global__ void res_restrict_27pt_kernel(
    size_t fnz, size_t fny, size_t fnx, size_t fpl, size_t fnodes,
    size_t cnz, size_t cny, size_t cnx, size_t cpl,
    const uint8_t* __restrict__ c_active,
    const double* __restrict__ fdiag, const double* __restrict__ foff,
    const double* __restrict__ b, const double* __restrict__ x, double* __restrict__ cr) {
    const size_t fx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t fy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t fz = size_t(blockIdx.z);
    if (fx >= fnx || fy >= fny || fz >= fnz) return;
    const size_t fi = fz * fpl + fy * fnx + fx;
    if (!(fdiag[fi] > 0.0)) return;
    double ax = fdiag[fi] * x[fi];
    for (int dir = 0; dir < 13; ++dir) {
        const int px = int(fx) + DX[dir], py = int(fy) + DY[dir], pz = int(fz) + DZ[dir];
        if (px >= 0 && px < int(fnx) && py >= 0 && py < int(fny) && pz >= 0 && pz < int(fnz))
            ax += foff[size_t(dir) * fnodes + fi] * x[size_t(pz) * fpl + size_t(py) * fnx + size_t(px)];
        const int mx = int(fx) - DX[dir], my = int(fy) - DY[dir], mz = int(fz) - DZ[dir];
        if (mx >= 0 && mx < int(fnx) && my >= 0 && my < int(fny) && mz >= 0 && mz < int(fnz)) {
            const size_t j = size_t(mz) * fpl + size_t(my) * fnx + size_t(mx);
            ax += foff[size_t(dir) * fnodes + j] * x[j];
        }
    }
    const double rf = b[fi] - ax;
    if (rf == 0.0) return;
    size_t z0, z1, y0, y1, x0, x1; double wz0, wz1, wy0, wy1, wx0, wx1; int nz_, ny_, nx_;
    parent_1d(fz, fnz, cnz, z0, wz0, z1, wz1, nz_);
    parent_1d(fy, fny, cny, y0, wy0, y1, wy1, ny_);
    parent_1d(fx, fnx, cnx, x0, wx0, x1, wx1, nx_);
    for (int az = 0; az < nz_; ++az) {
        const size_t cz = az ? z1 : z0; const double wzv = az ? wz1 : wz0;
        for (int ay = 0; ay < ny_; ++ay) {
            const size_t cy = ay ? y1 : y0; const double wyv = ay ? wy1 : wy0;
            for (int ax_i = 0; ax_i < nx_; ++ax_i) {
                const size_t cx = ax_i ? x1 : x0; const double wxv = ax_i ? wx1 : wx0;
                const size_t ci = cz * cpl + cy * cnx + cx;
                if (c_active[ci]) atomic_add_f64(&cr[ci], rf * wzv * wyv * wxv);
            }
        }
    }
}

__global__ void prolong_add_27pt_kernel(
    size_t fnz, size_t fny, size_t fnx, size_t fpl,
    size_t cnz, size_t cny, size_t cnx, size_t cpl,
    const uint8_t* __restrict__ c_active,
    const double* __restrict__ fdiag, const double* __restrict__ xc, double* __restrict__ xf) {
    const size_t fx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t fy = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t fz = size_t(blockIdx.z);
    if (fx >= fnx || fy >= fny || fz >= fnz) return;
    const size_t fi = fz * fpl + fy * fnx + fx;
    if (!(fdiag[fi] > 0.0)) return;
    size_t z0, z1, y0, y1, x0, x1; double wz0, wz1, wy0, wy1, wx0, wx1; int nz_, ny_, nx_;
    parent_1d(fz, fnz, cnz, z0, wz0, z1, wz1, nz_);
    parent_1d(fy, fny, cny, y0, wy0, y1, wy1, ny_);
    parent_1d(fx, fnx, cnx, x0, wx0, x1, wx1, nx_);
    double sum = 0.0;
    for (int az = 0; az < nz_; ++az) {
        const size_t cz = az ? z1 : z0; const double wzv = az ? wz1 : wz0;
        for (int ay = 0; ay < ny_; ++ay) {
            const size_t cy = ay ? y1 : y0; const double wyv = ay ? wy1 : wy0;
            for (int ax_i = 0; ax_i < nx_; ++ax_i) {
                const size_t cx = ax_i ? x1 : x0; const double wxv = ax_i ? wx1 : wx0;
                const size_t ci = cz * cpl + cy * cnx + cx;
                if (c_active[ci]) sum += wzv * wyv * wxv * xc[ci];
            }
        }
    }
    xf[fi] += sum;
}

__global__ void diag_terminal_kernel(size_t n, const double* __restrict__ diag,
                                     const double* __restrict__ b, double* __restrict__ x) {
    for (auto i = first(); i < n; i += step())
        x[i] = (diag[i] > 0.0) ? mg_quotient(b[i], diag[i]) : 0.0;
}

__global__ void terminal_pack_solve_unpack_kernel(
    size_t nodes, size_t m, const size_t* __restrict__ active,
    const double* __restrict__ lower, const double* __restrict__ b, double* __restrict__ x,
    double* __restrict__ work_y) {
    for (size_t i = 0; i < nodes; ++i) x[i] = 0.0;
    for (size_t i = 0; i < m; ++i) {
        double v = b[active[i]];
        for (size_t j = 0; j < i; ++j) v = valid(v - product(lower[i * m + j], work_y[j]));
        work_y[i] = mg_quotient(v, lower[i * m + i]);
    }
    for (size_t i = m; i--;) {
        double v = work_y[i];
        for (size_t j = i + 1; j < m; ++j) v = valid(v - product(lower[j * m + i], work_y[j]));
        work_y[i] = mg_quotient(v, lower[i * m + i]);
    }
    for (size_t i = 0; i < m; ++i) x[active[i]] = work_y[i];
}

__global__ void copy_zero_fixed_kernel(size_t n, const uint8_t* __restrict__ fixed,
                                       const double* __restrict__ r, double* __restrict__ b) {
    for (auto i = first(); i < n; i += step()) b[i] = fixed[i] ? 0.0 : r[i];
}

inline dim3 grid_3d(size_t nz, size_t ny, size_t nx) {
    return dim3(unsigned((nx + 15) / 16), unsigned((ny + 15) / 16), unsigned(nz));
}

class StructuredDeviceCycle {
    struct Level {
        size_t nz = 0, ny = 0, nx = 0, plane = 0, nodes = 0;
        Buffer<double> diag, off, rhs, x;
        Buffer<uint8_t> active;
        Level(size_t z, size_t y, size_t x_, bool fine)
            : nz(z), ny(y), nx(x_), plane(y * x_), nodes(z * y * x_),
              diag(fine ? 0 : nodes), off(fine ? 0 : 13 * nodes),
              rhs(nodes), x(nodes), active(fine ? 0 : nodes) {}
    };

    Buffer<double> d_weights_;
    Buffer<uint8_t> d_fixed_;
    std::vector<std::unique_ptr<Level>> levels_;
    std::optional<Buffer<size_t>> d_active_;
    std::optional<Buffer<double>> d_lower_;
    std::optional<Buffer<double>> d_term_work_;
    std::optional<Buffer<double>> d_term_diag_;
    bool diag_terminal_ = false;
    size_t term_m_ = 0;
    size_t nodes_ = 0;

    void vcycle(size_t k, const double* b, double* x) {
        auto& L = *levels_[k];
        const dim3 bl(16, 16, 1);
        const dim3 gp = grid_3d(L.nz, L.ny, L.nx);
        if (k + 1 == levels_.size()) {
            if (diag_terminal_) {
                const double* diag_ptr = (levels_.size() == 1) ? d_term_diag_->get() : L.diag.get();
                diag_terminal_kernel<<<blocks(L.nodes), threads>>>(L.nodes, diag_ptr, b, x);
            } else if (term_m_ > 0) {
                terminal_pack_solve_unpack_kernel<<<1, 1>>>(
                    L.nodes, term_m_, d_active_->get(), d_lower_->get(), b, x, d_term_work_->get());
            } else {
                check(cudaMemsetAsync(x, 0, L.nodes * sizeof(double)));
            }
            return;
        }
        auto& C = *levels_[k + 1];
        if (k == 0) {
            rbgs_7pt_kernel<0, true><<<gp, bl>>>(L.nz, L.ny, L.nx, L.plane, d_weights_.get(), d_fixed_.get(), b, x);
            rbgs_7pt_kernel<1, false><<<gp, bl>>>(L.nz, L.ny, L.nx, L.plane, d_weights_.get(), d_fixed_.get(), b, x);
            check(cudaMemsetAsync(C.rhs.get(), 0, C.nodes * sizeof(double)));
            res_restrict_7pt_kernel<<<gp, bl>>>(
                L.nz, L.ny, L.nx, L.plane, C.nz, C.ny, C.nx, C.plane,
                d_weights_.get(), d_fixed_.get(), C.active.get(), b, x, C.rhs.get());
            vcycle(k + 1, C.rhs.get(), C.x.get());
            prolong_add_7pt_kernel<<<gp, bl>>>(
                L.nz, L.ny, L.nx, L.plane, C.nz, C.ny, C.nx, C.plane,
                d_fixed_.get(), C.active.get(), C.x.get(), x);
            rbgs_7pt_kernel<1, false><<<gp, bl>>>(L.nz, L.ny, L.nx, L.plane, d_weights_.get(), d_fixed_.get(), b, x);
            rbgs_7pt_kernel<0, false><<<gp, bl>>>(L.nz, L.ny, L.nx, L.plane, d_weights_.get(), d_fixed_.get(), b, x);
        } else {
            gs_8color_27pt_kernel<true><<<gp, bl>>>(L.nz, L.ny, L.nx, L.plane, L.nodes, 0, L.diag.get(), L.off.get(), b, x);
            for (int c = 1; c < 8; ++c)
                gs_8color_27pt_kernel<false><<<gp, bl>>>(L.nz, L.ny, L.nx, L.plane, L.nodes, c, L.diag.get(), L.off.get(), b, x);
            check(cudaMemsetAsync(C.rhs.get(), 0, C.nodes * sizeof(double)));
            res_restrict_27pt_kernel<<<gp, bl>>>(
                L.nz, L.ny, L.nx, L.plane, L.nodes, C.nz, C.ny, C.nx, C.plane,
                C.active.get(), L.diag.get(), L.off.get(), b, x, C.rhs.get());
            vcycle(k + 1, C.rhs.get(), C.x.get());
            prolong_add_27pt_kernel<<<gp, bl>>>(
                L.nz, L.ny, L.nx, L.plane, C.nz, C.ny, C.nx, C.plane,
                C.active.get(), L.diag.get(), C.x.get(), x);
            for (int c = 7; c >= 0; --c)
                gs_8color_27pt_kernel<false><<<gp, bl>>>(L.nz, L.ny, L.nx, L.plane, L.nodes, c, L.diag.get(), L.off.get(), b, x);
        }
    }

public:
    static bool eligible(const wf_field_input_v1& input) {
        return input.rows == 0 && input.pair_count == 0 && input.reference == nullptr &&
               input.reference_weight == nullptr &&
               input.shape_zyx[0] >= 2 && input.shape_zyx[0] <= 65535 &&
               input.shape_zyx[1] >= 2 && input.shape_zyx[1] <= 65535 * 16 &&
               input.shape_zyx[2] >= 2 && input.nodes > 0;
    }

    StructuredDeviceCycle(const wf_field_input_v1& input, const wf::FieldSystem& host)
        : d_weights_(input.nodes, input.weights), d_fixed_(host.fixed), nodes_(input.nodes) {
        const size_t nz0 = input.shape_zyx[0], ny0 = input.shape_zyx[1], nx0 = input.shape_zyx[2];
        levels_.push_back(std::make_unique<Level>(nz0, ny0, nx0, true));
        std::vector<uint8_t> h_f_active(nodes_, 0);
        size_t prev_active = 0;
        for (size_t i = 0; i < nodes_; ++i) {
            if (!host.fixed[i]) {
                h_f_active[i] = 1;
                ++prev_active;
            }
        }
        if (prev_active == 0) return;

        const dim3 bl(16, 16, 1);
        while (prev_active > 512) {
            const auto& F = *levels_.back();
            const size_t cnz = coarse_dim(F.nz), cny = coarse_dim(F.ny), cnx = coarse_dim(F.nx);
            if (cnz == F.nz && cny == F.ny && cnx == F.nx) break;
            const size_t cpl = cny * cnx, cnodes = cnz * cpl;
            std::vector<uint8_t> h_c_active(cnodes, 0);
            size_t c_active_count = 0;
            for (size_t cz = 0; cz < cnz; ++cz)
                for (size_t cy = 0; cy < cny; ++cy)
                    for (size_t cx = 0; cx < cnx; ++cx) {
                        const uint8_t a = h_f_active[(2 * cz) * F.plane + (2 * cy) * F.nx + (2 * cx)];
                        if (a) {
                            h_c_active[cz * cpl + cy * cnx + cx] = 1;
                            ++c_active_count;
                        }
                    }
            if (c_active_count == 0 || c_active_count == prev_active) break;

            auto C = std::make_unique<Level>(cnz, cny, cnx, false);
            check(cudaMemcpy(C->active.get(), h_c_active.data(), cnodes * sizeof(uint8_t), cudaMemcpyHostToDevice));
            check(cudaMemset(C->diag.get(), 0, C->nodes * sizeof(double)));
            check(cudaMemset(C->off.get(), 0, 13 * C->nodes * sizeof(double)));
            const dim3 gp = grid_3d(F.nz, F.ny, F.nx);
            if (levels_.size() == 1) {
                galerkin_7to27_kernel<<<gp, bl>>>(
                    F.nz, F.ny, F.nx, F.plane, C->nz, C->ny, C->nx, C->plane, C->nodes,
                    d_weights_.get(), d_fixed_.get(), C->active.get(), C->diag.get(), C->off.get());
            } else {
                galerkin_27to27_kernel<<<gp, bl>>>(
                    F.nz, F.ny, F.nx, F.plane, F.nodes, C->nz, C->ny, C->nx, C->plane, C->nodes,
                    F.active.get(), C->active.get(), F.diag.get(), F.off.get(), C->diag.get(), C->off.get());
            }
            check(cudaGetLastError());
            levels_.push_back(std::move(C));
            h_f_active.swap(h_c_active);
            prev_active = c_active_count;
        }

        const auto& T = *levels_.back();
        if (prev_active > 512) {
            diag_terminal_ = true;
            if (levels_.size() == 1) {
                std::vector<double> h_diag(T.nodes, 0.0);
                for (size_t z = 0; z < T.nz; ++z)
                    for (size_t y = 0; y < T.ny; ++y)
                        for (size_t x = 0; x < T.nx; ++x) {
                            const size_t i = z * T.plane + y * T.nx + x;
                            auto edge = [&](size_t j) {
                                const double w = 0.5 * input.weights[i] + 0.5 * input.weights[j];
                                if (!host.fixed[i]) h_diag[i] += w;
                                if (!host.fixed[j]) h_diag[j] += w;
                            };
                            if (x + 1 < T.nx) edge(i + 1);
                            if (y + 1 < T.ny) edge(i + T.nx);
                            if (z + 1 < T.nz) edge(i + T.plane);
                        }
                d_term_diag_.emplace(h_diag);
            }
            return;
        }

        if (levels_.size() == 1) {
            std::vector<size_t> active;
            for (size_t i = 0; i < T.nodes; ++i)
                if (!host.fixed[i]) active.push_back(i);
            term_m_ = active.size();
            if (!term_m_) return;
            std::vector<std::ptrdiff_t> pos(T.nodes, -1);
            for (size_t k = 0; k < term_m_; ++k) pos[active[k]] = static_cast<std::ptrdiff_t>(k);
            std::vector<double> A(term_m_ * term_m_, 0.0);
            for (size_t z = 0; z < T.nz; ++z)
                for (size_t y = 0; y < T.ny; ++y)
                    for (size_t x = 0; x < T.nx; ++x) {
                        const size_t i = z * T.plane + y * T.nx + x;
                        const std::ptrdiff_t pi = pos[i];
                        auto edge = [&](size_t j) {
                            const double w = 0.5 * input.weights[i] + 0.5 * input.weights[j];
                            const std::ptrdiff_t pj = pos[j];
                            if (pi >= 0) A[size_t(pi) * term_m_ + size_t(pi)] += w;
                            if (pj >= 0) A[size_t(pj) * term_m_ + size_t(pj)] += w;
                            if (pi >= 0 && pj >= 0) {
                                A[size_t(pi) * term_m_ + size_t(pj)] -= w;
                                A[size_t(pj) * term_m_ + size_t(pi)] -= w;
                            }
                        };
                        if (x + 1 < T.nx) edge(i + 1);
                        if (y + 1 < T.ny) edge(i + T.nx);
                        if (z + 1 < T.nz) edge(i + T.plane);
                    }
            std::vector<double> L(term_m_ * term_m_, 0.0);
            for (size_t i = 0; i < term_m_; ++i) {
                for (size_t j = 0; j <= i; ++j) {
                    double s = A[i * term_m_ + j];
                    for (size_t k = 0; k < j; ++k) s -= L[i * term_m_ + k] * L[j * term_m_ + k];
                    if (i == j) {
                        require(s > 0.0 && std::isfinite(s), "structured MG coarsest matrix is not SPD");
                        L[i * term_m_ + j] = std::sqrt(s);
                    } else {
                        L[i * term_m_ + j] = s / L[j * term_m_ + j];
                    }
                }
            }
            d_active_.emplace(active);
            d_lower_.emplace(L);
            d_term_work_.emplace(term_m_);
        } else {
            std::vector<double> h_diag(T.nodes), h_off(13 * T.nodes);
            check(cudaMemcpy(h_diag.data(), T.diag.get(), T.nodes * sizeof(double), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(h_off.data(), T.off.get(), 13 * T.nodes * sizeof(double), cudaMemcpyDeviceToHost));
            std::vector<size_t> active;
            for (size_t i = 0; i < T.nodes; ++i)
                if (h_f_active[i] && h_diag[i] > 0.0) active.push_back(i);
            term_m_ = active.size();
            if (!term_m_) return;
            std::vector<std::ptrdiff_t> pos(T.nodes, -1);
            for (size_t k = 0; k < term_m_; ++k) pos[active[k]] = static_cast<std::ptrdiff_t>(k);
            std::vector<double> A(term_m_ * term_m_, 0.0);
            for (size_t z = 0; z < T.nz; ++z)
                for (size_t y = 0; y < T.ny; ++y)
                    for (size_t x = 0; x < T.nx; ++x) {
                        const size_t i = z * T.plane + y * T.nx + x;
                        const std::ptrdiff_t pi = pos[i];
                        if (pi >= 0) A[size_t(pi) * term_m_ + size_t(pi)] += h_diag[i];
                        for (int d = 0; d < 13; ++d) {
                            const int nz_i = int(z) + DZ_H[d], ny_i = int(y) + DY_H[d], nx_i = int(x) + DX_H[d];
                            if (nz_i < 0 || nz_i >= int(T.nz) || ny_i < 0 || ny_i >= int(T.ny) || nx_i < 0 || nx_i >= int(T.nx)) continue;
                            const size_t j = size_t(nz_i) * T.plane + size_t(ny_i) * T.nx + size_t(nx_i);
                            const std::ptrdiff_t pj = pos[j];
                            if (pi >= 0 && pj >= 0) {
                                const double v = h_off[size_t(d) * T.nodes + i];
                                A[size_t(pi) * term_m_ + size_t(pj)] += v;
                                A[size_t(pj) * term_m_ + size_t(pi)] += v;
                            }
                        }
                    }
            std::vector<double> L(term_m_ * term_m_, 0.0);
            for (size_t i = 0; i < term_m_; ++i) {
                for (size_t j = 0; j <= i; ++j) {
                    double s = A[i * term_m_ + j];
                    for (size_t k = 0; k < j; ++k) s -= L[i * term_m_ + k] * L[j * term_m_ + k];
                    if (i == j) {
                        require(s > 0.0 && std::isfinite(s), "structured MG coarsest matrix is not SPD");
                        L[i * term_m_ + j] = std::sqrt(s);
                    } else {
                        L[i * term_m_ + j] = s / L[j * term_m_ + j];
                    }
                }
            }
            d_active_.emplace(active);
            d_lower_.emplace(L);
            d_term_work_.emplace(term_m_);
        }
    }

    const double* apply(const double* r) {
        auto& L0 = *levels_[0];
        copy_zero_fixed_kernel<<<blocks(nodes_), threads>>>(nodes_, d_fixed_.get(), r, L0.rhs.get());
        vcycle(0, L0.rhs.get(), L0.x.get());
        check(cudaGetLastError());
        return L0.x.get();
    }
};

} // namespace structured_mg
