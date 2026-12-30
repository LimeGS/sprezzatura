// GPU Surface Extraction, CT Ray-Marching Sheet Locking & Smooth Rasterization
// in libwf_surface_cuda.so:
//   - wf_surface_cuda_free
//   - wf_cuda_surface_nets_v1
//   - wf_cuda_sheet_lock_v1
//   - wf_cuda_rasterize_v1
#include "gpu_sparse_solver.cuh"
#include "wf/surface_cuda.h"

#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace wf::surface_cuda {
namespace {

using Clock = std::chrono::steady_clock;

constexpr uint32_t kAbsentU32 = 0xFFFFFFFFu;
#define WF_DEV_NAN (__longlong_as_double(0x7ff8000000000000LL))
#define WF_DEV_INF (__longlong_as_double(0x7ff0000000000000LL))

// ============================================================================
// Device Trilinear Helpers
// ============================================================================
__device__ inline double dev_trilinear(const double c[8], double u, double v, double w,
                                       double* du = nullptr, double* dv = nullptr,
                                       double* dw = nullptr) {
    const double u0 = 1.0 - u, v0 = 1.0 - v, w0 = 1.0 - w;
    const double c00 = c[0] * u0 + c[1] * u;
    const double c10 = c[2] * u0 + c[3] * u;
    const double c01 = c[4] * u0 + c[5] * u;
    const double c11 = c[6] * u0 + c[7] * u;
    const double c0 = c00 * v0 + c10 * v;
    const double c1 = c01 * v0 + c11 * v;
    if (du) {
        const double d00 = c[1] - c[0];
        const double d10 = c[3] - c[2];
        const double d01 = c[5] - c[4];
        const double d11 = c[7] - c[6];
        *du = (d00 * v0 + d10 * v) * w0 + (d01 * v0 + d11 * v) * w;
    }
    if (dv) *dv = (c10 - c00) * w0 + (c11 - c01) * w;
    if (dw) *dw = c1 - c0;
    return c0 * w0 + c1 * w;
}

struct DevVol {
    const double* data;
    uint64_t nz, ny, nx;
    double ox, oy, oz;
    double sx, sy, sz;
};

__device__ inline bool dev_sample_only(const DevVol& vol, double px, double py, double pz,
                                       double& out_val) {
    if (!vol.data) return false;
    const double fx = (px - vol.ox) / vol.sx;
    const double fy = (py - vol.oy) / vol.sy;
    const double fz = (pz - vol.oz) / vol.sz;
    if (!(isfinite(fx) && isfinite(fy) && isfinite(fz))) return false;
    if (fx < 0.0 || fy < 0.0 || fz < 0.0 ||
        fx > static_cast<double>(vol.nx - 1) ||
        fy > static_cast<double>(vol.ny - 1) ||
        fz > static_cast<double>(vol.nz - 1)) return false;
    const uint64_t ix = min(static_cast<uint64_t>(fx), vol.nx - 2);
    const uint64_t iy = min(static_cast<uint64_t>(fy), vol.ny - 2);
    const uint64_t iz = min(static_cast<uint64_t>(fz), vol.nz - 2);
    const double u = fx - static_cast<double>(ix);
    const double v = fy - static_cast<double>(iy);
    const double w = fz - static_cast<double>(iz);
    const uint64_t plane = vol.ny * vol.nx;
    const uint64_t r00 = (iz * vol.ny + iy) * vol.nx + ix;
    const uint64_t r01 = r00 + vol.nx;
    const uint64_t r10 = r00 + plane;
    const uint64_t r11 = r01 + plane;
    const double u0 = 1.0 - u, v0 = 1.0 - v, w0 = 1.0 - w;
    const double c00 = vol.data[r00] * u0 + vol.data[r00 + 1] * u;
    const double c10 = vol.data[r01] * u0 + vol.data[r01 + 1] * u;
    const double c01 = vol.data[r10] * u0 + vol.data[r10 + 1] * u;
    const double c11 = vol.data[r11] * u0 + vol.data[r11 + 1] * u;
    out_val = (c00 * v0 + c10 * v) * w0 + (c01 * v0 + c11 * v) * w;
    return isfinite(out_val);
}

__device__ inline bool dev_sample_grad(const DevVol& vol, double px, double py, double pz,
                                       double& out_val, double& gx, double& gy, double& gz) {
    if (!vol.data) return false;
    const double fx = (px - vol.ox) / vol.sx;
    const double fy = (py - vol.oy) / vol.sy;
    const double fz = (pz - vol.oz) / vol.sz;
    if (!(isfinite(fx) && isfinite(fy) && isfinite(fz))) return false;
    if (fx < 0.0 || fy < 0.0 || fz < 0.0 ||
        fx > static_cast<double>(vol.nx - 1) ||
        fy > static_cast<double>(vol.ny - 1) ||
        fz > static_cast<double>(vol.nz - 1)) return false;
    const uint64_t ix = min(static_cast<uint64_t>(fx), vol.nx - 2);
    const uint64_t iy = min(static_cast<uint64_t>(fy), vol.ny - 2);
    const uint64_t iz = min(static_cast<uint64_t>(fz), vol.nz - 2);
    const double u = fx - static_cast<double>(ix);
    const double v = fy - static_cast<double>(iy);
    const double w = fz - static_cast<double>(iz);
    const uint64_t plane = vol.ny * vol.nx;
    const uint64_t r00 = (iz * vol.ny + iy) * vol.nx + ix;
    const uint64_t r01 = r00 + vol.nx;
    const uint64_t r10 = r00 + plane;
    const uint64_t r11 = r01 + plane;
    const double c[8] = {
        vol.data[r00], vol.data[r00 + 1], vol.data[r01], vol.data[r01 + 1],
        vol.data[r10], vol.data[r10 + 1], vol.data[r11], vol.data[r11 + 1]
    };
    for (int k = 0; k < 8; ++k) if (!isfinite(c[k])) return false;
    double du = 0.0, dv = 0.0, dw = 0.0;
    out_val = dev_trilinear(c, u, v, w, &du, &dv, &dw);
    gx = du / vol.sx; gy = dv / vol.sy; gz = dw / vol.sz;
    return isfinite(out_val) && isfinite(gx) && isfinite(gy) && isfinite(gz);
}

// ============================================================================
// GPU Smooth Vertex Normals (shared by Surface Nets & Sheet Lock)
// ============================================================================
__global__ void k_accum_face_normals(uint64_t nf, const double* verts, const int32_t* faces,
                                     double* normals) {
    const uint64_t fi = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (fi >= nf) return;
    const int32_t i0 = faces[3 * fi + 0];
    const int32_t i1 = faces[3 * fi + 1];
    const int32_t i2 = faces[3 * fi + 2];
    const double e1x = verts[3 * i1 + 0] - verts[3 * i0 + 0];
    const double e1y = verts[3 * i1 + 1] - verts[3 * i0 + 1];
    const double e1z = verts[3 * i1 + 2] - verts[3 * i0 + 2];
    const double e2x = verts[3 * i2 + 0] - verts[3 * i0 + 0];
    const double e2y = verts[3 * i2 + 1] - verts[3 * i0 + 1];
    const double e2z = verts[3 * i2 + 2] - verts[3 * i0 + 2];
    const double fx = e1y * e2z - e1z * e2y;
    const double fy = e1z * e2x - e1x * e2z;
    const double fz = e1x * e2y - e1y * e2x;
    const int32_t idx[3] = {i0, i1, i2};
    for (int k = 0; k < 3; ++k) {
        const uint64_t o = static_cast<uint64_t>(idx[k]) * 3;
        atomicAdd(&normals[o + 0], fx);
        atomicAdd(&normals[o + 1], fy);
        atomicAdd(&normals[o + 2], fz);
    }
}

__global__ void k_normalize_and_vote_field(uint64_t nv, const double* verts, double* normals,
                                           DevVol field, double* out_vote) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nv) return;
    double nx = normals[3 * i + 0], ny = normals[3 * i + 1], nz = normals[3 * i + 2];
    const double len = sqrt(nx * nx + ny * ny + nz * nz);
    if (len > 1e-30 && isfinite(len)) {
        nx /= len; ny /= len; nz /= len;
    } else {
        nx = 0.0; ny = 0.0; nz = 1.0;
    }
    normals[3 * i + 0] = nx; normals[3 * i + 1] = ny; normals[3 * i + 2] = nz;
    if (out_vote && field.data) {
        double val = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
        if (dev_sample_grad(field, verts[3 * i + 0], verts[3 * i + 1], verts[3 * i + 2],
                            val, gx, gy, gz)) {
            const double gn2 = gx * gx + gy * gy + gz * gz;
            if (gn2 > 1e-24) {
                const double inv = rsqrt(gn2);
                atomicAdd(out_vote, (nx * gx + ny * gy + nz * gz) * inv);
            }
        }
    }
}

__global__ void k_normalize_and_vote_prev(uint64_t nv, double* normals, const double* prev_normals,
                                          double* out_vote) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nv) return;
    double nx = normals[3 * i + 0], ny = normals[3 * i + 1], nz = normals[3 * i + 2];
    const double len = sqrt(nx * nx + ny * ny + nz * nz);
    if (len > 1e-30 && isfinite(len)) {
        nx /= len; ny /= len; nz /= len;
    } else if (prev_normals) {
        nx = prev_normals[3 * i + 0]; ny = prev_normals[3 * i + 1]; nz = prev_normals[3 * i + 2];
    } else {
        nx = 0.0; ny = 0.0; nz = 1.0;
    }
    normals[3 * i + 0] = nx; normals[3 * i + 1] = ny; normals[3 * i + 2] = nz;
    if (out_vote && prev_normals) {
        atomicAdd(out_vote, nx * prev_normals[3 * i + 0] + ny * prev_normals[3 * i + 1] +
                            nz * prev_normals[3 * i + 2]);
    }
}

__global__ void k_flip_normals(uint64_t nv, double* normals) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nv) return;
    normals[3 * i + 0] = -normals[3 * i + 0];
    normals[3 * i + 1] = -normals[3 * i + 1];
    normals[3 * i + 2] = -normals[3 * i + 2];
}

__global__ void k_emit_dir_edges(uint64_t nf, const int32_t* faces, uint64_t* keys) {
    const uint64_t fi = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (fi >= nf) return;
    const uint32_t a = static_cast<uint32_t>(faces[3 * fi + 0]);
    const uint32_t b = static_cast<uint32_t>(faces[3 * fi + 1]);
    const uint32_t c = static_cast<uint32_t>(faces[3 * fi + 2]);
    keys[6 * fi + 0] = (static_cast<uint64_t>(a) << 32) | b;
    keys[6 * fi + 1] = (static_cast<uint64_t>(b) << 32) | a;
    keys[6 * fi + 2] = (static_cast<uint64_t>(b) << 32) | c;
    keys[6 * fi + 3] = (static_cast<uint64_t>(c) << 32) | b;
    keys[6 * fi + 4] = (static_cast<uint64_t>(c) << 32) | a;
    keys[6 * fi + 5] = (static_cast<uint64_t>(a) << 32) | c;
}

__global__ void k_count_row_deg(uint64_t ne, const uint64_t* keys, uint32_t* deg, uint32_t* nbrs) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= ne) return;
    const uint32_t u = static_cast<uint32_t>(keys[i] >> 32);
    const uint32_t v = static_cast<uint32_t>(keys[i] & 0xFFFFFFFFu);
    nbrs[i] = v;
    atomicAdd(&deg[u], 1u);
}

__global__ void k_smooth_normals_pass(uint64_t nv, const uint32_t* row_ptr, const uint32_t* nbrs,
                                      const double* src, double* dst) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nv) return;
    const double nix = src[3 * i + 0], niy = src[3 * i + 1], niz = src[3 * i + 2];
    double sx = 2.0 * nix, sy = 2.0 * niy, sz = 2.0 * niz;
    const uint32_t beg = row_ptr[i], end = row_ptr[i + 1];
    for (uint32_t p = beg; p < end; ++p) {
        const uint32_t nb = nbrs[p];
        const double bx = src[3 * nb + 0], by = src[3 * nb + 1], bz = src[3 * nb + 2];
        if (bx * nix + by * niy + bz * niz > 0.0) {
            sx += bx; sy += by; sz += bz;
        }
    }
    const double len = sqrt(sx * sx + sy * sy + sz * sz);
    if (len > 1e-30 && isfinite(len)) {
        dst[3 * i + 0] = sx / len;
        dst[3 * i + 1] = sy / len;
        dst[3 * i + 2] = sz / len;
    } else {
        dst[3 * i + 0] = nix;
        dst[3 * i + 1] = niy;
        dst[3 * i + 2] = niz;
    }
}

void gpu_compute_smooth_normals(uint64_t nv, uint64_t nf, const double* d_verts,
                                const int32_t* d_faces, uint32_t smooth_passes,
                                const DevVol* field, const double* d_prev_normals,
                                double* d_normals) {
    if (nv == 0) return;
    cuda_chk(cudaMemset(d_normals, 0, nv * 3 * sizeof(double)), "zero normals");
    const unsigned fgrid = static_cast<unsigned>((nf + 255) / 256);
    const unsigned vgrid = static_cast<unsigned>((nv + 255) / 256);
    if (nf > 0) k_accum_face_normals<<<fgrid, 256>>>(nf, d_verts, d_faces, d_normals);

    GpuBuf<double> d_vote;
    d_vote.alloc(1);
    cuda_chk(cudaMemset(d_vote.ptr, 0, sizeof(double)), "zero vote");
    if (field && field->data) {
        k_normalize_and_vote_field<<<vgrid, 256>>>(nv, d_verts, d_normals, *field, d_vote.ptr);
    } else {
        k_normalize_and_vote_prev<<<vgrid, 256>>>(nv, d_normals, d_prev_normals,
                                                  d_prev_normals ? d_vote.ptr : nullptr);
    }
    double vote = 0.0;
    cuda_chk(cudaMemcpy(&vote, d_vote.ptr, sizeof(double), cudaMemcpyDeviceToHost), "vote D2H");
    if (vote < 0.0) k_flip_normals<<<vgrid, 256>>>(nv, d_normals);

    if (smooth_passes == 0 || nf == 0) return;

    // Build deduplicated directed adjacency CSR on GPU via Thrust sort + unique.
    GpuBuf<uint64_t> d_keys;
    d_keys.alloc(nf * 6);
    k_emit_dir_edges<<<fgrid, 256>>>(nf, d_faces, d_keys.ptr);
    auto kptr = thrust::device_pointer_cast(d_keys.ptr);
    thrust::sort(thrust::device, kptr, kptr + nf * 6);
    auto kend = thrust::unique(thrust::device, kptr, kptr + nf * 6);
    const uint64_t ne_dir = static_cast<uint64_t>(kend - kptr);

    GpuBuf<uint32_t> d_deg, d_row_ptr, d_nbrs;
    d_deg.alloc(nv + 1);
    d_row_ptr.alloc(nv + 1);
    d_nbrs.alloc(std::max<uint64_t>(1, ne_dir));
    cuda_chk(cudaMemset(d_deg.ptr, 0, (nv + 1) * sizeof(uint32_t)), "zero deg");
    if (ne_dir > 0) {
        k_count_row_deg<<<static_cast<unsigned>((ne_dir + 255) / 256), 256>>>(
            ne_dir, d_keys.ptr, d_deg.ptr, d_nbrs.ptr);
    }
    auto dptr = thrust::device_pointer_cast(d_deg.ptr);
    auto rptr = thrust::device_pointer_cast(d_row_ptr.ptr);
    thrust::exclusive_scan(thrust::device, dptr, dptr + nv + 1, rptr);

    GpuBuf<double> d_tmp;
    d_tmp.alloc(nv * 3);
    for (uint32_t p = 0; p < smooth_passes; ++p) {
        k_smooth_normals_pass<<<vgrid, 256>>>(nv, d_row_ptr.ptr, d_nbrs.ptr, d_normals, d_tmp.ptr);
        cuda_chk(cudaMemcpy(d_normals, d_tmp.ptr, nv * 3 * sizeof(double),
                            cudaMemcpyDeviceToDevice), "smooth normals copy");
    }
}

// ============================================================================
// 1. GPU Surface Nets Kernels
// ============================================================================
__device__ __constant__ int kDevCubeEdges[12][2] = {
    {0, 1}, {2, 3}, {4, 5}, {6, 7},
    {0, 2}, {1, 3}, {4, 6}, {5, 7},
    {0, 4}, {1, 5}, {2, 6}, {3, 7}
};

__device__ __constant__ int kDevFaceCorners[6][4] = {
    {0, 1, 3, 2}, {4, 5, 7, 6}, {0, 1, 5, 4},
    {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 3, 7, 5}
};

__device__ __constant__ int kDevFaceEdges[6][4] = {
    {0, 5, 1, 4}, {2, 7, 3, 6}, {0, 9, 2, 8},
    {1, 11, 3, 10}, {4, 10, 6, 8}, {5, 11, 7, 9}
};

struct DevActiveCell {
    uint64_t cid;
    uint32_t edge_vert[12];
};

__device__ inline int dev_uf_find(int parent[12], int a) {
    while (parent[a] != a) {
        parent[a] = parent[parent[a]];
        a = parent[a];
    }
    return a;
}

__device__ inline void dev_uf_unite(int parent[12], int a, int b) {
    a = dev_uf_find(parent, a);
    b = dev_uf_find(parent, b);
    if (a != b) parent[b] = a;
}

__global__ void k_sn_count_cells(uint64_t nz, uint64_t ny, uint64_t nx,
                                 const double* field, const double* mask,
                                 double level, uint32_t require_mask,
                                 uint32_t* active_count, uint32_t* vert_count,
                                 uint32_t* has_saddle) {
    const uint64_t cx_n = nx - 1, cy_n = ny - 1, cz_n = nz - 1;
    const uint64_t total = cx_n * cy_n * cz_n;
    const uint64_t cid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (cid >= total) return;
    const uint64_t ix = cid % cx_n;
    const uint64_t iy = (cid / cx_n) % cy_n;
    const uint64_t iz = cid / (cx_n * cy_n);
    const uint64_t plane = ny * nx;
    const uint64_t r00 = (iz * ny + iy) * nx + ix;
    const uint64_t r01 = r00 + nx;
    const uint64_t r10 = r00 + plane;
    const uint64_t r11 = r01 + plane;
    const double w[8] = {
        field[r00], field[r00 + 1], field[r01], field[r01 + 1],
        field[r10], field[r10 + 1], field[r11], field[r11 + 1]
    };
    const int pm = (w[0] >= level) | ((w[1] >= level) << 1) | ((w[2] >= level) << 2) |
                   ((w[3] >= level) << 3) | ((w[4] >= level) << 4) | ((w[5] >= level) << 5) |
                   ((w[6] >= level) << 6) | ((w[7] >= level) << 7);
    if (pm == 0 || pm == 255) return;
    for (int k = 0; k < 8; ++k) if (!isfinite(w[k])) return;
    if (mask && require_mask) {
        if (!(mask[r00] > 0.0 && mask[r00 + 1] > 0.0 && mask[r01] > 0.0 && mask[r01 + 1] > 0.0 &&
              mask[r10] > 0.0 && mask[r10 + 1] > 0.0 && mask[r11] > 0.0 && mask[r11 + 1] > 0.0)) {
            return;
        }
    }
    uint8_t crosses[12];
    for (int e = 0; e < 12; ++e) {
        crosses[e] = (((pm >> kDevCubeEdges[e][0]) & 1) != ((pm >> kDevCubeEdges[e][1]) & 1)) ? 1 : 0;
    }
    int parent[12];
    for (int e = 0; e < 12; ++e) parent[e] = e;
    double fv[8];
    for (int k = 0; k < 8; ++k) fv[k] = w[k] - level;
    for (int fi = 0; fi < 6; ++fi) {
        int ce[4], nc = 0;
        for (int k = 0; k < 4; ++k) {
            const int ed = kDevFaceEdges[fi][k];
            if (crosses[ed]) ce[nc++] = ed;
        }
        if (nc == 2) {
            dev_uf_unite(parent, ce[0], ce[1]);
        } else if (nc == 4) {
            atomicOr(has_saddle, 1u);
            const double f00 = fv[kDevFaceCorners[fi][0]];
            const double f10 = fv[kDevFaceCorners[fi][1]];
            const double f11 = fv[kDevFaceCorners[fi][2]];
            const double f01 = fv[kDevFaceCorners[fi][3]];
            const double denom = f00 + f11 - f10 - f01;
            const double mag = fabs(f00) + fabs(f10) + fabs(f11) + fabs(f01) + 1.0;
            const double fs = (fabs(denom) > 1e-24 * mag)
                                  ? (f00 * f11 - f10 * f01) / denom
                                  : 0.25 * (f00 + f10 + f11 + f01);
            if ((fs >= 0.0) == (f00 >= 0.0)) {
                dev_uf_unite(parent, kDevFaceEdges[fi][0], kDevFaceEdges[fi][1]);
                dev_uf_unite(parent, kDevFaceEdges[fi][2], kDevFaceEdges[fi][3]);
            } else {
                dev_uf_unite(parent, kDevFaceEdges[fi][0], kDevFaceEdges[fi][3]);
                dev_uf_unite(parent, kDevFaceEdges[fi][1], kDevFaceEdges[fi][2]);
            }
        }
    }
    uint32_t ncomp = 0;
    for (int e = 0; e < 12; ++e) {
        if (crosses[e] && dev_uf_find(parent, e) == e) ++ncomp;
    }
    atomicAdd(active_count, 1u);
    atomicAdd(vert_count, ncomp);
}

__global__ void k_sn_extract_cells(uint64_t nz, uint64_t ny, uint64_t nx,
                                   const double* field, const double* mask,
                                   double ox, double oy, double oz,
                                   double sx, double sy, double sz,
                                   double level, uint32_t newton_steps, uint32_t require_mask,
                                   uint32_t* cell_to_active, DevActiveCell* active_cells,
                                   double* verts, double* support,
                                   uint32_t* active_cursor, uint32_t* vert_cursor) {
    const uint64_t cx_n = nx - 1, cy_n = ny - 1, cz_n = nz - 1;
    const uint64_t total = cx_n * cy_n * cz_n;
    const uint64_t cid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (cid >= total) return;
    const uint64_t ix = cid % cx_n;
    const uint64_t iy = (cid / cx_n) % cy_n;
    const uint64_t iz = cid / (cx_n * cy_n);
    const uint64_t plane = ny * nx;
    const uint64_t r00 = (iz * ny + iy) * nx + ix;
    const uint64_t r01 = r00 + nx;
    const uint64_t r10 = r00 + plane;
    const uint64_t r11 = r01 + plane;
    const double w[8] = {
        field[r00], field[r00 + 1], field[r01], field[r01 + 1],
        field[r10], field[r10 + 1], field[r11], field[r11 + 1]
    };
    const int pm = (w[0] >= level) | ((w[1] >= level) << 1) | ((w[2] >= level) << 2) |
                   ((w[3] >= level) << 3) | ((w[4] >= level) << 4) | ((w[5] >= level) << 5) |
                   ((w[6] >= level) << 6) | ((w[7] >= level) << 7);
    if (pm == 0 || pm == 255) return;
    for (int k = 0; k < 8; ++k) if (!isfinite(w[k])) return;
    double mv[8] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    if (mask) {
        const double mr[8] = {
            mask[r00], mask[r00 + 1], mask[r01], mask[r01 + 1],
            mask[r10], mask[r10 + 1], mask[r11], mask[r11 + 1]
        };
        if (require_mask) {
            for (int k = 0; k < 8; ++k) if (!(mr[k] > 0.0)) return;
        }
        for (int k = 0; k < 8; ++k) mv[k] = (mr[k] > 0.0) ? 1.0 : 0.0;
    }

    uint8_t crosses[12];
    for (int e = 0; e < 12; ++e) {
        crosses[e] = (((pm >> kDevCubeEdges[e][0]) & 1) != ((pm >> kDevCubeEdges[e][1]) & 1)) ? 1 : 0;
    }
    int parent[12];
    for (int e = 0; e < 12; ++e) parent[e] = e;
    double fv[8];
    for (int k = 0; k < 8; ++k) fv[k] = w[k] - level;

    for (int fi = 0; fi < 6; ++fi) {
        int ce[4], nc = 0;
        for (int k = 0; k < 4; ++k) {
            const int ed = kDevFaceEdges[fi][k];
            if (crosses[ed]) ce[nc++] = ed;
        }
        if (nc == 2) {
            dev_uf_unite(parent, ce[0], ce[1]);
        } else if (nc == 4) {
            const double f00 = fv[kDevFaceCorners[fi][0]];
            const double f10 = fv[kDevFaceCorners[fi][1]];
            const double f11 = fv[kDevFaceCorners[fi][2]];
            const double f01 = fv[kDevFaceCorners[fi][3]];
            const double denom = f00 + f11 - f10 - f01;
            const double mag = fabs(f00) + fabs(f10) + fabs(f11) + fabs(f01) + 1.0;
            const double fs = (fabs(denom) > 1e-24 * mag)
                                  ? (f00 * f11 - f10 * f01) / denom
                                  : 0.25 * (f00 + f10 + f11 + f01);
            if ((fs >= 0.0) == (f00 >= 0.0)) {
                dev_uf_unite(parent, kDevFaceEdges[fi][0], kDevFaceEdges[fi][1]);
                dev_uf_unite(parent, kDevFaceEdges[fi][2], kDevFaceEdges[fi][3]);
            } else {
                dev_uf_unite(parent, kDevFaceEdges[fi][0], kDevFaceEdges[fi][3]);
                dev_uf_unite(parent, kDevFaceEdges[fi][1], kDevFaceEdges[fi][2]);
            }
        }
    }

    uint32_t root_to_vid[12];
    int root_cnt[12];
    int root_edges[12][12];
    for (int e = 0; e < 12; ++e) { root_to_vid[e] = kAbsentU32; root_cnt[e] = 0; }
    for (int e = 0; e < 12; ++e) {
        if (!crosses[e]) continue;
        const int r = dev_uf_find(parent, e);
        root_edges[r][root_cnt[r]++] = e;
    }

    for (int r = 0; r < 12; ++r) {
        if (root_cnt[r] == 0) continue;
        double ux = 0.0, uy = 0.0, uz = 0.0;
        for (int k = 0; k < root_cnt[r]; ++k) {
            const int e = root_edges[r][k];
            const int a = kDevCubeEdges[e][0], b = kDevCubeEdges[e][1];
            const double fa = fv[a], fb = fv[b], den = fb - fa;
            const double t = (fabs(den) > 1e-30) ? fmin(1.0, fmax(0.0, -fa / den)) : 0.5;
            const double ax = static_cast<double>(a & 1);
            const double ay = static_cast<double>((a >> 1) & 1);
            const double az = static_cast<double>((a >> 2) & 1);
            const double bx = static_cast<double>(b & 1);
            const double by = static_cast<double>((b >> 1) & 1);
            const double bz = static_cast<double>((b >> 2) & 1);
            ux += ax + t * (bx - ax);
            uy += ay + t * (by - ay);
            uz += az + t * (bz - az);
        }
        const double inv = 1.0 / static_cast<double>(root_cnt[r]);
        ux *= inv; uy *= inv; uz *= inv;

        for (uint32_t step = 0; step < newton_steps; ++step) {
            double du = 0.0, dv = 0.0, dw = 0.0;
            const double val = dev_trilinear(fv, ux, uy, uz, &du, &dv, &dw);
            if (fabs(val) <= 1e-14) break;
            const double g2 = du * du + dv * dv + dw * dw + 1e-24;
            double d0 = -val * du / g2, d1 = -val * dv / g2, d2 = -val * dw / g2;
            const double dn = sqrt(d0 * d0 + d1 * d1 + d2 * d2);
            if (!(dn > 0.0 && isfinite(dn))) break;
            if (dn > 0.35) { const double sc = 0.35 / dn; d0 *= sc; d1 *= sc; d2 *= sc; }
            bool acc = false;
            double alpha = 1.0;
            for (int bt = 0; bt < 4; ++bt) {
                const double nu = fmin(1.0, fmax(0.0, ux + alpha * d0));
                const double nv_c = fmin(1.0, fmax(0.0, uy + alpha * d1));
                const double nw = fmin(1.0, fmax(0.0, uz + alpha * d2));
                if (fabs(dev_trilinear(fv, nu, nv_c, nw)) < fabs(val)) {
                    ux = nu; uy = nv_c; uz = nw;
                    acc = true;
                    break;
                }
                alpha *= 0.5;
            }
            if (!acc) break;
        }

        const uint32_t vid = atomicAdd(vert_cursor, 1u);
        root_to_vid[r] = vid;
        verts[3 * vid + 0] = ox + (static_cast<double>(ix) + ux) * sx;
        verts[3 * vid + 1] = oy + (static_cast<double>(iy) + uy) * sy;
        verts[3 * vid + 2] = oz + (static_cast<double>(iz) + uz) * sz;
        const double sup = mask ? dev_trilinear(mv, ux, uy, uz) : 1.0;
        support[vid] = fmin(1.0, fmax(0.0, sup));
    }

    const uint32_t aid = atomicAdd(active_cursor, 1u);
    cell_to_active[cid] = aid;
    active_cells[aid].cid = cid;
    for (int e = 0; e < 12; ++e) {
        active_cells[aid].edge_vert[e] = crosses[e] ? root_to_vid[dev_uf_find(parent, e)] : kAbsentU32;
    }
}

__device__ inline bool dev_tri_ok(const double* verts, uint32_t a, uint32_t b, uint32_t c) {
    if (a == b || b == c || c == a) return false;
    const double e1x = verts[3 * b + 0] - verts[3 * a + 0];
    const double e1y = verts[3 * b + 1] - verts[3 * a + 1];
    const double e1z = verts[3 * b + 2] - verts[3 * a + 2];
    const double e2x = verts[3 * c + 0] - verts[3 * a + 0];
    const double e2y = verts[3 * c + 1] - verts[3 * a + 1];
    const double e2z = verts[3 * c + 2] - verts[3 * a + 2];
    const double cx = e1y * e2z - e1z * e2y;
    const double cy = e1z * e2x - e1x * e2z;
    const double cz = e1x * e2y - e1y * e2x;
    const double n2 = cx * cx + cy * cy + cz * cz;
    return n2 > 1e-30 && isfinite(n2);
}

__device__ inline void dev_emit_quad(const double* verts, const double* field, double level,
                                     uint64_t ny, uint64_t nx, uint64_t cx_n, uint64_t cy_n,
                                     const uint32_t* cell_to_active, const DevActiveCell* active,
                                     uint32_t v0,
                                     uint64_t c1x, uint64_t c1y, uint64_t c1z, int e1,
                                     uint64_t c2x, uint64_t c2y, uint64_t c2z, int e2,
                                     uint64_t c3x, uint64_t c3y, uint64_t c3z, int e3,
                                     uint64_t ix0, uint64_t iy0, uint64_t iz0,
                                     uint64_t ix1, uint64_t iy1, uint64_t iz1,
                                     uint64_t max_faces, int32_t* faces, uint32_t* face_cursor,
                                     uint32_t* ref_flags) {
    if (v0 == kAbsentU32) return;
    const uint32_t a1 = cell_to_active[(c1z * cy_n + c1y) * cx_n + c1x];
    if (a1 == kAbsentU32) return;
    const uint32_t a2 = cell_to_active[(c2z * cy_n + c2y) * cx_n + c2x];
    if (a2 == kAbsentU32) return;
    const uint32_t a3 = cell_to_active[(c3z * cy_n + c3y) * cx_n + c3x];
    if (a3 == kAbsentU32) return;
    uint32_t v1 = active[a1].edge_vert[e1];
    uint32_t v2 = active[a2].edge_vert[e2];
    uint32_t v3 = active[a3].edge_vert[e3];
    if (v1 == kAbsentU32 || v2 == kAbsentU32 || v3 == kAbsentU32) return;

    const double f0 = field[(iz0 * ny + iy0) * nx + ix0] - level;
    const double f1 = field[(iz1 * ny + iy1) * nx + ix1] - level;
    if (!(f1 >= 0.0 && f0 < 0.0)) {
        const uint32_t tmp = v1; v1 = v3; v3 = tmp;
    }

    const double dx02 = verts[3 * v2 + 0] - verts[3 * v0 + 0];
    const double dy02 = verts[3 * v2 + 1] - verts[3 * v0 + 1];
    const double dz02 = verts[3 * v2 + 2] - verts[3 * v0 + 2];
    const double d02 = dx02 * dx02 + dy02 * dy02 + dz02 * dz02;

    const double dx13 = verts[3 * v3 + 0] - verts[3 * v1 + 0];
    const double dy13 = verts[3 * v3 + 1] - verts[3 * v1 + 1];
    const double dz13 = verts[3 * v3 + 2] - verts[3 * v1 + 2];
    const double d13 = dx13 * dx13 + dy13 * dy13 + dz13 * dz13;

    bool use_02 = (d02 <= d13);
    bool ok = false;
    if (use_02 && dev_tri_ok(verts, v0, v1, v2) && dev_tri_ok(verts, v0, v2, v3)) {
        ok = true;
    } else if (!use_02 && dev_tri_ok(verts, v1, v2, v3) && dev_tri_ok(verts, v1, v3, v0)) {
        ok = true;
    } else if (!use_02 && dev_tri_ok(verts, v0, v1, v2) && dev_tri_ok(verts, v0, v2, v3)) {
        use_02 = true; ok = true;
    } else if (use_02 && dev_tri_ok(verts, v1, v2, v3) && dev_tri_ok(verts, v1, v3, v0)) {
        use_02 = false; ok = true;
    }
    if (!ok) return;

    const uint32_t slot = atomicAdd(face_cursor, 2u);
    if (static_cast<uint64_t>(slot) + 2 > max_faces) return;
    if (use_02) {
        faces[3 * slot + 0] = static_cast<int32_t>(v0);
        faces[3 * slot + 1] = static_cast<int32_t>(v1);
        faces[3 * slot + 2] = static_cast<int32_t>(v2);
        faces[3 * (slot + 1) + 0] = static_cast<int32_t>(v0);
        faces[3 * (slot + 1) + 1] = static_cast<int32_t>(v2);
        faces[3 * (slot + 1) + 2] = static_cast<int32_t>(v3);
    } else {
        faces[3 * slot + 0] = static_cast<int32_t>(v1);
        faces[3 * slot + 1] = static_cast<int32_t>(v2);
        faces[3 * slot + 2] = static_cast<int32_t>(v3);
        faces[3 * (slot + 1) + 0] = static_cast<int32_t>(v1);
        faces[3 * (slot + 1) + 1] = static_cast<int32_t>(v3);
        faces[3 * (slot + 1) + 2] = static_cast<int32_t>(v0);
    }
    ref_flags[v0] = 1u; ref_flags[v1] = 1u; ref_flags[v2] = 1u; ref_flags[v3] = 1u;
}

__global__ void k_sn_emit_quads(uint32_t n_active, uint64_t nz, uint64_t ny, uint64_t nx,
                                const double* field, double level,
                                const uint32_t* cell_to_active, const DevActiveCell* active,
                                const double* verts, uint64_t max_faces,
                                int32_t* faces, uint32_t* face_cursor, uint32_t* ref_flags) {
    const uint32_t ai = blockIdx.x * blockDim.x + threadIdx.x;
    if (ai >= n_active) return;
    const uint64_t cx_n = nx - 1, cy_n = ny - 1, cz_n = nz - 1;
    const DevActiveCell& ac = active[ai];
    const uint64_t cid = ac.cid;
    const uint64_t cix = cid % cx_n;
    const uint64_t ciy = (cid / cx_n) % cy_n;
    const uint64_t ciz = cid / (cx_n * cy_n);

    if (ac.edge_vert[3] != kAbsentU32 && ciy + 1 < cy_n && ciz + 1 < cz_n) {
        dev_emit_quad(verts, field, level, ny, nx, cx_n, cy_n, cell_to_active, active,
                      ac.edge_vert[3],
                      cix, ciy + 1, ciz, 2, cix, ciy + 1, ciz + 1, 0, cix, ciy, ciz + 1, 1,
                      cix, ciy + 1, ciz + 1, cix + 1, ciy + 1, ciz + 1,
                      max_faces, faces, face_cursor, ref_flags);
    }
    if (ac.edge_vert[7] != kAbsentU32 && cix + 1 < cx_n && ciz + 1 < cz_n) {
        dev_emit_quad(verts, field, level, ny, nx, cx_n, cy_n, cell_to_active, active,
                      ac.edge_vert[7],
                      cix, ciy, ciz + 1, 5, cix + 1, ciy, ciz + 1, 4, cix + 1, ciy, ciz, 6,
                      cix + 1, ciy, ciz + 1, cix + 1, ciy + 1, ciz + 1,
                      max_faces, faces, face_cursor, ref_flags);
    }
    if (ac.edge_vert[11] != kAbsentU32 && cix + 1 < cx_n && ciy + 1 < cy_n) {
        dev_emit_quad(verts, field, level, ny, nx, cx_n, cy_n, cell_to_active, active,
                      ac.edge_vert[11],
                      cix + 1, ciy, ciz, 10, cix + 1, ciy + 1, ciz, 8, cix, ciy + 1, ciz, 9,
                      cix + 1, ciy + 1, ciz, cix + 1, ciy + 1, ciz + 1,
                      max_faces, faces, face_cursor, ref_flags);
    }
}

__global__ void k_compact_verts(uint32_t raw_nv, const uint32_t* ref_flags, const uint32_t* remap,
                                const double* raw_v, const double* raw_s,
                                double* out_v, double* out_s) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= raw_nv || !ref_flags[i]) return;
    const uint32_t dst = remap[i];
    out_v[3 * dst + 0] = raw_v[3 * i + 0];
    out_v[3 * dst + 1] = raw_v[3 * i + 1];
    out_v[3 * dst + 2] = raw_v[3 * i + 2];
    out_s[dst] = raw_s[i];
}

__global__ void k_remap_faces(uint32_t nf, const uint32_t* remap, int32_t* faces) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * nf) return;
    faces[i] = static_cast<int32_t>(remap[faces[i]]);
}

// ============================================================================
// 2. GPU Sheet-Locking (CT/Prob Ray-March + Screened-Poisson Huber-IRLS PCG)
// ============================================================================
constexpr int kMaxProfileSamples = 256;

struct DevSheetLockParams {
    DevVol field, ct, prob;
    double sheet_step;
    double max_shift_sheets;
    double max_shift_um;
    double min_pitch_um;
    double max_pitch_um;
    double ds;
    double inv_2sig2;
    double ct_weight;
    double prob_weight;
    double side_offset_um;
    double anchor_weight;
    uint32_t has_target_level;
    double target_level;
    int lut_len;
    int r_cut;
};

__device__ inline bool dev_shift_in_bounds(const DevVol& field, double sheet_step,
                                           double w0, double px, double py, double pz,
                                           double max_shift_sheets,
                                           uint32_t has_target_level, double target_level,
                                           double target_bound) {
    double w1 = 0.0;
    if (!dev_sample_only(field, px, py, pz, w1)) return false;
    const double d = (w1 - w0) / sheet_step;
    if (!isfinite(d) || fabs(d) > max_shift_sheets) return false;
    if (has_target_level) {
        const double dt = (w1 - target_level) / sheet_step;
        if (!isfinite(dt) || fabs(dt) > target_bound) return false;
    }
    return true;
}

__device__ inline bool dev_gaussian_ncc(int m, const double* raw, const uint8_t* ok, int valid_cnt,
                                        bool uniform_grid, double min_range, double inv_2sig2,
                                        const double* s_vals, const double* g_lut,
                                        const double* p1_lut, const double* p2_lut, int r_cut,
                                        double* ncc) {
    for (int i = 0; i < m; ++i) ncc[i] = WF_DEV_NAN;
    if (valid_cnt < 3) return false;
    double sum_r = 0.0, r_min = WF_DEV_INF, r_max = -WF_DEV_INF;
    for (int j = 0; j < m; ++j) {
        if (!ok[j]) continue;
        const double v = raw[j];
        sum_r += v;
        if (v < r_min) r_min = v;
        if (v > r_max) r_max = v;
    }
    if (!(r_max - r_min > min_range)) return false;
    const double inv_cnt = 1.0 / static_cast<double>(valid_cnt);
    const double mean_r = sum_r * inv_cnt;
    double rc[kMaxProfileSamples];
    double rr = 0.0;
    for (int j = 0; j < m; ++j) {
        if (!ok[j]) { rc[j] = 0.0; continue; }
        const double c = raw[j] - mean_r;
        rc[j] = c;
        rr += c * c;
    }
    if (!(rr > 1e-24)) return false;
    const double inv_norm_r = rsqrt(rr);
    bool any_valid = false;

    if (uniform_grid && valid_cnt == m) {
        for (int i = 0; i < m; ++i) {
            const int left = i;
            const int right = m - 1 - i;
            const double sum_t = p1_lut[left + 1] + p1_lut[right + 1] - g_lut[0];
            const double sum_t2 = p2_lut[left + 1] + p2_lut[right + 1] - g_lut[0] * g_lut[0];
            const double tt = sum_t2 - (sum_t * sum_t) * inv_cnt;
            if (tt > 1e-24) {
                double rt = rc[i] * g_lut[0];
                const int dl = min(left, r_cut);
                const int dr = min(right, r_cut);
                for (int d = 1; d <= dl; ++d) rt += rc[i - d] * g_lut[d];
                for (int d = 1; d <= dr; ++d) rt += rc[i + d] * g_lut[d];
                ncc[i] = (rt * inv_norm_r) * rsqrt(tt);
                any_valid = true;
            }
        }
        return any_valid;
    }

    for (int i = 0; i < m; ++i) {
        if (!ok[i]) continue;
        double sum_t = 0.0;
        double tmpl[kMaxProfileSamples];
        for (int j = 0; j < m; ++j) {
            if (!ok[j]) continue;
            double t;
            if (uniform_grid) {
                const int d = (j >= i) ? (j - i) : (i - j);
                t = g_lut[d];
            } else {
                const double d = s_vals[j] - s_vals[i];
                t = exp(-d * d * inv_2sig2);
            }
            tmpl[j] = t;
            sum_t += t;
        }
        const double mean_t = sum_t * inv_cnt;
        double rt = 0.0, tt = 0.0;
        for (int j = 0; j < m; ++j) {
            if (!ok[j]) continue;
            const double tc = tmpl[j] - mean_t;
            rt += rc[j] * tc;
            tt += tc * tc;
        }
        if (tt > 1e-24) {
            ncc[i] = (rt * inv_norm_r) * rsqrt(tt);
            any_valid = true;
        }
    }
    return any_valid;
}

__global__ void k_sl_raymarch(uint64_t nv, const double* verts, const double* normals,
                              DevSheetLockParams p,
                              const double* g_lut, const double* p1_lut, const double* p2_lut,
                              double* out_s_lo, double* out_s_hi, double* out_target,
                              double* out_obs_w, double* out_ct_gain,
                              uint8_t* out_ct_hit, uint8_t* out_clamped) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nv) return;

    const double px = verts[3 * i + 0], py = verts[3 * i + 1], pz = verts[3 * i + 2];
    double nx = normals[3 * i + 0], ny = normals[3 * i + 1], nz = normals[3 * i + 2];
    const double nlen = sqrt(nx * nx + ny * ny + nz * nz);
    if (nlen > 1e-30 && isfinite(nlen)) { nx /= nlen; ny /= nlen; nz /= nlen; }
    else { nx = 0.0; ny = 0.0; nz = 1.0; }

    out_s_lo[i] = 0.0; out_s_hi[i] = 0.0;
    out_target[i] = 0.0; out_obs_w[i] = 0.0;
    out_ct_gain[i] = 0.0; out_ct_hit[i] = 0; out_clamped[i] = 0;

    // 1. Local sheet pitch from |grad(field)|.
    double w0 = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
    double pitch = 0.5 * (p.min_pitch_um + p.max_pitch_um);
    if (dev_sample_grad(p.field, px, py, pz, w0, gx, gy, gz)) {
        const double gn = sqrt(gx * gx + gy * gy + gz * gz);
        pitch = (gn > 1e-12 && isfinite(gn))
                    ? fmin(p.max_pitch_um, fmax(p.min_pitch_um, p.sheet_step / gn))
                    : p.max_pitch_um;
    } else if (!dev_sample_only(p.field, px, py, pz, w0)) {
        return;
    }

    // 2. Contiguous |delta_sheets| <= max_shift_sheets interval along normal.
    const double d0_target = p.has_target_level ? ((w0 - p.target_level) / p.sheet_step) : 0.0;
    const double target_bound = isfinite(d0_target)
                                    ? fmax(p.max_shift_sheets, fabs(d0_target))
                                    : p.max_shift_sheets;
    const double s_max = fmin(p.max_shift_um, p.max_shift_sheets * pitch);
    const int n_steps = max(1, static_cast<int>(floor(s_max / p.ds)));
    double lo = 0.0, hi = 0.0;
    for (int k = 1; k <= n_steps; ++k) {
        const double s = fmin(s_max, static_cast<double>(k) * p.ds);
        if (!dev_shift_in_bounds(p.field, p.sheet_step, w0,
                                 px + nx * s, py + ny * s, pz + nz * s, p.max_shift_sheets,
                                 p.has_target_level, p.target_level, target_bound)) break;
        hi = s;
    }
    for (int k = 1; k <= n_steps; ++k) {
        const double s = -fmin(s_max, static_cast<double>(k) * p.ds);
        if (!dev_shift_in_bounds(p.field, p.sheet_step, w0,
                                 px + nx * s, py + ny * s, pz + nz * s, p.max_shift_sheets,
                                 p.has_target_level, p.target_level, target_bound)) break;
        lo = s;
    }
    out_s_lo[i] = lo;
    out_s_hi[i] = hi;
    if (hi - lo < 1e-9) return;

    // 3. Normal-profile sampling & Gaussian-LUT NCC peak localization.
    const bool do_ct = (p.ct.data != nullptr) && (p.ct_weight > 0.0);
    const bool do_pr = (p.prob.data != nullptr) && (p.prob_weight > 0.0);
    if ((do_ct || do_pr) && (hi - lo >= p.ds * 0.5)) {
        const int k_lo = static_cast<int>(ceil(lo / p.ds - 1e-9));
        const int k_hi = static_cast<int>(floor(hi / p.ds + 1e-9));
        int m = k_hi - k_lo + 1;
        double step_eff = p.ds;
        bool uniform_grid = (m <= p.lut_len);
        if (m > kMaxProfileSamples) {
            m = kMaxProfileSamples;
            step_eff = (hi - lo) / static_cast<double>(m - 1);
            uniform_grid = false;
        }
        if (m >= 3) {
            double s_vals[kMaxProfileSamples];
            double ct_raw[kMaxProfileSamples], pr_raw[kMaxProfileSamples];
            uint8_t ct_ok[kMaxProfileSamples], pr_ok[kMaxProfileSamples];
            int n_ct = 0, n_pr = 0;
            double ct_abs_max = 0.0;
            for (int j = 0; j < m; ++j) {
                double s_raw = (step_eff == p.ds)
                                   ? static_cast<double>(k_lo + j) * p.ds
                                   : (lo + static_cast<double>(j) * step_eff);
                const double s = fmin(hi, fmax(lo, s_raw));
                if (fabs(s - s_raw) > 1e-7 * p.ds) uniform_grid = false;
                s_vals[j] = s;
                const double qx = px + nx * s, qy = py + ny * s, qz = pz + nz * s;
                ct_ok[j] = 0; pr_ok[j] = 0;
                if (do_ct) {
                    double v = 0.0;
                    if (dev_sample_only(p.ct, qx, qy, qz, v)) {
                        ct_raw[j] = v; ct_ok[j] = 1; ++n_ct;
                        ct_abs_max = fmax(ct_abs_max, fabs(v));
                    }
                }
                if (do_pr) {
                    double v = 0.0;
                    if (dev_sample_only(p.prob, qx, qy, qz, v)) {
                        pr_raw[j] = v; pr_ok[j] = 1; ++n_pr;
                    }
                }
            }
            double ct_sm[kMaxProfileSamples], pr_sm[kMaxProfileSamples];
            const bool ct_ok_ncc = (n_ct >= 3) && dev_gaussian_ncc(
                m, ct_raw, ct_ok, n_ct, uniform_grid, 1e-6 * (ct_abs_max + 1.0), p.inv_2sig2,
                s_vals, g_lut, p1_lut, p2_lut, p.r_cut, ct_sm);
            const bool pr_ok_ncc = (n_pr >= 3) && dev_gaussian_ncc(
                m, pr_raw, pr_ok, n_pr, uniform_grid, 1e-6, p.inv_2sig2,
                s_vals, g_lut, p1_lut, p2_lut, p.r_cut, pr_sm);

            if (ct_ok_ncc || pr_ok_ncc) {
                double score[kMaxProfileSamples];
                int best = -1;
                double best_val = -WF_DEV_INF;
                for (int j = 0; j < m; ++j) {
                    score[j] = -WF_DEV_INF;
                    double sa = 0.0, ws = 0.0;
                    if (ct_ok_ncc && isfinite(ct_sm[j])) { sa += p.ct_weight * ct_sm[j]; ws += p.ct_weight; }
                    if (pr_ok_ncc && isfinite(pr_sm[j])) { sa += p.prob_weight * pr_sm[j]; ws += p.prob_weight; }
                    if (ws > 0.0) {
                        score[j] = sa / ws;
                        if (score[j] > best_val + 1e-12 ||
                            (fabs(score[j] - best_val) <= 1e-12 &&
                             fabs(s_vals[j]) < fabs(s_vals[max(best, 0)]))) {
                            best_val = score[j];
                            best = j;
                        }
                    }
                }
                if (best >= 0 && best_val > 0.0) {
                    double s_peak = s_vals[best];
                    if (best > 0 && best + 1 < m) {
                        const double ym = score[best - 1], y0 = score[best], yp = score[best + 1];
                        if (isfinite(ym) && isfinite(y0) && isfinite(yp)) {
                            const double denom = ym - 2.0 * y0 + yp;
                            if (denom < -1e-12) {
                                const double delta = fmin(0.5, fmax(-0.5, 0.5 * (ym - yp) / denom));
                                s_peak = fmin(hi, fmax(lo, s_peak + delta * step_eff));
                            }
                        }
                    }
                    out_ct_hit[i] = 1;
                    out_clamped[i] = (best == 0 || best == m - 1) ? 1 : 0;
                    if (p.ct.data) {
                        double c0 = 0.0, c1 = 0.0;
                        if (dev_sample_only(p.ct, px, py, pz, c0) &&
                            dev_sample_only(p.ct, px + nx * s_peak, py + ny * s_peak, pz + nz * s_peak, c1)) {
                            out_ct_gain[i] = c1 - c0;
                        }
                    }
                    const double w_cp = (p.ct.data ? p.ct_weight : 0.0) +
                                        (p.prob.data ? p.prob_weight : 0.0);
                    if (w_cp > 0.0) {
                        out_target[i] = fmin(hi, fmax(lo, s_peak + p.side_offset_um));
                        out_obs_w[i] = w_cp;
                        return;
                    }
                }
            }
        }
    }
    if (p.side_offset_um != 0.0) {
        out_target[i] = fmin(hi, fmax(lo, p.side_offset_um));
        out_obs_w[i] = p.anchor_weight;
    }
}

__global__ void k_sl_emit_undir_edges(uint64_t nf, const int32_t* faces, uint64_t* keys) {
    const uint64_t fi = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (fi >= nf) return;
    const uint32_t v[3] = {
        static_cast<uint32_t>(faces[3 * fi + 0]),
        static_cast<uint32_t>(faces[3 * fi + 1]),
        static_cast<uint32_t>(faces[3 * fi + 2])
    };
    for (int k = 0; k < 3; ++k) {
        const uint32_t a = v[k], b = v[(k + 1) % 3];
        const uint32_t lo = (a < b) ? a : b, hi = (a < b) ? b : a;
        keys[3 * fi + k] = (static_cast<uint64_t>(lo) << 32) | hi;
    }
}

__global__ void k_sl_edge_lens(uint64_t ne, const uint64_t* ukeys, const double* verts,
                               uint32_t* eu, uint32_t* ev, double* elen) {
    const uint64_t e = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= ne) return;
    const uint32_t a = static_cast<uint32_t>(ukeys[e] >> 32);
    const uint32_t b = static_cast<uint32_t>(ukeys[e] & 0xFFFFFFFFu);
    eu[e] = a; ev[e] = b;
    const double dx = verts[3 * b + 0] - verts[3 * a + 0];
    const double dy = verts[3 * b + 1] - verts[3 * a + 1];
    const double dz = verts[3 * b + 2] - verts[3 * a + 2];
    elen[e] = fmax(1e-6, sqrt(dx * dx + dy * dy + dz * dz));
}

__global__ void k_sl_edge_weights(uint64_t ne, const double* elen, double mean_len, double* edge_w) {
    const uint64_t e = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= ne) return;
    edge_w[e] = fmin(10.0, fmax(0.1, mean_len / elen[e]));
}

__global__ void k_sl_expand_dir(uint64_t ne, const uint32_t* eu, const uint32_t* ev,
                                uint64_t* dkeys, uint32_t* deids) {
    const uint64_t e = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= ne) return;
    const uint32_t a = eu[e], b = ev[e];
    dkeys[2 * e + 0] = (static_cast<uint64_t>(a) << 32) | b;
    deids[2 * e + 0] = static_cast<uint32_t>(e);
    dkeys[2 * e + 1] = (static_cast<uint64_t>(b) << 32) | a;
    deids[2 * e + 1] = static_cast<uint32_t>(e);
}

__global__ void k_sl_huber_update(uint64_t ne, const uint32_t* eu, const uint32_t* ev,
                                  const double* s_sol, const double* edge_w,
                                  double smoothness, double huber_um, int iter,
                                  double* prev_huber, double* eff_w, uint32_t* changed) {
    const uint64_t e = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= ne) return;
    double h = 1.0;
    if (iter > 0 && huber_um > 0.0) {
        const double d = fabs(s_sol[eu[e]] - s_sol[ev[e]]);
        if (d > huber_um) h = huber_um / d;
    }
    eff_w[e] = smoothness * edge_w[e] * h;
    if (h != prev_huber[e]) {
        prev_huber[e] = h;
        atomicOr(changed, 1u);
    }
}

__global__ void k_sl_build_diag(uint64_t nv, const uint32_t* row_ptr, const uint32_t* adj_eid,
                                const double* obs_w, double anchor_w, const double* eff_w,
                                double* diag, double* inv_diag) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nv) return;
    double d = obs_w[i] + anchor_w;
    for (uint32_t p = row_ptr[i]; p < row_ptr[i + 1]; ++p) d += eff_w[adj_eid[p]];
    diag[i] = d;
    inv_diag[i] = (d > 1e-30) ? (1.0 / d) : 0.0;
}

__global__ void k_sl_rhs(uint64_t nv, const double* obs_w, const double* target, double* rhs) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < nv) rhs[i] = obs_w[i] * target[i];
}

__global__ void k_sl_spmv(uint64_t nv, const uint32_t* row_ptr, const uint32_t* adj_col,
                          const uint32_t* adj_eid, const double* diag, const double* eff_w,
                          const double* x, double* y) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nv) return;
    double acc = diag[i] * x[i];
    for (uint32_t p = row_ptr[i]; p < row_ptr[i + 1]; ++p) {
        acc -= eff_w[adj_eid[p]] * x[adj_col[p]];
    }
    y[i] = acc;
}

__global__ void k_vec_dot(uint64_t n, const double* a, const double* b, double* out) {
    __shared__ double sh[256];
    const unsigned tid = threadIdx.x;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
    sh[tid] = (i < n) ? (a[i] * b[i]) : 0.0;
    __syncthreads();
    for (unsigned s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out, sh[0]);
}

__global__ void k_pcg_init(uint64_t n, const double* rhs, const double* ax,
                           const double* inv_d, double* r, double* z, double* p,
                           double* out_rz, double* out_rr) {
    __shared__ double s_rz[256], s_rr[256];
    const unsigned tid = threadIdx.x;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
    double lrz = 0.0, lrr = 0.0;
    if (i < n) {
        const double ri = rhs[i] - (ax ? ax[i] : 0.0);
        const double zi = inv_d[i] * ri;
        r[i] = ri; z[i] = zi; p[i] = zi;
        lrz = ri * zi; lrr = ri * ri;
    }
    s_rz[tid] = lrz; s_rr[tid] = lrr;
    __syncthreads();
    for (unsigned s = 128; s > 0; s >>= 1) {
        if (tid < s) { s_rz[tid] += s_rz[tid + s]; s_rr[tid] += s_rr[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) { atomicAdd(out_rz, s_rz[0]); atomicAdd(out_rr, s_rr[0]); }
}

__global__ void k_pcg_step1(uint64_t n, double alpha, const double* p, const double* ap,
                            const double* inv_d, double* x, double* r, double* z,
                            double* out_rz, double* out_rr) {
    __shared__ double s_rz[256], s_rr[256];
    const unsigned tid = threadIdx.x;
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
    double lrz = 0.0, lrr = 0.0;
    if (i < n) {
        x[i] += alpha * p[i];
        const double ri = r[i] - alpha * ap[i];
        const double zi = inv_d[i] * ri;
        r[i] = ri; z[i] = zi;
        lrz = ri * zi; lrr = ri * ri;
    }
    s_rz[tid] = lrz; s_rr[tid] = lrr;
    __syncthreads();
    for (unsigned s = 128; s > 0; s >>= 1) {
        if (tid < s) { s_rz[tid] += s_rz[tid + s]; s_rr[tid] += s_rr[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) { atomicAdd(out_rz, s_rz[0]); atomicAdd(out_rr, s_rr[0]); }
}

__global__ void k_pcg_step2(uint64_t n, double beta, const double* z, double* p) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) p[i] = z[i] + beta * p[i];
}

__global__ void k_sl_apply_clamp(uint64_t nv, const double* verts_in, const double* normals_in,
                                 const double* s_sol, const double* s_lo, const double* s_hi,
                                 DevVol field, double sheet_step, double max_shift_sheets,
                                 uint32_t has_target_level, double target_level,
                                 double* verts_out, double* shifts_out, uint8_t* clamped_io,
                                 double* abs_delta_sheets) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nv) return;
    const double px = verts_in[3 * i + 0], py = verts_in[3 * i + 1], pz = verts_in[3 * i + 2];
    double nx = normals_in[3 * i + 0], ny = normals_in[3 * i + 1], nz = normals_in[3 * i + 2];
    const double nlen = sqrt(nx * nx + ny * ny + nz * nz);
    if (nlen > 1e-30 && isfinite(nlen)) { nx /= nlen; ny /= nlen; nz /= nlen; }
    else { nx = 0.0; ny = 0.0; nz = 1.0; }

    double s = isfinite(s_sol[i]) ? s_sol[i] : 0.0;
    double cs = fmin(s_hi[i], fmax(s_lo[i], s));
    bool was_clamped = (cs != s) || (clamped_io[i] != 0);

    double w0 = 0.0;
    double d_sh = 0.0;
    if (dev_sample_only(field, px, py, pz, w0)) {
        const double d0_target = has_target_level ? ((w0 - target_level) / sheet_step) : 0.0;
        const double target_bound = isfinite(d0_target)
                                        ? fmax(max_shift_sheets, fabs(d0_target))
                                        : max_shift_sheets;
        if (cs != 0.0 && !dev_shift_in_bounds(field, sheet_step, w0,
                                              px + nx * cs, py + ny * cs, pz + nz * cs,
                                              max_shift_sheets, has_target_level, target_level,
                                              target_bound)) {
            was_clamped = true;
            double lo_t = 0.0, hi_t = 1.0;
            for (int it = 0; it < 10; ++it) {
                const double mid_t = 0.5 * (lo_t + hi_t);
                const double sc = mid_t * cs;
                if (dev_shift_in_bounds(field, sheet_step, w0,
                                        px + nx * sc, py + ny * sc, pz + nz * sc,
                                        max_shift_sheets, has_target_level, target_level,
                                        target_bound)) {
                    lo_t = mid_t;
                } else {
                    hi_t = mid_t;
                }
            }
            cs = lo_t * cs;
        }
        double w1 = 0.0;
        if (dev_sample_only(field, px + nx * cs, py + ny * cs, pz + nz * cs, w1)) {
            d_sh = fabs((w1 - w0) / sheet_step);
            if (has_target_level) {
                const double d_tgt = fabs((w1 - target_level) / sheet_step);
                if (isfinite(d_tgt)) d_sh = fmax(d_sh, d_tgt);
            }
        }
    }
    clamped_io[i] = was_clamped ? 1 : 0;
    shifts_out[i] = cs;
    verts_out[3 * i + 0] = px + nx * cs;
    verts_out[3 * i + 1] = py + ny * cs;
    verts_out[3 * i + 2] = pz + nz * cs;
    abs_delta_sheets[i] = isfinite(d_sh) ? d_sh : 0.0;
}

// ============================================================================
// 3. GPU Smooth Rasterization Kernels
// ============================================================================
__global__ void k_rast_init(uint64_t pixels, uint32_t* owner, double* xyz, double* nrm, double* mask) {
    const uint64_t pid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pid >= pixels) return;
    owner[pid] = kAbsentU32;
    mask[pid] = 0.0;
    xyz[3 * pid + 0] = WF_DEV_NAN; xyz[3 * pid + 1] = WF_DEV_NAN; xyz[3 * pid + 2] = WF_DEV_NAN;
    nrm[3 * pid + 0] = WF_DEV_NAN; nrm[3 * pid + 1] = WF_DEV_NAN; nrm[3 * pid + 2] = WF_DEV_NAN;
}

__global__ void k_rast_bin_faces(uint64_t nf, const double* uv, const int32_t* faces,
                                 double min_u, double min_v, double inv_pitch,
                                 uint64_t width, uint64_t height,
                                 uint64_t row_off, uint64_t strip_h, uint32_t* owner) {
    const uint64_t fi = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (fi >= nf) return;
    const int32_t i0 = faces[3 * fi + 0], i1 = faces[3 * fi + 1], i2 = faces[3 * fi + 2];
    const double ax = (uv[2 * i0 + 0] - min_u) * inv_pitch;
    const double ay = (uv[2 * i0 + 1] - min_v) * inv_pitch;
    const double bx = (uv[2 * i1 + 0] - min_u) * inv_pitch;
    const double by = (uv[2 * i1 + 1] - min_v) * inv_pitch;
    const double cx = (uv[2 * i2 + 0] - min_u) * inv_pitch;
    const double cy = (uv[2 * i2 + 1] - min_v) * inv_pitch;
    const double bax = bx - ax, bay = by - ay;
    const double cax = cx - ax, cay = cy - ay;
    const double det = bax * cay - bay * cax;
    if (!(fabs(det) > 1e-24)) return;
    const double inv_det = 1.0 / det;
    const double max_w = static_cast<double>(width - 1);
    const double max_h = static_cast<double>(height - 1);
    const uint64_t r0 = static_cast<uint64_t>(fmin(max_h, fmax(0.0, floor(fmin(ay, fmin(by, cy))))));
    const uint64_t r1 = static_cast<uint64_t>(fmin(max_h, fmax(0.0, ceil(fmax(ay, fmax(by, cy))))));
    if (r1 < row_off || r0 >= row_off + strip_h) return;
    const uint64_t rs = max(r0, row_off);
    const uint64_t re = min(r1, row_off + strip_h - 1);
    const uint64_t c0 = static_cast<uint64_t>(fmin(max_w, fmax(0.0, floor(fmin(ax, fmin(bx, cx))))));
    const uint64_t c1 = static_cast<uint64_t>(fmin(max_w, fmax(0.0, ceil(fmax(ax, fmax(bx, cx))))));
    const double dw1_dc = cay * inv_det;
    const double dw2_dc = -bay * inv_det;
    for (uint64_t r = rs; r <= re; ++r) {
        const double dy = static_cast<double>(r) - ay;
        const double dx0 = static_cast<double>(c0) - ax;
        double w1 = (dx0 * cay - dy * cax) * inv_det;
        double w2 = (bax * dy - bay * dx0) * inv_det;
        uint64_t pid = (r - row_off) * width + c0;
        for (uint64_t c = c0; c <= c1; ++c, ++pid, w1 += dw1_dc, w2 += dw2_dc) {
            const double w0 = 1.0 - w1 - w2;
            if (w0 >= -1e-9 && w1 >= -1e-9 && w2 >= -1e-9) {
                atomicMin(&owner[pid], static_cast<uint32_t>(fi));
            }
        }
    }
}

__global__ void k_rast_shade(uint64_t width, uint64_t row_off, uint64_t strip_h,
                             const uint32_t* owner, const int32_t* faces,
                             const double* verts, const double* normals, const double* uv,
                             double min_u, double min_v, double inv_pitch,
                             double* out_xyz, double* out_nrm, double* out_mask,
                             unsigned long long* covered_out) {
    const uint64_t strip_pixels = width * strip_h;
    const uint64_t spid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (spid >= strip_pixels) return;
    const uint32_t fi = owner[spid];
    if (fi == kAbsentU32) return;
    const uint64_t r = row_off + spid / width;
    const uint64_t c = spid % width;
    const int32_t i0 = faces[3 * fi + 0], i1 = faces[3 * fi + 1], i2 = faces[3 * fi + 2];
    const double ax = (uv[2 * i0 + 0] - min_u) * inv_pitch;
    const double ay = (uv[2 * i0 + 1] - min_v) * inv_pitch;
    const double bx = (uv[2 * i1 + 0] - min_u) * inv_pitch;
    const double by = (uv[2 * i1 + 1] - min_v) * inv_pitch;
    const double cx = (uv[2 * i2 + 0] - min_u) * inv_pitch;
    const double cy = (uv[2 * i2 + 1] - min_v) * inv_pitch;
    const double bax = bx - ax, bay = by - ay;
    const double cax = cx - ax, cay = cy - ay;
    const double inv_det = 1.0 / (bax * cay - bay * cax);
    const double dx = static_cast<double>(c) - ax;
    const double dy = static_cast<double>(r) - ay;
    double w1 = fmax(0.0, (dx * cay - dy * cax) * inv_det);
    double w2 = fmax(0.0, (bax * dy - bay * dx) * inv_det);
    double w0 = fmax(0.0, 1.0 - w1 - w2);
    const double ws = w0 + w1 + w2;
    if (!(ws > 0.0)) return;
    const double iws = 1.0 / ws;
    w0 *= iws; w1 *= iws; w2 *= iws;
    out_xyz[3 * spid + 0] = w0 * verts[3 * i0 + 0] + w1 * verts[3 * i1 + 0] + w2 * verts[3 * i2 + 0];
    out_xyz[3 * spid + 1] = w0 * verts[3 * i0 + 1] + w1 * verts[3 * i1 + 1] + w2 * verts[3 * i2 + 1];
    out_xyz[3 * spid + 2] = w0 * verts[3 * i0 + 2] + w1 * verts[3 * i1 + 2] + w2 * verts[3 * i2 + 2];
    const double nx_v = w0 * normals[3 * i0 + 0] + w1 * normals[3 * i1 + 0] + w2 * normals[3 * i2 + 0];
    const double ny_v = w0 * normals[3 * i0 + 1] + w1 * normals[3 * i1 + 1] + w2 * normals[3 * i2 + 1];
    const double nz_v = w0 * normals[3 * i0 + 2] + w1 * normals[3 * i1 + 2] + w2 * normals[3 * i2 + 2];
    const double n2 = nx_v * nx_v + ny_v * ny_v + nz_v * nz_v;
    if (n2 > 1e-24 && isfinite(n2)) {
        const double inv_n = rsqrt(n2);
        out_nrm[3 * spid + 0] = nx_v * inv_n;
        out_nrm[3 * spid + 1] = ny_v * inv_n;
        out_nrm[3 * spid + 2] = nz_v * inv_n;
    } else {
        out_nrm[3 * spid + 0] = 0.0;
        out_nrm[3 * spid + 1] = 0.0;
        out_nrm[3 * spid + 2] = 1.0;
    }
    out_mask[spid] = 1.0;
    atomicAdd(covered_out, 1ULL);
}

}  // namespace
}  // namespace wf::surface_cuda

extern "C" void wf_surface_cuda_free(void* ptr) {
    std::free(ptr);
}

extern "C" int wf_cuda_surface_nets_v1(const wf_cuda_surface_nets_in_v1* in,
                                       wf_cuda_surface_nets_out_v1* out,
                                       char* error, size_t error_bytes) {
    if (error && error_bytes) error[0] = '\0';
    try {
        if (!in || !out || in->struct_size != sizeof(*in) || out->struct_size != sizeof(*out))
            throw std::invalid_argument("invalid wf_cuda_surface_nets_v1 ABI");
        using namespace wf::surface_cuda;
        const auto t0 = Clock::now();
        if (in->device >= 0) cuda_chk(cudaSetDevice(in->device), "cudaSetDevice");
        if (in->nz < 2 || in->ny < 2 || in->nx < 2 || !in->field)
            throw std::invalid_argument("invalid field dimensions for GPU Surface Nets");

        const uint64_t n_vox = in->nz * in->ny * in->nx;
        const uint64_t n_cells = (in->nz - 1) * (in->ny - 1) * (in->nx - 1);
        GpuBuf<double> d_field, d_mask;
        d_field.alloc(n_vox);
        d_field.upload(in->field, n_vox);
        if (in->mask) {
            d_mask.alloc(n_vox);
            d_mask.upload(in->mask, n_vox);
        }

        // Pass 1: count active cells and vertices.
        GpuBuf<uint32_t> d_counts;
        d_counts.alloc(3);
        cuda_chk(cudaMemset(d_counts.ptr, 0, 3 * sizeof(uint32_t)), "zero sn counts");
        const unsigned cgrid = static_cast<unsigned>((n_cells + 255) / 256);
        k_sn_count_cells<<<cgrid, 256>>>(
            in->nz, in->ny, in->nx, d_field.ptr, d_mask.ptr,
            in->level, in->require_mask, d_counts.ptr, d_counts.ptr + 1, d_counts.ptr + 2);
        uint32_t h_counts[3]{0, 0, 0};
        cuda_chk(cudaMemcpy(h_counts, d_counts.ptr, 3 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "counts D2H");
        const uint32_t n_active = h_counts[0];
        const uint32_t raw_nv = h_counts[1];
        if (n_active == 0 || raw_nv == 0)
            throw std::runtime_error("GPU Surface Nets extracted an empty surface");
        if (in->max_vertices > 0 && raw_nv > in->max_vertices)
            throw std::runtime_error("GPU Surface Nets vertex count exceeds max_vertices");

        // Pass 2: place dual vertices with damped trilinear Newton projection.
        GpuBuf<uint32_t> d_c2a, d_cursors;
        GpuBuf<DevActiveCell> d_active;
        GpuBuf<double> d_raw_v, d_raw_s;
        d_c2a.alloc(n_cells);
        cuda_chk(cudaMemset(d_c2a.ptr, 0xFF, n_cells * sizeof(uint32_t)), "init cell_to_active");
        d_active.alloc(n_active);
        d_raw_v.alloc(static_cast<uint64_t>(raw_nv) * 3);
        d_raw_s.alloc(raw_nv);
        d_cursors.alloc(2);
        cuda_chk(cudaMemset(d_cursors.ptr, 0, 2 * sizeof(uint32_t)), "zero cursors");

        k_sn_extract_cells<<<cgrid, 256>>>(
            in->nz, in->ny, in->nx, d_field.ptr, d_mask.ptr,
            in->origin[0], in->origin[1], in->origin[2],
            in->spacing[0], in->spacing[1], in->spacing[2],
            in->level, in->newton_steps, in->require_mask,
            d_c2a.ptr, d_active.ptr, d_raw_v.ptr, d_raw_s.ptr,
            d_cursors.ptr, d_cursors.ptr + 1);

        // Pass 3: emit oriented triangles from dual quads.
        const uint64_t max_faces_alloc = (in->max_faces > 0)
                                             ? std::min<uint64_t>(in->max_faces, static_cast<uint64_t>(n_active) * 6)
                                             : static_cast<uint64_t>(n_active) * 6;
        GpuBuf<int32_t> d_faces;
        GpuBuf<uint32_t> d_face_cur, d_ref_flags, d_remap;
        d_faces.alloc(max_faces_alloc * 3);
        d_face_cur.alloc(1);
        cuda_chk(cudaMemset(d_face_cur.ptr, 0, sizeof(uint32_t)), "zero face_cur");
        d_ref_flags.alloc(raw_nv);
        cuda_chk(cudaMemset(d_ref_flags.ptr, 0, raw_nv * sizeof(uint32_t)), "zero ref_flags");
        d_remap.alloc(raw_nv);

        const unsigned agrid = static_cast<unsigned>((n_active + 255) / 256);
        k_sn_emit_quads<<<agrid, 256>>>(
            n_active, in->nz, in->ny, in->nx, d_field.ptr, in->level,
            d_c2a.ptr, d_active.ptr, d_raw_v.ptr, max_faces_alloc,
            d_faces.ptr, d_face_cur.ptr, d_ref_flags.ptr);

        uint32_t nf = 0;
        cuda_chk(cudaMemcpy(&nf, d_face_cur.ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost), "nf D2H");
        if (nf == 0) throw std::runtime_error("GPU Surface Nets extracted zero faces");
        if (in->max_faces > 0 && nf > in->max_faces)
            throw std::runtime_error("GPU Surface Nets face count exceeds max_faces");

        // Pass 4: compact unreferenced vertices on GPU.
        auto rf_ptr = thrust::device_pointer_cast(d_ref_flags.ptr);
        auto rm_ptr = thrust::device_pointer_cast(d_remap.ptr);
        thrust::exclusive_scan(thrust::device, rf_ptr, rf_ptr + raw_nv, rm_ptr);
        uint32_t last_rf = 0, last_rm = 0;
        cuda_chk(cudaMemcpy(&last_rf, d_ref_flags.ptr + (raw_nv - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost), "last_rf");
        cuda_chk(cudaMemcpy(&last_rm, d_remap.ptr + (raw_nv - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost), "last_rm");
        const uint32_t nv = last_rm + last_rf;

        GpuBuf<double> d_verts, d_support, d_normals;
        d_verts.alloc(static_cast<uint64_t>(nv) * 3);
        d_support.alloc(nv);
        d_normals.alloc(static_cast<uint64_t>(nv) * 3);
        k_compact_verts<<<static_cast<unsigned>((raw_nv + 255) / 256), 256>>>(
            raw_nv, d_ref_flags.ptr, d_remap.ptr, d_raw_v.ptr, d_raw_s.ptr, d_verts.ptr, d_support.ptr);
        k_remap_faces<<<static_cast<unsigned>((3 * nf + 255) / 256), 256>>>(nf, d_remap.ptr, d_faces.ptr);

        // Pass 5: smooth vertex normals oriented along +grad(field).
        DevVol fvol{d_field.ptr, in->nz, in->ny, in->nx,
                    in->origin[0], in->origin[1], in->origin[2],
                    in->spacing[0], in->spacing[1], in->spacing[2]};
        gpu_compute_smooth_normals(nv, nf, d_verts.ptr, d_faces.ptr,
                                   in->normal_smooth_passes, &fvol, nullptr, d_normals.ptr);

        double* h_verts = static_cast<double*>(std::malloc(static_cast<size_t>(nv) * 3 * sizeof(double)));
        double* h_norms = static_cast<double*>(std::malloc(static_cast<size_t>(nv) * 3 * sizeof(double)));
        double* h_sup = static_cast<double*>(std::malloc(static_cast<size_t>(nv) * sizeof(double)));
        int32_t* h_faces = static_cast<int32_t*>(std::malloc(static_cast<size_t>(nf) * 3 * sizeof(int32_t)));
        if (!h_verts || !h_norms || !h_sup || !h_faces) {
            std::free(h_verts); std::free(h_norms); std::free(h_sup); std::free(h_faces);
            throw std::bad_alloc();
        }
        d_verts.download(h_verts, static_cast<size_t>(nv) * 3);
        d_normals.download(h_norms, static_cast<size_t>(nv) * 3);
        d_support.download(h_sup, nv);
        d_faces.download(h_faces, static_cast<size_t>(nf) * 3);
        cuda_chk(cudaDeviceSynchronize(), "sn sync");

        out->num_vertices = nv;
        out->num_faces = nf;
        out->vertices = h_verts;
        out->normals = h_norms;
        out->observed_support = h_sup;
        out->faces = h_faces;
        out->kernel_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return 0;
    } catch (const std::exception& e) {
        if (error && error_bytes) std::snprintf(error, error_bytes, "%s", e.what());
    } catch (...) {
        if (error && error_bytes) std::snprintf(error, error_bytes, "unknown GPU Surface Nets error");
    }
    return 1;
}

extern "C" int wf_cuda_sheet_lock_v1(const wf_cuda_sheet_lock_in_v1* in,
                                     wf_cuda_sheet_lock_out_v1* out,
                                     char* error, size_t error_bytes) {
    if (error && error_bytes) error[0] = '\0';
    try {
        if (!in || !out || in->struct_size != sizeof(*in) || out->struct_size != sizeof(*out))
            throw std::invalid_argument("invalid wf_cuda_sheet_lock_v1 ABI");
        using namespace wf::surface_cuda;
        const auto t0 = Clock::now();
        if (in->device >= 0) cuda_chk(cudaSetDevice(in->device), "cudaSetDevice");
        const uint64_t nv = in->nv, nf = in->nf;
        if (nv == 0 || !in->vertices || !in->normals || !in->field)
            throw std::invalid_argument("invalid GPU sheet_lock input");

        GpuBuf<double> d_verts, d_norms, d_field, d_ct, d_prob;
        GpuBuf<int32_t> d_faces;
        d_verts.alloc(nv * 3); d_verts.upload(in->vertices, nv * 3);
        d_norms.alloc(nv * 3); d_norms.upload(in->normals, nv * 3);
        if (nf > 0) { d_faces.alloc(nf * 3); d_faces.upload(in->faces, nf * 3); }
        const uint64_t fn = in->f_nz * in->f_ny * in->f_nx;
        d_field.alloc(fn); d_field.upload(in->field, fn);
        if (in->ct && in->ct_nz >= 2 && in->ct_ny >= 2 && in->ct_nx >= 2) {
            const uint64_t cn = in->ct_nz * in->ct_ny * in->ct_nx;
            d_ct.alloc(cn); d_ct.upload(in->ct, cn);
        }
        if (in->prob && in->pr_nz >= 2 && in->pr_ny >= 2 && in->pr_nx >= 2) {
            const uint64_t pn = in->pr_nz * in->pr_ny * in->pr_nx;
            d_prob.alloc(pn); d_prob.upload(in->prob, pn);
        }

        const double min_fsp = std::min({in->f_spacing[0], in->f_spacing[1], in->f_spacing[2]});
        const double min_csp = d_ct.ptr
                                   ? std::min({in->ct_spacing[0], in->ct_spacing[1], in->ct_spacing[2]})
                                   : min_fsp;
        const double ds = (in->sample_step_um > 0.0) ? in->sample_step_um : (0.5 * min_csp);
        const double inv_2sig2 = 0.5 / std::max(in->ct_sigma_um * in->ct_sigma_um, 1e-6);

        // Build Gaussian LUT on host (256 entries) and upload.
        std::vector<double> h_g(kMaxProfileSamples, 0.0), h_p1(kMaxProfileSamples + 1, 0.0), h_p2(kMaxProfileSamples + 1, 0.0);
        int r_cut = 0;
        for (int k = 0; k < kMaxProfileSamples; ++k) {
            const double d = static_cast<double>(k) * ds;
            const double v = std::exp(-d * d * inv_2sig2);
            h_g[static_cast<size_t>(k)] = v;
            if (v > 1e-12) r_cut = k;
            h_p1[static_cast<size_t>(k + 1)] = h_p1[static_cast<size_t>(k)] + v;
            h_p2[static_cast<size_t>(k + 1)] = h_p2[static_cast<size_t>(k)] + v * v;
        }
        GpuBuf<double> d_g, d_p1, d_p2;
        d_g.alloc(kMaxProfileSamples); d_g.upload(h_g.data(), kMaxProfileSamples);
        d_p1.alloc(kMaxProfileSamples + 1); d_p1.upload(h_p1.data(), kMaxProfileSamples + 1);
        d_p2.alloc(kMaxProfileSamples + 1); d_p2.upload(h_p2.data(), kMaxProfileSamples + 1);

        DevSheetLockParams p{};
        p.field = {d_field.ptr, in->f_nz, in->f_ny, in->f_nx,
                   in->f_origin[0], in->f_origin[1], in->f_origin[2],
                   in->f_spacing[0], in->f_spacing[1], in->f_spacing[2]};
        p.ct = {d_ct.ptr, in->ct_nz, in->ct_ny, in->ct_nx,
                in->ct_origin[0], in->ct_origin[1], in->ct_origin[2],
                in->ct_spacing[0], in->ct_spacing[1], in->ct_spacing[2]};
        p.prob = {d_prob.ptr, in->pr_nz, in->pr_ny, in->pr_nx,
                  in->pr_origin[0], in->pr_origin[1], in->pr_origin[2],
                  in->pr_spacing[0], in->pr_spacing[1], in->pr_spacing[2]};
        p.sheet_step = in->sheet_step;
        p.max_shift_sheets = in->max_shift_sheets;
        p.max_shift_um = in->max_shift_um;
        p.min_pitch_um = in->min_pitch_um;
        p.max_pitch_um = in->max_pitch_um;
        p.ds = ds;
        p.inv_2sig2 = inv_2sig2;
        p.ct_weight = in->ct_weight;
        p.prob_weight = in->prob_weight;
        p.side_offset_um = in->side_offset_um;
        p.anchor_weight = in->anchor_weight;
        p.has_target_level = in->has_target_level;
        p.target_level = in->target_level;
        p.lut_len = kMaxProfileSamples;
        p.r_cut = r_cut;

        GpuBuf<double> d_s_lo, d_s_hi, d_target, d_obs_w, d_ct_gain;
        GpuBuf<uint8_t> d_ct_hit, d_clamped;
        d_s_lo.alloc(nv); d_s_hi.alloc(nv); d_target.alloc(nv);
        d_obs_w.alloc(nv); d_ct_gain.alloc(nv);
        d_ct_hit.alloc(nv); d_clamped.alloc(nv);

        const unsigned vgrid = static_cast<unsigned>((nv + 255) / 256);
        k_sl_raymarch<<<vgrid, 256>>>(
            nv, d_verts.ptr, d_norms.ptr, p, d_g.ptr, d_p1.ptr, d_p2.ptr,
            d_s_lo.ptr, d_s_hi.ptr, d_target.ptr, d_obs_w.ptr, d_ct_gain.ptr,
            d_ct_hit.ptr, d_clamped.ptr);

        // Build unique mesh edges & symmetric CSR on GPU.
        uint64_t ne = 0;
        GpuBuf<uint32_t> d_eu, d_ev, d_row_ptr, d_adj_col, d_adj_eid;
        GpuBuf<double> d_edge_w;
        d_row_ptr.alloc(nv + 1);
        cuda_chk(cudaMemset(d_row_ptr.ptr, 0, (nv + 1) * sizeof(uint32_t)), "zero row_ptr");

        if (nf > 0) {
            GpuBuf<uint64_t> d_ukeys;
            d_ukeys.alloc(nf * 3);
            k_sl_emit_undir_edges<<<static_cast<unsigned>((nf + 255) / 256), 256>>>(nf, d_faces.ptr, d_ukeys.ptr);
            auto uptr = thrust::device_pointer_cast(d_ukeys.ptr);
            thrust::sort(thrust::device, uptr, uptr + nf * 3);
            auto uend = thrust::unique(thrust::device, uptr, uptr + nf * 3);
            ne = static_cast<uint64_t>(uend - uptr);

            if (ne > 0) {
                d_eu.alloc(ne); d_ev.alloc(ne); d_edge_w.alloc(ne);
                GpuBuf<double> d_elen;
                d_elen.alloc(ne);
                const unsigned egrid = static_cast<unsigned>((ne + 255) / 256);
                k_sl_edge_lens<<<egrid, 256>>>(ne, d_ukeys.ptr, d_verts.ptr, d_eu.ptr, d_ev.ptr, d_elen.ptr);
                auto lptr = thrust::device_pointer_cast(d_elen.ptr);
                const double sum_len = thrust::reduce(thrust::device, lptr, lptr + ne, 0.0);
                k_sl_edge_weights<<<egrid, 256>>>(ne, d_elen.ptr, sum_len / static_cast<double>(ne), d_edge_w.ptr);

                GpuBuf<uint64_t> d_dkeys;
                d_dkeys.alloc(ne * 2);
                d_adj_eid.alloc(ne * 2);
                k_sl_expand_dir<<<egrid, 256>>>(ne, d_eu.ptr, d_ev.ptr, d_dkeys.ptr, d_adj_eid.ptr);
                auto dkptr = thrust::device_pointer_cast(d_dkeys.ptr);
                auto deptr = thrust::device_pointer_cast(d_adj_eid.ptr);
                thrust::sort_by_key(thrust::device, dkptr, dkptr + ne * 2, deptr);

                GpuBuf<uint32_t> d_deg;
                d_deg.alloc(nv + 1);
                d_adj_col.alloc(ne * 2);
                cuda_chk(cudaMemset(d_deg.ptr, 0, (nv + 1) * sizeof(uint32_t)), "zero sl deg");
                k_count_row_deg<<<static_cast<unsigned>((ne * 2 + 255) / 256), 256>>>(
                    ne * 2, d_dkeys.ptr, d_deg.ptr, d_adj_col.ptr);
                auto degp = thrust::device_pointer_cast(d_deg.ptr);
                auto rpp = thrust::device_pointer_cast(d_row_ptr.ptr);
                thrust::exclusive_scan(thrust::device, degp, degp + nv + 1, rpp);
            }
        }

        // Screened-Poisson Huber-IRLS on GPU (Jacobi-PCG + GpuRealSpdSolver fallback).
        GpuBuf<double> d_s_sol, d_rhs, d_diag, d_inv_d, d_r, d_z, d_p, d_ap, d_scalars;
        d_s_sol.alloc(nv); cuda_chk(cudaMemset(d_s_sol.ptr, 0, nv * sizeof(double)), "zero s_sol");
        d_rhs.alloc(nv); d_diag.alloc(nv); d_inv_d.alloc(nv);
        d_r.alloc(nv); d_z.alloc(nv); d_p.alloc(nv); d_ap.alloc(nv);
        d_scalars.alloc(2);
        k_sl_rhs<<<vgrid, 256>>>(nv, d_obs_w.ptr, d_target.ptr, d_rhs.ptr);
        cuda_chk(cudaMemset(d_scalars.ptr, 0, sizeof(double)), "zero rhs_n2");
        k_vec_dot<<<vgrid, 256>>>(nv, d_rhs.ptr, d_rhs.ptr, d_scalars.ptr);
        double rhs_n2 = 0.0;
        cuda_chk(cudaMemcpy(&rhs_n2, d_scalars.ptr, sizeof(double), cudaMemcpyDeviceToHost), "rhs_n2");

        GpuBuf<double> d_prev_h, d_eff_w;
        GpuBuf<uint32_t> d_changed;
        if (ne > 0) {
            d_prev_h.alloc(ne);
            d_eff_w.alloc(ne);
            std::vector<double> neg1(ne, -1.0);
            d_prev_h.upload(neg1.data(), ne);
        }
        d_changed.alloc(1);

        const uint32_t irls_passes = std::max<uint32_t>(1u, in->irls_iterations);
        bool all_pcg_ok = true;
        std::unique_ptr<GpuRealSpdSolver> direct_fallback;
        std::vector<int> h_fb_ptr, h_fb_col;

        if (rhs_n2 > 0.0) {
            const double tol2 = 1e-18 * rhs_n2;
            for (uint32_t it = 0; it < irls_passes; ++it) {
                if (ne > 0) {
                    cuda_chk(cudaMemset(d_changed.ptr, 0, sizeof(uint32_t)), "zero changed");
                    k_sl_huber_update<<<static_cast<unsigned>((ne + 255) / 256), 256>>>(
                        ne, d_eu.ptr, d_ev.ptr, d_s_sol.ptr, d_edge_w.ptr,
                        in->smoothness, in->huber_um, static_cast<int>(it),
                        d_prev_h.ptr, d_eff_w.ptr, d_changed.ptr);
                    uint32_t chg = 0;
                    cuda_chk(cudaMemcpy(&chg, d_changed.ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost), "chg");
                    if (it > 0 && chg == 0) break;
                }
                k_sl_build_diag<<<vgrid, 256>>>(nv, d_row_ptr.ptr, d_adj_eid.ptr,
                                                d_obs_w.ptr, in->anchor_weight, d_eff_w.ptr,
                                                d_diag.ptr, d_inv_d.ptr);

                if (it > 0) {
                    k_sl_spmv<<<vgrid, 256>>>(nv, d_row_ptr.ptr, d_adj_col.ptr, d_adj_eid.ptr,
                                              d_diag.ptr, d_eff_w.ptr, d_s_sol.ptr, d_ap.ptr);
                }
                cuda_chk(cudaMemset(d_scalars.ptr, 0, 2 * sizeof(double)), "zero init scalars");
                k_pcg_init<<<vgrid, 256>>>(nv, d_rhs.ptr, (it > 0) ? d_ap.ptr : nullptr,
                                           d_inv_d.ptr, d_r.ptr, d_z.ptr, d_p.ptr,
                                           d_scalars.ptr, d_scalars.ptr + 1);
                double sc[2]{0.0, 0.0};
                cuda_chk(cudaMemcpy(sc, d_scalars.ptr, 2 * sizeof(double), cudaMemcpyDeviceToHost), "sc init");
                double rz = sc[0], rr = sc[1];
                bool solved = (rr <= tol2);

                constexpr int kMaxPcg = 256;
                for (int cg = 0; !solved && cg < kMaxPcg; ++cg) {
                    if (!(rz > 0.0 && std::isfinite(rz))) break;
                    k_sl_spmv<<<vgrid, 256>>>(nv, d_row_ptr.ptr, d_adj_col.ptr, d_adj_eid.ptr,
                                              d_diag.ptr, d_eff_w.ptr, d_p.ptr, d_ap.ptr);
                    cuda_chk(cudaMemset(d_scalars.ptr, 0, sizeof(double)), "zero pAp");
                    k_vec_dot<<<vgrid, 256>>>(nv, d_p.ptr, d_ap.ptr, d_scalars.ptr);
                    double pAp = 0.0;
                    cuda_chk(cudaMemcpy(&pAp, d_scalars.ptr, sizeof(double), cudaMemcpyDeviceToHost), "pAp");
                    if (!(pAp > 0.0 && std::isfinite(pAp))) break;
                    const double alpha = rz / pAp;
                    cuda_chk(cudaMemset(d_scalars.ptr, 0, 2 * sizeof(double)), "zero step1");
                    k_pcg_step1<<<vgrid, 256>>>(nv, alpha, d_p.ptr, d_ap.ptr, d_inv_d.ptr,
                                                d_s_sol.ptr, d_r.ptr, d_z.ptr,
                                                d_scalars.ptr, d_scalars.ptr + 1);
                    cuda_chk(cudaMemcpy(sc, d_scalars.ptr, 2 * sizeof(double), cudaMemcpyDeviceToHost), "step1 sc");
                    const double rz_new = sc[0];
                    rr = sc[1];
                    if (rr <= tol2) { solved = true; break; }
                    if (!(rz_new > 0.0 && std::isfinite(rz_new))) break;
                    k_pcg_step2<<<vgrid, 256>>>(nv, rz_new / rz, d_z.ptr, d_p.ptr);
                    rz = rz_new;
                }

                if (!solved) {
                    all_pcg_ok = false;
                    // GPU direct Cholesky fallback (cuDSS / cuSOLVER) for large unobserved holes!
                    std::vector<uint32_t> h_rp(nv + 1), h_ac(ne * 2), h_ae(ne * 2);
                    std::vector<double> h_diag(nv), h_ew(ne);
                    d_row_ptr.download(h_rp.data(), nv + 1);
                    if (ne > 0) {
                        d_adj_col.download(h_ac.data(), ne * 2);
                        d_adj_eid.download(h_ae.data(), ne * 2);
                        d_eff_w.download(h_ew.data(), ne);
                    }
                    d_diag.download(h_diag.data(), nv);
                    std::vector<double> h_val;
                    if (!direct_fallback) {
                        h_fb_ptr.assign(nv + 1, 0);
                        h_fb_col.reserve(nv + ne * 2);
                        for (uint64_t i = 0; i < nv; ++i) {
                            bool inserted_diag = false;
                            for (uint32_t q = h_rp[i]; q < h_rp[i + 1]; ++q) {
                                if (!inserted_diag && h_ac[q] > i) {
                                    h_fb_col.push_back(static_cast<int>(i));
                                    inserted_diag = true;
                                }
                                h_fb_col.push_back(static_cast<int>(h_ac[q]));
                            }
                            if (!inserted_diag) h_fb_col.push_back(static_cast<int>(i));
                            h_fb_ptr[i + 1] = static_cast<int>(h_fb_col.size());
                        }
                        direct_fallback = std::make_unique<GpuRealSpdSolver>(
                            static_cast<int>(nv), h_fb_ptr, h_fb_col, WF_SURFACE_PREC_AUTO,
                            false, false, false);
                    }
                    h_val.reserve(h_fb_col.size());
                    for (uint64_t i = 0; i < nv; ++i) {
                        bool inserted_diag = false;
                        for (uint32_t q = h_rp[i]; q < h_rp[i + 1]; ++q) {
                            if (!inserted_diag && h_ac[q] > i) {
                                h_val.push_back(h_diag[i]);
                                inserted_diag = true;
                            }
                            h_val.push_back(-h_ew[h_ae[q]]);
                        }
                        if (!inserted_diag) h_val.push_back(h_diag[i]);
                    }
                    GpuBuf<double> d_fb_val;
                    d_fb_val.alloc(h_val.size());
                    d_fb_val.upload(h_val.data(), h_val.size());
                    if (!direct_fallback->factor_and_solve(d_fb_val.ptr, d_rhs.ptr, d_s_sol.ptr)) {
                        throw std::runtime_error("GPU sheet_lock direct fallback solve failed");
                    }
                }
            }
        }

        // Apply continuous sheet-bound clamp & displace vertices on GPU.
        GpuBuf<double> d_verts_out, d_shifts_out, d_abs_dsh, d_norms_out;
        d_verts_out.alloc(nv * 3);
        d_shifts_out.alloc(nv);
        d_abs_dsh.alloc(nv);
        d_norms_out.alloc(nv * 3);

        k_sl_apply_clamp<<<vgrid, 256>>>(
            nv, d_verts.ptr, d_norms.ptr, d_s_sol.ptr, d_s_lo.ptr, d_s_hi.ptr,
            p.field, in->sheet_step, in->max_shift_sheets,
            in->has_target_level, in->target_level,
            d_verts_out.ptr, d_shifts_out.ptr, d_clamped.ptr, d_abs_dsh.ptr);

        auto dsh_ptr = thrust::device_pointer_cast(d_abs_dsh.ptr);
        const double max_dsh = thrust::reduce(thrust::device, dsh_ptr, dsh_ptr + nv, 0.0,
                                              thrust::maximum<double>());

        // Recompute smooth vertex normals (2 passes, oriented consistently with input normals).
        gpu_compute_smooth_normals(nv, nf, d_verts_out.ptr, d_faces.ptr, 2u,
                                   nullptr, d_norms.ptr, d_norms_out.ptr);

        d_verts_out.download(out->out_vertices, nv * 3);
        d_norms_out.download(out->out_normals, nv * 3);
        d_shifts_out.download(out->out_shifts, nv);
        d_ct_gain.download(out->out_ct_gain, nv);
        d_ct_hit.download(out->out_ct_hit, nv);
        d_clamped.download(out->out_clamped, nv);
        cuda_chk(cudaDeviceSynchronize(), "sheet_lock sync");

        out->max_abs_delta_sheets = max_dsh;
        out->pcg_converged = all_pcg_ok ? 1u : 0u;
        out->kernel_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return 0;
    } catch (const std::exception& e) {
        if (error && error_bytes) std::snprintf(error, error_bytes, "%s", e.what());
    } catch (...) {
        if (error && error_bytes) std::snprintf(error, error_bytes, "unknown GPU sheet_lock error");
    }
    return 1;
}

extern "C" int wf_cuda_rasterize_v1(const wf_cuda_rasterize_in_v1* in,
                                    wf_cuda_rasterize_out_v1* out,
                                    char* error, size_t error_bytes) {
    if (error && error_bytes) error[0] = '\0';
    try {
        if (!in || !out || in->struct_size != sizeof(*in) || out->struct_size != sizeof(*out))
            throw std::invalid_argument("invalid wf_cuda_rasterize_v1 ABI");
        using namespace wf::surface_cuda;
        const auto t0 = Clock::now();
        if (in->device >= 0) cuda_chk(cudaSetDevice(in->device), "cudaSetDevice");
        if (in->nv == 0 || in->nf == 0 || in->width == 0 || in->height == 0 ||
            !in->vertices || !in->normals || !in->uv || !in->faces ||
            !out->out_xyz || !out->out_normals || !out->out_mask) {
            throw std::invalid_argument("invalid GPU rasterize input");
        }
        if (in->width > std::numeric_limits<uint64_t>::max() / 60ULL) {
            throw std::runtime_error("cudaMalloc: out of memory (grid width overflow)");
        }
        const uint64_t bytes_per_row = in->width * 60ULL;  // owner(4) + xyz(24) + nrm(24) + mask(8)
        const double inv_pitch = 1.0 / in->pitch_um;

        GpuBuf<double> d_verts, d_norms, d_uv, d_out_xyz, d_out_nrm, d_out_mask;
        GpuBuf<int32_t> d_faces;
        GpuBuf<uint32_t> d_owner;
        GpuBuf<unsigned long long> d_cov;

        d_verts.alloc(in->nv * 3); d_verts.upload(in->vertices, in->nv * 3);
        d_norms.alloc(in->nv * 3); d_norms.upload(in->normals, in->nv * 3);
        d_uv.alloc(in->nv * 2); d_uv.upload(in->uv, in->nv * 2);
        d_faces.alloc(in->nf * 3); d_faces.upload(in->faces, in->nf * 3);

        d_cov.alloc(1);
        cuda_chk(cudaMemset(d_cov.ptr, 0, sizeof(unsigned long long)), "zero cov");

        size_t free_mem = 0, total_mem = 0;
        cuda_chk(cudaMemGetInfo(&free_mem, &total_mem), "cudaMemGetInfo");
        uint64_t budget = std::min<uint64_t>((static_cast<uint64_t>(free_mem) * 65ULL) / 100ULL,
                                             2ULL << 30);
        if (const char* env_cap_s = std::getenv("WF_CUDA_RAST_MAX_VRAM_BYTES")) {
            if (std::isdigit(static_cast<unsigned char>(*env_cap_s))) {
                errno = 0;
                char* end_p = nullptr;
                const unsigned long long parsed = std::strtoull(env_cap_s, &end_p, 10);
                if (errno == 0 && end_p && *end_p == '\0') {
                    if (parsed == 0ULL) {
                        throw std::runtime_error("cudaMalloc: out of memory (WF_CUDA_RAST_MAX_VRAM_BYTES=0)");
                    }
                    budget = std::min<uint64_t>(budget, static_cast<uint64_t>(parsed));
                }
            }
        }
        if (budget < bytes_per_row) {
            throw std::runtime_error("cudaMalloc: out of memory (row exceeds GPU rasterize VRAM budget)");
        }
        const uint64_t strip_rows = std::min<uint64_t>(in->height, std::max<uint64_t>(1ULL, budget / bytes_per_row));
        const uint64_t alloc_px = strip_rows * in->width;

        d_owner.alloc(alloc_px);
        d_out_xyz.alloc(alloc_px * 3);
        d_out_nrm.alloc(alloc_px * 3);
        d_out_mask.alloc(alloc_px);

        const unsigned fgrid = static_cast<unsigned>((in->nf + 255) / 256);
        for (uint64_t row_off = 0; row_off < in->height; row_off += strip_rows) {
            const uint64_t cur_h = std::min<uint64_t>(strip_rows, in->height - row_off);
            const uint64_t cur_px = cur_h * in->width;
            const unsigned pgrid = static_cast<unsigned>((cur_px + 255) / 256);
            k_rast_init<<<pgrid, 256>>>(cur_px, d_owner.ptr, d_out_xyz.ptr, d_out_nrm.ptr, d_out_mask.ptr);
            cuda_chk(cudaGetLastError(), "k_rast_init");
            k_rast_bin_faces<<<fgrid, 256>>>(in->nf, d_uv.ptr, d_faces.ptr,
                                             in->min_u, in->min_v, inv_pitch,
                                             in->width, in->height, row_off, cur_h, d_owner.ptr);
            cuda_chk(cudaGetLastError(), "k_rast_bin_faces");
            k_rast_shade<<<pgrid, 256>>>(in->width, row_off, cur_h, d_owner.ptr, d_faces.ptr,
                                         d_verts.ptr, d_norms.ptr, d_uv.ptr,
                                         in->min_u, in->min_v, inv_pitch,
                                         d_out_xyz.ptr, d_out_nrm.ptr, d_out_mask.ptr, d_cov.ptr);
            cuda_chk(cudaGetLastError(), "k_rast_shade");
            const uint64_t out_off = row_off * in->width;
            d_out_xyz.download(out->out_xyz + out_off * 3, cur_px * 3);
            d_out_nrm.download(out->out_normals + out_off * 3, cur_px * 3);
            d_out_mask.download(out->out_mask + out_off, cur_px);
        }

        unsigned long long cov = 0;
        cuda_chk(cudaMemcpy(&cov, d_cov.ptr, sizeof(unsigned long long), cudaMemcpyDeviceToHost), "cov D2H");
        cuda_chk(cudaDeviceSynchronize(), "rasterize sync");

        out->covered_pixels = static_cast<uint64_t>(cov);
        out->kernel_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return 0;
    } catch (const std::exception& e) {
        if (error && error_bytes) std::snprintf(error, error_bytes, "%s", e.what());
    } catch (...) {
        if (error && error_bytes) std::snprintf(error, error_bytes, "unknown GPU rasterize error");
    }
    return 1;
}
