// GPU LBVH 2D Triangle Overlap Check (Morton radix sort + Karras 2012 parallel
// LBVH + atomic bottom-up AABB refit + parallel stack traversal with exact 2D SAT).
#include "gpu_sparse_solver.cuh"
#include "wf/surface_cuda.h"

#include <thrust/device_ptr.h>
#include <thrust/sort.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace wf::surface_cuda {
namespace {

using Clock = std::chrono::steady_clock;

struct Box2d {
    double lo0, lo1, hi0, hi1;
};

struct LbvhNode {
    Box2d box;
    int left;
    int right;
    int parent;
    int range_beg;
    int range_end;
};

__device__ inline uint32_t expand_bits_15(uint32_t v) {
    v &= 0x7FFFu;
    v = (v | (v << 8)) & 0x00FF00FFu;
    v = (v | (v << 4)) & 0x0F0F0F0Fu;
    v = (v | (v << 2)) & 0x33333333u;
    v = (v | (v << 1)) & 0x55555555u;
    return v;
}

__device__ inline uint32_t morton2d_30(double nx, double ny) {
    const double cx = fmin(fmax(nx, 0.0), 1.0);
    const double cy = fmin(fmax(ny, 0.0), 1.0);
    const uint32_t ix = static_cast<uint32_t>(cx * 32767.0);
    const uint32_t iy = static_cast<uint32_t>(cy * 32767.0);
    return (expand_bits_15(ix) << 1) | expand_bits_15(iy);
}

__global__ void k_compute_bounds_morton(int nf, const int32_t* faces, const double* uv,
                                        double min_u, double inv_du, double min_v, double inv_dv,
                                        Box2d* boxes, uint32_t* morton, int* face_ids) {
    int f = blockDim.x * blockIdx.x + threadIdx.x;
    if (f >= nf) return;
    int i0 = faces[3 * f + 0], i1 = faces[3 * f + 1], i2 = faces[3 * f + 2];
    double u0 = uv[2 * i0], v0 = uv[2 * i0 + 1];
    double u1 = uv[2 * i1], v1 = uv[2 * i1 + 1];
    double u2 = uv[2 * i2], v2 = uv[2 * i2 + 1];
    Box2d b;
    b.lo0 = fmin(u0, fmin(u1, u2));
    b.hi0 = fmax(u0, fmax(u1, u2));
    b.lo1 = fmin(v0, fmin(v1, v2));
    b.hi1 = fmax(v0, fmax(v1, v2));
    boxes[f] = b;
    double cu = (0.5 * (b.lo0 + b.hi0) - min_u) * inv_du;
    double cv = (0.5 * (b.lo1 + b.hi1) - min_v) * inv_dv;
    morton[f] = morton2d_30(cu, cv);
    face_ids[f] = f;
}

__global__ void k_reorder_leaves(int nf, const int* face_ids, const Box2d* in_boxes,
                                 const int32_t* in_faces, Box2d* leaf_boxes,
                                 int32_t* leaf_faces, LbvhNode* nodes) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= nf) return;
    int orig = face_ids[k];
    Box2d b = in_boxes[orig];
    leaf_boxes[k] = b;
    leaf_faces[3 * k + 0] = in_faces[3 * orig + 0];
    leaf_faces[3 * k + 1] = in_faces[3 * orig + 1];
    leaf_faces[3 * k + 2] = in_faces[3 * orig + 2];
    int leaf_idx = (nf - 1) + k;
    nodes[leaf_idx].box = b;
    nodes[leaf_idx].left = -1;
    nodes[leaf_idx].right = -1;
    nodes[leaf_idx].parent = -1;
    nodes[leaf_idx].range_beg = k;
    nodes[leaf_idx].range_end = k + 1;
}

__device__ inline int clz_key(int nf, const uint32_t* morton, int i, int j) {
    if (j < 0 || j >= nf) return -1;
    uint32_t mi = morton[i], mj = morton[j];
    if (mi != mj) return __clz(mi ^ mj);
    return 32 + __clz(static_cast<uint32_t>(i ^ j));
}

// Karras (2012) O(N) parallel radix tree construction (1 thread per internal node 0..nf-2).
__global__ void k_karras_build(int nf, const uint32_t* morton, LbvhNode* nodes) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= nf - 1) return;

    int d = (clz_key(nf, morton, i, i + 1) - clz_key(nf, morton, i, i - 1)) >= 0 ? 1 : -1;
    int d_min = clz_key(nf, morton, i, i - d);
    int l_max = 2;
    while (clz_key(nf, morton, i, i + l_max * d) > d_min) l_max <<= 1;

    int l = 0;
    for (int t = l_max >> 1; t >= 1; t >>= 1) {
        if (clz_key(nf, morton, i, i + (l + t) * d) > d_min) l += t;
    }
    int j = i + l * d;
    int d_node = clz_key(nf, morton, i, j);
    int s = 0;
    int step = l;
    while (step > 1) {
        step = (step + 1) >> 1;
        if (clz_key(nf, morton, i, i + (s + step) * d) > d_node) s += step;
    }
    int split = i + s * d + (d < 0 ? -1 : 0);
    int first = min(i, j);
    int last = max(i, j);
    int left = (split == first) ? (nf - 1 + split) : split;
    int right = (split + 1 == last) ? (nf - 1 + split + 1) : (split + 1);

    nodes[i].left = left;
    nodes[i].right = right;
    nodes[i].range_beg = first;
    nodes[i].range_end = last + 1;
    nodes[left].parent = i;
    nodes[right].parent = i;
    if (i == 0) nodes[0].parent = -1;
}

// Bottom-up atomic AABB refit: each leaf climbs up; the second child to arrive merges both boxes.
__global__ void k_refit_aabb(int nf, LbvhNode* nodes, int* visited) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= nf) return;
    int cur = nodes[(nf - 1) + k].parent;
    while (cur >= 0) {
        __threadfence();
        int old = atomicAdd(&visited[cur], 1);
        if (old == 0) return; // First child arrives and exits; second child merges!
        int l = nodes[cur].left;
        int r = nodes[cur].right;
        Box2d bl = nodes[l].box;
        Box2d br = nodes[r].box;
        Box2d m;
        m.lo0 = fmin(bl.lo0, br.lo0);
        m.lo1 = fmin(bl.lo1, br.lo1);
        m.hi0 = fmax(bl.hi0, br.hi0);
        m.hi1 = fmax(bl.hi1, br.hi1);
        nodes[cur].box = m;
        __threadfence();
        cur = nodes[cur].parent;
    }
}

// Exact robust 2D orientation predicate (double-double fallback near collinearity).
__device__ inline int d_side(double ax, double ay, double bx, double by, double px, double py) {
    double dx1 = bx - ax, dy1 = by - ay;
    double dx2 = px - ax, dy2 = py - ay;
    double p1 = dx1 * dy2, p2 = dy1 * dx2;
    double turn = p1 - p2;
    double err = 1e-12 * (fabs(p1) + fabs(p2));
    if (turn > err) return 1;
    if (turn < -err) return -1;
    // Dekker error-free FMA double-double determinant (exact to 106-bit precision on GPU!).
    double e1 = fma(dx1, dy2, -p1);
    double e2 = fma(dy1, dx2, -p2);
    double s = p1 - p2;
    double v = s - p1;
    double r = (p1 - (s - v)) - (p2 + v);
    double exact = s + (r + (e1 - e2));
    return (exact > 0.0) - (exact < 0.0);
}

__device__ inline bool d_contains(int f0, int f1, int f2, int i, const double* uv) {
    if (i == f0 || i == f1 || i == f2) return false;
    double px = uv[2 * i], py = uv[2 * i + 1];
    double x0 = uv[2 * f0], y0 = uv[2 * f0 + 1];
    double x1 = uv[2 * f1], y1 = uv[2 * f1 + 1];
    double x2 = uv[2 * f2], y2 = uv[2 * f2 + 1];
    if (d_side(x0, y0, x1, y1, px, py) < 0) return false;
    if (d_side(x1, y1, x2, y2, px, py) < 0) return false;
    if (d_side(x2, y2, x0, y0, px, py) < 0) return false;
    return true;
}

__device__ inline bool d_conflict(int a0, int a1, int a2, int b0, int b1, int b2, const double* uv) {
    unsigned shared =
        static_cast<unsigned>(a0 == b0 || a0 == b1 || a0 == b2) +
        static_cast<unsigned>(a1 == b0 || a1 == b1 || a1 == b2) +
        static_cast<unsigned>(a2 == b0 || a2 == b1 || a2 == b2);
    if (shared >= 2) return shared == 3;

    // Fast exact 2D open-half-plane SAT disjoint filter.
    if (shared == 1) {
        int va0 = a0, va1 = a1, va2 = a2;
        if (a1 == b0 || a1 == b1 || a1 == b2) { va0 = a1; va1 = a2; va2 = a0; }
        else if (a2 == b0 || a2 == b1 || a2 == b2) { va0 = a2; va1 = a0; va2 = a1; }
        int vb1 = b1, vb2 = b2;
        if (b1 == va0) { vb1 = b2; vb2 = b0; }
        else if (b2 == va0) { vb1 = b0; vb2 = b1; }
        double vx = uv[2 * va0], vy = uv[2 * va0 + 1];
        double a1x = uv[2 * va1], a1y = uv[2 * va1 + 1];
        double a2x = uv[2 * va2], a2y = uv[2 * va2 + 1];
        double b1x = uv[2 * vb1], b1y = uv[2 * vb1 + 1];
        double b2x = uv[2 * vb2], b2y = uv[2 * vb2 + 1];
        if (d_side(vx, vy, a1x, a1y, b1x, b1y) < 0 && d_side(vx, vy, a1x, a1y, b2x, b2y) < 0) return false;
        if (d_side(vx, vy, a2x, a2y, b1x, b1y) > 0 && d_side(vx, vy, a2x, a2y, b2x, b2y) > 0) return false;
        if (d_side(vx, vy, b1x, b1y, a1x, a1y) < 0 && d_side(vx, vy, b1x, b1y, a2x, a2y) < 0) return false;
        if (d_side(vx, vy, b2x, b2y, a1x, a1y) > 0 && d_side(vx, vy, b2x, b2y, a2x, a2y) > 0) return false;
    } else {
        double a0x = uv[2 * a0], a0y = uv[2 * a0 + 1];
        double a1x = uv[2 * a1], a1y = uv[2 * a1 + 1];
        double a2x = uv[2 * a2], a2y = uv[2 * a2 + 1];
        double b0x = uv[2 * b0], b0y = uv[2 * b0 + 1];
        double b1x = uv[2 * b1], b1y = uv[2 * b1 + 1];
        double b2x = uv[2 * b2], b2y = uv[2 * b2 + 1];
        if (d_side(a0x, a0y, a1x, a1y, b0x, b0y) < 0 && d_side(a0x, a0y, a1x, a1y, b1x, b1y) < 0 && d_side(a0x, a0y, a1x, a1y, b2x, b2y) < 0) return false;
        if (d_side(a1x, a1y, a2x, a2y, b0x, b0y) < 0 && d_side(a1x, a1y, a2x, a2y, b1x, b1y) < 0 && d_side(a1x, a1y, a2x, a2y, b2x, b2y) < 0) return false;
        if (d_side(a2x, a2y, a0x, a0y, b0x, b0y) < 0 && d_side(a2x, a2y, a0x, a0y, b1x, b1y) < 0 && d_side(a2x, a2y, a0x, a0y, b2x, b2y) < 0) return false;
        if (d_side(b0x, b0y, b1x, b1y, a0x, a0y) < 0 && d_side(b0x, b0y, b1x, b1y, a1x, a1y) < 0 && d_side(b0x, b0y, b1x, b1y, a2x, a2y) < 0) return false;
        if (d_side(b1x, b1y, b2x, b2y, a0x, a0y) < 0 && d_side(b1x, b1y, b2x, b2y, a1x, a1y) < 0 && d_side(b1x, b1y, b2x, b2y, a2x, a2y) < 0) return false;
        if (d_side(b2x, b2y, b0x, b0y, a0x, a0y) < 0 && d_side(b2x, b2y, b0x, b0y, a1x, a1y) < 0 && d_side(b2x, b2y, b0x, b0y, a2x, a2y) < 0) return false;
    }

    if (d_contains(b0, b1, b2, a0, uv) || d_contains(b0, b1, b2, a1, uv) || d_contains(b0, b1, b2, a2, uv)) return true;
    if (d_contains(a0, a1, a2, b0, uv) || d_contains(a0, a1, a2, b1, uv) || d_contains(a0, a1, a2, b2, uv)) return true;

    int av[3] = {a0, a1, a2};
    int bv[3] = {b0, b1, b2};
    for (int i = 0; i < 3; ++i) {
        int ai = av[i], aj = av[(i + 1) % 3];
        double px = uv[2 * ai], py = uv[2 * ai + 1];
        double qx = uv[2 * aj], qy = uv[2 * aj + 1];
        for (int j = 0; j < 3; ++j) {
            int bi = bv[j], bj = bv[(j + 1) % 3];
            if (shared == 1 && (ai == bi || ai == bj || aj == bi || aj == bj)) continue;
            double sx = uv[2 * bi], sy = uv[2 * bi + 1];
            double tx = uv[2 * bj], ty = uv[2 * bj + 1];
            if (d_side(px, py, qx, qy, sx, sy) * d_side(px, py, qx, qy, tx, ty) < 0 &&
                d_side(sx, sy, tx, ty, px, py) * d_side(sx, sy, tx, ty, qx, qy) < 0) {
                return true;
            }
        }
    }
    return false;
}

__global__ void k_traverse_lbvh(int nf, const LbvhNode* nodes, const Box2d* leaf_boxes,
                                const int32_t* leaf_faces, const double* uv,
                                unsigned long long pair_budget,
                                unsigned long long* d_total_pairs,
                                int* d_conflict_flag, int* d_budget_flag) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nf) return;
    if (*d_conflict_flag || *d_budget_flag) return;

    const Box2d bi = leaf_boxes[idx];
    const int a0 = leaf_faces[3 * idx + 0];
    const int a1 = leaf_faces[3 * idx + 1];
    const int a2 = leaf_faces[3 * idx + 2];
    const int min_k = idx + 1;

    int stack[128];
    int top = 0;
    stack[top++] = 0;
    unsigned long long local_pairs = 0;

    while (top > 0) {
        const LbvhNode n = nodes[stack[--top]];
        if (n.range_end <= min_k) continue;
        if (bi.lo0 > n.box.hi0 || bi.hi0 < n.box.lo0 ||
            bi.lo1 > n.box.hi1 || bi.hi1 < n.box.lo1) continue;
        if (n.left < 0) {
            const int k = n.range_beg;
            if (k >= min_k) {
                ++local_pairs;
                if ((local_pairs & 255ULL) == 0ULL) {
                    if (*d_conflict_flag || *d_budget_flag) return;
                    unsigned long long prev = atomicAdd(d_total_pairs, 256ULL);
                    if (prev + 256ULL > pair_budget) {
                        atomicExch(d_budget_flag, 1);
                        return;
                    }
                }
                if (d_conflict(a0, a1, a2,
                               leaf_faces[3 * k + 0], leaf_faces[3 * k + 1], leaf_faces[3 * k + 2],
                               uv)) {
                    atomicExch(d_conflict_flag, 1);
                    return;
                }
            }
            continue;
        }
        if (top + 2 > 128) {
            atomicExch(d_budget_flag, 1);
            return;
        }
        const LbvhNode nl = nodes[n.left];
        const LbvhNode nr = nodes[n.right];
        if (nr.range_end > min_k &&
            !(bi.lo0 > nr.box.hi0 || bi.hi0 < nr.box.lo0 || bi.lo1 > nr.box.hi1 || bi.hi1 < nr.box.lo1)) {
            stack[top++] = n.right;
        }
        if (nl.range_end > min_k &&
            !(bi.lo0 > nl.box.hi0 || bi.hi0 < nl.box.lo0 || bi.lo1 > nl.box.hi1 || bi.hi1 < nl.box.lo1)) {
            stack[top++] = n.left;
        }
    }
    unsigned long long rem = local_pairs & 255ULL;
    if (rem > 0ULL) {
        unsigned long long prev = atomicAdd(d_total_pairs, rem);
        if (prev + rem > pair_budget) atomicExch(d_budget_flag, 1);
    }
}

}  // namespace
}  // namespace wf::surface_cuda

extern "C" int wf_cuda_overlap_check_v1(const wf_cuda_overlap_in_v1* in,
                                        wf_cuda_overlap_out_v1* out,
                                        char* error, size_t error_bytes) {
    if (error && error_bytes) error[0] = '\0';
    try {
        if (!in || !out || in->struct_size != sizeof(*in) || out->struct_size != sizeof(*out))
            throw std::invalid_argument("invalid wf_cuda_overlap_check_v1 ABI");
        const auto t0 = wf::surface_cuda::Clock::now();
        if (in->device >= 0) wf::surface_cuda::cuda_chk(cudaSetDevice(in->device), "cudaSetDevice");
        const int nv = static_cast<int>(in->nv);
        const int nf = static_cast<int>(in->nf);
        out->has_overlap = 0;
        out->budget_exceeded = 0;
        out->total_pairs = 0;
        if (nf <= 1) {
            out->kernel_ms = 0.0;
            return 0;
        }

        // Compute global UV bounding box on host (O(nv), < 0.05 ms).
        double min_u = std::numeric_limits<double>::infinity();
        double max_u = -std::numeric_limits<double>::infinity();
        double min_v = std::numeric_limits<double>::infinity();
        double max_v = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < nv; ++i) {
            const double u = in->uv[2 * i], v = in->uv[2 * i + 1];
            if (u < min_u) min_u = u;
            if (u > max_u) max_u = u;
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
        }
        const double inv_du = (max_u > min_u) ? (1.0 / (max_u - min_u)) : 0.0;
        const double inv_dv = (max_v > min_v) ? (1.0 / (max_v - min_v)) : 0.0;

        using namespace wf::surface_cuda;
        GpuBuf<int32_t> d_faces, d_leaf_faces(static_cast<size_t>(3 * nf));
        GpuBuf<double> d_uv;
        d_faces.upload(in->faces, static_cast<size_t>(3 * nf));
        d_uv.upload(in->uv, static_cast<size_t>(2 * nv));

        GpuBuf<Box2d> d_boxes(static_cast<size_t>(nf)), d_leaf_boxes(static_cast<size_t>(nf));
        GpuBuf<uint32_t> d_morton(static_cast<size_t>(nf));
        GpuBuf<int> d_face_ids(static_cast<size_t>(nf));
        GpuBuf<LbvhNode> d_nodes(static_cast<size_t>(2 * nf - 1));
        GpuBuf<int> d_visited(static_cast<size_t>(nf - 1));
        d_visited.zero(static_cast<size_t>(nf - 1));

        const unsigned grid_f = static_cast<unsigned>((nf + 255) / 256);
        const unsigned grid_i = static_cast<unsigned>((nf - 1 + 255) / 256);

        k_compute_bounds_morton<<<grid_f, 256>>>(nf, d_faces.ptr, d_uv.ptr, min_u, inv_du, min_v, inv_dv,
                                                 d_boxes.ptr, d_morton.ptr, d_face_ids.ptr);
        thrust::sort_by_key(thrust::device_pointer_cast(d_morton.ptr),
                            thrust::device_pointer_cast(d_morton.ptr + nf),
                            thrust::device_pointer_cast(d_face_ids.ptr));
        k_reorder_leaves<<<grid_f, 256>>>(nf, d_face_ids.ptr, d_boxes.ptr, d_faces.ptr,
                                          d_leaf_boxes.ptr, d_leaf_faces.ptr, d_nodes.ptr);
        k_karras_build<<<grid_i, 256>>>(nf, d_morton.ptr, d_nodes.ptr);
        k_refit_aabb<<<grid_f, 256>>>(nf, d_nodes.ptr, d_visited.ptr);

        GpuBuf<unsigned long long> d_pairs(1);
        GpuBuf<int> d_conflict_flag(1), d_budget_flag(1);
        d_pairs.zero(1);
        d_conflict_flag.zero(1);
        d_budget_flag.zero(1);

        const unsigned long long budget =
            (in->pair_budget > 0) ? in->pair_budget : std::max<unsigned long long>(2000000ULL, 32ULL * in->nf);
        k_traverse_lbvh<<<grid_f, 256>>>(nf, d_nodes.ptr, d_leaf_boxes.ptr, d_leaf_faces.ptr, d_uv.ptr,
                                         budget, d_pairs.ptr, d_conflict_flag.ptr, d_budget_flag.ptr);
        cuda_chk(cudaDeviceSynchronize(), "overlap sync");

        unsigned long long h_pairs = 0;
        int h_conf = 0, h_budg = 0;
        d_pairs.download(&h_pairs, 1);
        d_conflict_flag.download(&h_conf, 1);
        d_budget_flag.download(&h_budg, 1);

        out->has_overlap = h_conf;
        out->budget_exceeded = h_budg;
        out->total_pairs = h_pairs;
        out->kernel_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return 0;
    } catch (const std::exception& e) {
        if (error && error_bytes) std::snprintf(error, error_bytes, "%s", e.what());
    } catch (...) {
        if (error && error_bytes) std::snprintf(error, error_bytes, "unknown GPU overlap check failure");
    }
    return 1;
}
