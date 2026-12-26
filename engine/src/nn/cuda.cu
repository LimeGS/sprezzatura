// CUDA backend: cuDNN convolutions (with optional cuDNN 9 Graph fusion),
// cuBLAS / cuBLASLt matrix products (with fused bias epilogue),
// non-blocking stream + pinned staging, zero-sync SurfaceNet refinement,
// GPU stream compaction for ridge_nodes, and shared-memory separable filters.
#include "engine.hpp"
#include "adaptive.hpp"
#include "log.hpp"

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>
#include <type_traits>
#include <vector>

namespace wf::nn {
// Worker processes own a single device, including the optional refinement pool.
namespace {
thread_local std::size_t cached_bytes = 0, live_bytes = 0, peak_bytes = 0, baseline = 0;
thread_local cudaStream_t active_nn_stream = nullptr;
}
MemorySample device_memory() {
    std::size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free,&total) != cudaSuccess)
        throw std::runtime_error("cannot measure CUDA memory");
    const auto growth = peak_bytes > baseline ? peak_bytes-baseline : 0;
    baseline = peak_bytes = live_bytes;
    return {free,total,cached_bytes,growth};
}
#ifdef WF_NN_SDPA
bool fused_attention(cudnnHandle_t handle, const void* q, const void* k, const void* v, void* out,
                     std::size_t batch, std::size_t heads, std::size_t tokens, std::size_t width, float scale,
                     bool bf16, std::string& reason);
#endif
namespace {

void cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("CUDA ") + what + ": " + cudaGetErrorString(status));
}
void dnn(cudnnStatus_t status, const char* what) {
    if (status != CUDNN_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuDNN ") + what + ": " + cudnnGetErrorString(status));
}
void blas(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuBLAS ") + what + " failed with status " + std::to_string(int(status)));
}

__device__ __forceinline__ float nn_from_bf16(std::uint16_t bits) {
    return op::from_bf16(bits);
}
__device__ __forceinline__ std::uint16_t nn_to_bf16(float value) {
    return op::to_bf16(value);
}

template<class F> __global__ void each(F kernel, std::size_t count) {
    const std::size_t i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < count) kernel(i);
}

// Sum and sum of squares of the elements of each group: grid (chunks, samples*groups).
// For BF16 activations, accumulate intra-thread sums in FP32 to avoid 64x FP64 ALU
// throttling on consumer Blackwell/Ada/Ampere GPUs while keeping FP64 inter-warp reduction.
constexpr unsigned MOMENT_THREADS = 256;
template<bool HalfAccumF32>
__global__ void group_moments(op::Span x, op::Map map, std::size_t groups, double* partial) {
    const std::size_t chunks = gridDim.x, chunk = blockIdx.x, item = blockIdx.y;
    const std::size_t n = item/groups, group = item%groups, width = map.c/groups, count = width*map.v;
    double sum = 0, squares = 0;
    if constexpr (HalfAccumF32) {
        float fsum = 0.f, fsq = 0.f;
        const std::size_t base = map.last ? n*map.c*map.v + group*width : (n*map.c + group*width)*map.v;
        const auto* xp = static_cast<const std::uint16_t*>(x.data);
        if (!map.last) {
            for (std::size_t j = chunk*MOMENT_THREADS + threadIdx.x; j < count; j += chunks*MOMENT_THREADS) {
                const float value = nn_from_bf16(xp[base + j]);
                fsum += value;
                fsq += value*value;
            }
        } else {
            for (std::size_t j = chunk*MOMENT_THREADS + threadIdx.x; j < count; j += chunks*MOMENT_THREADS) {
                const std::size_t at = base + (j/width)*map.c + (j%width);
                const float value = nn_from_bf16(xp[at]);
                fsum += value;
                fsq += value*value;
            }
        }
        sum = double(fsum);
        squares = double(fsq);
    } else {
        for (std::size_t j = chunk*MOMENT_THREADS + threadIdx.x; j < count; j += chunks*MOMENT_THREADS) {
            const std::size_t at = map.last ? n*map.c*map.v + (j/width)*map.c + group*width + j%width
                                            : (n*map.c + group*width)*map.v + j;
            const double value = x.get(at);
            sum += value;
            squares += value*value;
        }
    }
    __shared__ double sums[MOMENT_THREADS], squared[MOMENT_THREADS];
    sums[threadIdx.x] = sum;
    squared[threadIdx.x] = squares;
    __syncthreads();
    for (unsigned half = MOMENT_THREADS/2; half > 32; half /= 2) {
        if (threadIdx.x < half) {
            sums[threadIdx.x] += sums[threadIdx.x+half];
            squared[threadIdx.x] += squared[threadIdx.x+half];
        }
        __syncthreads();
    }
    if (threadIdx.x < 32) {
        sum = sums[threadIdx.x] + sums[threadIdx.x+32];
        squares = squared[threadIdx.x] + squared[threadIdx.x+32];
        for (int distance = 16; distance; distance /= 2) {
            sum += __shfl_down_sync(0xffffffffu, sum, distance);
            squares += __shfl_down_sync(0xffffffffu, squares, distance);
        }
        if (!threadIdx.x) {
            partial[2*(item*chunks+chunk)] = sum;
            partial[2*(item*chunks+chunk)+1] = squares;
        }
    }
}

// For large NCDHW planes all lanes in a block share the channel and normalization group.
template<class F>
__global__ void channel_tile(F kernel, unsigned channels, unsigned width) {
    const auto voxel = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (voxel >= kernel.map.v) return;
    const auto i = std::size_t(blockIdx.y)*kernel.map.v+voxel;
    const unsigned ci = blockIdx.y%channels;
    if constexpr (std::is_same_v<F, op::Normalise>) {
        kernel.apply(i, ci, blockIdx.y/width);
    } else {
        kernel.x.set(i, kernel.x.get(i) + kernel.bias[ci]);
    }
}

// Vectorized NDHWC AddBias / Normalise fast paths.
__global__ void add_bias_last_bf16(std::uint16_t* x, std::size_t total, std::size_t c, const float* bias) {
    const std::size_t i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < total) {
        const std::size_t ci = i % c;
        x[i] = nn_to_bf16(nn_from_bf16(x[i]) + bias[ci]);
    }
}
__global__ void normalise_last_bf16(op::Normalise k, std::size_t total, unsigned c, unsigned width) {
    const std::size_t i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= total) return;
    const std::size_t inner = i % (std::size_t(c) * k.map.v);
    const unsigned ci = unsigned(inner % c);
    const std::size_t n = i / (std::size_t(c) * k.map.v);
    k.apply(i, ci, n*k.groups + ci/width);
}

// Warp-cooperative ChannelNorm for NDHWC (coalesced reads along C).
__global__ void channel_norm_last_kernel(op::Span x, op::Span out, op::Map map,
                                         const float* weight, const float* bias,
                                         float eps, Act act, op::Span residual) {
    const std::size_t warps_per_block = blockDim.x >> 5;
    const std::size_t item = std::size_t(blockIdx.x)*warps_per_block + (threadIdx.x >> 5);
    const std::size_t total = (map.v ? std::size_t(blockIdx.y) * map.v : 0) + item;
    if (item >= map.v) return;
    const unsigned lane = threadIdx.x & 31u;
    const std::size_t base = (std::size_t(blockIdx.y)*map.v + item) * map.c;
    (void)total;
    float sum = 0.f;
    for (std::size_t ci = lane; ci < map.c; ci += 32) sum += x.get(base + ci);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    const float mean = __shfl_sync(0xffffffffu, sum / float(map.c), 0);
    float sq = 0.f;
    for (std::size_t ci = lane; ci < map.c; ci += 32) {
        const float d = x.get(base + ci) - mean;
        sq += d*d;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    const float scale = __shfl_sync(0xffffffffu, rsqrtf(sq / float(map.c) + eps), 0);
    for (std::size_t ci = lane; ci < map.c; ci += 32) {
        float val = weight[ci] * ((x.get(base + ci) - mean) * scale) + bias[ci];
        if (residual.data) val += residual.get(base + ci);
        out.set(base + ci, op::activation(val, act, 0));
    }
}

// Warp-cooperative ChannelNorm for NCDHW tokens (one warp handles one token across C).
__global__ void channel_norm_first_warp_kernel(op::Span x, op::Span out, op::Map map,
                                               const float* weight, const float* bias,
                                               float eps, Act act, op::Span residual) {
    const std::size_t warps_per_block = blockDim.x >> 5;
    const std::size_t vi = std::size_t(blockIdx.x)*warps_per_block + (threadIdx.x >> 5);
    if (vi >= map.v) return;
    const unsigned lane = threadIdx.x & 31u;
    const std::size_t n_base = std::size_t(blockIdx.y) * map.c * map.v + vi;
    float sum = 0.f;
    for (std::size_t ci = lane; ci < map.c; ci += 32) sum += x.get(n_base + ci * map.v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    const float mean = __shfl_sync(0xffffffffu, sum / float(map.c), 0);
    float sq = 0.f;
    for (std::size_t ci = lane; ci < map.c; ci += 32) {
        const float d = x.get(n_base + ci * map.v) - mean;
        sq += d*d;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    const float scale = __shfl_sync(0xffffffffu, rsqrtf(sq / float(map.c) + eps), 0);
    for (std::size_t ci = lane; ci < map.c; ci += 32) {
        const std::size_t at = n_base + ci * map.v;
        float val = weight[ci] * ((x.get(at) - mean) * scale) + bias[ci];
        if (residual.data) val += residual.get(at);
        out.set(at, op::activation(val, act, 0));
    }
}

__global__ void copy_planes(op::CopyChannels kernel, std::size_t from, std::size_t to, std::size_t offset) {
    const auto i = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i < from) kernel.y.set(blockIdx.y*to+offset+i, kernel.x.get(blockIdx.y*from+i));
}

// Native BF16 SplitHeads & JoinFused for BF16 SDPA (avoids FP16 cast round-trips).
__global__ void split_heads_bf16_kernel(
    op::Span x, op::Map map, std::size_t heads, std::size_t width, std::size_t prefix,
    std::size_t gd, std::size_t gh, std::size_t gw,
    const float* q_weight, const float* k_weight, const float* frequencies,
    const float* rope_cs, float eps,
    std::uint16_t* q_out, std::uint16_t* k_out, std::uint16_t* v_out, std::size_t total_rows) {
    const std::size_t i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= total_rows) return;
    const std::size_t t = i % map.v;
    const std::size_t head = (i / map.v) % heads;
    const std::size_t n = i / (map.v * heads);
    const std::size_t pairs = width / 2;
    const bool rotate = t >= prefix;
    float coords[3]{0.f, 0.f, 0.f};
    if (rotate && !rope_cs) {
        const std::size_t cell = t - prefix;
        coords[0] = 2.f * ((float(cell / (gh*gw)) + .5f) / float(gd)) - 1.f;
        coords[1] = 2.f * ((float((cell / gw) % gh) + .5f) / float(gh)) - 1.f;
        coords[2] = 2.f * ((float(cell % gw) + .5f) / float(gw)) - 1.f;
    }
    const std::size_t at = i * width;
    for (int which = 0; which < 2; ++which) {
        const std::size_t first = (std::size_t(which)*heads + head) * width;
        const float* weight = which ? k_weight : q_weight;
        std::uint16_t* out = which ? k_out : q_out;
        float squares = 0.f;
        for (std::size_t j = 0; j < width; ++j) {
            const float val = x.get(map.at(n, first + j, t));
            squares += val * val;
        }
        const float scale = rsqrtf(squares / float(width) + eps);
        for (std::size_t j = 0; j < pairs; ++j) {
            const float a = x.get(map.at(n, first + j, t)) * scale * weight[j];
            const float b = x.get(map.at(n, first + pairs + j, t)) * scale * weight[pairs + j];
            if (!rotate) {
                out[at + j] = nn_to_bf16(a);
                out[at + pairs + j] = nn_to_bf16(b);
                continue;
            }
            float cosine = 1.f, sine = 0.f;
            if (rope_cs) {
                const std::size_t idx = (((t - prefix)*heads + head)*pairs + j)*2;
                cosine = rope_cs[idx];
                sine = rope_cs[idx + 1];
            } else {
                const float* f = frequencies + (head*pairs + j)*3;
                const float phase = 6.283185307179586f*(coords[0]*f[0] + coords[1]*f[1] + coords[2]*f[2]);
                sine = sinf(phase);
                cosine = cosf(phase);
            }
            out[at + j] = nn_to_bf16(a*cosine - b*sine);
            out[at + pairs + j] = nn_to_bf16(b*cosine + a*sine);
        }
    }
    const std::size_t first = (2*heads + head) * width;
    for (std::size_t j = 0; j < width; ++j) {
        v_out[at + j] = nn_to_bf16(x.get(map.at(n, first + j, t)));
    }
}

__global__ void join_fused_bf16_kernel(const std::uint16_t* rows, op::Span y, op::Map map,
                                       std::size_t heads, std::size_t width, std::size_t total) {
    const std::size_t i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= total) return;
    const std::size_t j = i % width;
    const std::size_t t = (i / width) % map.v;
    const std::size_t head = (i / (width * map.v)) % heads;
    const std::size_t n = i / (width * map.v * heads);
    y.set(map.at(n, head*width + j, t), nn_from_bf16(rows[i]));
}

__global__ void precompute_rope_kernel(const float* frequencies, std::size_t heads, std::size_t pairs,
                                       std::size_t gd, std::size_t gh, std::size_t gw, float* out) {
    const std::size_t cells = gd * gh * gw;
    const std::size_t total = cells * heads * pairs;
    const std::size_t i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= total) return;
    const std::size_t j = i % pairs;
    const std::size_t head = (i / pairs) % heads;
    const std::size_t cell = i / (pairs * heads);
    const float cz = 2.f * ((float(cell / (gh*gw)) + .5f) / float(gd)) - 1.f;
    const float cy = 2.f * ((float((cell / gw) % gh) + .5f) / float(gh)) - 1.f;
    const float cx = 2.f * ((float(cell % gw) + .5f) / float(gw)) - 1.f;
    const float* f = frequencies + (head*pairs + j)*3;
    const float phase = 6.283185307179586f*(cz*f[0] + cy*f[1] + cx*f[2]);
    float s = 0.f, c = 0.f;
    sincosf(phase, &s, &c);
    out[2*i] = c;
    out[2*i + 1] = s;
}

// Shared-memory tiled 1D separable Gaussian filter kernels for 3D stacked volumes [k, d, h, w].
template<class T>
__global__ void filter_x_smem_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                     std::size_t d, std::size_t h, std::size_t w,
                                     long radius, const T* __restrict__ kweights, bool nearest) {
    extern __shared__ unsigned char smem_raw[];
    T* sh = reinterpret_cast<T*>(smem_raw);
    const long row = long(blockIdx.y);
    const long z_and_c = long(blockIdx.z);
    const long base = (z_and_c * long(h) + row) * long(w);
    const long tile_x = long(blockIdx.x) * long(blockDim.x);
    const long tx = long(threadIdx.x);
    const long tile_w = long(blockDim.x) + 2*radius;
    for (long idx = tx; idx < tile_w; idx += long(blockDim.x)) {
        long px = tile_x + idx - radius;
        T v = T(0);
        if (px < 0) { if (nearest) v = src[base]; }
        else if (px >= long(w)) { if (nearest) v = src[base + long(w) - 1]; }
        else v = src[base + px];
        sh[idx] = v;
    }
    __syncthreads();
    const long gx = tile_x + tx;
    if (gx >= long(w)) return;
    T sum = T(0);
    for (long k = -radius; k <= radius; ++k) sum += kweights[k + radius] * sh[tx + radius + k];
    dst[base + gx] = sum;
}

template<class T>
__global__ void filter_y_smem_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                     std::size_t d, std::size_t h, std::size_t w,
                                     long radius, const T* __restrict__ kweights, bool nearest) {
    extern __shared__ unsigned char smem_raw[];
    T* sh = reinterpret_cast<T*>(smem_raw);  // [blockDim.y + 2*radius][blockDim.x]
    const long gx = long(blockIdx.x) * long(blockDim.x) + long(threadIdx.x);
    const long tile_y = long(blockIdx.y) * long(blockDim.y);
    const long ty = long(threadIdx.y);
    const long tx = long(threadIdx.x);
    const long z_and_c = long(blockIdx.z);
    const long base = z_and_c * long(h) * long(w);
    const long tile_h = long(blockDim.y) + 2*radius;
    if (gx < long(w)) {
        for (long idx = ty; idx < tile_h; idx += long(blockDim.y)) {
            long py = tile_y + idx - radius;
            T v = T(0);
            if (py < 0) { if (nearest) v = src[base + gx]; }
            else if (py >= long(h)) { if (nearest) v = src[base + (long(h) - 1)*long(w) + gx]; }
            else v = src[base + py*long(w) + gx];
            sh[idx*long(blockDim.x) + tx] = v;
        }
    }
    __syncthreads();
    const long gy = tile_y + ty;
    if (gx >= long(w) || gy >= long(h)) return;
    T sum = T(0);
    for (long k = -radius; k <= radius; ++k) sum += kweights[k + radius] * sh[(ty + radius + k)*long(blockDim.x) + tx];
    dst[base + gy*long(w) + gx] = sum;
}

template<class T>
__global__ void filter_z_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                std::size_t d, std::size_t h, std::size_t w,
                                long radius, const T* __restrict__ kweights, bool nearest) {
    const std::size_t plane = h * w;
    const std::size_t xy = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (xy >= plane) return;
    const std::size_t c = std::size_t(blockIdx.z);
    const std::size_t z = std::size_t(blockIdx.y);
    const T* vol = src + c * d * plane;
    T sum = T(0);
    for (long k = -radius; k <= radius; ++k) {
        long pz = long(z) + k;
        if (pz < 0) { if (!nearest) continue; pz = 0; }
        else if (pz >= long(d)) { if (!nearest) continue; pz = long(d) - 1; }
        sum += kweights[k + radius] * vol[std::size_t(pz)*plane + xy];
    }
    dst[(c*d + z)*plane + xy] = sum;
}

// Deterministic ascending-order 3-kernel GPU stream compaction for uint8 masks -> uint32 indices.
__global__ void compact_count_blocks_kernel(const std::uint8_t* __restrict__ mask, std::size_t count,
                                            unsigned int* __restrict__ block_counts) {
    const std::size_t i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const bool keep = (i < count && mask[i] != 0);
    const unsigned ballot = __ballot_sync(0xffffffffu, keep);
    const int lane = int(threadIdx.x & 31u);
    const int wid = int(threadIdx.x >> 5);
    __shared__ unsigned int wc[8];
    if (lane == 0) wc[wid] = unsigned(__popc(ballot));
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int total = 0;
        for (int w = 0; w < 8; ++w) total += wc[w];
        block_counts[blockIdx.x] = total;
    }
}

__global__ void compact_scan_blocks_kernel(const unsigned int* __restrict__ block_counts,
                                           unsigned int* __restrict__ block_offsets,
                                           std::size_t blocks, unsigned int* __restrict__ total_out) {
    __shared__ unsigned int ws[8];
    __shared__ unsigned int carry;
    if (threadIdx.x == 0) carry = 0;
    __syncthreads();
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (std::size_t base = 0; base < blocks; base += 256) {
        const std::size_t idx = base + std::size_t(tid);
        const unsigned int v = (idx < blocks) ? block_counts[idx] : 0u;
        unsigned int inc = v;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const unsigned int n = __shfl_up_sync(0xffffffffu, inc, d);
            if (lane >= d) inc += n;
        }
        if (lane == 31) ws[wid] = inc;
        __syncthreads();
        if (wid == 0) {
            unsigned int wt = (lane < 8) ? ws[lane] : 0u;
            #pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                const unsigned int n = __shfl_up_sync(0xffffffffu, wt, d);
                if (lane >= d) wt += n;
            }
            if (lane < 8) ws[lane] = wt;
        }
        __syncthreads();
        const unsigned int excl = carry + ((wid > 0) ? ws[wid - 1] : 0u) + (inc - v);
        if (idx < blocks) block_offsets[idx] = excl;
        __syncthreads();
        if (tid == 0) carry += ws[7];
        __syncthreads();
    }
    if (tid == 0) *total_out = carry;
}

__global__ void compact_scatter_blocks_kernel(const std::uint8_t* __restrict__ mask, std::size_t count,
                                              const unsigned int* __restrict__ block_offsets,
                                              std::uint32_t* __restrict__ out) {
    const std::size_t i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const bool keep = (i < count && mask[i] != 0);
    const unsigned ballot = __ballot_sync(0xffffffffu, keep);
    const int lane = int(threadIdx.x & 31u);
    const int wid = int(threadIdx.x >> 5);
    __shared__ unsigned int wc[8];
    if (lane == 0) wc[wid] = unsigned(__popc(ballot));
    __syncthreads();
    if (keep) {
        unsigned int warp_off = 0;
        for (int w = 0; w < wid; ++w) warp_off += wc[w];
        const unsigned int lane_rank = unsigned(__popc(ballot & ((1u << lane) - 1u)));
        out[std::size_t(block_offsets[blockIdx.x]) + std::size_t(warp_off) + std::size_t(lane_rank)] =
            static_cast<std::uint32_t>(i);
    }
}

// SurfaceNet zero-sync GPU helpers.
__global__ void phase_shift_from_sums_kernel(const double* partial, std::size_t chunks,
                                             std::size_t samples, float* offsets) {
    const std::size_t n = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (n >= samples) return;
    double s = 0., c = 0., w = 0.;
    for (std::size_t k = 0; k < chunks; ++k) {
        s += partial[3*(n*chunks + k)];
        c += partial[3*(n*chunks + k) + 1];
        w += partial[3*(n*chunks + k) + 2];
    }
    offsets[n] = (w > 1e-4) ? float(atan2(s, c) / 6.283185307179586) : 0.f;
}

__global__ void refinement_input_kernel(const float* __restrict__ pooled, const float* __restrict__ coarse,
                                        const float* __restrict__ cue_w, const float* __restrict__ cue_b,
                                        std::size_t samples, std::size_t g, std::size_t channels,
                                        std::size_t cues, float* __restrict__ out) {
    const std::size_t cells = g*g*g;
    const std::size_t total = samples * cells;
    const std::size_t idx = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const std::size_t n = idx / cells;
    const std::size_t cell = idx % cells;
    const std::size_t quantities = 13 + 2*channels;
    const std::size_t width = 20 + 3*cues;
    const float* in = pooled + n * quantities * cells;
    const float* phase = coarse + n * cells;
    float* dst = out + n * width * cells;
    for (std::size_t k = 0; k < 4; ++k) {
        const float re = in[k*cells + cell], im = in[(4+k)*cells + cell];
        const float len = sqrtf(re*re + im*im + 1e-6f);
        dst[k*cells + cell] = re / (len + .05f);
        dst[(4+k)*cells + cell] = im / (len + .05f);
        dst[(8+k)*cells + cell] = len;
        dst[(12 + 3*cues + k)*cells + cell] = in[(8+k)*cells + cell];
    }
    const float at3 = in[3*cells + cell], at7 = in[7*cells + cell];
    for (std::size_t k = 0; k < cues; ++k) {
        float re = cue_b[k]*at3, im = cue_b[k]*at7;
        const float* row = cue_w + k*channels;
        for (std::size_t c = 0; c < channels; ++c) {
            re += row[c] * in[(13+c)*cells + cell];
            im += row[c] * in[(13+channels+c)*cells + cell];
        }
        const float len = sqrtf(re*re + im*im + 1e-6f);
        dst[(12+k)*cells + cell] = re / (len + .05f);
        dst[(12+cues+k)*cells + cell] = im / (len + .05f);
        dst[(12+2*cues+k)*cells + cell] = len;
    }
    const std::size_t zyx[3]{cell/(g*g), (cell/g)%g, cell%g};
    const std::size_t strides[3]{g*g, g, 1};
    for (std::size_t a = 0; a < 3; ++a) {
        const std::size_t low = zyx[a] ? cell - strides[a] : cell;
        const std::size_t high = zyx[a]+1 < g ? cell + strides[a] : cell;
        const float span = (zyx[a] && zyx[a]+1 < g) ? 2.f : 1.f;
        dst[(16 + 3*cues + a)*cells + cell] = (phase[high] - phase[low]) / span * (float(g) / 24.f);
    }
    dst[(19 + 3*cues)*cells + cell] = in[12*cells + cell];
}

__global__ void tanh_scale_kernel(const float* in, float* out, std::size_t n, float turns) {
    const std::size_t i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < n) out[i] = turns * tanhf(in[i]);
}

__global__ void bspline_axis_kernel(const float* in, float* out, std::size_t samples, std::size_t g, int axis) {
    const std::size_t cells = g*g*g;
    const std::size_t total = samples * cells;
    const std::size_t i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= total) return;
    const std::size_t stride = (axis == 0) ? g*g : (axis == 1) ? g : 1;
    const std::size_t k = (i % cells / stride) % g;
    const float lo = in[k ? i - stride : i];
    const float hi = in[k+1 < g ? i + stride : i];
    out[i] = (lo + 4.f*in[i] + hi) * (1.f / 6.f);
}

__global__ void phase_grad_f32_kernel(op::Span phase, op::Map map, op::Window win,
                                      double hx, double hy, double hz,
                                      double* out_f64, float* out_f32) {
    const std::size_t v = win.d * win.h * win.w;
    const std::size_t i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= v) return;
    const std::size_t z = i/(win.h*win.w), y = (i/win.w)%win.h, x = i%win.w;
    const std::size_t x0 = x ? x-1 : 0, x1 = x+1 < win.w ? x+1 : x;
    const std::size_t y0 = y ? y-1 : 0, y1 = y+1 < win.h ? y+1 : y;
    const std::size_t z0 = z ? z-1 : 0, z1 = z+1 < win.d ? z+1 : z;
    auto val = [&](std::size_t zz, std::size_t yy, std::size_t xx) {
        return double(phase.get(map.at(win.n, 0, (zz*win.ph + yy)*win.pw + xx)));
    };
    const double gx = (val(z, y, x1) - val(z, y, x0)) / (double(x1-x0)*hx);
    const double gy = (val(z, y1, x) - val(z, y0, x)) / (double(y1-y0)*hy);
    const double gz = (val(z1, y, x) - val(z0, y, x)) / (double(z1-z0)*hz);
    out_f64[i] = gx; out_f64[v+i] = gy; out_f64[2*v+i] = gz;
    out_f32[i] = float(gx); out_f32[v+i] = float(gy); out_f32[2*v+i] = float(gz);
}

__global__ void agreement_f32_kernel(op::Span band, op::Span normal, op::Map band_map, op::Map normal_map,
                                     op::Window win, const std::uint8_t* ct, int invalid,
                                     const float* smooth, std::size_t length, double* partial) {
    const std::size_t chunk = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const std::size_t chunks = (win.d*win.h*win.w + length - 1) / length;
    if (chunk >= chunks) return;
    const std::size_t v = win.d*win.h*win.w;
    const std::size_t end = (chunk+1)*length < v ? (chunk+1)*length : v;
    double sum = 0.;
    for (std::size_t i = chunk*length; i < end; ++i) {
        double unit[3];
        op::unit_normal(normal, normal_map, win, i, unit);
        const double dot = unit[0]*double(smooth[i]) + unit[1]*double(smooth[v+i]) + unit[2]*double(smooth[2*v+i]);
        const double p = double(op::surface(band, band_map, win, i, ct, invalid));
        sum += (p < 1e-3 ? 1e-3 : p) * dot;
    }
    partial[chunk] = sum;
}

__global__ void reduce_sign_kernel(const double* partial, std::size_t count, double* sign_out) {
    double sum = 0.;
    for (std::size_t i = threadIdx.x; i < count; i += blockDim.x) sum += partial[i];
    __shared__ double sh[256];
    sh[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) *sign_out = (sh[0] >= 0.) ? 1. : -1.;
}

__global__ void bytes_from_span_u8_kernel(op::Span src, op::Map map, std::size_t sample,
                                          std::size_t v, std::uint8_t* dst) {
    const std::size_t i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= v) return;
    const float val = src.get(map.at(sample, 0, i));
    const float r = rintf(val);
    dst[i] = std::uint8_t(r < 0.f ? 0.f : r > 255.f ? 255.f : r);
}

// Device memory by size class.
struct Pool {
    std::multimap<std::size_t, void*> spare;
    std::map<std::size_t, std::weak_ptr<void>> quant_scales;
    Pool() = default;
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;
    Pool(Pool&&) = delete;
    Pool& operator=(Pool&&) = delete;
    ~Pool() { release(); }
    void release() {
        for (auto& [size, block] : spare) { cudaFree(block); cached_bytes -= size; }
        spare.clear();
    }
    static std::size_t size_class(std::size_t bytes) {
        std::size_t step = 256;
        while (step*16 < bytes) step *= 2;
        return (std::max<std::size_t>(bytes, 1)+step-1)/step*step;
    }
    void* take(std::size_t bytes) {
        if (const auto it = spare.find(bytes); it != spare.end()) {
            void* block = it->second;
            spare.erase(it);
            cached_bytes -= bytes;
            return block;
        }
        void* block = nullptr;
        if (auto status = cudaMalloc(&block, bytes); status != cudaSuccess) {
            if (status != cudaErrorMemoryAllocation) cuda(status, "allocate device memory");
            cudaGetLastError();
            cuda(cudaDeviceSynchronize(), "synchronize");
            release();
            status = cudaMalloc(&block, bytes);
            if (status == cudaErrorMemoryAllocation) { cudaGetLastError(); throw DeviceExhausted(); }
            cuda(status, "allocate device memory");
        }
        return block;
    }
};

std::shared_ptr<void> pooled(const std::shared_ptr<Pool>& pool, std::size_t bytes) {
    const std::size_t size = Pool::size_class(bytes);
    auto* allocation = pool->take(size);
    live_bytes += size;
    peak_bytes = std::max(peak_bytes, live_bytes);
    return {allocation, [pool = pool, size](void* block) mutable {
        pool->spare.emplace(size, block);
        cached_bytes += size;
        live_bytes -= size;
        pool.reset();
    }};
}

// Reusable pinned staging buffer for faster H2D/D2H transfers.
struct PinnedStage {
    static constexpr std::size_t kCap = 16u << 20;
    unsigned char* ptr = nullptr;
    PinnedStage() = default;
    ~PinnedStage() { if (ptr) cudaFreeHost(ptr); }
    PinnedStage(const PinnedStage&) = delete;
    PinnedStage& operator=(const PinnedStage&) = delete;
    unsigned char* ensure(std::size_t bytes) {
        if (bytes > kCap) return nullptr;
        if (!ptr) {
            if (cudaMallocHost(reinterpret_cast<void**>(&ptr), kCap) != cudaSuccess) {
                cudaGetLastError();
                return nullptr;
            }
        }
        return ptr;
    }
};

struct LtBiasPlan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulHeuristicResult_t algo{};
    bool valid = false;
    LtBiasPlan() = default;
    LtBiasPlan(const LtBiasPlan&) = delete;
    LtBiasPlan& operator=(const LtBiasPlan&) = delete;
    LtBiasPlan(LtBiasPlan&& o) noexcept : op(o.op), a(o.a), b(o.b), c(o.c), algo(o.algo), valid(o.valid) {
        o.op = nullptr; o.a = nullptr; o.b = nullptr; o.c = nullptr; o.valid = false;
    }
    ~LtBiasPlan() {
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (op) cublasLtMatmulDescDestroy(op);
    }
};

struct Plan {
    cudnnTensorDescriptor_t x = nullptr, y = nullptr;
    int algorithm = 0;
    std::size_t workspace = 0;
    std::vector<std::pair<int, std::size_t>> others;
#ifdef WF_NN_CUDNN9_GRAPH
    cudnnBackendDescriptor_t graph_plan = nullptr;
    cudnnBackendDescriptor_t graph_varpack = nullptr;
    std::size_t graph_workspace = 0;
    bool graph_tried = false;
    bool graph_ok = false;
#endif
    Plan() = default;
    Plan(const Plan&) = delete;
    Plan& operator=(const Plan&) = delete;
    Plan(Plan&& other) noexcept
        : x(other.x), y(other.y), algorithm(other.algorithm), workspace(other.workspace),
          others(std::move(other.others))
#ifdef WF_NN_CUDNN9_GRAPH
        , graph_plan(other.graph_plan), graph_varpack(other.graph_varpack),
          graph_workspace(other.graph_workspace), graph_tried(other.graph_tried), graph_ok(other.graph_ok)
#endif
    {
        other.x = nullptr;
        other.y = nullptr;
#ifdef WF_NN_CUDNN9_GRAPH
        other.graph_plan = nullptr;
        other.graph_varpack = nullptr;
#endif
    }
    Plan& operator=(Plan&&) = delete;
    void reset() noexcept {
#ifdef WF_NN_CUDNN9_GRAPH
        if (graph_varpack) cudnnBackendDestroyDescriptor(graph_varpack);
        if (graph_plan) cudnnBackendDestroyDescriptor(graph_plan);
        graph_varpack = nullptr;
        graph_plan = nullptr;
#endif
        if (x) cudnnDestroyTensorDescriptor(x);
        if (y) cudnnDestroyTensorDescriptor(y);
        x = nullptr;
        y = nullptr;
    }
    ~Plan() { reset(); }
};

struct Convolution {
    std::shared_ptr<Pool> pool;
    std::shared_ptr<void> weight, bias, bias_half;
    std::vector<std::uint16_t> fallback;
    void offload(std::size_t elements) {
        if (!weight || weight.use_count() != 1) return;
        const auto bytes = elements*sizeof(std::uint16_t);
        if (fallback.empty()) {
            std::vector<std::uint16_t> host(elements);
            cuda(cudaMemcpy(host.data(),weight.get(),bytes,cudaMemcpyDeviceToHost), "save fallback filter");
            fallback.swap(host);
        }
        auto* block = weight.get();
        weight.reset();
        const auto [first,last] = pool->spare.equal_range(Pool::size_class(bytes));
        for (auto it = first; it != last; ++it) {
            if (it->second != block) continue;
            cached_bytes -= it->first;
            pool->spare.erase(it);
            cuda(cudaFree(block), "release fallback filter");
            return;
        }
    }
    cudnnFilterDescriptor_t filter = nullptr;
    cudnnConvolutionDescriptor_t conv = nullptr;
    std::map<std::array<std::size_t, 4>, Plan> plans;
    std::map<std::tuple<std::size_t, std::size_t, std::size_t, bool, bool>, LtBiasPlan> lt_bias_plans;
    Convolution() = default;
    Convolution(const Convolution&) = delete;
    Convolution& operator=(const Convolution&) = delete;
    Convolution(Convolution&&) = delete;
    Convolution& operator=(Convolution&&) = delete;
    ~Convolution() {
        plans.clear();
        lt_bias_plans.clear();
        if (filter) cudnnDestroyFilterDescriptor(filter);
        if (conv) cudnnDestroyConvolutionDescriptor(conv);
    }
};

bool setting(const char* name, const char* value) {
    const char* text = std::getenv(name);
    return text && std::string(text) == value;
}

#ifdef WF_NN_CUDNN9_GRAPH
static bool try_build_cudnn9_conv_bias_graph(
    cudnnHandle_t handle, const Layer& layer, const Convolution& state,
    const Tensor& x, const Tensor& y, Plan& plan) {
    if (layer.transposed || !state.bias) return false;
    // cuDNN 9 backend pointwise bias epilogue uses float or bf16 bias matching IO.
    if (x.half) return false; // bias stored as FP32; skip BF16 graph unless bias_half is matched
    const cudnnDataType_t dt = CUDNN_DATA_FLOAT;
    cudnnBackendDescriptor_t x_desc = nullptr, w_desc = nullptr, b_desc = nullptr,
                             conv_out = nullptr, y_desc = nullptr,
                             conv_desc = nullptr, conv_op = nullptr,
                             pw_desc = nullptr, pw_op = nullptr,
                             op_graph = nullptr, heur = nullptr, engcfg = nullptr, eplan = nullptr;
    auto cleanup = [&] {
        if (engcfg) cudnnBackendDestroyDescriptor(engcfg);
        if (heur) cudnnBackendDestroyDescriptor(heur);
        if (op_graph) cudnnBackendDestroyDescriptor(op_graph);
        if (pw_op) cudnnBackendDestroyDescriptor(pw_op);
        if (pw_desc) cudnnBackendDestroyDescriptor(pw_desc);
        if (conv_op) cudnnBackendDestroyDescriptor(conv_op);
        if (conv_desc) cudnnBackendDestroyDescriptor(conv_desc);
        if (y_desc) cudnnBackendDestroyDescriptor(y_desc);
        if (conv_out) cudnnBackendDestroyDescriptor(conv_out);
        if (b_desc) cudnnBackendDestroyDescriptor(b_desc);
        if (w_desc) cudnnBackendDestroyDescriptor(w_desc);
        if (x_desc) cudnnBackendDestroyDescriptor(x_desc);
    };
    auto make_tensor = [&](int64_t uid, const int64_t dims[5], const int64_t strides[5], bool is_virt, cudnnBackendDescriptor_t& out) -> bool {
        if (cudnnBackendCreateDescriptor(CUDNN_BACKEND_TENSOR_DESCRIPTOR, &out) != CUDNN_STATUS_SUCCESS) return false;
        int64_t align = 16;
        bool virt = is_virt;
        if (cudnnBackendSetAttribute(out, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &dt) ||
            cudnnBackendSetAttribute(out, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, 5, dims) ||
            cudnnBackendSetAttribute(out, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, 5, strides) ||
            cudnnBackendSetAttribute(out, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, &uid) ||
            cudnnBackendSetAttribute(out, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, &align) ||
            cudnnBackendSetAttribute(out, CUDNN_ATTR_TENSOR_IS_VIRTUAL, CUDNN_TYPE_BOOLEAN, 1, &virt) ||
            cudnnBackendFinalize(out) != CUDNN_STATUS_SUCCESS) return false;
        return true;
    };
    const auto& xs = x.shape;
    const auto& ys = y.shape;
    const int64_t x_dims[5]{int64_t(xs.n), int64_t(xs.c), int64_t(xs.d), int64_t(xs.h), int64_t(xs.w)};
    const int64_t x_str_f[5]{x_dims[1]*x_dims[2]*x_dims[3]*x_dims[4], x_dims[2]*x_dims[3]*x_dims[4], x_dims[3]*x_dims[4], x_dims[4], 1};
    const int64_t x_str_l[5]{x_dims[1]*x_dims[2]*x_dims[3]*x_dims[4], 1, x_dims[3]*x_dims[4]*x_dims[1], x_dims[4]*x_dims[1], x_dims[1]};
    const int64_t w_dims[5]{int64_t(layer.out), int64_t(layer.in), layer.kernel[0], layer.kernel[1], layer.kernel[2]};
    const int64_t w_str_f[5]{w_dims[1]*w_dims[2]*w_dims[3]*w_dims[4], w_dims[2]*w_dims[3]*w_dims[4], w_dims[3]*w_dims[4], w_dims[4], 1};
    const int64_t w_str_l[5]{w_dims[1]*w_dims[2]*w_dims[3]*w_dims[4], 1, w_dims[3]*w_dims[4]*w_dims[1], w_dims[4]*w_dims[1], w_dims[1]};
    const int64_t y_dims[5]{int64_t(ys.n), int64_t(ys.c), int64_t(ys.d), int64_t(ys.h), int64_t(ys.w)};
    const int64_t y_str_f[5]{y_dims[1]*y_dims[2]*y_dims[3]*y_dims[4], y_dims[2]*y_dims[3]*y_dims[4], y_dims[3]*y_dims[4], y_dims[4], 1};
    const int64_t y_str_l[5]{y_dims[1]*y_dims[2]*y_dims[3]*y_dims[4], 1, y_dims[3]*y_dims[4]*y_dims[1], y_dims[4]*y_dims[1], y_dims[1]};
    const int64_t b_dims[5]{1, int64_t(layer.out), 1, 1, 1};
    const int64_t b_str[5]{int64_t(layer.out), 1, 1, 1, 1};
    if (!make_tensor(1, x_dims, x.last ? x_str_l : x_str_f, false, x_desc) ||
        !make_tensor(2, w_dims, x.last ? w_str_l : w_str_f, false, w_desc) ||
        !make_tensor(3, b_dims, b_str, false, b_desc) ||
        !make_tensor(4, y_dims, x.last ? y_str_l : y_str_f, true, conv_out) ||
        !make_tensor(5, y_dims, x.last ? y_str_l : y_str_f, false, y_desc)) {
        cleanup(); return false;
    }
    const int64_t pad[3]{layer.pad[0], layer.pad[1], layer.pad[2]};
    const int64_t str[3]{layer.stride[0], layer.stride[1], layer.stride[2]};
    const int64_t dil[3]{layer.dilation[0], layer.dilation[1], layer.dilation[2]};
    const int64_t spatial = 3;
    const cudnnConvolutionMode_t cmode = CUDNN_CROSS_CORRELATION;
    if (cudnnBackendCreateDescriptor(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR, &conv_desc) ||
        cudnnBackendSetAttribute(conv_desc, CUDNN_ATTR_CONVOLUTION_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &dt) ||
        cudnnBackendSetAttribute(conv_desc, CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_TYPE_CONVOLUTION_MODE, 1, &cmode) ||
        cudnnBackendSetAttribute(conv_desc, CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, CUDNN_TYPE_INT64, 1, &spatial) ||
        cudnnBackendSetAttribute(conv_desc, CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, CUDNN_TYPE_INT64, 3, pad) ||
        cudnnBackendSetAttribute(conv_desc, CUDNN_ATTR_CONVOLUTION_POST_PADDINGS, CUDNN_TYPE_INT64, 3, pad) ||
        cudnnBackendSetAttribute(conv_desc, CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, CUDNN_TYPE_INT64, 3, str) ||
        cudnnBackendSetAttribute(conv_desc, CUDNN_ATTR_CONVOLUTION_DILATIONS, CUDNN_TYPE_INT64, 3, dil) ||
        cudnnBackendFinalize(conv_desc)) {
        cleanup(); return false;
    }
    float alpha = 1.f, beta = 0.f;
    if (cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR, &conv_op) ||
        cudnnBackendSetAttribute(conv_op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &x_desc) ||
        cudnnBackendSetAttribute(conv_op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &w_desc) ||
        cudnnBackendSetAttribute(conv_op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &conv_out) ||
        cudnnBackendSetAttribute(conv_op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &conv_desc) ||
        cudnnBackendSetAttribute(conv_op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA, CUDNN_TYPE_FLOAT, 1, &alpha) ||
        cudnnBackendSetAttribute(conv_op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA, CUDNN_TYPE_FLOAT, 1, &beta) ||
        cudnnBackendFinalize(conv_op)) {
        cleanup(); return false;
    }
    cudnnPointwiseMode_t pm = CUDNN_POINTWISE_ADD;
    if (cudnnBackendCreateDescriptor(CUDNN_BACKEND_POINTWISE_DESCRIPTOR, &pw_desc) ||
        cudnnBackendSetAttribute(pw_desc, CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, 1, &pm) ||
        cudnnBackendSetAttribute(pw_desc, CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_TYPE_DATA_TYPE, 1, &dt) ||
        cudnnBackendFinalize(pw_desc)) {
        cleanup(); return false;
    }
    if (cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR, &pw_op) ||
        cudnnBackendSetAttribute(pw_op, CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &pw_desc) ||
        cudnnBackendSetAttribute(pw_op, CUDNN_ATTR_OPERATION_POINTWISE_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &conv_out) ||
        cudnnBackendSetAttribute(pw_op, CUDNN_ATTR_OPERATION_POINTWISE_BDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &b_desc) ||
        cudnnBackendSetAttribute(pw_op, CUDNN_ATTR_OPERATION_POINTWISE_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &y_desc) ||
        cudnnBackendFinalize(pw_op)) {
        cleanup(); return false;
    }
    cudnnBackendDescriptor_t ops[2]{conv_op, pw_op};
    if (cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, &op_graph) ||
        cudnnBackendSetAttribute(op_graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle) ||
        cudnnBackendSetAttribute(op_graph, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 2, ops) ||
        cudnnBackendFinalize(op_graph)) {
        cleanup(); return false;
    }
    cudnnBackendHeurMode_t hm = CUDNN_HEUR_MODE_INSTANT;
    if (cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR, &heur) ||
        cudnnBackendSetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &op_graph) ||
        cudnnBackendSetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, 1, &hm) ||
        cudnnBackendFinalize(heur)) {
        cleanup(); return false;
    }
    int64_t rcount = 0;
    if (cudnnBackendGetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &rcount, nullptr) ||
        rcount <= 0) {
        cleanup(); return false;
    }
    std::vector<cudnnBackendDescriptor_t> configs(std::min<std::size_t>(std::size_t(rcount), 4), nullptr);
    for (auto& c : configs) cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, &c);
    int64_t got = 0;
    const auto st = cudnnBackendGetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR,
                                             int64_t(configs.size()), &got, configs.data());
    bool built = false;
    for (int64_t i = 0; st == CUDNN_STATUS_SUCCESS && i < got && !built; ++i) {
        if (cudnnBackendCreateDescriptor(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR, &eplan)) continue;
        if (cudnnBackendSetAttribute(eplan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle) ||
            cudnnBackendSetAttribute(eplan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &configs[std::size_t(i)]) ||
            cudnnBackendFinalize(eplan)) {
            cudnnBackendDestroyDescriptor(eplan);
            eplan = nullptr;
            continue;
        }
        int64_t ws = 0, ws_cnt = 0;
        if (cudnnBackendGetAttribute(eplan, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64, 1, &ws_cnt, &ws) == CUDNN_STATUS_SUCCESS &&
            ws_cnt == 1 && ws >= 0 && std::size_t(ws) <= (512u << 20)) {
            plan.graph_plan = eplan;
            plan.graph_workspace = std::size_t(ws);
            eplan = nullptr;
            built = true;
        } else {
            cudnnBackendDestroyDescriptor(eplan);
            eplan = nullptr;
        }
    }
    for (auto c : configs) if (c) cudnnBackendDestroyDescriptor(c);
    if (!built) { cleanup(); return false; }
    cleanup();
    return true;
}
#endif

struct CudaExec {
    static constexpr bool native_convolution = true;
    std::shared_ptr<Pool> pool = std::make_shared<Pool>();
    cudaStream_t stream = nullptr;
    cudnnHandle_t dnn_handle = nullptr;
    cublasHandle_t blas_handle = nullptr;
    cublasLtHandle_t lt_handle = nullptr;
    std::shared_ptr<void> workspace;
    std::size_t workspace_bytes = 0;
    PinnedStage pinned;
    int device;
    bool heuristic = setting("SPREZZATURA_NN_ALGORITHMS", "heuristic");
    bool tf32 = !setting("SPREZZATURA_NN_TF32", "0");
    bool use_cudnn9_graph = !setting("SPREZZATURA_NN_CUDNN_GRAPH", "0");
    bool use_lt_bias = !setting("SPREZZATURA_NN_LT_BIAS", "0");
    bool share_algorithms;
    bool profile = setting("SPREZZATURA_NN_PROFILE", "1");
    int sm_major = 0;
    using Geometry = std::array<int, 3>;
    using Signature = std::tuple<std::array<std::size_t, 4>, std::size_t, std::size_t,
                                 Geometry, Geometry, Geometry, Geometry, bool, bool>;
    using Ranking = std::vector<std::pair<int, std::size_t>>;
    std::map<Signature, Ranking> rankings;
    std::size_t reused = 0;
    // Cached precomputed RoPE (cos, sin) tables keyed by (freq_ptr, heads, pairs, gd, gh, gw).
    using RopeKey = std::tuple<const void*, std::size_t, std::size_t, std::size_t, std::size_t, std::size_t>;
    std::map<RopeKey, std::shared_ptr<void>> rope_cache;

    CudaExec(int index, bool bf16)
        : device(index), share_algorithms(bf16 && setting("SPREZZATURA_NN_ALGORITHMS", "shared")) {
        cuda(cudaSetDevice(index), "select the device");
        cudaDeviceProp prop{};
        cuda(cudaGetDeviceProperties(&prop, index), "read device properties");
        sm_major = prop.major;
        cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
        active_nn_stream = stream;
        try {
            dnn(cudnnCreate(&dnn_handle), "start");
            dnn(cudnnSetStream(dnn_handle, stream), "set stream");
            blas(cublasCreate(&blas_handle), "start");
            blas(cublasSetStream(blas_handle, stream), "set stream");
            blas(cublasLtCreate(&lt_handle), "start lt");
            if (tf32) blas(cublasSetMathMode(blas_handle, CUBLAS_TF32_TENSOR_OP_MATH), "math mode");
        } catch (...) {
            if (lt_handle) cublasLtDestroy(lt_handle);
            if (blas_handle) cublasDestroy(blas_handle);
            if (dnn_handle) cudnnDestroy(dnn_handle);
            if (stream) cudaStreamDestroy(stream);
            active_nn_stream = nullptr;
            throw;
        }
    }
    CudaExec(const CudaExec&) = delete;
    CudaExec& operator=(const CudaExec&) = delete;
    CudaExec(CudaExec&&) = delete;
    CudaExec& operator=(CudaExec&&) = delete;
    ~CudaExec() {
        if (!rankings.empty() && profile)
            log_msg(LogLevel::info, "nn.cuda",
                    "sprezzatura-nn cuDNN BF16 searches " + std::to_string(rankings.size()) +
                    " reused " + std::to_string(reused));
        if (stream) cudaStreamSynchronize(stream);
        rope_cache.clear();
        workspace.reset();
        if (lt_handle) cublasLtDestroy(lt_handle);
        if (blas_handle) cublasDestroy(blas_handle);
        if (dnn_handle) cudnnDestroy(dnn_handle);
        if (stream) cudaStreamDestroy(stream);
        if (active_nn_stream == stream) active_nn_stream = nullptr;
    }

    std::shared_ptr<void> allocate(std::size_t bytes) { return pooled(pool, bytes); }
    void copy_device(void* dst, const void* src, std::size_t bytes) {
        if (bytes) cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream), "device copy");
    }

    template<class F> void run(std::size_t count, const F& kernel) const {
        if (!count) return;
        const unsigned block = 256;
        if constexpr (std::is_same_v<F, op::Filter<float>> || std::is_same_v<F, op::Filter<double>>) {
            using T = typename std::conditional_t<std::is_same_v<F, op::Filter<float>>, float, double>;
            const std::size_t v = kernel.d * kernel.h * kernel.w;
            const std::size_t kcnt = (v > 0) ? (count / v) : 0;
            if (kernel.radius >= 1 && kernel.radius <= 16 && kcnt >= 1 && kcnt <= 65535 &&
                kernel.w <= 65535 && kernel.h <= 65535 && kernel.d <= 65535) {
                if (kernel.axis == 2) {
                    const dim3 gr(unsigned((kernel.w + block - 1)/block), unsigned(kernel.h), unsigned(kcnt*kernel.d));
                    const std::size_t smem = (block + std::size_t(2*kernel.radius)) * sizeof(T);
                    if (kcnt * kernel.d <= 65535) {
                        filter_x_smem_kernel<T><<<gr, block, smem, stream>>>(
                            kernel.source, kernel.out, kernel.d, kernel.h, kernel.w,
                            kernel.radius, kernel.kernel, kernel.nearest);
                        cuda(cudaGetLastError(), "filter x smem");
                        return;
                    }
                } else if (kernel.axis == 1) {
                    const dim3 bl(32, 8);
                    const dim3 gr(unsigned((kernel.w + 31)/32), unsigned((kernel.h + 7)/8), unsigned(kcnt*kernel.d));
                    const std::size_t smem = 32u * (8u + std::size_t(2*kernel.radius)) * sizeof(T);
                    if (kcnt * kernel.d <= 65535) {
                        filter_y_smem_kernel<T><<<gr, bl, smem, stream>>>(
                            kernel.source, kernel.out, kernel.d, kernel.h, kernel.w,
                            kernel.radius, kernel.kernel, kernel.nearest);
                        cuda(cudaGetLastError(), "filter y smem");
                        return;
                    }
                } else if (kernel.axis == 0) {
                    const std::size_t plane = kernel.h * kernel.w;
                    const dim3 gr(unsigned((plane + block - 1)/block), unsigned(kernel.d), unsigned(kcnt));
                    filter_z_kernel<T><<<gr, block, 0, stream>>>(
                        kernel.source, kernel.out, kernel.d, kernel.h, kernel.w,
                        kernel.radius, kernel.kernel, kernel.nearest);
                    cuda(cudaGetLastError(), "filter z");
                    return;
                }
            }
        }
        if constexpr (std::is_same_v<F, op::CopyChannels>) {
            const auto from = kernel.from.c*kernel.from.v;
            if (kernel.x.half && kernel.y.half && !kernel.from.last && !kernel.to.last &&
                from >= block && count/from <= 65535 && from <= 0x7fffffffu) {
                const auto grid = dim3(unsigned((from+block-1)/block), unsigned(count/from));
                copy_planes<<<grid, block, 0, stream>>>(kernel, from, kernel.to.c*kernel.to.v, kernel.offset*kernel.to.v);
                cuda(cudaGetLastError(), "copy BF16 channels");
                return;
            }
        }
        if constexpr (std::is_same_v<F, op::Normalise>) {
            if (kernel.x.half && kernel.map.last) {
                const std::size_t blocks = (count + block - 1) / block;
                normalise_last_bf16<<<unsigned(blocks), block, 0, stream>>>(
                    kernel, count, unsigned(kernel.map.c), unsigned(kernel.map.c / kernel.groups));
                cuda(cudaGetLastError(), "normalise NDHWC BF16");
                return;
            }
        }
        if constexpr (std::is_same_v<F, op::AddBias>) {
            if (kernel.x.half && kernel.map.last) {
                const std::size_t blocks = (count + block - 1) / block;
                add_bias_last_bf16<<<unsigned(blocks), block, 0, stream>>>(
                    static_cast<std::uint16_t*>(kernel.x.data), count, kernel.map.c, kernel.bias);
                cuda(cudaGetLastError(), "add bias NDHWC BF16");
                return;
            }
        }
        if constexpr (std::is_same_v<F, op::Normalise> || std::is_same_v<F, op::AddBias>) {
            const auto v = kernel.map.v;
            if (kernel.x.half && !kernel.map.last && v >= block && count/v <= 65535 && v <= 0x7fffffffu) {
                const auto planes = unsigned(count/v);
                const auto tiles = unsigned((v+block-1)/block);
                unsigned width = 1;
                if constexpr (std::is_same_v<F, op::Normalise>) width = unsigned(kernel.map.c/kernel.groups);
                channel_tile<<<dim3(tiles, planes), block, 0, stream>>>(kernel, unsigned(kernel.map.c), width);
                cuda(cudaGetLastError(), "launch a channel tile");
                return;
            }
        }
        if constexpr (std::is_same_v<F, op::ChannelNorm>) {
            const std::size_t n_samples = (kernel.map.v > 0) ? (count / kernel.map.v) : 0;
            if (n_samples >= 1 && n_samples <= 65535 && kernel.map.c >= 32) {
                constexpr unsigned warps = 8;
                const unsigned gr_x = unsigned((kernel.map.v + warps - 1) / warps);
                if (kernel.map.last) {
                    channel_norm_last_kernel<<<dim3(gr_x, unsigned(n_samples)), warps*32, 0, stream>>>(
                        kernel.x, kernel.out, kernel.map, kernel.weight, kernel.bias,
                        kernel.eps, kernel.act, kernel.residual);
                    cuda(cudaGetLastError(), "channel norm NDHWC warp");
                    return;
                } else if (kernel.map.v <= 65536) {
                    channel_norm_first_warp_kernel<<<dim3(gr_x, unsigned(n_samples)), warps*32, 0, stream>>>(
                        kernel.x, kernel.out, kernel.map, kernel.weight, kernel.bias,
                        kernel.eps, kernel.act, kernel.residual);
                    cuda(cudaGetLastError(), "channel norm NCDHW warp");
                    return;
                }
            }
        }
        const std::size_t blocks = (count+block-1)/block;
        need(blocks <= 0x7fffffffu, "too many items for one kernel");
        each<F><<<unsigned(blocks), block, 0, stream>>>(kernel, count);
        cuda(cudaGetLastError(), "launch a kernel");
    }

    void write(void* target, const void* host, std::size_t bytes) {
        if (!bytes) return;
        if (bytes <= PinnedStage::kCap) {
            if (unsigned char* p = pinned.ensure(bytes)) {
                std::memcpy(p, host, bytes);
                cuda(cudaMemcpyAsync(target, p, bytes, cudaMemcpyHostToDevice, stream), "copy to the device");
                cuda(cudaStreamSynchronize(stream), "sync pinned H2D");
                return;
            }
        }
        cuda(cudaMemcpyAsync(target, host, bytes, cudaMemcpyHostToDevice, stream), "copy to the device");
        cuda(cudaStreamSynchronize(stream), "sync H2D");
    }
    void read(void* host, const void* source, std::size_t bytes) {
        if (!bytes) return;
        if (bytes <= PinnedStage::kCap) {
            if (unsigned char* p = pinned.ensure(bytes)) {
                cuda(cudaMemcpyAsync(p, source, bytes, cudaMemcpyDeviceToHost, stream), "copy from the device");
                cuda(cudaStreamSynchronize(stream), "sync pinned D2H");
                std::memcpy(host, p, bytes);
                return;
            }
        }
        cuda(cudaMemcpyAsync(host, source, bytes, cudaMemcpyDeviceToHost, stream), "copy from the device");
        cuda(cudaStreamSynchronize(stream), "sync D2H");
    }
    void wait() { cuda(cudaStreamSynchronize(stream), "synchronize"); }

    static std::size_t moment_chunks(std::size_t count) {
        const std::size_t per_block = std::size_t(MOMENT_THREADS)*16;
        return std::clamp<std::size_t>((count+per_block-1)/per_block, 1, 1024);
    }
    void moments(op::Span x, op::Map map, std::size_t samples, std::size_t groups, std::size_t chunks,
                 double* partial) const {
        need(samples*groups <= 65535, "too many normalisation groups for one kernel");
        if (x.half) {
            group_moments<true><<<dim3(unsigned(chunks), unsigned(samples*groups)), MOMENT_THREADS, 0, stream>>>(
                x, map, groups, partial);
        } else {
            group_moments<false><<<dim3(unsigned(chunks), unsigned(samples*groups)), MOMENT_THREADS, 0, stream>>>(
                x, map, groups, partial);
        }
        cuda(cudaGetLastError(), "launch moments kernel");
    }

    const float* rope_table(const void* freq_ptr, std::size_t heads, std::size_t pairs,
                            std::size_t gd, std::size_t gh, std::size_t gw) {
        const std::size_t cells = gd * gh * gw;
        if (!freq_ptr || !heads || !pairs || !cells) return nullptr;
        const RopeKey key{freq_ptr, heads, pairs, gd, gh, gw};
        if (const auto it = rope_cache.find(key); it != rope_cache.end())
            return static_cast<const float*>(it->second.get());
        const std::size_t total = cells * heads * pairs;
        auto buf = allocate(2 * total * sizeof(float));
        const unsigned blocks = unsigned((total + 255) / 256);
        precompute_rope_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<const float*>(freq_ptr), heads, pairs, gd, gh, gw, static_cast<float*>(buf.get()));
        cuda(cudaGetLastError(), "precompute RoPE table");
        rope_cache.emplace(key, buf);
        return static_cast<const float*>(buf.get());
    }

    void split_heads_bf16(op::Span x, op::Map map, std::size_t heads, std::size_t width, std::size_t prefix,
                          std::size_t gd, std::size_t gh, std::size_t gw,
                          const float* qw, const float* kw, const float* freq, const float* rope_cs,
                          float eps, void* q, void* k, void* v, std::size_t rows) const {
        if (!rows) return;
        const unsigned blocks = unsigned((rows + 255) / 256);
        split_heads_bf16_kernel<<<blocks, 256, 0, stream>>>(
            x, map, heads, width, prefix, gd, gh, gw, qw, kw, freq, rope_cs, eps,
            static_cast<std::uint16_t*>(q), static_cast<std::uint16_t*>(k),
            static_cast<std::uint16_t*>(v), rows);
        cuda(cudaGetLastError(), "split_heads_bf16");
    }

    void join_fused_bf16(const void* rows, op::Span y, op::Map map,
                         std::size_t heads, std::size_t width, std::size_t total) const {
        if (!total) return;
        const unsigned blocks = unsigned((total + 255) / 256);
        join_fused_bf16_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<const std::uint16_t*>(rows), y, map, heads, width, total);
        cuda(cudaGetLastError(), "join_fused_bf16");
    }

    void compact_u8(const std::uint8_t* mask, std::size_t count, Buffer& out_idx, std::size_t& out_count) {
        const std::size_t blocks = (count + 255) / 256;
        if (!blocks) {
            out_count = 0;
            out_idx = {allocate(sizeof(std::uint32_t)), 0};
            return;
        }
        auto block_counts = allocate(blocks * sizeof(unsigned int));
        auto block_offsets = allocate(blocks * sizeof(unsigned int));
        auto total_buf = allocate(sizeof(unsigned int));
        auto idx_buf = allocate(std::max<std::size_t>(count, 1) * sizeof(std::uint32_t));
        compact_count_blocks_kernel<<<unsigned(blocks), 256, 0, stream>>>(
            mask, count, static_cast<unsigned int*>(block_counts.get()));
        cuda(cudaGetLastError(), "compact_count_blocks");
        compact_scan_blocks_kernel<<<1, 256, 0, stream>>>(
            static_cast<const unsigned int*>(block_counts.get()),
            static_cast<unsigned int*>(block_offsets.get()),
            blocks, static_cast<unsigned int*>(total_buf.get()));
        cuda(cudaGetLastError(), "compact_scan_blocks");
        compact_scatter_blocks_kernel<<<unsigned(blocks), 256, 0, stream>>>(
            mask, count, static_cast<const unsigned int*>(block_offsets.get()),
            static_cast<std::uint32_t*>(idx_buf.get()));
        cuda(cudaGetLastError(), "compact_scatter_blocks");
        unsigned int h_cnt = 0;
        cuda(cudaMemcpyAsync(&h_cnt, total_buf.get(), sizeof(unsigned int), cudaMemcpyDeviceToHost, stream),
             "read compact count");
        cuda(cudaStreamSynchronize(stream), "sync compact count");
        out_count = std::size_t(h_cnt);
        out_idx = {std::move(idx_buf), out_count};
    }

    bool project_gemm(const Tensor& x, const float* weight, const float* bias,
                      std::size_t out_c, Tensor& y) {
        const auto& s = x.shape;
        const std::size_t v = s.voxels(), k = s.c, m = out_c;
        if (v >= (std::size_t(1) << 31) || s.n >= (std::size_t(1) << 31) || !v || !k || !m) return false;
        const float one = 1.f, zero = 0.f;
        if (!x.half && !x.last) {
            // y[n][m, v] (row-major) = W[m, k] * x[n][k, v]
            // col-major: y^T[v, m] = x^T[v, k] * W^T[k, m]
            if (cublasSgemmStridedBatched(blas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                          int(v), int(m), int(k), &one,
                                          static_cast<const float*>(x.data.get()), int(v), static_cast<long long>(k*v),
                                          weight, int(k), 0, &zero,
                                          static_cast<float*>(y.data.get()), int(v), static_cast<long long>(m*v),
                                          int(s.n)) != CUBLAS_STATUS_SUCCESS) return false;
            if (bias)
                run(y.shape.count(), op::AddBias{{y.data.get(), false}, {m, v, false}, bias});
            return true;
        }
        return false;
    }

    void align_phase_gpu(Tensor& full_phase, Tensor& coarse_phase, const Tensor& band) {
        const auto& s = full_phase.shape;
        const std::size_t length = 4096, chunks = (s.voxels() + length - 1) / length;
        auto partial = allocate(3 * s.n * chunks * sizeof(double));
        auto offsets = allocate(s.n * sizeof(float));
        run(s.n * chunks, op::PhaseSums{{full_phase.data.get(), full_phase.half},
                                        {band.data.get(), band.half},
                                        {full_phase.shape.c, full_phase.shape.voxels(), full_phase.last},
                                        {band.shape.c, band.shape.voxels(), band.last},
                                        chunks, length, static_cast<double*>(partial.get())});
        phase_shift_from_sums_kernel<<<unsigned((s.n + 63)/64), 64, 0, stream>>>(
            static_cast<const double*>(partial.get()), chunks, s.n, static_cast<float*>(offsets.get()));
        cuda(cudaGetLastError(), "phase_shift_from_sums");
        run(full_phase.shape.count(), op::Shift{{full_phase.data.get(), full_phase.half},
                                                {full_phase.shape.c, full_phase.shape.voxels(), full_phase.last},
                                                static_cast<const float*>(offsets.get()), false});
        run(coarse_phase.shape.count(), op::Shift{{coarse_phase.data.get(), coarse_phase.half},
                                                  {coarse_phase.shape.c, coarse_phase.shape.voxels(), coarse_phase.last},
                                                  static_cast<const float*>(offsets.get()), false});
    }

    Tensor refinement_input_gpu(const Tensor& feat, const Tensor& ct, const Tensor& raw_ct,
                                const Tensor& base, const Tensor& band, const Tensor& coarse,
                                std::size_t grid, const Buffer& cue_w, const Buffer& cue_b,
                                std::size_t cues) {
        const auto& s = feat.shape;
        const std::size_t v = s.voxels(), cells = grid*grid*grid;
        const std::size_t quantities = 13 + 2*s.c, width = 20 + 3*cues;
        auto cosine = allocate(s.n * v * sizeof(float));
        auto sine = allocate(s.n * v * sizeof(float));
        auto pooled_buf = allocate(s.n * quantities * cells * sizeof(float));
        auto area_buf = allocate(s.n * coarse.shape.c * cells * sizeof(float));
        run(s.n * v, op::Carrier{{base.data.get(), base.half},
                                 {base.shape.c, base.shape.voxels(), base.last},
                                 static_cast<float*>(cosine.get()), static_cast<float*>(sine.get())});
        run(s.n * quantities * cells,
            op::PhasorPool{{feat.data.get(), feat.half}, {ct.data.get(), ct.half},
                           {raw_ct.data.get(), raw_ct.half}, {band.data.get(), band.half},
                           {feat.shape.c, feat.shape.voxels(), feat.last},
                           {ct.shape.c, ct.shape.voxels(), ct.last},
                           {raw_ct.shape.c, raw_ct.shape.voxels(), raw_ct.last},
                           {band.shape.c, band.shape.voxels(), band.last},
                           static_cast<const float*>(cosine.get()), static_cast<const float*>(sine.get()),
                           s.d, grid, static_cast<float*>(pooled_buf.get())});
        run(s.n * coarse.shape.c * cells,
            op::AreaPool{{coarse.data.get(), coarse.half},
                         {coarse.shape.c, coarse.shape.voxels(), coarse.last},
                         coarse.shape.d, coarse.shape.h, coarse.shape.w,
                         grid, grid, grid, static_cast<float*>(area_buf.get())});
        Tensor out{{s.n, width, grid, grid, grid}, allocate(s.n * width * cells * sizeof(float)), false, false};
        const unsigned blocks = unsigned((s.n * cells + 255) / 256);
        refinement_input_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<const float*>(pooled_buf.get()), static_cast<const float*>(area_buf.get()),
            static_cast<const float*>(cue_w.data.get()), static_cast<const float*>(cue_b.data.get()),
            s.n, grid, s.c, cues, static_cast<float*>(out.data.get()));
        cuda(cudaGetLastError(), "refinement_input_gpu");
        return out;
    }

    Tensor refine_knots_gpu(const Tensor& raw_knots, float turns,
                            std::array<std::size_t, 3> half_sz, std::array<std::size_t, 3> full_sz) {
        const auto& s = raw_knots.shape;
        const std::size_t g = s.d, count = s.count();
        auto buf_a = allocate(count * sizeof(float));
        auto buf_b = allocate(count * sizeof(float));
        const unsigned bl = unsigned((count + 255) / 256);
        tanh_scale_kernel<<<bl, 256, 0, stream>>>(
            static_cast<const float*>(raw_knots.data.get()), static_cast<float*>(buf_a.get()), count, turns);
        bspline_axis_kernel<<<bl, 256, 0, stream>>>(
            static_cast<const float*>(buf_a.get()), static_cast<float*>(buf_b.get()), s.n, g, 0);
        bspline_axis_kernel<<<bl, 256, 0, stream>>>(
            static_cast<const float*>(buf_b.get()), static_cast<float*>(buf_a.get()), s.n, g, 1);
        bspline_axis_kernel<<<bl, 256, 0, stream>>>(
            static_cast<const float*>(buf_a.get()), static_cast<float*>(buf_b.get()), s.n, g, 2);
        cuda(cudaGetLastError(), "bspline smooth");
        const Shape hshape{s.n, 1, half_sz[0], half_sz[1], half_sz[2]};
        const Shape fshape{s.n, 1, full_sz[0], full_sz[1], full_sz[2]};
        Tensor mid{hshape, allocate(hshape.count() * sizeof(float)), false, false};
        run(hshape.count(), op::Resize{{buf_b.get(), false}, {mid.data.get(), false},
                                       {1, g*g*g, false}, {1, hshape.voxels(), false},
                                       g, g, g, half_sz[0], half_sz[1], half_sz[2]});
        Tensor out{fshape, allocate(fshape.count() * sizeof(float)), false, false};
        run(fshape.count(), op::Resize{{mid.data.get(), false}, {out.data.get(), false},
                                       {1, hshape.voxels(), false}, {1, fshape.voxels(), false},
                                       half_sz[0], half_sz[1], half_sz[2], full_sz[0], full_sz[1], full_sz[2]});
        return out;
    }

    WindingNodes winding_nodes_gpu(const Tensor& band, const Tensor& normal, const Tensor& phase,
                                   const Tensor& embedding, std::size_t sample, std::array<std::size_t, 3> shape,
                                   const std::uint8_t* ct, const Tensor* ct_dev, std::size_t ratio,
                                   double spacing, int invalid) {
        const auto& p = band.shape;
        const std::size_t v = shape[0]*shape[1]*shape[2];
        const op::Window win{sample, shape[0], shape[1], shape[2], p.h, p.w};
        std::shared_ptr<void> mask_buf;
        const std::uint8_t* mask = nullptr;
        if (invalid >= 0 && (ct_dev || ct)) {
            mask_buf = allocate(v);
            if (ct_dev && ct_dev->shape.d == shape[0] && ct_dev->shape.h == shape[1] && ct_dev->shape.w == shape[2]) {
                bytes_from_span_u8_kernel<<<unsigned((v+255)/256), 256, 0, stream>>>(
                    {ct_dev->data.get(), ct_dev->half},
                    {ct_dev->shape.c, ct_dev->shape.voxels(), ct_dev->last},
                    sample, v, static_cast<std::uint8_t*>(mask_buf.get()));
                cuda(cudaGetLastError(), "extract resident CT mask");
            } else {
                write(mask_buf.get(), ct, v);
            }
            mask = static_cast<const std::uint8_t*>(mask_buf.get());
        }
        auto grad_f64 = allocate(3 * v * sizeof(double));
        auto grad_f32 = allocate(3 * v * sizeof(float));
        auto smooth_f32 = allocate(3 * v * sizeof(float));
        auto scratch_f32 = allocate(3 * v * sizeof(float));
        phase_grad_f32_kernel<<<unsigned((v+255)/256), 256, 0, stream>>>(
            {phase.data.get(), phase.half}, {phase.shape.c, phase.shape.voxels(), phase.last},
            win, spacing, spacing, spacing,
            static_cast<double*>(grad_f64.get()), static_cast<float*>(grad_f32.get()));
        cuda(cudaGetLastError(), "phase_grad_f32");
        // scipy.ndimage.gaussian_filter(sigma=1, mode="nearest") in FP32 (avoids 64x FP64 ALU bottleneck).
        std::vector<float> kernel(9);
        double sum = 0.;
        for (std::size_t idx = 0; idx < 9; ++idx) {
            const int k = int(idx) - 4;
            sum += std::exp(-.5 * double(k) * double(k));
        }
        for (std::size_t idx = 0; idx < 9; ++idx) {
            const int k = int(idx) - 4;
            kernel[idx] = float(std::exp(-.5 * double(k) * double(k)) / sum);
        }
        auto kw_buf = allocate(9 * sizeof(float));
        write(kw_buf.get(), kernel.data(), 9 * sizeof(float));
        const float* kw = static_cast<const float*>(kw_buf.get());
        run(3*v, op::Filter<float>{static_cast<const float*>(grad_f32.get()),
                                   static_cast<float*>(smooth_f32.get()),
                                   shape[0], shape[1], shape[2], 0, 4, kw, true});
        run(3*v, op::Filter<float>{static_cast<const float*>(smooth_f32.get()),
                                   static_cast<float*>(scratch_f32.get()),
                                   shape[0], shape[1], shape[2], 1, 4, kw, true});
        run(3*v, op::Filter<float>{static_cast<const float*>(scratch_f32.get()),
                                   static_cast<float*>(smooth_f32.get()),
                                   shape[0], shape[1], shape[2], 2, 4, kw, true});
        scratch_f32.reset();
        grad_f32.reset();

        const std::size_t length = 4096, chunks = (v + length - 1) / length;
        auto partial = allocate(chunks * sizeof(double));
        auto sign_dev = allocate(sizeof(double));
        agreement_f32_kernel<<<unsigned((chunks+255)/256), 256, 0, stream>>>(
            {band.data.get(), band.half}, {normal.data.get(), normal.half},
            {band.shape.c, band.shape.voxels(), band.last},
            {normal.shape.c, normal.shape.voxels(), normal.last},
            win, mask, invalid, static_cast<const float*>(smooth_f32.get()),
            length, static_cast<double*>(partial.get()));
        reduce_sign_kernel<<<1, 256, 0, stream>>>(
            static_cast<const double*>(partial.get()), chunks, static_cast<double*>(sign_dev.get()));
        cuda(cudaGetLastError(), "agreement + reduce_sign");

        WindingNodes out;
        for (int a = 0; a < 3; ++a) out.nodes[std::size_t(a)] = (shape[std::size_t(a)] + ratio - 1) / ratio;
        const std::size_t nodes = out.nodes[0]*out.nodes[1]*out.nodes[2], channels = embedding.shape.c;
        out.channels = channels;
        auto prob = allocate(nodes * sizeof(float));
        auto aligned = allocate(3 * nodes * sizeof(float));
        auto node_ph = allocate(nodes * sizeof(float));
        auto node_grad = allocate(3 * nodes * sizeof(double));
        auto node_emb = allocate(std::max<std::size_t>(nodes * channels, 1) * sizeof(std::uint16_t));
        auto bad_flag = allocate(sizeof(unsigned int));
        cuda(cudaMemsetAsync(bad_flag.get(), 0, sizeof(unsigned int), stream), "zero bad_flag");

        op::FieldNode fn{};
        fn.band = {band.data.get(), band.half};
        fn.normal = {normal.data.get(), normal.half};
        fn.phase = {phase.data.get(), phase.half};
        fn.embedding = {embedding.data.get(), embedding.half};
        fn.band_map = {band.shape.c, band.shape.voxels(), band.last};
        fn.normal_map = {normal.shape.c, normal.shape.voxels(), normal.last};
        fn.phase_map = {phase.shape.c, phase.shape.voxels(), phase.last};
        fn.embedding_map = {embedding.shape.c, embedding.shape.voxels(), embedding.last};
        fn.win = win;
        fn.ct = mask;
        fn.invalid = invalid;
        fn.gradient = static_cast<const double*>(grad_f64.get());
        fn.smooth = nullptr;
        fn.fallback = 1.;
        fn.ratio = ratio;
        fn.nh = out.nodes[1];
        fn.nw = out.nodes[2];
        fn.ed = embedding.shape.d;
        fn.eh = embedding.shape.h;
        fn.ew = embedding.shape.w;
        fn.pd = p.d;
        fn.probability = static_cast<float*>(prob.get());
        fn.aligned = static_cast<float*>(aligned.get());
        fn.node_phase = static_cast<float*>(node_ph.get());
        fn.node_gradient = static_cast<double*>(node_grad.get());
        fn.node_embedding = static_cast<std::uint16_t*>(node_emb.get());
        fn.fallback_sign_ptr = static_cast<const double*>(sign_dev.get());
        fn.smooth_f32 = static_cast<const float*>(smooth_f32.get());
        fn.nonfinite_flag = static_cast<unsigned int*>(bad_flag.get());
        run(nodes, fn);

        out.surface_prob.resize(nodes);
        out.normal_xyz.resize(3 * nodes);
        out.phase.resize(nodes);
        out.grad_phi_xyz.resize(3 * nodes);
        out.embedding.resize(nodes * channels);
        unsigned int h_bad = 0;
        cuda(cudaMemcpyAsync(out.surface_prob.data(), prob.get(), nodes * sizeof(float), cudaMemcpyDeviceToHost, stream), "read prob");
        cuda(cudaMemcpyAsync(out.normal_xyz.data(), aligned.get(), 3 * nodes * sizeof(float), cudaMemcpyDeviceToHost, stream), "read normal");
        cuda(cudaMemcpyAsync(out.phase.data(), node_ph.get(), nodes * sizeof(float), cudaMemcpyDeviceToHost, stream), "read phase");
        cuda(cudaMemcpyAsync(out.grad_phi_xyz.data(), node_grad.get(), 3 * nodes * sizeof(double), cudaMemcpyDeviceToHost, stream), "read grad");
        if (channels)
            cuda(cudaMemcpyAsync(out.embedding.data(), node_emb.get(), nodes * channels * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, stream), "read emb");
        cuda(cudaMemcpyAsync(&h_bad, bad_flag.get(), sizeof(unsigned int), cudaMemcpyDeviceToHost, stream), "read bad_flag");
        cuda(cudaStreamSynchronize(stream), "sync winding_nodes");
        out.finite = (h_bad == 0);
        return out;
    }

    std::string describe() const {
        cudaDeviceProp properties{};
        int driver = 0, runtime = 0, cublas = 0;
        cuda(cudaGetDeviceProperties(&properties, device), "read the backend device");
        cuda(cudaDriverGetVersion(&driver), "read the driver version");
        cuda(cudaRuntimeGetVersion(&runtime), "read the runtime version");
        blas(cublasGetVersion(blas_handle, &cublas), "read the library version");
        return std::string("cuda:") + std::to_string(device) + " " + properties.name +
               ", driver API " + std::to_string(driver) + ", runtime " + std::to_string(runtime) +
               ", cuBLAS " + std::to_string(cublas) + ", cuDNN " +
               std::to_string(cudnnGetVersion()) + (heuristic ? ", heuristic algorithms" :
                                                  share_algorithms ? ", shared measured algorithms" : ", measured algorithms") +
               (tf32 ? ", TF32 allowed" : ", TF32 off");
    }

    std::shared_ptr<void> convolution(const Layer& layer, const Array& weight, const Array* bias, bool half,
                                      bool last) {
        auto state = std::make_shared<Convolution>();
        state->pool = pool;
        const std::size_t outer = weight.shape[0], inner = weight.shape[1];
        const std::size_t taps = weight.shape[2]*weight.shape[3]*weight.shape[4];
        std::vector<float> ordered(weight.data.size());
        for (std::size_t k = 0; k < outer; ++k)
            for (std::size_t c = 0; c < inner; ++c)
                for (std::size_t t = 0; t < taps; ++t)
                    ordered[last ? (k*taps+t)*inner+c : (k*inner+c)*taps+t] = weight.data[(k*inner+c)*taps+t];
        if (half) {
            std::vector<std::uint16_t> narrow(ordered.size());
            for (std::size_t i = 0; i < ordered.size(); ++i) narrow[i] = op::to_bf16(ordered[i]);
            state->weight = allocate(narrow.size()*2);
            write(state->weight.get(), narrow.data(), narrow.size()*2);
        } else {
            state->weight = allocate(ordered.size()*4);
            write(state->weight.get(), ordered.data(), ordered.size()*4);
        }
        if (bias) {
            state->bias = allocate(bias->data.size()*4);
            write(state->bias.get(), bias->data.data(), bias->data.size()*4);
            if (half) {
                std::vector<std::uint16_t> bn(bias->data.size());
                for (std::size_t i = 0; i < bias->data.size(); ++i) bn[i] = op::to_bf16(bias->data[i]);
                state->bias_half = allocate(bn.size()*2);
                write(state->bias_half.get(), bn.data(), bn.size()*2);
            }
        }
        const cudnnDataType_t type = half ? CUDNN_DATA_BFLOAT16 : CUDNN_DATA_FLOAT;
        dnn(cudnnCreateFilterDescriptor(&state->filter), "filter");
        const int dims[5]{int(outer), int(inner), layer.kernel[0], layer.kernel[1], layer.kernel[2]};
        dnn(cudnnSetFilterNdDescriptor(state->filter, type, last ? CUDNN_TENSOR_NHWC : CUDNN_TENSOR_NCHW, 5, dims),
            "filter");
        dnn(cudnnCreateConvolutionDescriptor(&state->conv), "convolution");
        dnn(cudnnSetConvolutionNdDescriptor(state->conv, 3, layer.pad.data(), layer.stride.data(),
                                            layer.dilation.data(), CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT),
            "convolution");
        dnn(cudnnSetConvolutionMathType(state->conv, half ? CUDNN_TENSOR_OP_MATH : tf32 ? CUDNN_DEFAULT_MATH : CUDNN_FMA_MATH),
            "math type");
        return state;
    }

    static void describe_tensor(cudnnTensorDescriptor_t descriptor, const Tensor& x) {
        const auto& s = x.shape;
        const int dims[5]{int(s.n), int(s.c), int(s.d), int(s.h), int(s.w)};
        const int c = int(s.c), d = int(s.d), h = int(s.h), w = int(s.w);
        const int first[5]{c*d*h*w, d*h*w, h*w, w, 1}, final[5]{c*d*h*w, 1, h*w*c, w*c, c};
        dnn(cudnnSetTensorNdDescriptor(descriptor, x.half ? CUDNN_DATA_BFLOAT16 : CUDNN_DATA_FLOAT, 5, dims,
                                       x.last ? final : first), "tensor");
    }

    bool pointwise_gemm = !setting("SPREZZATURA_NN_POINTWISE", "cudnn");
    static bool pointwise(const Layer& layer) {
        for (int a = 0; a < 3; ++a)
            if (layer.kernel[a] != 1 || layer.stride[a] != 1 || layer.pad[a] || layer.dilation[a] != 1) return false;
        return !layer.transposed;
    }

    bool try_pointwise_lt_bias(const Layer& layer, Convolution& state, const Tensor& x, Tensor& y) {
        if (!use_lt_bias || !state.bias || !x.last || x.shape.n == 0) return false;
        const std::size_t m = layer.out, k = layer.in, nv = x.shape.n * x.shape.voxels();
        if (!m || !k || !nv) return false;
        const auto key = std::make_tuple(m, nv, k, x.half, x.last);
        auto it = state.lt_bias_plans.find(key);
        if (it == state.lt_bias_plans.end()) {
            LtBiasPlan lp;
            const auto dt = x.half ? CUDA_R_16BF : CUDA_R_32F;
            const auto trans_t = CUBLAS_OP_T, trans_n = CUBLAS_OP_N;
            const auto epi = CUBLASLT_EPILOGUE_BIAS;
            const void* bptr = x.half ? state.bias_half.get() : state.bias.get();
            const std::size_t ws_lim = 32u << 20;
            cublasLtMatmulPreference_t pref = nullptr;
            if (bptr &&
                cublasLtMatmulDescCreate(&lp.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulDescSetAttribute(lp.op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulDescSetAttribute(lp.op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulDescSetAttribute(lp.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulDescSetAttribute(lp.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bptr, sizeof(bptr)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&lp.a, dt, k, m, int64_t(k)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&lp.b, dt, k, nv, int64_t(k)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&lp.c, dt, m, nv, int64_t(m)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_lim, sizeof(ws_lim)) == CUBLAS_STATUS_SUCCESS) {
                int found = 0;
                if (cublasLtMatmulAlgoGetHeuristic(lt_handle, lp.op, lp.a, lp.b, lp.c, lp.c, pref, 1, &lp.algo, &found) == CUBLAS_STATUS_SUCCESS &&
                    found == 1 && lp.algo.state == CUBLAS_STATUS_SUCCESS) {
                    lp.valid = true;
                }
            }
            if (pref) cublasLtMatmulPreferenceDestroy(pref);
            if (state.lt_bias_plans.size() >= 8) state.lt_bias_plans.erase(state.lt_bias_plans.begin());
            it = state.lt_bias_plans.emplace(key, std::move(lp)).first;
        }
        LtBiasPlan& lp = it->second;
        if (!lp.valid) return false;
        if (lp.algo.workspaceSize > workspace_bytes) {
            wait();
            workspace.reset();
            workspace_bytes = 0;
            workspace = allocate(lp.algo.workspaceSize);
            workspace_bytes = Pool::size_class(lp.algo.workspaceSize);
        }
        const float one = 1.f, zero = 0.f;
        const auto st = cublasLtMatmul(lt_handle, lp.op, &one, state.weight.get(), lp.a,
                                       x.data.get(), lp.b, &zero, y.data.get(), lp.c,
                                       y.data.get(), lp.c, &lp.algo.algo,
                                       workspace.get(), workspace_bytes, stream);
        if (st != CUBLAS_STATUS_SUCCESS) {
            lp.valid = false;
            return false;
        }
        return true;
    }

    void pointwise_product(const Layer& layer, Convolution& state, const Tensor& x, Tensor& y) {
        const auto& s = x.shape;
        const std::size_t v = s.voxels(), k = layer.in, m = layer.out;
        need(v < (std::size_t(1) << 31) && s.n < (std::size_t(1) << 31), "a tensor is too large for cuBLAS");
        if (try_pointwise_lt_bias(layer, state, x, y)) return;
        const cudaDataType_t type = x.half ? CUDA_R_16BF : CUDA_R_32F;
        const float one = 1, zero = 0;
        if (x.last) {
            blas(cublasGemmEx(blas_handle, CUBLAS_OP_T, CUBLAS_OP_N, int(m), int(s.n*v), int(k), &one,
                              state.weight.get(), type, int(k), x.data.get(), type, int(k), &zero, y.data.get(), type,
                              int(m), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                 "pointwise convolution");
        } else {
            blas(cublasGemmStridedBatchedEx(blas_handle, CUBLAS_OP_N, CUBLAS_OP_N, int(v), int(m), int(k), &one,
                                            x.data.get(), type, int(v), (long long)(k*v), state.weight.get(), type,
                                            int(k), 0, &zero, y.data.get(), type, int(v), (long long)(m*v), int(s.n),
                                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                 "pointwise convolution");
        }
        if (state.bias)
            run(y.shape.count(), op::AddBias{{y.data.get(), y.half}, {y.shape.c, y.shape.voxels(), y.last},
                                             static_cast<const float*>(state.bias.get())});
    }

    void ensure_workspace(std::size_t need_bytes) {
        if (need_bytes > workspace_bytes) {
            wait();
            workspace.reset();
            workspace_bytes = 0;
            workspace = allocate(need_bytes);
            workspace_bytes = Pool::size_class(need_bytes);
        }
    }

    void convolve(const Layer& layer, const Tensor& x, Tensor& y) {
        auto& state = *static_cast<Convolution*>(layer.state.get());
        if (!state.weight) {
            need(x.half && !state.fallback.empty(), "missing fallback filter");
            const auto bytes = state.fallback.size()*sizeof(std::uint16_t);
            auto restored = allocate(bytes);
            write(restored.get(),state.fallback.data(),bytes);
            state.weight = std::move(restored);
        }
        if (pointwise_gemm && pointwise(layer)) {
            try {
                pointwise_product(layer, state, x, y);
                return;
            } catch (const std::exception& error) {
                log_msg(LogLevel::warn, "nn.cuda",
                        std::string("sprezzatura-nn: no matrix product for pointwise layers (") +
                        error.what() + "); cuDNN runs them");
                pointwise_gemm = false;
            }
        }
        need(x.shape.count() < (std::size_t(1) << 31) && y.shape.count() < (std::size_t(1) << 31),
             "a tensor is too large for cuDNN");
        const std::array<std::size_t, 4> key{x.shape.n, x.shape.d, x.shape.h, x.shape.w};
        auto found = state.plans.find(key);
        if (found == state.plans.end()) {
            Plan plan;
            dnn(cudnnCreateTensorDescriptor(&plan.x), "tensor");
            dnn(cudnnCreateTensorDescriptor(&plan.y), "tensor");
            describe_tensor(plan.x, x);
            describe_tensor(plan.y, y);
            const Signature signature{key, layer.in, layer.out, layer.kernel, layer.stride, layer.pad,
                                      layer.dilation, layer.transposed, x.last};
            const bool share = share_algorithms && x.half;
            const auto cached = share ? rankings.find(signature) : rankings.end();
            if (cached != rankings.end()) {
                plan.others = cached->second;
                ++reused;
            } else {
                const auto append_unique = [&](const auto& results, int count) {
                    for (int i = 0; i < count; ++i) {
                        if (results[i].status != CUDNN_STATUS_SUCCESS) continue;
                        const int algo = int(results[i].algo);
                        const std::size_t mem = results[i].memory;
                        const bool seen = std::any_of(plan.others.begin(), plan.others.end(),
                                                      [&](const auto& e) { return e.first == algo; });
                        if (!seen) plan.others.emplace_back(algo, mem);
                    }
                };
                const auto is_oom = [](cudnnStatus_t st) {
                    if (st == CUDNN_STATUS_ALLOC_FAILED) return true;
                    const char* msg = cudnnGetErrorString(st);
                    return msg && (std::strstr(msg, "ALLOCATION_FAILED") != nullptr ||
                                   std::strstr(msg, "ALLOC_FAILED") != nullptr);
                };
                if (layer.transposed) {
                    cudnnConvolutionBwdDataAlgoPerf_t results[CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT];
                    constexpr int limit = CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT;
                    const auto query_heuristic = [&] {
                        int count = 0;
                        const cudnnStatus_t st = cudnnGetConvolutionBackwardDataAlgorithm_v7(
                            dnn_handle, state.filter, plan.x, state.conv, plan.y, limit, &count, results);
                        if (st == CUDNN_STATUS_SUCCESS) append_unique(results, count);
                        return st;
                    };
                    if (heuristic) {
                        dnn(query_heuristic(), "choose a transposed convolution algorithm");
                    } else {
                        int count = 0;
                        cudnnStatus_t st = cudnnFindConvolutionBackwardDataAlgorithm(
                            dnn_handle, state.filter, plan.x, state.conv, plan.y, limit, &count, results);
                        if (is_oom(st)) {
                            wait();
                            workspace.reset();
                            workspace_bytes = 0;
                            pool->release();
                            cudaGetLastError();
                            st = cudnnFindConvolutionBackwardDataAlgorithm(
                                dnn_handle, state.filter, plan.x, state.conv, plan.y, limit, &count, results);
                        }
                        if (st == CUDNN_STATUS_SUCCESS) {
                            append_unique(results, count);
                            (void)query_heuristic();
                        } else if (is_oom(st)) {
                            cudaGetLastError();
                            log_msg(LogLevel::warn, "nn.cuda",
                                    "sprezzatura-nn: cuDNN algorithm search ran out of device memory; falling back to heuristic");
                            dnn(query_heuristic(), "choose a transposed convolution algorithm");
                        } else {
                            dnn(st, "choose a transposed convolution algorithm");
                        }
                    }
                } else {
                    cudnnConvolutionFwdAlgoPerf_t results[CUDNN_CONVOLUTION_FWD_ALGO_COUNT];
                    constexpr int limit = CUDNN_CONVOLUTION_FWD_ALGO_COUNT;
                    const auto query_heuristic = [&] {
                        int count = 0;
                        const cudnnStatus_t st = cudnnGetConvolutionForwardAlgorithm_v7(
                            dnn_handle, plan.x, state.filter, state.conv, plan.y, limit, &count, results);
                        if (st == CUDNN_STATUS_SUCCESS) append_unique(results, count);
                        return st;
                    };
                    if (heuristic) {
                        dnn(query_heuristic(), "choose a convolution algorithm");
                    } else {
                        int count = 0;
                        cudnnStatus_t st = cudnnFindConvolutionForwardAlgorithm(
                            dnn_handle, plan.x, state.filter, state.conv, plan.y, limit, &count, results);
                        if (is_oom(st)) {
                            wait();
                            workspace.reset();
                            workspace_bytes = 0;
                            pool->release();
                            cudaGetLastError();
                            st = cudnnFindConvolutionForwardAlgorithm(
                                dnn_handle, plan.x, state.filter, state.conv, plan.y, limit, &count, results);
                        }
                        if (st == CUDNN_STATUS_SUCCESS) {
                            append_unique(results, count);
                            (void)query_heuristic();
                        } else if (is_oom(st)) {
                            cudaGetLastError();
                            log_msg(LogLevel::warn, "nn.cuda",
                                    "sprezzatura-nn: cuDNN algorithm search ran out of device memory; falling back to heuristic");
                            dnn(query_heuristic(), "choose a convolution algorithm");
                        } else {
                            dnn(st, "choose a convolution algorithm");
                        }
                    }
                }
                if (plan.others.empty()) {
                    need(false, x.half ? "cuDNN has no bfloat16 convolution on this GPU; use fp32"
                                       : "cuDNN has no algorithm for a convolution of this type and layout");
                }
                if (share) rankings.emplace(signature, plan.others);
            }
            plan.algorithm = plan.others.front().first;
            plan.workspace = plan.others.front().second;
            plan.others.erase(plan.others.begin());
            found = state.plans.emplace(key, std::move(plan)).first;
        }
        Plan& plan = found->second;
#ifdef WF_NN_CUDNN9_GRAPH
        if (use_cudnn9_graph && !layer.transposed && state.bias && !x.half) {
            if (!plan.graph_tried) {
                plan.graph_tried = true;
                plan.graph_ok = try_build_cudnn9_conv_bias_graph(dnn_handle, layer, state, x, y, plan);
            }
            if (plan.graph_ok) {
                ensure_workspace(plan.graph_workspace);
                void* ptrs[4]{const_cast<void*>(x.data.get()), const_cast<void*>(state.weight.get()),
                              const_cast<void*>(state.bias.get()), y.data.get()};
                int64_t uids[4]{1, 2, 3, 5};
                void* ws_ptr = plan.graph_workspace ? workspace.get() : nullptr;
                cudnnBackendDescriptor_t vp = nullptr;
                if (cudnnBackendCreateDescriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR, &vp) == CUDNN_STATUS_SUCCESS) {
                    const bool ok =
                        cudnnBackendSetAttribute(vp, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, 4, ptrs) == CUDNN_STATUS_SUCCESS &&
                        cudnnBackendSetAttribute(vp, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, 4, uids) == CUDNN_STATUS_SUCCESS &&
                        cudnnBackendSetAttribute(vp, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, &ws_ptr) == CUDNN_STATUS_SUCCESS &&
                        cudnnBackendFinalize(vp) == CUDNN_STATUS_SUCCESS &&
                        cudnnBackendExecute(dnn_handle, plan.graph_plan, vp) == CUDNN_STATUS_SUCCESS;
                    cudnnBackendDestroyDescriptor(vp);
                    if (ok) return;
                }
                plan.graph_ok = false;
            }
        }
#endif
        const float one = 1, zero = 0;
        for (;;) {
            try {
                ensure_workspace(plan.workspace);
            } catch (const DeviceExhausted&) {
                if (plan.others.empty()) throw;
                plan.algorithm = plan.others.front().first;
                plan.workspace = plan.others.front().second;
                plan.others.erase(plan.others.begin());
                continue;
            }
            const cudnnStatus_t status = layer.transposed
                ? cudnnConvolutionBackwardData(dnn_handle, &one, state.filter, state.weight.get(), plan.x, x.data.get(),
                                               state.conv, cudnnConvolutionBwdDataAlgo_t(plan.algorithm),
                                               workspace.get(), plan.workspace, &zero, plan.y, y.data.get())
                : cudnnConvolutionForward(dnn_handle, &one, plan.x, x.data.get(), state.filter, state.weight.get(),
                                          state.conv, cudnnConvolutionFwdAlgo_t(plan.algorithm), workspace.get(),
                                          plan.workspace, &zero, plan.y, y.data.get());
            if (status == CUDNN_STATUS_SUCCESS) break;
            cudaGetLastError();
            if (plan.others.empty())
                throw std::runtime_error(
                    std::string("cuDNN convolution: ") + cudnnGetErrorString(status) + " (" +
                    (layer.transposed ? "transposed, " : "") + std::to_string(layer.in) + " to " +
                    std::to_string(layer.out) + " channels, kernel " + std::to_string(layer.kernel[0]) + ", stride " +
                    std::to_string(layer.stride[0]) + ", dilation " + std::to_string(layer.dilation[0]) + ", input " +
                    std::to_string(x.shape.d) + "x" + std::to_string(x.shape.h) + "x" + std::to_string(x.shape.w) +
                    (x.half ? ", bf16" : ", fp32") + (x.last ? ", channel-last)" : ", channel-first)"));
            plan.algorithm = plan.others.front().first;
            plan.workspace = plan.others.front().second;
            plan.others.erase(plan.others.begin());
        }
        if (state.bias)
            run(y.shape.count(), op::AddBias{{y.data.get(), y.half}, {y.shape.c, y.shape.voxels(), y.last},
                                             static_cast<const float*>(state.bias.get())});
    }

    bool attend_bf16(const void* q, const void* k, const void* v, void* out, std::size_t batch,
                     std::size_t heads, std::size_t tokens, std::size_t width, float scale) {
#ifdef WF_NN_SDPA
        if (sm_major < 8) return false;
        std::string reason;
        if (fused_attention(dnn_handle, q, k, v, out, batch, heads, tokens, width, scale, true, reason)) return true;
        log_msg(LogLevel::warn, "nn.cuda", "sprezzatura-nn: no native BF16 fused attention, " + reason);
#else
        (void)q, (void)k, (void)v, (void)out, (void)batch, (void)heads, (void)tokens, (void)width, (void)scale;
#endif
        return false;
    }

    bool attend(const void* q, const void* k, const void* v, void* out, std::size_t batch, std::size_t heads,
                std::size_t tokens, std::size_t width, float scale) {
#ifdef WF_NN_SDPA
        std::string reason;
        if (fused_attention(dnn_handle, q, k, v, out, batch, heads, tokens, width, scale, false, reason)) return true;
        log_msg(LogLevel::warn, "nn.cuda", "sprezzatura-nn: no fused attention, " + reason);
#else
        (void)q, (void)k, (void)v, (void)out, (void)batch, (void)heads, (void)tokens, (void)width, (void)scale;
#endif
        return false;
    }

    void product(const void* a, std::size_t a_stride, const void* b, std::size_t b_stride, void* c,
                 std::size_t c_stride, std::size_t batch, std::size_t m, std::size_t n, std::size_t k,
                 bool transposed, float alpha, bool narrow, bool narrow_result) {
        const float zero = 0;
        const cublasOperation_t first = transposed ? CUBLAS_OP_T : CUBLAS_OP_N;
        const int lead = transposed ? int(k) : int(n);
        if (!narrow && !narrow_result) {
            blas(cublasSgemmStridedBatched(blas_handle, first, CUBLAS_OP_N, int(n), int(m), int(k), &alpha,
                                           static_cast<const float*>(b), lead, (long long)b_stride,
                                           static_cast<const float*>(a), int(k), (long long)a_stride, &zero,
                                           static_cast<float*>(c), int(n), (long long)c_stride, int(batch)),
                 "matrix product");
            return;
        }
        const cudaDataType_t in = narrow ? CUDA_R_16F : CUDA_R_32F, out = narrow_result ? CUDA_R_16F : CUDA_R_32F;
        blas(cublasGemmStridedBatchedEx(blas_handle, first, CUBLAS_OP_N, int(n), int(m), int(k), &alpha, b, in, lead,
                                        (long long)b_stride, a, in, int(k), (long long)a_stride, &zero, c, out, int(n),
                                        (long long)c_stride, int(batch), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
             "float16 matrix product");
    }
};

} // namespace

std::unique_ptr<Backend> make_cuda_backend(int device, const std::string& precision, const std::string& layout) {
    need(precision == "fp32" || precision == "bf16", "precision is fp32 or bf16");
    need(layout == "first" || layout == "last", "layout is first or last");
    return std::make_unique<Engine<CudaExec>>(precision == "bf16", layout == "last", device, precision == "bf16");
}

} // namespace wf::nn

#include "quant/gpu.cuh"
