// CUDA backend: cuDNN convolutions, cuBLAS matrix products and the kernels
// shared with the CPU reference backend. Built with WF_CUDA when cuDNN is found.
#include "engine.hpp"
#include "adaptive.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <tuple>
#include <type_traits>
#include <vector>

namespace wf::nn {
// Worker processes own a single device, including the optional refinement pool.
namespace {
thread_local std::size_t cached_bytes = 0, live_bytes = 0, peak_bytes = 0, baseline = 0;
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
                     std::string& reason);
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

template<class F> __global__ void each(F kernel, std::size_t count) {
    const std::size_t i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < count) kernel(i);
}

// Sum and sum of squares of the elements of each group, one partial per block: grid (chunks, samples*groups).
// Consecutive threads read consecutive elements of the group, so the reads coalesce in channel-first order.
constexpr unsigned MOMENT_THREADS = 256;
__global__ void group_moments(op::Span x, op::Map map, std::size_t groups, double* partial) {
    const std::size_t chunks = gridDim.x, chunk = blockIdx.x, item = blockIdx.y;
    const std::size_t n = item/groups, group = item%groups, width = map.c/groups, count = width*map.v;
    double sum = 0, squares = 0;
    for (std::size_t j = chunk*MOMENT_THREADS + threadIdx.x; j < count; j += chunks*MOMENT_THREADS) {
        const std::size_t at = map.last ? n*map.c*map.v + (j/width)*map.c + group*width + j%width
                                        : (n*map.c + group*width)*map.v + j;
        const double value = x.get(at);
        sum += value;
        squares += value*value;
    }
    __shared__ double sums[MOMENT_THREADS], squared[MOMENT_THREADS];
    sums[threadIdx.x] = sum;
    squared[threadIdx.x] = squares;
    __syncthreads();
    // Keep the original 128,64,32,...,1 operand order. Once 64 partials
    // remain, the first warp needs no more block-wide barriers.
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

// For large NCDHW planes all lanes in a block share the channel and
// normalization group. Derive both from the grid instead of the voxel index.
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

// Each sample of a channel-first skip tensor is contiguous. Avoid div/mod
// per voxel while retaining the same BF16 load/store semantics.
__global__ void copy_planes(op::CopyChannels kernel, std::size_t from, std::size_t to, std::size_t offset) {
    const auto i = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i < from) kernel.y.set(blockIdx.y*to+offset+i, kernel.x.get(blockIdx.y*from+i));
}

// Device memory by size class. A released block serves the next request of its class.
struct Pool {
    std::multimap<std::size_t, void*> spare;
    // cuBLASLt descriptors retain their scale pointers. The backend queues all
    // products on the same default stream, so equal-size activation scales can
    // share a buffer. Weak references avoid a cycle through the pool deleter.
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
        while (step*16 < bytes) step *= 2;  // eight classes per doubling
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

// Both native tensors and packed scratch buffers must account for the
// rounded block on every ownership transition, including cache hits.
std::shared_ptr<void> pooled(const std::shared_ptr<Pool>& pool, std::size_t bytes) {
    const std::size_t size = Pool::size_class(bytes);
    auto* allocation = pool->take(size);
    live_bytes += size;
    peak_bytes = std::max(peak_bytes, live_bytes);
    return {allocation, [pool = pool, size](void* block) mutable {
        pool->spare.emplace(size, block);
        cached_bytes += size;
        live_bytes -= size;
        // quant_scales keeps weak references to the shared control block.
        // Drop its deleter's strong pool reference when the last owner exits.
        pool.reset();
    }};
}

struct Plan {
    cudnnTensorDescriptor_t x = nullptr, y = nullptr;
    int algorithm = 0;
    std::size_t workspace = 0;
    std::vector<std::pair<int, std::size_t>> others;  // further algorithms, tried if the first one fails
    Plan() = default;
    Plan(const Plan&) = delete;
    Plan& operator=(const Plan&) = delete;
    Plan(Plan&& other) noexcept
        : x(other.x), y(other.y), algorithm(other.algorithm), workspace(other.workspace),
          others(std::move(other.others)) {
        other.x = nullptr;
        other.y = nullptr;
    }
    Plan& operator=(Plan&&) = delete;
    void reset() noexcept {
        if (x) cudnnDestroyTensorDescriptor(x);
        if (y) cudnnDestroyTensorDescriptor(y);
        x = nullptr;
        y = nullptr;
    }
    ~Plan() { reset(); }
};

struct Convolution {
    std::shared_ptr<Pool> pool;
    std::shared_ptr<void> weight, bias;
    std::vector<std::uint16_t> fallback;
    // Keep the exact BF16 filter in cuDNN order for lazy restoration. Only the
    // first successful packed operation pays a device-to-host copy.
    void offload(std::size_t elements) {
        if (!weight || weight.use_count() != 1) return;
        const auto bytes = elements*sizeof(std::uint16_t);
        if (fallback.empty()) {
            std::vector<std::uint16_t> host(elements);
            cuda(cudaMemcpy(host.data(),weight.get(),bytes,cudaMemcpyDeviceToHost), "save fallback filter");
            fallback.swap(host);
        }
        // This allocation normally returns to the pool. Drop just that block
        // so that the CUDA allocator can actually reclaim the filter memory.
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
    Convolution() = default;
    Convolution(const Convolution&) = delete;
    Convolution& operator=(const Convolution&) = delete;
    Convolution(Convolution&&) = delete;
    Convolution& operator=(Convolution&&) = delete;
    ~Convolution() {
        plans.clear();
        if (filter) cudnnDestroyFilterDescriptor(filter);
        if (conv) cudnnDestroyConvolutionDescriptor(conv);
    }
};

bool setting(const char* name, const char* value) {
    const char* text = std::getenv(name);
    return text && std::string(text) == value;
}

struct CudaExec {
    static constexpr bool native_convolution = true;
    std::shared_ptr<Pool> pool = std::make_shared<Pool>();
    cudnnHandle_t dnn_handle = nullptr;
    cublasHandle_t blas_handle = nullptr;
    std::shared_ptr<void> workspace;
    std::size_t workspace_bytes = 0;
    int device;
    bool heuristic = setting("SPREZZATURA_NN_ALGORITHMS", "heuristic");
    bool tf32 = !setting("SPREZZATURA_NN_TF32", "0");
    // Scope the cache to a single device/handle and BF16 math mode. Reuse
    // only the ranking. Descriptors, filters and retries stay per layer.
    bool share_algorithms;
    bool profile = setting("SPREZZATURA_NN_PROFILE", "1");
    using Geometry = std::array<int, 3>;
    using Signature = std::tuple<std::array<std::size_t, 4>, std::size_t, std::size_t,
                                 Geometry, Geometry, Geometry, Geometry, bool, bool>;
    using Ranking = std::vector<std::pair<int, std::size_t>>;
    std::map<Signature, Ranking> rankings;
    std::size_t reused = 0;

    CudaExec(int index, bool bf16)
        : device(index), share_algorithms(bf16 && setting("SPREZZATURA_NN_ALGORITHMS", "shared")) {
        cuda(cudaSetDevice(index), "select the device");
        try {
            dnn(cudnnCreate(&dnn_handle), "start");
            blas(cublasCreate(&blas_handle), "start");
            if (tf32) blas(cublasSetMathMode(blas_handle, CUBLAS_TF32_TENSOR_OP_MATH), "math mode");
        } catch (...) {
            if (blas_handle) cublasDestroy(blas_handle);
            if (dnn_handle) cudnnDestroy(dnn_handle);
            throw;
        }
    }
    CudaExec(const CudaExec&) = delete;
    CudaExec& operator=(const CudaExec&) = delete;
    CudaExec(CudaExec&&) = delete;
    CudaExec& operator=(CudaExec&&) = delete;
    ~CudaExec() {
        if (!rankings.empty() && profile)
            std::fprintf(stderr, "sprezzatura-nn cuDNN BF16 searches %zu reused %zu\n", rankings.size(), reused);
        cudaDeviceSynchronize();
        workspace.reset();
        if (blas_handle) cublasDestroy(blas_handle);
        if (dnn_handle) cudnnDestroy(dnn_handle);
    }

    std::shared_ptr<void> allocate(std::size_t bytes) { return pooled(pool, bytes); }
    template<class F> void run(std::size_t count, const F& kernel) const {
        if (!count) return;
        const unsigned block = 256;
        if constexpr (std::is_same_v<F, op::CopyChannels>) {
            const auto from = kernel.from.c*kernel.from.v;
            if (kernel.x.half && kernel.y.half && !kernel.from.last && !kernel.to.last &&
                from >= block && count/from <= 65535 && from <= 0x7fffffffu) {
                const auto grid = dim3(unsigned((from+block-1)/block), unsigned(count/from));
                copy_planes<<<grid, block>>>(kernel, from, kernel.to.c*kernel.to.v, kernel.offset*kernel.to.v);
                cuda(cudaGetLastError(), "copy BF16 channels");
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
                channel_tile<<<dim3(tiles, planes), block>>>(kernel, unsigned(kernel.map.c), width);
                cuda(cudaGetLastError(), "launch a channel tile");
                return;
            }
        }
        const std::size_t blocks = (count+block-1)/block;
        need(blocks <= 0x7fffffffu, "too many items for one kernel");
        each<F><<<unsigned(blocks), block>>>(kernel, count);
        cuda(cudaGetLastError(), "launch a kernel");
    }
    void write(void* target, const void* host, std::size_t bytes) {
        if (bytes) cuda(cudaMemcpy(target, host, bytes, cudaMemcpyHostToDevice), "copy to the device");
    }
    void read(void* host, const void* source, std::size_t bytes) {
        if (bytes) cuda(cudaMemcpy(host, source, bytes, cudaMemcpyDeviceToHost), "copy from the device");
    }
    void wait() { cuda(cudaDeviceSynchronize(), "synchronize"); }

    // Blocks per group for the moments of `count` elements: about 16 elements per thread, at most 1024 blocks.
    static std::size_t moment_chunks(std::size_t count) {
        const std::size_t per_block = std::size_t(MOMENT_THREADS)*16;
        return std::clamp<std::size_t>((count+per_block-1)/per_block, 1, 1024);
    }
    void moments(op::Span x, op::Map map, std::size_t samples, std::size_t groups, std::size_t chunks,
                 double* partial) const {
        need(samples*groups <= 65535, "too many normalisation groups for one kernel");
        group_moments<<<dim3(unsigned(chunks), unsigned(samples*groups)), MOMENT_THREADS>>>(x, map, groups, partial);
        cuda(cudaGetLastError(), "launch a kernel");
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
        // Filter memory: [K, C, kd, kh, kw], or [K, kd, kh, kw, C] in channel-last order.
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

    // A 1x1x1 convolution with unit stride is a matrix product over the positions. cuBLAS runs it
    // with float32 sums in either storage; SPREZZATURA_NN_POINTWISE=cudnn keeps cuDNN.
    bool pointwise_gemm = !setting("SPREZZATURA_NN_POINTWISE", "cudnn");
    static bool pointwise(const Layer& layer) {
        for (int a = 0; a < 3; ++a)
            if (layer.kernel[a] != 1 || layer.stride[a] != 1 || layer.pad[a] || layer.dilation[a] != 1) return false;
        return !layer.transposed;
    }
    void pointwise_product(const Layer& layer, const Convolution& state, const Tensor& x, Tensor& y) {
        const auto& s = x.shape;
        const std::size_t v = s.voxels(), k = layer.in, m = layer.out;
        need(v < (std::size_t(1) << 31) && s.n < (std::size_t(1) << 31), "a tensor is too large for cuBLAS");
        const cudaDataType_t type = x.half ? CUDA_R_16BF : CUDA_R_32F;
        const float one = 1, zero = 0;
        // The filter is a row-major [out, in] matrix in both orders.
        if (x.last) {
            // Row-major y[n*v, m] = x[n*v, k] w^T: column-major y^T[m, n*v] = w[m, k] x^T[k, n*v].
            blas(cublasGemmEx(blas_handle, CUBLAS_OP_T, CUBLAS_OP_N, int(m), int(s.n*v), int(k), &one,
                              state.weight.get(), type, int(k), x.data.get(), type, int(k), &zero, y.data.get(), type,
                              int(m), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                 "pointwise convolution");
        } else {
            // Row-major y[n][m, v] = w[m, k] x[n][k, v]: column-major y^T[v, m] = x^T[v, k] w^T[k, m].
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
                // cuBLAS can refuse the operand type. cuDNN runs these layers from here on.
                std::fprintf(stderr, "sprezzatura-nn: no matrix product for pointwise layers (%s); cuDNN runs them\n",
                             error.what());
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
                int count = 0;
                const auto collect = [&](const auto& results) {
                    for (int i = 0; i < count; ++i)
                        if (results[i].status == CUDNN_STATUS_SUCCESS)
                            plan.others.emplace_back(int(results[i].algo), results[i].memory);
                };
                if (layer.transposed) {
                    cudnnConvolutionBwdDataAlgoPerf_t results[CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT];
                    constexpr int limit = CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT;
                    dnn(heuristic ? cudnnGetConvolutionBackwardDataAlgorithm_v7(dnn_handle, state.filter, plan.x,
                                                state.conv, plan.y, limit, &count, results)
                                  : cudnnFindConvolutionBackwardDataAlgorithm(dnn_handle, state.filter, plan.x,
                                                state.conv, plan.y, limit, &count, results),
                        "choose a transposed convolution algorithm");
                    collect(results);
                } else {
                    cudnnConvolutionFwdAlgoPerf_t results[CUDNN_CONVOLUTION_FWD_ALGO_COUNT];
                    constexpr int limit = CUDNN_CONVOLUTION_FWD_ALGO_COUNT;
                    dnn(heuristic ? cudnnGetConvolutionForwardAlgorithm_v7(dnn_handle, plan.x, state.filter,
                                                state.conv, plan.y, limit, &count, results)
                                  : cudnnFindConvolutionForwardAlgorithm(dnn_handle, plan.x, state.filter,
                                                state.conv, plan.y, limit, &count, results),
                        "choose a convolution algorithm");
                    collect(results);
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
        const float one = 1, zero = 0;
        // cuDNN can list an algorithm that then refuses the call: try the next one.
        for (;;) {
            if (plan.workspace > workspace_bytes) {
                wait();
                workspace.reset();
                workspace_bytes = 0;
                workspace = allocate(plan.workspace);
                workspace_bytes = Pool::size_class(plan.workspace);
            }
            const cudnnStatus_t status = layer.transposed
                ? cudnnConvolutionBackwardData(dnn_handle, &one, state.filter, state.weight.get(), plan.x, x.data.get(),
                                               state.conv, cudnnConvolutionBwdDataAlgo_t(plan.algorithm),
                                               workspace.get(), plan.workspace, &zero, plan.y, y.data.get())
                : cudnnConvolutionForward(dnn_handle, &one, plan.x, x.data.get(), state.filter, state.weight.get(),
                                          state.conv, cudnnConvolutionFwdAlgo_t(plan.algorithm), workspace.get(),
                                          plan.workspace, &zero, plan.y, y.data.get());
            if (status == CUDNN_STATUS_SUCCESS) break;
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

    // The fused attention of cuDNN on float16 operands [batch, heads, tokens, width]. False if
    // this build or this device has none; the reason goes to the standard error stream once.
    bool attend(const void* q, const void* k, const void* v, void* out, std::size_t batch, std::size_t heads,
                std::size_t tokens, std::size_t width, float scale) {
#ifdef WF_NN_SDPA
        std::string reason;
        if (fused_attention(dnn_handle, q, k, v, out, batch, heads, tokens, width, scale, reason)) return true;
        std::fprintf(stderr, "sprezzatura-nn: no fused attention, %s\n", reason.c_str());
#else
        (void)q, (void)k, (void)v, (void)out, (void)batch, (void)heads, (void)tokens, (void)width, (void)scale;
#endif
        return false;
    }
    // Row-major c[m, n] = alpha * a[m, k] * b for each matrix of the batch. In
    // the column-major terms of cuBLAS every operand is its own transpose.
    // `narrow` operands and results are float16; the sums are float32.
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
