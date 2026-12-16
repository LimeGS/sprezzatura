// Included once at the end of cuda.cu. Uses its allocator, layer state and default stream.
#include "gpu.hpp"

namespace wf::nn::gpu {
std::array<std::size_t,2> pool_usage(const Layer& layer) {
    const auto& pool = *static_cast<Convolution*>(layer.state.get())->pool;
    return {pool.high_water,pool.reserved};
}
} // namespace wf::nn::gpu

#if CUDART_VERSION >= 12080
#include <cuda_fp8.h>
#include <cublasLt.h>

namespace wf::nn::gpu {
namespace {
using Byte = unsigned char;
using Size = std::size_t;
constexpr Size workspace_limit = 8u << 20;

std::shared_ptr<void> scratch(const std::shared_ptr<Pool>& pool, Size bytes) {
    const Size size = Pool::size_class(bytes);
    return {pool->take(size), [pool, size](void* p) { pool->spare.emplace(size, p); }};
}

template<class T> std::shared_ptr<void> upload(const std::vector<T>& v) {
    if (v.empty()) return {};
    const Size bytes = v.size()*sizeof(T);
    void* p = nullptr;
    cuda(cudaMalloc(&p, bytes), "allocate quantized parameters");
    std::shared_ptr<void> out(p, [](void* x) { cudaFree(x); });
    cuda(cudaMemcpy(p, v.data(), bytes, cudaMemcpyHostToDevice), "upload quantized parameters");
    return out;
}

__host__ __device__ inline Size rounded(Size n, Size unit) { return ((n+unit-1)/unit)*unit; }

// cuBLASLt TN scale-factor layout: 128 rows x 4 blocks per 512-byte tile.
// The low five row bits select the 16-byte lane, then the high two select a word.
__host__ __device__ inline Size sf_offset(Size row, Size group, Size k) {
    return ((row/128)*rounded(k/16, 4)/4 + group/4)*512
         + (row%32)*16 + ((row/32)%4)*4 + group%4;
}
inline Size sf_bytes(Size rows, Size k) { return rounded(rows,128)*rounded(k/16,4); }

__host__ __device__ inline Byte e4(float x) {
    return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

// E2M1 codes, saturating with ties to even. Lower nibble holds the earlier element.
__host__ __device__ inline Byte e2(float x) {
    const float v = fabsf(x);
    const int code = (v > .25f) + (v >= .75f) + (v > 1.25f) + (v >= 1.75f)
                   + (v > 2.5f) + (v >= 3.5f) + (v > 5.f);
    return Byte(code | (x < 0 ? 8 : 0));
}
__host__ __device__ inline void group16(const float* values, float global, Byte* codes, Byte& scale) {
    float m = 0;
    for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(values[i]));
    __nv_fp8_e4m3 factor(global > 0 ? m/(6.f*global) : 0.f);
    scale = factor.__x;
    const float d = global*float(factor);
    for (int i = 0; i < 8; ++i)
        codes[i] = d > 0 ? Byte(e2(values[2*i]/d) | (e2(values[2*i+1]/d) << 4)) : 0;
}

struct Product {
    // Retain the activation scale storage for the descriptor lifetime. The
    // owning Packed object destroys its plans before its weight scales.
    std::shared_ptr<void> input_sf;
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t a{}, b{}, d{};
    cublasLtMatmulPreference_t preference{};
    cublasLtMatmulHeuristicResult_t plan{};
    Product() = default;
    Product(const Product&) = delete;
    Product& operator=(const Product&) = delete;
    ~Product() {
        if (preference) cublasLtMatmulPreferenceDestroy(preference);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (d) cublasLtMatrixLayoutDestroy(d);
        if (op) cublasLtMatmulDescDestroy(op);
        if (handle) cublasLtDestroy(handle);
    }
    bool setup(Size m, Size n, Size k, bool four, const void* sa, const void* sb) {
        const auto type = four ? CUDA_R_4F_E2M1 : CUDA_R_8F_E4M3;
        const auto transpose = CUBLAS_OP_T;
        if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)) ||
            cublasLtMatrixLayoutCreate(&a, type, k, m, k) ||
            cublasLtMatrixLayoutCreate(&b, type, k, n, k) ||
            cublasLtMatrixLayoutCreate(&d, CUDA_R_16BF, m, n, m) ||
            cublasLtMatmulPreferenceCreate(&preference) ||
            cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &workspace_limit, sizeof(workspace_limit))) return false;
        if (four) {
            const auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
            if (cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)) ||
                cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)) ||
                cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa)) ||
                cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb))) return false;
        }
        int count = 0;
        return cublasLtMatmulAlgoGetHeuristic(handle, op, a, b, d, d, preference, 1, &plan, &count)
                   == CUBLAS_STATUS_SUCCESS && count == 1 && plan.state == CUBLAS_STATUS_SUCCESS;
    }
};

struct Packed {
    bool four;
    int device;
    Size m, k;
    float clip;
    std::shared_ptr<void> codes, factor, sf, smooth;
    // M, K and formats are immutable. N alone varies across tiled products.
    std::map<Size,std::unique_ptr<Product>> plans;
};

struct Input {
    op::Span x;
    op::Map map;
    const float* smooth;
    __device__ float get(Size n, Size c, Size v) const {
        float a = x.get(map.at(n,c,v));
        return smooth ? a/smooth[c] : a;
    }
};

// The peak belongs to the original activation, independent of padding and tile boundaries.
__global__ void maximum(Input in, Size count, unsigned* result) {
    __shared__ unsigned maxima[256];
    Size i = Size(blockIdx.x)*256 + threadIdx.x;
    unsigned value = 0;
    for (; i < count; i += Size(gridDim.x)*256) {
        const Size c = in.map.channel(i);
        const float v = in.x.get(i)/(in.smooth ? in.smooth[c] : 1.f);
        value = max(value, isfinite(v) ? __float_as_uint(fabsf(v)) : 0x7fc00000u);
    }
    maxima[threadIdx.x] = value;
    __syncthreads();
    for (unsigned s = 128; s; s /= 2) {
        if (threadIdx.x < s) maxima[threadIdx.x] = max(maxima[threadIdx.x], maxima[threadIdx.x+s]);
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicMax(result, maxima[0]);
}

struct Geometry {
    int in[3], out[3], kernel[3], stride[3], pad[3], dilation[3];
    Size taps, voxels;
    __device__ float lower(Input x, Size row, Size t) const {
        Size point = row%voxels, tap = t%taps, offset = 0, step = 1;
        for (int axis = 2; axis >= 0; --axis) {
            const int p = int(point%out[axis])*stride[axis] - pad[axis] + int(tap%kernel[axis])*dilation[axis];
            if (p < 0 || p >= in[axis]) return 0.f;
            offset += Size(p)*step;
            step *= in[axis];
            point /= out[axis];
            tap /= kernel[axis];
        }
        return x.get(row/voxels,t/taps,offset);
    }
};

__global__ void pack8(Input x, Geometry g, Size start, Size rows, Size k, Size tile,
                      const float* peak, float clip, Byte* dst) {
    const float scale = *peak*clip/448.f;
    for (Size i = Size(blockIdx.x)*256+threadIdx.x; i < tile*k; i += Size(gridDim.x)*256) {
        const Size r = i/k, col = i%k;
        dst[i] = r < rows && scale > 0 ? e4(g.lower(x,start+r,col)/scale) : 0;
    }
}

__global__ void pack4(Input x, Size start, Size rows, Size k, Size tile, const float* peak, float clip,
                      Byte* dst, Byte* factors) {
    const float limit = *peak*clip;
    for (Size i = Size(blockIdx.x)*256+threadIdx.x; i < tile*(k/16); i += Size(gridDim.x)*256) {
        const Size row = i/(k/16), group = i%(k/16), at = start+row;
        float a[16]{};
        if (row < rows) {
            for (int j = 0; j < 16; ++j)
                a[j] = fminf(limit, fmaxf(-limit, x.get(at/x.map.v, group*16+j, at%x.map.v)));
        }
        group16(a, limit/2688.f, dst+i*8, factors[sf_offset(row,group,k)]);
    }
}

__global__ void scatter(const std::uint16_t* values, op::Span y, op::Map map, Size start, Size rows,
                        const float* peak, float clip, bool four, const float* scale, const float* bias) {
    const float g = *peak*clip/(four ? 2688.f : 448.f);
    for (Size i = Size(blockIdx.x)*256+threadIdx.x; i < rows*map.c; i += Size(gridDim.x)*256) {
        const Size row = start + i/map.c, c = i%map.c;
        float v = op::from_bf16(values[i])*(g*scale[c]);
        if (bias) v += bias[c];
        y.set(map.at(row/map.v, c, row%map.v), v);
    }
}
} // namespace

std::shared_ptr<void> prepare(const Array& weight, const std::string& format, float weight_clip,
                              float activation_clip, const std::vector<float>& smooth) {
    const bool four = format == "nvfp4";
    const auto& dims = weight.shape;
    if ((!four && format != "fp8") || (dims.size() != 2 && dims.size() != 5)) return {};
    int device = 0;
    cuda(cudaGetDevice(&device), "select packed weights device");
    cudaDeviceProp info{};
    cuda(cudaGetDeviceProperties(&info, device), "read FP8 capabilities");
    if (info.major*10+info.minor < (four ? 100 : 89)) return {};
    const Size m = dims[0];
    if (!m || !dims[1] || weight.data.empty() || weight.data.size()%m) return {};
    const Size k = weight.data.size()/m;
    if (m%8 || k%(four ? 32 : 16) || (four && k != dims[1])) return {};
    need((smooth.empty() || smooth.size() == dims[1]) && weight_clip > 0 && weight_clip <= 1 &&
         activation_clip > 0 && activation_clip <= 1, "bad CUDA quantization scales");
    for (float s : smooth) need(s > 0 && std::isfinite(s), "invalid smoothing factor");
    auto p = std::make_shared<Packed>();
    p->device = device;
    p->m = m;
    p->k = k;
    p->four = four;
    p->clip = activation_clip;
    std::vector<float> limit(m, 0.f), factor(m);
    for (Size i = 0; i < weight.data.size(); ++i) {
        need(std::isfinite(weight.data[i]), "nonfinite packed weight");
        limit[i/k] = std::max(limit[i/k],std::abs(weight.data[i]));
    }
    for (auto& v : limit) v *= weight_clip;
    std::vector<Byte> bytes(four ? m*k/2 : m*k);
    if (four) {
        const float g = *std::max_element(limit.begin(),limit.end())/2688.f;
        std::fill(factor.begin(),factor.end(),g);
        std::vector<Byte> sf(sf_bytes(m,k));
        for (Size i = 0; i < m*k; i += 16) {
            float a[16];
            const float l = limit[i/k];
            for (Size j = 0; j < 16; ++j) a[j] = std::clamp(weight.data[i+j],-l,l);
            group16(a,g,bytes.data()+i/2,sf[sf_offset(i/k,(i%k)/16,k)]);
        }
        p->sf = upload(sf);
    } else {
        for (Size row = 0; row < m; ++row) {
            const float s = factor[row] = limit[row]/448.f;
            for (Size j = row*k; j < (row+1)*k; ++j) bytes[j] = s > 0 ? e4(weight.data[j]/s) : 0;
        }
    }
    p->factor = upload(factor);
    p->smooth = upload(smooth);
    p->codes = upload(bytes);
    return p;
}

std::shared_ptr<void> prepare_codes(Layer& layer, const Layer& stem, bool four, float clip,
                                    const std::vector<Byte>& codes, const std::vector<float>& factor,
                                    const std::vector<float>& smooth, const std::vector<Byte>& sf) {
    if (!stem.state || layer.state || layer.transposed || !layer.in || !layer.out) return {};
    int device = 0;
    cuda(cudaGetDevice(&device), "select packed weights device");
    cudaDeviceProp info{};
    cuda(cudaGetDeviceProperties(&info, device), "read packed product capabilities");
    if (info.major*10+info.minor < (four ? 100 : 89)) return {};
    const Size m = layer.out;
    Size k = layer.in;
    for (const auto width : layer.kernel) k *= Size(width);
    if (m%8 || k%(four ? 32 : 16) || (four && !CudaExec::pointwise(layer)) ||
        codes.size() != m*k/(four ? 2 : 1) || sf.size() != (four ? sf_bytes(m,k) : 0) ||
        (!smooth.empty() && smooth.size() != layer.in) || factor.size() != m || !(clip > 0 && clip <= 1)) return {};
    auto p = std::make_shared<Packed>();
    p->device = device;
    p->m = m;
    p->k = k;
    p->four = four;
    p->clip = clip;
    p->factor = upload(factor);
    p->smooth = upload(smooth);
    p->codes = upload(codes);
    p->sf = upload(sf);
    auto conv = std::make_shared<Convolution>();
    conv->pool = static_cast<Convolution*>(stem.state.get())->pool;
    layer.state = std::move(conv);
    return p;
}

Tensor apply(const std::shared_ptr<void>& packed, const Layer& layer, const Tensor& x) {
    if (!packed || !x.half || layer.transposed || !layer.state || x.shape.c != layer.in) return {};
    auto& p = *static_cast<Packed*>(packed.get());
    auto& conv = *static_cast<Convolution*>(layer.state.get());
    int device = 0;
    cuda(cudaGetDevice(&device), "check packed weight device");
    if (device != p.device || p.m != layer.out || (p.four && !CudaExec::pointwise(layer))) return {};
    const Size dims[]{x.shape.d, x.shape.h, x.shape.w};
    Geometry g{};
    g.taps = g.voxels = 1;
    for (int a = 0; a < 3; ++a) {
        g.in[a] = int(dims[a]);
        g.kernel[a] = layer.kernel[a];
        g.stride[a] = layer.stride[a];
        g.pad[a] = layer.pad[a];
        g.dilation[a] = layer.dilation[a];
        const int usable = g.in[a]+2*g.pad[a]-g.dilation[a]*(g.kernel[a]-1)-1;
        if (usable < 0 || g.stride[a] < 1) return {};
        g.out[a] = 1+usable/g.stride[a];
        g.taps *= Size(g.kernel[a]);
        g.voxels *= Size(g.out[a]);
    }
    if (p.k != layer.in*g.taps) return {};
    const Shape shape{x.shape.n,p.m,Size(g.out[0]),Size(g.out[1]),Size(g.out[2])};
    const Size count = shape.n*g.voxels;
    if (!count) return {};
    // A row is one output voxel. Tail rows are zero-padded to the same GEMM shape.
    const Size tile = std::min<Size>(8192,rounded(count,128));
    const auto alloc = [&](Size bytes) { return scratch(conv.pool,bytes); };
    auto found = p.plans.find(tile);
    if (found == p.plans.end()) {
        auto plan = std::make_unique<Product>();
        if (p.four) {
            const auto bytes = sf_bytes(tile,p.k);
            auto& cached = conv.pool->quant_scales[bytes];
            plan->input_sf = cached.lock();
            if (!plan->input_sf) {
                plan->input_sf = alloc(bytes);
                cached = plan->input_sf;
            }
        }
        if (!plan->setup(p.m,tile,p.k,p.four,p.sf.get(),plan->input_sf.get())) return {};
        // Bound descriptor and scale storage even if many window shapes run.
        if (p.plans.size() >= 4) p.plans.erase(p.plans.begin());
        found = p.plans.emplace(tile,std::move(plan)).first;
    }
    auto& product = *found->second;
    const auto& sf = product.input_sf;
    auto work = alloc(workspace_limit), codes = alloc(tile*p.k/(p.four ? 2 : 1));
    auto result = alloc(tile*p.m*2), peak = alloc(sizeof(float));
    Tensor y{shape,alloc(shape.count()*2),true,x.last};
    Input input{{x.data.get(),true},{layer.in,x.shape.voxels(),x.last},static_cast<float*>(p.smooth.get())};
    const auto blocks = [](Size n) { return unsigned(std::min<Size>(65535,(n+255)/256)); };
    cuda(cudaMemset(peak.get(),0,4),"clear input scale");
    maximum<<<blocks(x.shape.count()),256>>>(input,x.shape.count(),static_cast<unsigned*>(peak.get()));
    cuda(cudaGetLastError(),"measure activation peak");
    if (p.four) cuda(cudaMemset(sf.get(),0,sf_bytes(tile,p.k)),"clear padded scale factors");
    const auto* max_value = static_cast<const float*>(peak.get());
    for (Size offset = 0; offset < count; offset += tile) {
        const Size rows = std::min(tile,count-offset);
        if (p.four)
            pack4<<<blocks(tile*p.k/16),256>>>(input,offset,rows,p.k,tile,max_value,p.clip,
                                                static_cast<Byte*>(codes.get()),static_cast<Byte*>(sf.get()));
        else
            pack8<<<blocks(tile*p.k),256>>>(input,g,offset,rows,p.k,tile,max_value,p.clip,
                                            static_cast<Byte*>(codes.get()));
        cuda(cudaGetLastError(),"pack activation tiles");
        const float alpha = 1.f, beta = 0.f;
        auto status = cublasLtMatmul(product.handle,product.op,&alpha,p.codes.get(),product.a,
                                    codes.get(),product.b,&beta,result.get(),product.d,result.get(),product.d,
                                    &product.plan.algo,work.get(),workspace_limit,nullptr);
        if (status == CUBLAS_STATUS_NOT_SUPPORTED) return {};
        blas(status,"quantized matrix multiplication");
        scatter<<<blocks(rows*p.m),256>>>(static_cast<const std::uint16_t*>(result.get()),
                                           {y.data.get(),true},{p.m,g.voxels,y.last},offset,rows,max_value,
                                           p.clip,p.four,static_cast<const float*>(p.factor.get()),
                                           static_cast<const float*>(conv.bias.get()));
        cuda(cudaGetLastError(),"restore quantized product scales");
    }
    conv.offload(p.m*p.k);
    return y;
}
} // namespace wf::nn::gpu
#else
namespace wf::nn::gpu {
std::shared_ptr<void> prepare(const Array&, const std::string&, float, float, const std::vector<float>&) { return {}; }
std::shared_ptr<void> prepare_codes(Layer&, const Layer&, bool, float, const std::vector<std::uint8_t>&,
                                    const std::vector<float>&, const std::vector<float>&,
                                    const std::vector<std::uint8_t>&) { return {}; }
Tensor apply(const std::shared_ptr<void>&, const Layer&, const Tensor&) { return {}; }
} // namespace wf::nn::gpu
#endif
