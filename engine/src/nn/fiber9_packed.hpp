#pragma once
// Fiber9Q's serialized, pre-quantized filter contract. The reference path
// mirrors gpu.cuh's pack -> BF16 product -> scale -> BF16 scatter sequence.
// It deliberately does not dequantize the operands before accumulating.
#include "kernels.hpp"
#include "quant/emulation.hpp"

namespace wf::nn::fiber9 {
using Size = std::size_t;
using Byte = std::uint8_t;
using quant::require;

inline float bf16(float x) { return op::from_bf16(op::to_bf16(x)); }

inline float decode8(Byte code) {
    if ((code & 127) == 127) throw std::runtime_error("nonfinite E4M3 code");
    const int e = (code >> 3) & 15, m = code & 7;
    const float v = e ? std::ldexp(float(8+m), e-10) : std::ldexp(float(m), -9);
    return (code & 128) ? -v : v;
}

inline float decode4(Byte code) {
    constexpr float values[]{0, .5f, 1, 1.5f, 2, 3, 4, 6};
    const float v = values[code & 7];
    return (code & 8) ? -v : v;
}

inline Size padded(Size x, Size n) { return (x+n-1)/n*n; }

// cuBLASLt TN UE4M3. Padding bytes are required to be zero.
inline Size sf_at(Size row, Size group, Size k) {
    return ((row/128)*padded(k/16,4)/4 + group/4)*512
         + (row%32)*16 + ((row/32)%4)*4 + group%4;
}

struct Encoding {
    std::vector<Byte> codes, sf;
    std::vector<float> factor, smooth;

    void validate(Size m, Size k, bool four) const {
        for (float x : smooth) require(x >= 1.f/4096 && x <= 4096, "invalid smoothing factor");
        for (float x : factor) {
            require(x >= 0 && std::isfinite(x), "invalid weight scale");
            require(!four || x == factor.front(), "NVFP4 needs one global scale");
        }
        if (four) {
            for (Size i = 0; i < padded(m,128); ++i) {
                for (Size j = 0; j < padded(k/16,4); ++j) {
                    const Byte code = sf.at(sf_at(i,j,k));
                    if (code > 126 || ((i >= m || j >= k/16) && code))
                        throw std::runtime_error("invalid NVFP4 scale or padding");
                }
            }
        } else {
            for (Byte code : codes)
                if ((code & 127) == 127) throw std::runtime_error("nonfinite E4M3 weight");
        }
    }

    std::vector<float> decode(Size m, Size k, bool four) const {
        std::vector<float> w(m*k);
        for (Size i = 0; i < w.size(); ++i) {
            if (!four) w[i] = decode8(codes[i]);
            else {
                const Byte value = Byte(codes[i/2] >> (4*(i%2)));
                w[i] = decode4(value)*decode8(sf[sf_at(i/k,(i%k)/16,k)]);
            }
        }
        return w;
    }
};

// Return the global scale; leave the unscaled matrix entries in NCDHW order.
// One peak per tensor is measured before padding or tiling, including for FP4.
inline float pack_cpu(std::span<float> a, Size voxels, bool four, float clip) {
    const float limit = quant::peak(a)*clip;
    const float global = limit/(four ? 2688.f : 448.f);
    if (!four) {
        for (float& v : a) v = global > 0 ? quant::e4(v/global) : 0.f;
        return global;
    }
    require(voxels && a.size()%(16*voxels) == 0, "NVFP4 needs groups of 16");
    for (Size start = 0; start < a.size(); start += 16*voxels) {
        for (Size point = 0; point < voxels; ++point) {
            float* row = a.data()+start+point;
            float maximum = 0;
            for (Size c = 0; c < 16; ++c) {
                float& x = row[c*voxels];
                x = std::clamp(x,-limit,limit);
                maximum = std::max(maximum,std::abs(x));
            }
            const float sf = global > 0 ? quant::e4(maximum/(6.f*global)) : 0.f;
            const float scale = global*sf;
            for (Size c = 0; c < 16; ++c) {
                float& x = row[c*voxels];
                x = scale > 0 ? sf*quant::e2(x/scale) : 0.f;
            }
        }
    }
    return global;
}

struct Product {
    Layer layer;
    bool four = false;
    float clip = 1;
    std::shared_ptr<void> packed;
    std::vector<float> smooth, factor;

    void bind(Backend& b, bool cuda, const Layer& stem, Encoding& bytes) {
        const Size m = layer.out, width = Size(layer.kernel[0]);
        const Size k = layer.in*width*width*width;
        bytes.validate(m,k,four);
        if (cuda) {
#ifdef WF_NN_CUDA
            packed = gpu::prepare_codes(layer,stem,four,clip,bytes.codes,bytes.factor,bytes.smooth,bytes.sf);
            require(bool(packed), "unsupported native packed format in " + layer.precision_name);
#else
            (void)stem;
            throw std::runtime_error("this build has no CUDA backend");
#endif
        } else {
            const Array w{{m,layer.in,width,width,width},bytes.decode(m,k,four)};
            layer = b.convolution(w,nullptr,layer.stride,layer.pad,false);
            smooth = std::move(bytes.smooth);
            factor = std::move(bytes.factor);
        }
    }

    Tensor run(Backend& b, const Tensor& x) const {
#ifdef WF_NN_CUDA
        if (packed) {
            auto y = gpu::apply(packed,layer,x);
            require(bool(y.data), "no native cuBLASLt plan for " + layer.precision_name);
            return y;
        }
#endif
        if (factor.empty()) return b.apply(layer,x);
        auto a = b.download(x);
        quant::rescale(a,smooth,x.shape.voxels(),true);
        const float global = pack_cpu(a,x.shape.voxels(),four,clip);
        // exact() bypasses a redundant input cast. apply() rounds its product to BF16.
        auto result = b.apply(layer,b.exact(x.shape,a.data()));
        auto y = b.download(result);
        const Size voxels = result.shape.voxels();
        for (Size i = 0; i < y.size(); ++i) y[i] *= global*factor[i/voxels];
        return b.upload(result.shape,y.data());
    }
};
} // namespace wf::nn::fiber9
