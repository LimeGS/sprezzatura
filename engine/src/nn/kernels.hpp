#pragma once
// Element kernels shared by the CPU and the CUDA backend. Each kernel is a
// small value type whose operator() computes one output item, so one source
// defines the arithmetic of both backends.
#include "tensor.hpp"

#include <cmath>
#include <cstring>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#define WF_NN_FN __host__ __device__ inline
#else
#define WF_NN_FN inline
#endif

namespace wf::nn::op {

using Size = std::size_t;

WF_NN_FN float from_bf16(std::uint16_t bits) {
    const std::uint32_t wide = std::uint32_t(bits) << 16;
    float out = 0.0f;
    memcpy(&out, &wide, 4);
    return out;
}

// Round to nearest, ties to even.
WF_NN_FN std::uint16_t to_bf16(float value) {
    std::uint32_t bits = 0;
    memcpy(&bits, &value, 4);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return std::uint16_t(bits >> 16);
}

// Round to nearest, ties to even.
WF_NN_FN std::uint16_t to_half(float value) {
#ifdef __CUDA_ARCH__
    return __half_as_ushort(__float2half(value));
#else
    std::uint32_t x = 0;
    memcpy(&x, &value, 4);
    const std::uint32_t sign = x >> 16 & 0x8000u;
    x &= 0x7fffffffu;
    if (x >= 0x7f800000u) return std::uint16_t(sign | (x > 0x7f800000u ? 0x7e00u : 0x7c00u));
    const int e = int(x >> 23)-127+15;
    std::uint32_t m = x & 0x7fffffu;
    if (e >= 31) return std::uint16_t(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return std::uint16_t(sign);
        m |= 0x800000u;
        const int shift = 14-e;
        std::uint32_t half = m >> shift;
        const std::uint32_t rest = m & ((1u << shift)-1), middle = 1u << (shift-1);
        if (rest > middle || (rest == middle && (half & 1))) ++half;
        return std::uint16_t(sign | half);
    }
    std::uint32_t half = std::uint32_t(e) << 10 | m >> 13;
    const std::uint32_t rest = m & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (half & 1))) ++half;
    return std::uint16_t(sign | half);
#endif
}

WF_NN_FN float from_half(std::uint16_t bits) {
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(bits));
#else
    const std::uint32_t sign = std::uint32_t(bits & 0x8000u) << 16, e = bits >> 10 & 31u, m = bits & 0x3ffu;
    std::uint32_t x = 0;
    if (e == 0) {
        const float small = float(m)*5.9604644775390625e-8f;  // m * 2^-24
        memcpy(&x, &small, 4);
        x |= sign;
    } else if (e == 31) {
        x = sign | 0x7f800000u | m << 13;
    } else {
        x = sign | (e+112) << 23 | m << 13;
    }
    float out = 0.0f;
    memcpy(&out, &x, 4);
    return out;
#endif
}

// Attention operands in float32 or float16.
struct Real {
    void* data;
    bool half;
    WF_NN_FN float get(Size i) const {
        return half ? from_half(static_cast<const std::uint16_t*>(data)[i]) : static_cast<const float*>(data)[i];
    }
    WF_NN_FN void set(Size i, float value) const {
        if (half) static_cast<std::uint16_t*>(data)[i] = to_half(value);
        else static_cast<float*>(data)[i] = value;
    }
};

// Activations in float32 or bfloat16 storage.
struct Span {
    void* data;
    bool half;
    WF_NN_FN float get(Size i) const {
        return half ? from_bf16(static_cast<const std::uint16_t*>(data)[i]) : static_cast<const float*>(data)[i];
    }
    WF_NN_FN void set(Size i, float value) const {
        if (half) static_cast<std::uint16_t*>(data)[i] = to_bf16(value);
        else static_cast<float*>(data)[i] = value;
    }
};

// Quotient and remainder of item indices. A device divides 32-bit integers
// several times faster than 64-bit ones, and nearly every index fits.
WF_NN_FN Size over(Size a, Size b) { return (a | b) >> 32 ? a/b : Size(std::uint32_t(a)/std::uint32_t(b)); }
WF_NN_FN Size rest(Size a, Size b) { return (a | b) >> 32 ? a%b : Size(std::uint32_t(a)%std::uint32_t(b)); }

// Index of (sample, channel, voxel) in channel-first or channel-last order.
struct Map {
    Size c, v;
    bool last;
    WF_NN_FN Size at(Size n, Size ci, Size vi) const { return n*c*v + (last ? vi*c+ci : ci*v+vi); }
    // The channel-first index `i` in storage order.
    WF_NN_FN Size plain(Size i) const {
        if (!last) return i;
        const Size inner = rest(i, c*v);
        return i-inner + rest(inner, v)*c + over(inner, v);
    }
    // The channel of the storage index `i`.
    WF_NN_FN Size channel(Size i) const {
        const Size inner = rest(i, c*v);
        return last ? rest(inner, c) : over(inner, v);
    }
};

WF_NN_FN float activation(float x, Act act, float slope) {
    switch (act) {
    case Act::relu: return x > 0 ? x : 0;
    case Act::leaky: return x > 0 ? x : slope*x;
    case Act::silu: return x/(1+expf(-x));
    default: return x;
    }
}

struct FromBytes {
    const std::uint8_t* source;
    Span out;
    WF_NN_FN void operator()(Size i) const { out.set(i, float(source[i])); }
};

// Contiguous storage needs no channel indexing or per-element type dispatch.
struct UnpackBF16 {
    const std::uint16_t* x;
    float* out;
    WF_NN_FN void operator()(Size i) const { out[i] = from_bf16(x[i]); }
};

struct PackBF16 {
    const float* source;
    std::uint16_t* x;
    WF_NN_FN void operator()(Size i) const { x[i] = to_bf16(source[i]); }
};

struct Unpack {
    Span x;
    Map map;
    float* out;
    WF_NN_FN void operator()(Size i) const { out[i] = x.get(map.plain(i)); }
};

struct Pack {
    const float* source;
    Span x;
    Map map;
    WF_NN_FN void operator()(Size i) const { x.set(map.plain(i), source[i]); }
};

// Sum and sum of squares of one chunk of one group: item = (sample*groups + group)*chunks + chunk.
struct Moments {
    Span x;
    Map map;
    Size groups, chunks, length;
    double* partial;
    WF_NN_FN void operator()(Size i) const {
        const Size chunk = i%chunks, group = i/chunks%groups, n = i/(chunks*groups), width = map.c/groups;
        const Size first = chunk*length, end = first+length < map.v ? first+length : map.v;
        double sum = 0, squares = 0;
        for (Size ci = group*width; ci < (group+1)*width; ++ci)
            for (Size vi = first; vi < end; ++vi) {
                const double value = x.get(map.at(n, ci, vi));
                sum += value;
                squares += value*value;
            }
        partial[2*i] = sum;
        partial[2*i+1] = squares;
    }
};

// Mean and reciprocal deviation of one group from its chunks.
struct Deviation {
    const double* partial;
    Size chunks;
    double count, eps, floor;
    bool unbiased;
    float *mean, *scale;
    WF_NN_FN void operator()(Size i) const {
        double sum = 0, squares = 0;
        for (Size k = 0; k < chunks; ++k) {
            sum += partial[2*(i*chunks+k)];
            squares += partial[2*(i*chunks+k)+1];
        }
        const double m = sum/count;
        double variance = squares/count-m*m;
        if (variance < 0) variance = 0;
        if (unbiased) variance *= count/(count > 1 ? count-1 : 1);
        double deviation = sqrt(variance+eps);
        if (deviation < floor) deviation = floor;
        mean[i] = float(m);
        scale[i] = float(1/deviation);
    }
};

// y = act(weight * (x - mean) * scale + bias [+ residual]), in storage order.
struct Normalise {
    Span x;
    Map map;
    Size groups;
    const float *mean, *scale, *weight, *bias;
    Act act;
    float slope;
    Span residual{nullptr, false};  // same shape and storage as x, or none
    bool round_before_add = false;
    WF_NN_FN void operator()(Size i) const {
        const Size ci = map.channel(i), group = over(i, map.c*map.v)*groups + over(ci, map.c/groups);
        apply(i, ci, group);
    }
    WF_NN_FN void apply(Size i, Size ci, Size group) const {
        float value = (x.get(i)-mean[group])*scale[group];
        if (weight) value = value*weight[ci] + bias[ci];
        // Qual adds the skip after a BF16 store. The Winding decoder adds before rounding.
        if (round_before_add && x.half) value = from_bf16(to_bf16(value));
        if (residual.data) value += residual.get(i);
        x.set(i, activation(value, act, slope));
    }
};

// Normalisation over the channels of one position: item = sample*voxels + voxel.
struct ChannelNorm {
    Span x, out;
    Map map;
    const float *weight, *bias;
    float eps;
    Act act;
    Span residual{nullptr, false};  // same shape and storage as x, or none
    WF_NN_FN void operator()(Size i) const {
        const Size n = i/map.v, vi = i%map.v;
        float sum = 0;
        for (Size ci = 0; ci < map.c; ++ci) sum += x.get(map.at(n, ci, vi));
        const float mean = sum/float(map.c);
        float squares = 0;
        for (Size ci = 0; ci < map.c; ++ci) {
            const float d = x.get(map.at(n, ci, vi))-mean;
            squares += d*d;
        }
        const float scale = 1/sqrtf(squares/float(map.c)+eps);
        for (Size ci = 0; ci < map.c; ++ci) {
            const Size at = map.at(n, ci, vi);
            float value = weight[ci]*((x.get(at)-mean)*scale)+bias[ci];
            if (residual.data) value += residual.get(at);
            out.set(at, activation(value, act, 0));
        }
    }
};

// Adds one value per channel, in storage order.
struct AddBias {
    Span x;
    Map map;
    const float* bias;
    WF_NN_FN void operator()(Size i) const {
        x.set(i, x.get(i) + bias[map.channel(i)]);
    }
};

struct Activate {
    Span x;
    Act act;
    float slope;
    WF_NN_FN void operator()(Size i) const { x.set(i, activation(x.get(i), act, slope)); }
};

struct Add {
    Span a, b;
    Map map;
    const float* scale;
    Act act;
    float slope;
    WF_NN_FN void operator()(Size i) const {
        const float other = b.get(i);
        a.set(i, activation(a.get(i) + (scale ? scale[map.channel(i)]*other : other), act, slope));
    }
};

// Mean over stride boxes: item is a channel-first index of the output.
struct AveragePool {
    Span x, y;
    Map from, to;
    Size h, w, oh, ow, sd, sh, sw;
    WF_NN_FN void operator()(Size i) const {
        const Size vi = rest(i, to.v), ci = rest(over(i, to.v), to.c), n = over(i, to.c*to.v);
        const Size z = over(vi, oh*ow), yy = rest(over(vi, ow), oh), xx = rest(vi, ow);
        float sum = 0;
        for (Size dz = 0; dz < sd; ++dz)
            for (Size dy = 0; dy < sh; ++dy)
                for (Size dx = 0; dx < sw; ++dx)
                    sum += x.get(from.at(n, ci, ((z*sd+dz)*h + yy*sh+dy)*w + xx*sw+dx));
        y.set(to.at(n, ci, vi), sum/float(sd*sh*sw));
    }
};

// Preserve the layout when copying or changing storage precision.
struct CastCopy {
    Span x, y;
    WF_NN_FN void operator()(Size i) const { y.set(i, x.get(i)); }
};

// Copies the channels of one part into a wider tensor: item is a channel-first index of the part.
struct CopyChannels {
    Span x, y;
    Map from, to;
    Size offset;
    WF_NN_FN void operator()(Size i) const {
        const Size vi = rest(i, from.v), ci = rest(over(i, from.v), from.c), n = over(i, from.c*from.v);
        y.set(to.at(n, offset+ci, vi), x.get(from.at(n, ci, vi)));
    }
};

// Softmax over the channels; keeps channels 1 and 2. Item = sample*voxels + voxel.
struct FibreSoftmax {
    Span x;
    Map map;
    float* out;  // [n, 2, v]
    WF_NN_FN void operator()(Size i) const {
        const Size n = i/map.v, vi = i%map.v;
        float top = x.get(map.at(n, 0, vi));
        for (Size ci = 1; ci < map.c; ++ci) {
            const float value = x.get(map.at(n, ci, vi));
            if (value > top) top = value;
        }
        float sum = 0, kept[2] = {0, 0};
        for (Size ci = 0; ci < map.c; ++ci) {
            const float e = expf(x.get(map.at(n, ci, vi))-top);
            sum += e;
            if (ci == 1 || ci == 2) kept[ci-1] = e;
        }
        out[(n*2)*map.v+vi] = kept[0]/sum;
        out[(n*2+1)*map.v+vi] = kept[1]/sum;
    }
};

WF_NN_FN std::uint8_t level(float value) {
    const float scaled = rintf(value*255);
    return std::uint8_t(scaled < 0 ? 0 : scaled > 255 ? 255 : scaled);
}

// One reply byte of the fibre stream. A sample holds, for both families, the
// optional unpooled core and then the core pooled by two.
struct FibreBytes {
    const float* p;  // [n, 2, w, w, w]
    Size width, border, core;
    bool both;
    std::uint8_t* out;
    WF_NN_FN void operator()(Size i) const {
        const Size half = core/2, full = both ? 2*core*core*core : 0, each = full + 2*half*half*half;
        const Size n = i/each;
        Size r = i%each;
        const float* sample = p + n*2*width*width*width;
        if (r < full) {
            const Size family = r/(core*core*core);
            r %= core*core*core;
            const Size z = r/(core*core)+border, y = r/core%core+border, x = r%core+border;
            out[i] = level(sample[((family*width+z)*width+y)*width+x]);
            return;
        }
        r -= full;
        const Size family = r/(half*half*half);
        r %= half*half*half;
        const Size z = 2*(r/(half*half))+border, y = 2*(r/half%half)+border, x = 2*(r%half)+border;
        float sum = 0;
        for (Size dz = 0; dz < 2; ++dz)
            for (Size dy = 0; dy < 2; ++dy)
                for (Size dx = 0; dx < 2; ++dx) sum += sample[((family*width+z+dz)*width+y+dy)*width+x+dx];
        out[i] = level(sum/8);
    }
};

// Marks a chunk that holds a value which is not finite.
struct NotFinite {
    const float* p;
    Size count, length;
    std::uint8_t* flag;
    WF_NN_FN void operator()(Size i) const {
        const Size end = (i+1)*length < count ? (i+1)*length : count;
        std::uint8_t bad = 0;
        for (Size k = i*length; k < end; ++k)
            if (!(p[k]-p[k] == 0)) bad = 1;
        flag[i] = bad;
    }
};

} // namespace wf::nn::op
