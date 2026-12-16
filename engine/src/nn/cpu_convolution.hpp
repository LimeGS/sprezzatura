#pragma once
// Cache-blocked CPU convolution. Output columns and filters are independent;
// the reduction for each element stays in input-channel, Z, Y, X order.
#include "tensor.hpp"

#include <algorithm>

namespace wf::nn::cpu_conv {

using Size = std::size_t;
inline constexpr Size filters = 8;
#if defined(__AVX512F__)
inline constexpr Size columns = 32;
#elif defined(__AVX2__)
inline constexpr Size columns = 8;
#else
inline constexpr Size columns = 4;
#endif
inline constexpr Size panel = 216; // Eight 3x3x3 input channels.

inline bool supported(const Layer& l) {
    return !l.transposed && l.out && l.out%filters == 0 && l.in &&
           (l.kernel == std::array{3,3,3} || l.kernel == std::array{1,1,1});
}

inline Size tap_count(const Layer& l) {
    return Size(l.kernel[0])*Size(l.kernel[1])*Size(l.kernel[2]);
}

// Store each group of eight filters together instead of retaining a second copy.
inline void pack(const Layer& l, const float* src, float* dst) {
    const Size k = l.in*tap_count(l);
    for (Size oc = 0; oc < l.out; oc += filters)
        for (Size t = 0; t < k; ++t)
            for (Size j = 0; j < filters; ++j)
                dst[(oc*k+t*filters)+j] = src[(oc+j)*k+t];
}

// The compiler can vectorize across columns without reassociating a single sum.
inline void product(float* out, Size stride, const float* weights, const float* patch,
                    Size length, Size count, bool first, const float* bias) {
    alignas(64) float tile[filters][columns]{};
    for (Size j = 0; j < filters; ++j) {
        if (!first) std::copy_n(out+j*stride, count, tile[j]);
        else if (bias) std::fill_n(tile[j], columns, bias[j]);
    }
    for (Size t = 0; t < length; ++t) {
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC unroll 8
#endif
        for (Size j = 0; j < filters; ++j)
            for (Size i = 0; i < columns; ++i)
                tile[j][i] += weights[t*filters+j]*patch[t*columns+i];
    }
    for (Size j = 0; j < filters; ++j) std::copy_n(tile[j], count, out+j*stride);
}

// Gather one spatial tile. Compute clipped row bounds once for all input
// channels, without materializing the full lowered volume.
inline void lower(const Layer& l, Shape xs, Shape ys, const float* x, Size channels,
                  Size pos, Size count, float* patch) {
    const Size taps = tap_count(l);
    if (taps == 1 && l.stride == std::array{1,1,1} && l.pad == std::array{0,0,0}) {
        for (Size ic = 0; ic < channels; ++ic) {
            std::copy_n(x+ic*xs.voxels()+pos, count, patch+ic*columns);
            std::fill(patch+ic*columns+count, patch+(ic+1)*columns, 0.f);
        }
        return;
    }
    std::fill_n(patch, channels*taps*columns, 0.f);
    for (Size done = 0; done < count;) {
        const Size pixel = pos+done, row = pixel/ys.w;
        const Size run = std::min(count-done, ys.w-pixel%ys.w);
        const Size sx = Size(l.stride[2]);
        for (int a = 0; a < l.kernel[0]; ++a) {
            // Unsigned underflow at a padded border also fails the bound.
            const Size z = row/ys.h*Size(l.stride[0])+Size(a)*Size(l.dilation[0])-Size(l.pad[0]);
            if (z >= xs.d) continue;
            for (int b = 0; b < l.kernel[1]; ++b) {
                const Size y = row%ys.h*Size(l.stride[1])+Size(b)*Size(l.dilation[1])-Size(l.pad[1]);
                if (y >= xs.h) continue;
                for (int c = 0; c < l.kernel[2]; ++c) {
                    const Size start = pixel%ys.w*sx+Size(c)*Size(l.dilation[2]);
                    const Size pad = Size(l.pad[2]);
                    const Size skip = start < pad ? (pad-start+sx-1)/sx : 0;
                    const Size first = start+skip*sx-pad;
                    if (skip >= run || first >= xs.w) continue;
                    const Size width = std::min(run-skip, (xs.w-first+sx-1)/sx);
                    const Size tap = (Size(a)*Size(l.kernel[1])+Size(b))*Size(l.kernel[2])+Size(c);
                    const float* src = x+(z*xs.h+y)*xs.w+first;
                    float* dst = patch+tap*columns+done+skip;
                    for (Size ic = 0; ic < channels; ++ic) {
                        const auto* in = src+ic*xs.voxels();
                        auto* to = dst+ic*taps*columns;
                        if (sx == 1) std::copy_n(in, width, to);
                        else for (Size i = 0; i < width; ++i) to[i] = in[i*sx];
                    }
                }
            }
        }
        done += run;
    }
}

template<class Parallel>
void convolve(const Layer& l, const float* weights, const float* bias, const float* x, Shape xs,
              float* out, Shape ys, Size workers, Parallel parallel) {
    const Size taps = tap_count(l);
    const Size pixels = ys.voxels(), tiles = (pixels+columns-1)/columns;
    if (!ys.n || !tiles) return;
    const Size groups = ys.c/filters;
    // On the smallest feature maps split the filters as well as the tiles.
    const Size parts = std::min(groups, (workers+tiles*ys.n-1)/(tiles*ys.n));
    parallel(ys.n*tiles*parts, [&](Size begin, Size end) {
        alignas(64) float patch[panel*columns];
        for (Size task = begin; task < end; ++task) {
            const Size part = task%parts, sample = task/parts/tiles;
            const Size pos = task/parts%tiles*columns, count = std::min(columns, pixels-pos);
            for (Size ic = 0; ic < xs.c; ic += panel/taps) {
                const Size channels = std::min(xs.c-ic, panel/taps);
                lower(l, xs, ys, x+(sample*xs.c+ic)*xs.voxels(), channels, pos, count, patch);
                for (Size g = part*groups/parts; g < (part+1)*groups/parts; ++g) {
                    const Size oc = g*filters;
                    product(out+(sample*ys.c+oc)*pixels+pos, pixels,
                            weights+(oc*xs.c+ic*filters)*taps, patch, channels*taps,
                            count, ic == 0, bias ? bias+oc : nullptr);
                }
            }
        }
    });
}
} // namespace wf::nn::cpu_conv
