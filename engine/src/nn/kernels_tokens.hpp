#pragma once
// Kernels of the transformer part: tokens, gated units, attention and resizing.
#include "kernels.hpp"

namespace wf::nn::op {

// [n, c, d, h, w] to tokens with a learned prefix: item is a channel-first index of the output.
struct ToTokens {
    Span x, y;
    Map from, to;
    const float* prefix;  // [count, c]
    Size count;
    WF_NN_FN void operator()(Size i) const {
        const Size t = i%to.v, ci = i/to.v%to.c, n = i/(to.c*to.v);
        y.set(to.at(n, ci, t), t < count ? prefix[t*to.c+ci] : x.get(from.at(n, ci, t-count)));
    }
};

// Drops the prefix: item is a channel-first index of the output.
struct FromTokens {
    Span x, y;
    Map from, to;
    Size count;
    WF_NN_FN void operator()(Size i) const {
        const Size vi = i%to.v, ci = i/to.v%to.c, n = i/(to.c*to.v);
        y.set(to.at(n, ci, vi), x.get(from.at(n, ci, vi+count)));
    }
};

// silu(first half) * second half: item is a channel-first index of the output.
struct Gated {
    Span x, y;
    Map from, to;
    WF_NN_FN void operator()(Size i) const {
        const Size vi = i%to.v, ci = i/to.v%to.c, n = i/(to.c*to.v);
        y.set(to.at(n, ci, vi), activation(x.get(from.at(n, ci, vi)), Act::silu, 0)*x.get(from.at(n, to.c+ci, vi)));
    }
};

// Queries, keys and values of one token of one head as [n, heads, tokens, width]; the values
// carry one more column of ones, so that the product with the weights also gives their sum.
// Queries and keys are RMS normalised and rotated by the position of the token.
struct SplitHeads {
    Span x;       // fused [n, 3*heads*width, tokens]
    Map map;
    Size heads, width, prefix, gd, gh, gw;
    const float *q_weight, *k_weight, *frequencies;  // frequencies [heads, width/2, 3]
    float eps;
    Real q, k, v;
    Size v_width;  // width, or width + 1 for the column of ones
    const float* rope_cs = nullptr;  // optional precomputed [gd*gh*gw, heads, width/2, 2] (cos, sin)
    WF_NN_FN void operator()(Size i) const {
        const Size t = i%map.v, head = i/map.v%heads, n = i/(map.v*heads), pairs = width/2;
        float coords[3]{0, 0, 0};
        const bool rotate = t >= prefix;
        if (rotate && !rope_cs) {
            const Size cell = t-prefix;
            const Size gx = cell%gw, gy = (cell/gw)%gh, gz = cell/(gh*gw);
            coords[0] = 2*((float(gz)+.5f)/float(gd))-1;
            coords[1] = 2*((float(gy)+.5f)/float(gh))-1;
            coords[2] = 2*((float(gx)+.5f)/float(gw))-1;
        }
        for (int which = 0; which < 2; ++which) {
            const Size first = (Size(which)*heads+head)*width;
            const float* weight = which ? k_weight : q_weight;
            const Real out = which ? k : q;
            const Size at = i*width;
            float squares = 0;
            for (Size j = 0; j < width; ++j) {
                const float value = x.get(map.at(n, first+j, t));
                squares += value*value;
            }
            const float scale = 1/sqrtf(squares/float(width)+eps);
            for (Size j = 0; j < pairs; ++j) {
                const float a = x.get(map.at(n, first+j, t))*scale*weight[j];
                const float b = x.get(map.at(n, first+pairs+j, t))*scale*weight[pairs+j];
                if (!rotate) {
                    out.set(at+j, a);
                    out.set(at+pairs+j, b);
                    continue;
                }
                float sine = 0.f, cosine = 1.f;
                if (rope_cs) {
                    const Size idx = (((t-prefix)*heads+head)*pairs+j)*2;
                    cosine = rope_cs[idx];
                    sine = rope_cs[idx+1];
                } else {
                    const float* f = frequencies + (head*pairs+j)*3;
                    const float phase = 6.283185307179586f*(coords[0]*f[0]+coords[1]*f[1]+coords[2]*f[2]);
                    sine = sinf(phase);
                    cosine = cosf(phase);
                }
                out.set(at+j, a*cosine - b*sine);
                out.set(at+pairs+j, b*cosine + a*sine);
            }
        }
        const Size first = (2*heads+head)*width;
        for (Size j = 0; j < width; ++j) {
            float value = x.get(map.at(n, first+j, t));
            if (v.half) value = value > 65504 ? 65504 : value < -65504 ? -65504 : value;
            v.set(i*v_width+j, value);
        }
        if (v_width > width) v.set(i*v_width+width, 1);
    }
};

// Softmax weights of each row in place, not yet divided by their sum: the largest value of
// each row in two steps, then exp(x - largest) of each value. A chunk of scores holds fewer
// than 2^32 values, so the kernels divide 32-bit indices.
constexpr Size SOFTMAX_LANES = 256;

// Largest value of one lane of a row, the columns lane, lane + LANES, ...: item = row*LANES + lane.
// Neighbouring items read neighbouring values.
struct LaneMax {
    Real rows;
    Size width;
    float* partial;
    WF_NN_FN void operator()(Size i) const {
        const std::uint32_t item = std::uint32_t(i), lane = item%std::uint32_t(SOFTMAX_LANES);
        const Size row = Size(item/std::uint32_t(SOFTMAX_LANES))*width;
        float top = -INFINITY;
        for (Size j = lane; j < width; j += SOFTMAX_LANES) {
            const float value = rows.get(row+j);
            if (value > top) top = value;
        }
        partial[i] = top;
    }
};

// The largest partial value of each row.
struct RowMax {
    const float* partial;
    float* out;
    WF_NN_FN void operator()(Size row) const {
        const float* p = partial + row*SOFTMAX_LANES;
        float value = p[0];
        for (Size j = 1; j < SOFTMAX_LANES; ++j) value = p[j] > value ? p[j] : value;
        out[row] = value;
    }
};

struct ScoreExp {
    Real rows;
    Size width;
    const float* top;
    WF_NN_FN void operator()(Size i) const {
        rows.set(i, expf(rows.get(i)-top[std::uint32_t(i)/std::uint32_t(width)]));
    }
};

// Attention sums [n*heads, count, width+1] of the query rows from `first`, divided by the sum
// of their weights in the last column, into the channels of their heads.
struct JoinHeads {
    const float* rows;
    Span y;
    Map map;
    Size heads, width, count, first;
    WF_NN_FN void operator()(Size i) const {
        const Size j = i%width, at = i/width, row = at%count, head = at/count%heads, n = at/(count*heads);
        y.set(map.at(n, head*width+j, first+row), rows[at*(width+1)+j]/rows[at*(width+1)+width]);
    }
};

// Fused attention outputs [n, heads, tokens, width] in float16 into the channels of their heads.
struct JoinFused {
    Real rows;
    Span y;
    Map map;
    Size heads, width;
    WF_NN_FN void operator()(Size i) const {
        const Size j = i%width, t = i/width%map.v, head = i/(width*map.v)%heads, n = i/(width*map.v*heads);
        y.set(map.at(n, head*width+j, t), rows.get(i));
    }
};

// Position and weight of a linear resize with aligned pixel centres.
WF_NN_FN void linear_tap(Size out, Size size, Size target, Size* low, Size* high, float* weight) {
    float at = (float(out)+.5f)*float(size)/float(target)-.5f;
    if (at < 0) at = 0;
    *low = Size(at);
    *high = *low+1 < size ? *low+1 : size-1;
    *weight = at-float(*low);
}

// Trilinear resize: item is a channel-first index of the output.
struct Resize {
    Span x, y;
    Map from, to;
    Size d, h, w, od, oh, ow;
    WF_NN_FN float at(Size n, Size ci, Size z, Size yy, Size xx) const {
        Size z0 = 0, z1 = 0, y0 = 0, y1 = 0, x0 = 0, x1 = 0;
        float fz = 0.0f, fy = 0.0f, fx = 0.0f;
        linear_tap(z, d, od, &z0, &z1, &fz);
        linear_tap(yy, h, oh, &y0, &y1, &fy);
        linear_tap(xx, w, ow, &x0, &x1, &fx);
        const auto value = [&](Size a, Size b, Size c) { return x.get(from.at(n, ci, (a*h+b)*w+c)); };
        const float low = (value(z0, y0, x0)*(1-fx) + value(z0, y0, x1)*fx)*(1-fy) +
                          (value(z0, y1, x0)*(1-fx) + value(z0, y1, x1)*fx)*fy;
        const float high = (value(z1, y0, x0)*(1-fx) + value(z1, y0, x1)*fx)*(1-fy) +
                           (value(z1, y1, x0)*(1-fx) + value(z1, y1, x1)*fx)*fy;
        return low*(1-fz) + high*fz;
    }
    WF_NN_FN void operator()(Size i) const {
        const Size vi = i%to.v, ci = i/to.v%to.c, n = i/(to.c*to.v);
        y.set(to.at(n, ci, vi), at(n, ci, vi/(oh*ow), vi/ow%oh, vi%ow));
    }
};

} // namespace wf::nn::op
