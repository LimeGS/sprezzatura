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

// Queries, keys and values of one token of one head as float32 [n, heads, tokens, width].
// Queries and keys are RMS normalised and rotated by the position of the token.
struct SplitHeads {
    Span x;       // fused [n, 3*heads*width, tokens]
    Map map;
    Size heads, width, prefix, gd, gh, gw;
    const float *q_weight, *k_weight, *frequencies;  // frequencies [heads, width/2, 3]
    float eps;
    float *q, *k, *v;
    WF_NN_FN void operator()(Size i) const {
        const Size t = i%map.v, head = i/map.v%heads, n = i/(map.v*heads), pairs = width/2;
        float coords[3]{0, 0, 0};
        const bool rotate = t >= prefix;
        if (rotate) {
            const Size cell = t-prefix;
            coords[0] = 2*((float(cell/(gh*gw))+.5f)/float(gd))-1;
            coords[1] = 2*((float(cell/gw%gh)+.5f)/float(gh))-1;
            coords[2] = 2*((float(cell%gw)+.5f)/float(gw))-1;
        }
        for (int which = 0; which < 2; ++which) {
            const Size first = (Size(which)*heads+head)*width;
            const float* weight = which ? k_weight : q_weight;
            float* out = (which ? k : q) + i*width;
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
                    out[j] = a;
                    out[pairs+j] = b;
                    continue;
                }
                const float* f = frequencies + (head*pairs+j)*3;
                const float phase = 6.283185307179586f*(coords[0]*f[0]+coords[1]*f[1]+coords[2]*f[2]);
                const float sine = sinf(phase), cosine = cosf(phase);
                out[j] = a*cosine - b*sine;
                out[pairs+j] = b*cosine + a*sine;
            }
        }
        const Size first = (2*heads+head)*width;
        for (Size j = 0; j < width; ++j) v[i*width+j] = x.get(map.at(n, first+j, t));
    }
};

// Softmax of each row in place, in four parallel steps over segments of a row.
constexpr Size SOFTMAX_SEGMENT = 256;

// Largest value of one segment: item = row*segments + segment.
struct SegmentMax {
    const float* rows;
    Size width, segments;
    float* partial;
    WF_NN_FN void operator()(Size i) const {
        const Size first = i%segments*SOFTMAX_SEGMENT;
        const Size end = first+SOFTMAX_SEGMENT < width ? first+SOFTMAX_SEGMENT : width;
        const float* row = rows + i/segments*width;
        float top = row[first];
        for (Size j = first+1; j < end; ++j)
            if (row[j] > top) top = row[j];
        partial[i] = top;
    }
};

// Reduces the partial values of each row: the largest value, or the reciprocal of the sum.
struct RowReduce {
    const float* partial;
    Size segments;
    bool sum;
    float* out;
    WF_NN_FN void operator()(Size row) const {
        const float* p = partial + row*segments;
        float value = p[0];
        for (Size j = 1; j < segments; ++j) value = sum ? value+p[j] : (p[j] > value ? p[j] : value);
        out[row] = sum ? 1/value : value;
    }
};

// exp(x - top) of one segment in place and its sum.
struct SegmentExp {
    float* rows;
    Size width, segments;
    const float* top;
    float* partial;
    WF_NN_FN void operator()(Size i) const {
        const Size first = i%segments*SOFTMAX_SEGMENT;
        const Size end = first+SOFTMAX_SEGMENT < width ? first+SOFTMAX_SEGMENT : width;
        float* row = rows + i/segments*width;
        const float shift = top[i/segments];
        float sum = 0;
        for (Size j = first; j < end; ++j) sum += row[j] = expf(row[j]-shift);
        partial[i] = sum;
    }
};

struct RowScale {
    float* rows;
    Size width;
    const float* scale;
    WF_NN_FN void operator()(Size i) const { rows[i] *= scale[i/width]; }
};

// Attention outputs [n*heads, count, width] of the query rows from `first` into the channels of their heads.
struct JoinHeads {
    const float* rows;
    Span y;
    Map map;
    Size heads, width, count, first;
    WF_NN_FN void operator()(Size i) const {
        const Size j = i%width, row = i/width%count, head = i/(width*count)%heads, n = i/(width*count*heads);
        y.set(map.at(n, head*width+j, first+row), rows[i]);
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
        Size z0, z1, y0, y1, x0, x1;
        float fz, fy, fx;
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
