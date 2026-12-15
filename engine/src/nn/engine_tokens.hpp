#pragma once
#include "kernels_tokens.hpp"

namespace wf::nn {

template<class Exec> Tensor Engine<Exec>::tokens(const Tensor& x, const Buffer& prefix, Size count) {
    const auto& s = x.shape;
    need(prefix.count == count*s.c, "token prefix differs");
    auto y = make({s.n, s.c, 1, 1, count+s.voxels()});
    exec.run(y.shape.count(), op::ToTokens{span(x), span(y), map(x), map(y), raw<float>(prefix.data), count});
    return y;
}

template<class Exec> Tensor Engine<Exec>::grid(const Tensor& x, Size prefix, std::array<Size, 3> size) {
    const auto& s = x.shape;
    need(s.d == 1 && s.h == 1 && s.w == prefix+size[0]*size[1]*size[2], "token grid differs");
    auto y = make({s.n, s.c, size[0], size[1], size[2]});
    exec.run(y.shape.count(), op::FromTokens{span(x), span(y), map(x), map(y), prefix});
    return y;
}

template<class Exec> Tensor Engine<Exec>::gated(const Tensor& x) {
    auto shape = x.shape;
    need(shape.c%2 == 0, "a gated unit needs an even number of channels");
    shape.c /= 2;
    auto y = make(shape);
    exec.run(shape.count(), op::Gated{span(x), span(y), map(x), map(y)});
    return y;
}

// Each head: softmax(scale * Q K^T) V in float32, in chunks of query rows that bound the memory.
template<class Exec>
Tensor Engine<Exec>::attention(const Tensor& qkv, const Buffer& q_weight, const Buffer& k_weight, float eps,
                               const Rotary& r) {
    const auto& s = qkv.shape;
    const Size tokens = s.w, heads = r.heads, width = 2*r.pairs;
    need(s.d == 1 && s.h == 1 && heads && r.pairs && s.c == 3*heads*width && q_weight.count == width &&
         k_weight.count == width && r.frequencies.count == heads*r.pairs*3 &&
         tokens == r.prefix + r.grid[0]*r.grid[1]*r.grid[2], "attention shapes differ");
    const Size rows = s.n*heads*tokens;
    auto q = buffer<float>(rows*width), k = buffer<float>(rows*width), v = buffer<float>(rows*width);
    exec.run(rows, op::SplitHeads{span(qkv), map(qkv), heads, width, r.prefix, r.grid[0], r.grid[1], r.grid[2],
                                  raw<float>(q_weight.data), raw<float>(k_weight.data), raw<float>(r.frequencies.data),
                                  eps, raw<float>(q.data), raw<float>(k.data), raw<float>(v.data)});
    auto y = make({s.n, heads*width, 1, 1, tokens});
    // Query rows of all heads in chunks whose scores stay near 1 GiB.
    const Size batch = s.n*heads, chunk = std::max<Size>(1, std::min<Size>(tokens, (Size(1) << 28)/(batch*tokens)));
    const Size segments = (tokens+op::SOFTMAX_SEGMENT-1)/op::SOFTMAX_SEGMENT;
    auto scores = buffer<float>(batch*chunk*tokens), mixed = buffer<float>(batch*chunk*width);
    auto partial = buffer<float>(batch*chunk*segments), reduced = buffer<float>(batch*chunk);
    const float scale = 1/std::sqrt(float(width));
    for (Size first = 0; first < tokens; first += chunk) {
        const Size count = std::min(chunk, tokens-first);
        exec.product(raw<float>(q.data)+first*width, tokens*width, raw<float>(k.data), tokens*width,
                     raw<float>(scores.data), count*tokens, batch, count, tokens, width, true, scale);
        const Size rows_now = batch*count;
        exec.run(rows_now*segments, op::SegmentMax{raw<float>(scores.data), tokens, segments, raw<float>(partial.data)});
        exec.run(rows_now, op::RowReduce{raw<float>(partial.data), segments, false, raw<float>(reduced.data)});
        exec.run(rows_now*segments, op::SegmentExp{raw<float>(scores.data), tokens, segments,
                                                   raw<float>(reduced.data), raw<float>(partial.data)});
        exec.run(rows_now, op::RowReduce{raw<float>(partial.data), segments, true, raw<float>(reduced.data)});
        exec.run(rows_now*tokens, op::RowScale{raw<float>(scores.data), tokens, raw<float>(reduced.data)});
        exec.product(raw<float>(scores.data), count*tokens, raw<float>(v.data), tokens*width, raw<float>(mixed.data),
                     count*width, batch, count, width, tokens, false, 1);
        exec.run(batch*count*width, op::JoinHeads{raw<float>(mixed.data), span(y), map(y), heads, width, count, first});
    }
    return y;
}

template<class Exec> Tensor Engine<Exec>::resize(const Tensor& x, std::array<Size, 3> size) {
    const auto& s = x.shape;
    need(size[0] && size[1] && size[2], "invalid resize");
    const Shape shape{s.n, s.c, size[0], size[1], size[2]};
    Tensor y{shape, exec.allocate(shape.count()*(x.half ? 2 : 4)), x.half, x.last};
    exec.run(y.shape.count(), op::Resize{span(x), span(y), map(x), map(y), s.d, s.h, s.w, size[0], size[1], size[2]});
    return y;
}

} // namespace wf::nn
