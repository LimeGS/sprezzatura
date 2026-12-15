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

// Each head: softmax(scale * Q K^T) V in chunks of query rows that bound the memory. In bfloat16
// storage the operands and the scores are float16, if the device multiplies float16 matrices.
template<class Exec>
Tensor Engine<Exec>::attention(const Tensor& qkv, const Buffer& q_weight, const Buffer& k_weight, float eps,
                               const Rotary& r) {
    if (half && narrow_scores) {
        try {
            return attend(qkv, q_weight, k_weight, eps, r, true);
        } catch (const std::runtime_error&) {
            narrow_scores = false;
        }
    }
    return attend(qkv, q_weight, k_weight, eps, r, false);
}

template<class Exec>
Tensor Engine<Exec>::attend(const Tensor& qkv, const Buffer& q_weight, const Buffer& k_weight, float eps,
                            const Rotary& r, bool narrow) {
    const auto& s = qkv.shape;
    const Size tokens = s.w, heads = r.heads, width = 2*r.pairs, bytes = narrow ? 2 : 4;
    need(s.d == 1 && s.h == 1 && heads && r.pairs && s.c == 3*heads*width && q_weight.count == width &&
         k_weight.count == width && r.frequencies.count == heads*r.pairs*3 &&
         tokens == r.prefix + r.grid[0]*r.grid[1]*r.grid[2], "attention shapes differ");
    const Size rows = s.n*heads*tokens;
    auto q = exec.allocate(rows*width*bytes), k = exec.allocate(rows*width*bytes);
    auto v = exec.allocate(rows*(width+1)*bytes);
    exec.run(rows, op::SplitHeads{span(qkv), map(qkv), heads, width, r.prefix, r.grid[0], r.grid[1], r.grid[2],
                                  raw<float>(q_weight.data), raw<float>(k_weight.data), raw<float>(r.frequencies.data),
                                  eps, {q.get(), narrow}, {k.get(), narrow}, {v.get(), narrow}});
    auto y = make({s.n, heads*width, 1, 1, tokens});
    // Query rows of all heads in chunks whose scores stay near 1 GiB.
    const Size batch = s.n*heads;
    const Size chunk = std::max<Size>(1, std::min<Size>(tokens, (Size(1) << (narrow ? 29 : 28))/(batch*tokens)));
    const Size segments = (tokens+op::SOFTMAX_SEGMENT-1)/op::SOFTMAX_SEGMENT;
    auto scores = exec.allocate(batch*chunk*tokens*bytes);
    auto mixed = buffer<float>(batch*chunk*(width+1));
    auto partial = buffer<float>(batch*chunk*segments), top = buffer<float>(batch*chunk);
    const op::Real weights{scores.get(), narrow};
    const float scale = 1/std::sqrt(float(width));
    for (Size first = 0; first < tokens; first += chunk) {
        const Size count = std::min(chunk, tokens-first);
        exec.product(static_cast<char*>(q.get())+first*width*bytes, tokens*width, k.get(), tokens*width,
                     scores.get(), count*tokens, batch, count, tokens, width, true, scale, narrow, narrow);
        const Size rows_now = batch*count;
        exec.run(rows_now*segments, op::SegmentMax{weights, tokens, segments, raw<float>(partial.data)});
        exec.run(rows_now, op::RowMax{raw<float>(partial.data), segments, raw<float>(top.data)});
        exec.run(rows_now*tokens, op::ScoreExp{weights, tokens, raw<float>(top.data)});
        exec.product(scores.get(), count*tokens, v.get(), tokens*(width+1), mixed.data.get(), count*(width+1), batch,
                     count, width+1, tokens, false, 1, narrow, false);
        exec.run(rows_now*width, op::JoinHeads{raw<float>(mixed.data), span(y), map(y), heads, width, count, first});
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
