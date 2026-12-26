#pragma once
#include "kernels_tokens.hpp"
#include "log.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace wf::nn {

// Stage times of the attention, printed at exit when SPREZZATURA_NN_PROFILE is 1.
struct AttentionTimes {
    bool on = false;
    double seconds[7]{};
    std::size_t narrow = 0, wide = 0, fused = 0;
    std::chrono::steady_clock::time_point last;
    AttentionTimes() {
        const char* text = std::getenv("SPREZZATURA_NN_PROFILE");
        on = text && text[0] == '1' && !text[1];
    }
    AttentionTimes(const AttentionTimes&) = delete;
    AttentionTimes& operator=(const AttentionTimes&) = delete;
    void lap(int stage) {
        const auto now = std::chrono::steady_clock::now();
        if (stage >= 0) seconds[stage] += std::chrono::duration<double>(now-last).count();
        last = now;
    }
    ~AttentionTimes() {
        if (!on || !(narrow+wide+fused)) return;
        const char* names[7]{"split heads", "scores product", "row maximum", "exponential", "values product", "join heads",
                              "fused attention"};
        char line[256];
        std::snprintf(line, sizeof line,
                      "sprezzatura-nn attention stages: %zu fused calls, %zu with float16 scores, %zu with float32 scores",
                      fused, narrow, wide);
        log_msg(LogLevel::info, "nn.tokens", line);
        for (int i = 0; i < 7; ++i) {
            std::snprintf(line, sizeof line, "  %-20s %9.3f s", names[i], seconds[i]);
            log_msg(LogLevel::info, "nn.tokens", line);
        }
    }
};
// Bytes of the scores of one chunk of query rows: 1 GiB, or SPREZZATURA_NN_ATTENTION_MIB.
// A chunk that fits the cache of the device keeps the scores out of its main memory.
inline std::size_t score_bytes() {
    static const std::size_t bytes = [] {
        const char* text = std::getenv("SPREZZATURA_NN_ATTENTION_MIB");
        long asked = 0;
        if (text && *text) {
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (end != text && *end == '\0') asked = parsed;
        }
        return std::size_t(asked >= 1 && asked <= 4096 ? asked : 1024) << 20;
    }();
    return bytes;
}
inline AttentionTimes& attention_times() {
    static AttentionTimes times;
    return times;
}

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
    const float* rope_cs = nullptr;
    if constexpr (requires { exec.rope_table(r.frequencies.data.get(), Size{}, Size{}, Size{}, Size{}, Size{}); }) {
        rope_cs = exec.rope_table(r.frequencies.data.get(), r.heads, r.pairs, r.grid[0], r.grid[1], r.grid[2]);
    }
    if (half && fused) {
        const auto& s = qkv.shape;
        const Size tokens = s.w, heads = r.heads, width = 2*r.pairs, rows = s.n*heads*tokens;
        need(s.d == 1 && s.h == 1 && heads && r.pairs && s.c == 3*heads*width && q_weight.count == width &&
             k_weight.count == width && r.frequencies.count == heads*r.pairs*3 &&
             tokens == r.prefix + r.grid[0]*r.grid[1]*r.grid[2], "attention shapes differ");
        AttentionTimes& times = attention_times();
        if (times.on) { exec.wait(); times.lap(-1); }
        auto q = exec.allocate(rows*width*2), k = exec.allocate(rows*width*2), v = exec.allocate(rows*width*2);
        auto out = exec.allocate(rows*width*2);
        if constexpr (requires { exec.split_heads_bf16(op::Span{}, op::Map{}, Size{}, Size{}, Size{}, Size{}, Size{}, Size{}, static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), float{}, static_cast<void*>(nullptr), static_cast<void*>(nullptr), static_cast<void*>(nullptr), Size{}); }) {
            if (fused_bf16) {
                exec.split_heads_bf16(span(qkv), map(qkv), heads, width, r.prefix, r.grid[0], r.grid[1], r.grid[2],
                                      raw<float>(q_weight.data), raw<float>(k_weight.data),
                                      raw<float>(r.frequencies.data), rope_cs, eps, q.get(), k.get(), v.get(), rows);
                if (times.on) { exec.wait(); times.lap(0); }
                if (exec.attend_bf16(q.get(), k.get(), v.get(), out.get(), s.n, heads, tokens, width,
                                     1/std::sqrt(float(width)))) {
                    auto y = make({s.n, heads*width, 1, 1, tokens});
                    exec.join_fused_bf16(out.get(), span(y), map(y), heads, width, rows*width);
                    if (times.on) { exec.wait(); times.lap(6); ++times.fused; }
                    return y;
                }
                fused_bf16 = false;
            }
        }
        exec.run(rows, op::SplitHeads{span(qkv), map(qkv), heads, width, r.prefix, r.grid[0], r.grid[1], r.grid[2],
                                      raw<float>(q_weight.data), raw<float>(k_weight.data),
                                      raw<float>(r.frequencies.data), eps, {q.get(), true}, {k.get(), true},
                                      {v.get(), true}, width, rope_cs});
        if (times.on) { exec.wait(); times.lap(0); }
        if (exec.attend(q.get(), k.get(), v.get(), out.get(), s.n, heads, tokens, width, 1/std::sqrt(float(width)))) {
            auto y = make({s.n, heads*width, 1, 1, tokens});
            exec.run(rows*width, op::JoinFused{{out.get(), true}, span(y), map(y), heads, width});
            if (times.on) { exec.wait(); times.lap(6); ++times.fused; }
            return y;
        }
        fused = false;
    }
    if (half && narrow_scores) {
        try {
            return attend(qkv, q_weight, k_weight, eps, r, true);
        } catch (const std::runtime_error& error) {
            log_msg(LogLevel::warn, "nn.tokens",
                    std::string("sprezzatura-nn: FP16 attention failed (") + error.what() +
                    "), retrying scores in FP32");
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
    const float* rope_cs = nullptr;
    if constexpr (requires { exec.rope_table(r.frequencies.data.get(), Size{}, Size{}, Size{}, Size{}, Size{}); }) {
        rope_cs = exec.rope_table(r.frequencies.data.get(), r.heads, r.pairs, r.grid[0], r.grid[1], r.grid[2]);
    }
    const Size rows = s.n*heads*tokens;
    auto q = exec.allocate(rows*width*bytes), k = exec.allocate(rows*width*bytes);
    auto v = exec.allocate(rows*(width+1)*bytes);
    AttentionTimes& times = attention_times();
    const auto lap = [&](int stage) { if (times.on) { exec.wait(); times.lap(stage); } };
    lap(-1);
    exec.run(rows, op::SplitHeads{span(qkv), map(qkv), heads, width, r.prefix, r.grid[0], r.grid[1], r.grid[2],
                                  raw<float>(q_weight.data), raw<float>(k_weight.data), raw<float>(r.frequencies.data),
                                  eps, {q.get(), narrow}, {k.get(), narrow}, {v.get(), narrow}, width+1, rope_cs});
    lap(0);
    auto y = make({s.n, heads*width, 1, 1, tokens});
    // Query rows of all heads in chunks that bound the bytes of the scores.
    const Size batch = s.n*heads;
    const Size chunk = std::max<Size>(1, std::min<Size>(tokens, score_bytes()/bytes/(batch*tokens)));
    auto scores = exec.allocate(batch*chunk*tokens*bytes);
    auto mixed = buffer<float>(batch*chunk*(width+1));
    auto partial = buffer<float>(batch*chunk*op::SOFTMAX_LANES), top = buffer<float>(batch*chunk);
    const op::Real weights{scores.get(), narrow};
    const float scale = 1/std::sqrt(float(width));
    for (Size first = 0; first < tokens; first += chunk) {
        const Size count = std::min(chunk, tokens-first);
        lap(-1);
        exec.product(static_cast<char*>(q.get())+first*width*bytes, tokens*width, k.get(), tokens*width,
                     scores.get(), count*tokens, batch, count, tokens, width, true, scale, narrow, narrow);
        lap(1);
        const Size rows_now = batch*count;
        exec.run(rows_now*op::SOFTMAX_LANES, op::LaneMax{weights, tokens, raw<float>(partial.data)});
        exec.run(rows_now, op::RowMax{raw<float>(partial.data), raw<float>(top.data)});
        lap(2);
        exec.run(rows_now*tokens, op::ScoreExp{weights, tokens, raw<float>(top.data)});
        lap(3);
        exec.product(scores.get(), count*tokens, v.get(), tokens*(width+1), mixed.data.get(), count*(width+1), batch,
                     count, width+1, tokens, false, 1, narrow, false);
        lap(4);
        exec.run(rows_now*width, op::JoinHeads{raw<float>(mixed.data), span(y), map(y), heads, width, count, first});
        lap(5);
    }
    if (times.on) ++(narrow ? times.narrow : times.wide);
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
