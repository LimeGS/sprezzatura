// Exercise BF16 spatial channel tiles, remainder handling and independent
// filters with identical cuDNN geometry. All values are dyadic for exact checks.
#include "tensor.hpp"

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace {
using namespace wf::nn;

void check_layout(const char* layout) {
    auto gpu = make_backend("cuda:0", "bf16", layout);
    if (gpu->describe().find("shared measured algorithms") == std::string::npos)
        throw std::runtime_error("missing BF16 shared algorithm mode");

    // Several moment blocks, multiple samples and a partial final spatial tile.
    const Shape s{2, 16, 8, 17, 33};
    std::vector<float> data(s.count()), weights(s.c), bias(s.c);
    for (std::size_t c = 0; c < s.c; ++c) {
        weights[c] = float(c+1);
        bias[c] = float(c)/8;
    }
    for (const std::size_t groups : {4u, 16u}) {
        std::vector<float> expected(data.size());
        for (std::size_t i = 0; i < data.size(); ++i) {
            const auto plane = i/s.voxels(), c = plane%s.c, g = plane/(s.c/groups);
            const float value = (i%2) ? -1.f : 1.f;
            data[i] = float(g) + value*(g%2 ? 2.f : 1.f);
            expected[i] = weights[c]*value+bias[c]+.25f;
        }
        auto x = gpu->upload(s, data.data());
        auto skip = gpu->upload(s, std::vector<float>(s.count(), .25f).data());
        gpu->group_norm(x, groups, gpu->floats(weights), gpu->floats(bias), 0.f, Act::none, 0, &skip);
        if (gpu->download(x) != expected) throw std::runtime_error("BF16 group normalization changed");
    }
    // Convolution bias is added after writing the BF16 product.
    const Shape small{2, 16, 5, 7, 11};
    for (std::size_t i = 0; i < small.count(); ++i) data[i] = float(i%4+i/(small.c*small.voxels()));
    const auto input = gpu->upload(small, data.data());
    const auto concat = gpu->download(gpu->concatenate({input, input}));
    const auto width = small.c*small.voxels();
    for (std::size_t n = 0; n < small.n; ++n)
        for (std::size_t i = 0; i < 2*width; ++i)
            if (concat.at(n*2*width+i) != data[n*width+i%width])
                throw std::runtime_error("BF16 skip concatenation changed");
    const Array b{{s.c}, bias};
    for (const float gain : {1.f, 2.f}) {
        Array filter{{s.c, s.c, 3, 3, 3}, std::vector<float>(s.c*s.c*27)};
        for (std::size_t c = 0; c < s.c; ++c) filter.data[(c*s.c+c)*27+13] = gain;
        const auto layer = gpu->convolution(filter, &b, {1,1,1}, {1,1,1}, false);
        for (int pass = 0; pass < 2; ++pass) {
            const auto values = gpu->download(gpu->apply(layer, input));
            for (std::size_t i = 0; i < small.count(); ++i)
                if (values.at(i) != gain*data[i] + bias[(i/small.voxels())%s.c])
                    throw std::runtime_error("BF16 convolution or bias changed");
        }
    }

    // Batch > 1 attention must match independent batch == 1 runs on every sample.
    const std::size_t heads = 4, pairs = 16, head_width = 2*pairs, prefix = 1, tokens = 9;
    const Shape qkv_s{2, 3*heads*head_width, 1, 1, tokens};
    const Shape qkv_1{1, 3*heads*head_width, 1, 1, tokens};
    std::vector<float> qkv_data(qkv_s.count());
    for (std::size_t n = 0; n < 2; ++n)
        for (std::size_t c = 0; c < qkv_s.c; ++c)
            for (std::size_t t = 0; t < tokens; ++t) {
                const int code = int((n*11 + c*7 + t*5 + (n ? 3 : 0)) % 17) - 8;
                qkv_data[(n*qkv_s.c + c)*tokens + t] = float(code) / 8.f;
            }
    std::vector<float> qw(head_width, 1.f), kw(head_width, 1.f), freqs(heads*pairs*3);
    for (std::size_t i = 0; i < freqs.size(); ++i) freqs[i] = float(int(i % 7) - 3) / 16.f;
    Rotary rotary{gpu->floats(freqs), heads, pairs, prefix, {2, 2, 2}};
    const auto q_buf = gpu->floats(qw), k_buf = gpu->floats(kw);
    const auto out_b2 = gpu->download(gpu->attention(gpu->upload(qkv_s, qkv_data.data()), q_buf, k_buf, 1e-5f, rotary));
    const std::size_t one_n = heads*head_width*tokens;
    const auto out_0 = gpu->download(gpu->attention(gpu->upload(qkv_1, qkv_data.data()), q_buf, k_buf, 1e-5f, rotary));
    const auto out_1 = gpu->download(gpu->attention(gpu->upload(qkv_1, qkv_data.data() + qkv_1.count()), q_buf, k_buf, 1e-5f, rotary));
    float max_diff_01 = 0.f;
    for (std::size_t i = 0; i < one_n; ++i) {
        const float v0 = out_b2.at(i), v1 = out_b2.at(one_n + i);
        if (!std::isfinite(v0) || !std::isfinite(v1))
            throw std::runtime_error("BF16 batch=2 attention returned non-finite value");
        if (std::fabs(v0 - out_0.at(i)) > 2e-2f || std::fabs(v1 - out_1.at(i)) > 2e-2f)
            throw std::runtime_error("BF16 batch=2 attention diverged from batch=1");
        max_diff_01 = std::max(max_diff_01, std::fabs(v0 - v1));
    }
    if (max_diff_01 < 1e-2f) throw std::runtime_error("BF16 batch=2 attention samples were unexpectedly identical");

    // Cross-backend FP32 NCDHW refinement interop with BF16 backend (first or last layout).
    auto fine = make_backend("cuda:0", "fp32", "first");
    const Shape ref_s{1, 4, 4, 4, 4};
    std::vector<float> ref_in(ref_s.count()), ref_w(4*4*27, 0.f);
    for (std::size_t i = 0; i < ref_in.size(); ++i) ref_in[i] = float(int(i % 13) - 6) / 8.f;
    for (std::size_t c = 0; c < 4; ++c) ref_w[(c*4+c)*27+13] = 1.f;
    const Array ref_filter{{4, 4, 3, 3, 3}, ref_w};
    auto fine_layer = fine->convolution(ref_filter, nullptr, {1, 1, 1}, {1, 1, 1}, false);
    auto base = gpu->exact(ref_s, ref_in.data());
    auto fine_x = fine->exact(ref_s, ref_in.data());
    auto delta = fine->apply(fine_layer, fine_x);
    fine->wait();
    gpu->add(base, delta, {}, Act::none);
    gpu->wait();
    const auto added = gpu->download(base);
    for (std::size_t i = 0; i < ref_in.size(); ++i)
        if (added.at(i) != 2.f * ref_in[i]) throw std::runtime_error("FP32 fine -> BF16 base add mismatch");
}
} // namespace

int main() try {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) return 77;
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    if (!count) return 77;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) throw std::runtime_error("device properties");
    if (prop.major < 8) return 77;
    if (setenv("SPREZZATURA_NN_ALGORITHMS", "shared", 1)) throw std::runtime_error("setenv");
    check_layout("first");
    check_layout("last");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
