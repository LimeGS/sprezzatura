// Exercise BF16 spatial channel tiles, remainder handling and independent
// filters with identical cuDNN geometry. All values are dyadic for exact checks.
#include "tensor.hpp"

#include <cuda_runtime_api.h>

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
