// Native cuBLASLt product vs the emulation oracle with the same smoothing and clipping.
// Exercise both memory orders, bias, padded tails, a second tile and repeated use of a packed filter.
#include "emulation.hpp"
#include "adaptive.hpp"
#include <cuda_runtime_api.h>
#include <cmath>
#include <cstdio>
#include <random>

namespace {
using namespace wf::nn;

bool compare(const char* layout, const char* format, bool volume) {
    auto device = make_backend("cuda:0","bf16",layout);
    auto host = make_backend("cpu","fp32","first");
    constexpr std::size_t outputs = 128;
    const std::size_t taps = volume ? 3 : 1;
    const Shape shape = volume ? Shape{2,32,7,9,11} : Shape{1,96,1,1,8193};
    const auto stride = volume ? std::array{2,1,2} : std::array{1,1,1};
    const int border = volume ? 1 : 0;
    const std::array pad{border,border,border};
    Array w{{outputs,shape.c,taps,taps,taps},std::vector<float>(outputs*shape.c*taps*taps*taps)};
    Array bias{{outputs},std::vector<float>(outputs)};
    std::vector<float> data(shape.count());
    std::mt19937 rng(4711);
    std::uniform_real_distribution<float> uniform(-1.f,1.f);
    for (auto& a : data) a = uniform(rng);
    for (auto& a : w.data) a = uniform(rng);
    for (auto& a : bias.data) a = uniform(rng);

    quant::Policy p;
    p.weights = p.activations = format;
    p.weight_clip = 0.95f;
    p.activation_clip = 0.9f;
    for (std::size_t c = 0; c < shape.c; ++c) p.smooth.push_back(1.f+float(c%3)*.25f);
    quant::rescale(w.data,p.smooth,taps*taps*taps,false);
    auto packed = gpu::prepare(w,format,p.weight_clip,p.activation_clip,p.smooth);
    if (!packed) return false;
    quant::emulate_weight(w,p);
    const auto layer = device->convolution(w,&bias,stride,pad,false);
    const auto oracle = host->convolution(w,&bias,stride,pad,false);
    for (int pass = 0; pass < 2; ++pass) {
        if (pass) std::fill(data.begin(),data.end(),0.f);
        const auto x = device->upload(shape,data.data());
        auto a = device->download(x);
        quant::emulate_input(a,shape,p);
        const auto emulated = device->upload(shape,a.data());
        const auto before = device->download(device->apply(layer,emulated));
        // Reset the peak immediately before dispatch. The output and
        // temporary products coexist before offloading the BF16 filter.
        (void)device_memory();
        const auto y = gpu::apply(packed,layer,x);
        if (!y.data) return false;
        const auto memory = device_memory();
        if (memory.peak_growth <= y.shape.count()*sizeof(std::uint16_t) || !memory.cached ||
            memory.cached > memory.total)
            throw std::runtime_error("invalid packed CUDA pool accounting");
        const auto actual = device->download(y);
        // A second packed operation must reuse its plan without the BF16 filter.
        const auto cached = gpu::apply(packed,layer,x);
        if (!cached.data || device->download(cached) != actual)
            throw std::runtime_error("cached GPU plan changed its result");
        // Emulate a later shape without a packed plan. The fallback must
        // restore the original filter in the correct memory order.
        if (device->download(device->apply(layer,emulated)) != before)
            throw std::runtime_error("CUDA filter changed during fallback");
        const auto expected = host->download(host->apply(oracle,host->upload(shape,a.data())));
        if (expected.size() != actual.size()) throw std::runtime_error("packed output shape");
        double error = 0, magnitude = 0;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const double diff = double(actual[i])-expected[i];
            error += diff*diff;
            magnitude += double(expected[i])*expected[i];
        }
        const double rel = std::sqrt(error/magnitude);
        std::fprintf(stderr,"%s %s taps=%zu pass=%d relative L2 %.6g\n",layout,format,taps,pass,rel);
        if (!(rel < .015)) throw std::runtime_error("packed result differs from Q/DQ");
    }
    return true;
}
} // namespace

int main() try {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) return 77;
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    if (!count || CUDART_VERSION < 12080) return 77;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop,0) != cudaSuccess) throw std::runtime_error("device properties");
    const int sm = prop.major*10 + prop.minor;
    if (sm < 89) return 77;
    bool complete = true;
    for (auto layout : {"first","last"}) {
        complete &= compare(layout,"fp8",false);
        complete &= compare(layout,"fp8",true);
        if (sm >= 100) complete &= compare(layout,"nvfp4",false);
        // All model pools have been destroyed. An offloaded filter must
        // leave no credit, even after repeated restoration and eviction.
        if (wf::nn::device_memory().cached != 0)
            throw std::runtime_error("CUDA pool credit after teardown");
    }
    if (!complete) std::fprintf(stderr,"no cuBLASLt candidate for a requested shape\n");
    return complete ? 0 : 77;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
