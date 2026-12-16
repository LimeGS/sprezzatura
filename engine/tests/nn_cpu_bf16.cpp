// Compare both CPU convolution paths at tensor boundaries, including channels
// split across reduction panels, partial spatial tiles and independent samples.
#include "tensor.hpp"
#include "cpu_team.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>

namespace {
using namespace wf::nn;

void check(const char* storage, const char* layout) {
    auto b = make_cpu_backend(storage, layout);
    std::mt19937 rng(423);
    const auto generate = [&](std::size_t n) {
        std::vector<float> data(n);
        for (auto& v : data) v = float(int(rng()%8192)-4096)/4096;
        return data;
    };
    using Triple = std::array<int,3>;
    const auto compare = [&](Shape s, std::size_t outputs, int kernel, Triple steps, Triple dilation, bool bias) {
        const auto k = std::size_t(kernel);
        const Triple pad = kernel == 3 ? dilation : Triple{};
        const Array filter{{outputs,s.c,k,k,k}, generate(outputs*s.c*k*k*k)};
        const Array offset{{outputs}, generate(outputs)};
        const auto input = b->upload(s, generate(s.count()).data());
        auto apply = [&](const char* mode) {
            if (setenv("SPREZZATURA_NN_CPU_CONV", mode, 1)) throw std::runtime_error("setenv");
            const auto l = b->convolution(filter, bias ? &offset : nullptr, steps, pad, false, dilation);
            return b->download(b->apply(l, input));
        };
        const auto expected = apply("direct"), actual = apply("blocked");
        if (expected.size() != actual.size() || std::memcmp(expected.data(), actual.data(), actual.size()*sizeof(float)))
            throw std::runtime_error("blocked convolution differs from direct");
    };
    constexpr Triple unit{1,1,1};
    compare({2,13,3,7,19}, 24, 3, unit, unit, true);
    compare({2,17,6,5,37}, 16, 3, {2,1,2}, {1,3,2}, false);
    compare({1,18,1,1,1}, 48, 3, unit, unit, false);
    compare({1,480,1,1,69}, 32, 1, unit, unit, true);
    compare({2,5,4,9,11}, 8, 1, {1,2,3}, unit, false);
    compare({2,8,5,4,9}, 7, 3, unit, unit, true);
    const Array w{{8,1,3,3,3}, std::vector<float>(8*27, 1.f)}, minus{{8}, std::vector<float>(8,-0.f)};
    const auto neg = b->convolution(w, &minus, unit, unit, false);
    const float zero = -0.f;
    for (const float value : b->download(b->apply(neg, b->upload({1,1,1,1,1}, &zero))))
        if (!std::signbit(value)) throw std::runtime_error("padded negative zero changed");
    bool rejected = false;
    try { (void)b->convolution({{8,8,3,3,3}, {1}}, nullptr, unit, unit, false, unit); }
    catch (const std::runtime_error&) { rejected = true; }
    if (!rejected) throw std::runtime_error("malformed packed filter accepted");
}

void check_team() {
    CpuTeam team(4);
    bool caught = false;
    try {
        team.run(8, 4, [](auto first, auto) { if (first == 2) throw std::runtime_error("worker"); });
    } catch (const std::runtime_error&) { caught = true; }
    if (!caught) throw std::runtime_error("lost worker exception");
    std::vector<int> hits(83);
    for (std::size_t i = 0; i < 100; ++i)
        team.run(hits.size(), 2+i%3, [&](auto first, auto end) {
            for (auto j = first; j < end; ++j) ++hits[j];
        });
    for (auto n : hits) if (n != 100) throw std::runtime_error("partition missed or repeated");
}
} // namespace

int main() try {
    check_team();
    for (auto storage : {"bf16","fp32"})
        for (auto layout : {"first","last"}) check(storage, layout);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
