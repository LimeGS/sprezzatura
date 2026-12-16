// SPDX-License-Identifier: Apache-2.0
#include "../native/trace_gather.hpp"

#include <limits>

namespace {
void check(bool ok) {
    if (!ok) throw std::runtime_error("unexpected auxiliary sample");
}
template<class F> void reject(F fn) {
    try { fn(); }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("accepted invalid auxiliary sample");
}
}

int main() {
    using namespace f9trace;
    constexpr std::size_t side = 4, volume = side*side*side;
    wf::nn::Tensor logits{{1,16,side,side,side},std::make_shared<float[]>(16*volume)};
    auto* data = static_cast<float*>(logits.data.get());
    std::array<std::vector<wf::flow::RidgeNode>, 2> rows;
    auto collect = [&] { return gather_aux(nullptr,logits,{},rows); };
    check(collect()[0].empty() && collect()[1].empty());
    // XYZ (1,2,3) corresponds to flat index 57 in the ZYX volume.
    rows[1].push_back({{.5f,2.1f,2.7f},{},{},1});
    for (int c = 3; c < 16; ++c) data[volume*std::size_t(c)+57] = float(c-8);
    check(collect()[1][0].direction[0] == -4);
    rows[0].push_back({{0,0,0},{},{},1});
    rows[0].push_back(rows[1][0]);
    rows[1].push_back(rows[0][0]);
    const auto out = collect();
    check(out[0].size()==2 && out[1].size()==2);
    check(out[0][0].centre==.5f && out[1][1].centre==.5f);
    const auto& a = out[0][1];
    check(a.centre==out[1][0].centre && std::abs(a.centre-.006692851f)<1e-6f);
    for (int j = 0; j < 3; ++j) {
        check(a.direction[j]==float(j-4));
        check(std::abs(a.offset[j]-.5f*std::tanh(float(j-1)))<1e-6f);
    }
    for (int j = 0; j < 6; ++j)
        check(std::abs(a.affinity[j]-1.f/(1.f+std::exp(-float(j+2))))<1e-6f);
    check(rows[1][0].position[0]==.5f);
    rows[0][0].position[1] = -1;
    reject(collect);
    rows[0][0].position[1] = std::numeric_limits<float>::quiet_NaN();
    reject(collect);
    rows[0][0].position[1] = 0;
    data[15*volume+57] = std::numeric_limits<float>::infinity();
    reject(collect);
}
