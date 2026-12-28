#include "hv_boundaries/profile.hpp"
#include <iostream>
#include <stdexcept>
using namespace hv;

void expect(bool pass, const char *message) {
    if (!pass)
        throw std::runtime_error(message);
}

int main() {
    for (int gap = 0; gap <= 3; ++gap) {
        std::vector<Sample> ray(45, Sample{0});
        for (int start : {6, 20 + gap})
            for (int i = 0; i < 14; ++i)
                ray[start + i] = {130, i < 7 ? Scores{.01, .9} : Scores{.9, .01}};
        auto base = ct_pairs(ray, 80);
        expect(base.size() == std::size_t(gap >= 2), "CT gap gate");
        for (int swap = 0; swap < 2; ++swap) {
            auto candidates = transitions(ray, 7);
            expect(candidates.size() == 3, "E1 expected two internal transitions and a boundary");
            expect(candidates[0].order == (swap ? 1 : -1) && candidates[1].order == (swap ? -1 : 1) &&
                       candidates[2].order == (swap ? 1 : -1),
                   "signed transition order");
            expect(candidates[1].depth == 19.5 + .5 * gap, "midpoint bias");
            for (auto &v : ray)
                std::swap(v.scores[0], v.scores[1]);
        }
        ray[19].valid = false;
        expect(transitions(ray, 7).size() == 2 && ct_pairs(ray, 80).empty(), "crossed invalid stencil");
    }
    for (auto flat : {Scores{0, 0}, Scores{.6, .6}, Scores{.1, 0}, Scores{.8, .1}}) {
        expect(transitions(std::vector<Sample>(45, Sample{120, flat}), 7).empty(),
               "flat or weak evidence");
    }
    std::vector<Sample> ray(45, Sample{120});
    std::vector<Trace> curves{{0, {}}, {1, {}}};
    for (int i = -5; i <= 5; ++i) {
        curves[0].points.push_back({0., double(i), 20.});
        curves[1].points.push_back({double(i), 0., 24.});
    }
    auto evidence = project(curves, {}, {0, 0, 1}, ray, true);
    auto c = transitions(ray, 7);
    expect(c.size() == 1 && c[0].order == 1 && c[0].depth == 22, "Z-axis projection or sign");
    expect(evidence.supports(c[0], 6), "orthogonal continuous traces");
    curves[1].points = {{-4, 0, 24}, {4, 0, 24}};
    expect(!project(curves, {}, {0, 0, 1}, ray, false).supports(c[0], 6), "bridged disconnected points");
    curves[1].points = {{0, -2, 24}, {0, 0, 24}, {0, 2, 24}};
    expect(!project(curves, {}, {0, 0, 1}, ray, false).supports(c[0], 6), "accepted collinear traces");
    std::cout << "H/V candidate checks passed\n";
}
