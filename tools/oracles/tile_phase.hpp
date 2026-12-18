#pragma once

#include "common.hpp"

#include <cmath>
#include <numbers>

namespace oracle {
// Accumulate the synthetic FP32 phase weights against the analytical blend.
struct TilePhase {
    double sine = 0, cosine = 0;
    static constexpr double tau = 2 * std::numbers::pi;

    void observe(int x, double turns) {
        const double truth = 2.125 - x/16.0;
        const double weight = float((1 + std::cos(tau*(truth - 0.25)))/2);
        sine += weight * std::sin(tau * turns);
        cosine += weight * std::cos(tau * turns);
    }

    void check(double offset, const Values& levels) const {
        require(sine != 0 || cosine != 0, "undefined reference phase");
        double expected = std::atan2(sine, cosine) / tau;
        if (expected < 0) expected += 1;
        require(std::abs(offset - expected) <= 1e-7, "changed phase offset");
        require(levels.size() == 8, "wrong level count");
        for (int i = 0; i < 8; ++i)
            require(std::abs(levels[i] - (i-6+expected)) <= 1e-7 &&
                    std::abs(levels[i] - (i-6+offset)) <= 1e-7, "changed levels");
    }
};
} // namespace oracle
