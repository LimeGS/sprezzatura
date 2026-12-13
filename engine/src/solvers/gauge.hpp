#pragma once

#include "arithmetic.hpp"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cstdint>
#include <limits>
#include <map>
#include <span>

namespace wf {
// Testing the bits after arithmetic detects both denormal inputs treated as
// zero and results flushed to zero by a caller's floating-point mode.
inline void require_constraint_arithmetic() {
    static_assert(std::numeric_limits<double>::is_iec559);
    volatile double least = std::numeric_limits<double>::denorm_min();
    arithmetic::require(std::fegetround() == FE_TONEAREST &&
                            std::bit_cast<std::uint64_t>(least + least) == 2,
                        "constraints require round-to-nearest and gradual underflow");
}

// A nonzero response to ones can be an artifact of centering. A single plain
// row or two rows in a group must resolve an offset beyond summation error.
// Evaluate the original binary64 coefficients, including their low bits,
// with the error envelope and curvature floor of the iteration precision.
template<class Precision = double, class Coefficients>
bool absolute_witness(std::size_t rows, const double* weights, const std::int64_t* labels,
                      Coefficients coefficients, bool padded = false) {
    require_constraint_arithmetic();
    struct Bounds {
        double lower = -std::numeric_limits<double>::infinity();
        double upper = std::numeric_limits<double>::infinity();
        double lower_weight = 0, upper_weight = 0;
    };
    std::map<std::int64_t, Bounds> groups;
    constexpr double epsilon = std::numeric_limits<Precision>::epsilon();
    constexpr double smallest = std::numeric_limits<Precision>::denorm_min();
    const auto floor = std::sqrt(smallest);
    for (std::size_t i = 0; i < rows; ++i) {
        const double w = weights[i];
        if (!w) continue;
        double sum = 0, magnitude = 0;
        std::size_t length = 0;
        for (double value : coefficients(i)) {
            if (padded && !value) continue;  // Fixed-width padding is not a CSR nonzero.
            sum = arithmetic::checked(sum + value);
            magnitude = arithmetic::checked(magnitude + std::abs(value));
            ++length;
        }
        const double error = (length + 2) * epsilon * magnitude;
        if (labels[i] < 0) {
            if (std::sqrt(w) * (std::abs(sum) - error) >= floor) return true;
        } else {
            auto& g = groups[labels[i]];
            if (sum - error >= g.lower) {
                g.lower = sum - error;
                g.lower_weight = w;
            }
            if (sum + error <= g.upper) {
                g.upper = sum + error;
                g.upper_weight = w;
            }
        }
    }
    for (const auto& [id, g] : groups) {
        const auto mass = std::min(g.lower_weight, g.upper_weight);
        if (std::sqrt(mass) * ((g.lower - g.upper) / std::sqrt(2.0)) >= floor) return true;
    }
    return false;
}
}  // namespace wf
