#pragma once

#include "arithmetic.hpp"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cstdint>
#include <limits>
#include <map>
#include <span>
#include <vector>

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

inline bool gauge_fp32_range(double value) {
    return !value || (std::abs(value) >= std::numeric_limits<float>::min() &&
                      std::abs(value) <= std::numeric_limits<float>::max());
}

// FastTwoSum retains all nonzero remainders. Compare the lists directly:
// rounding each row first can erase a small, unresolved absolute response.
inline bool exact_same(std::span<const double> a, std::span<const double> b) {
    std::vector<double> parts;
    const auto add = [&](double x) {
        size_t keep = 0;
        for (double y : parts) {
            if (std::abs(x) < std::abs(y)) std::swap(x, y);
            const double sum = x + y;
            arithmetic::require(std::isfinite(sum), "constraint gauge exceeds binary64 range");
            const double low = y - (sum - x);
            if (low) parts[keep++] = low;
            x = sum;
        }
        parts.resize(keep);
        if (x) parts.push_back(x);
    };
    for (auto value : a) add(value);
    for (auto value : b) add(-value);
    return parts.empty();
}

// A nonzero response to ones can be an artifact of centering. A single plain
// row or two rows in a group must resolve an offset beyond summation error.
// Evaluate the original binary64 coefficients, including their low bits,
// with the error envelope and curvature floor of the iteration precision.
template<class Precision = double>
class AbsoluteWitness {
    struct Bounds {
        double lower = -std::numeric_limits<double>::infinity();
        double upper = std::numeric_limits<double>::infinity();
        double lower_weight = 0, upper_weight = 0;
    };
    std::map<std::int64_t, Bounds> groups;
    static constexpr double epsilon = std::numeric_limits<Precision>::epsilon();
    static constexpr double smallest = std::numeric_limits<Precision>::denorm_min();
    const double floor = std::sqrt(smallest);
public:
    AbsoluteWitness() { require_constraint_arithmetic(); }
    std::size_t group_count() const { return groups.size(); }
    // A plain observation can anchor immediately. Consensus groups need all their rows.
    template<class Row>
    bool observe(double w, std::int64_t label, const Row& coefficients, bool padded) {
        if (!w) return false;
        double sum = 0, magnitude = 0;
        std::size_t length = 0;
        for (double value : coefficients) {
            if (padded && !value) continue;  // Fixed-width padding is not a CSR nonzero.
            sum = arithmetic::checked(sum + value);
            magnitude = arithmetic::checked(magnitude + std::abs(value));
            ++length;
        }
        const double error = static_cast<double>(length + 2) * epsilon * magnitude;
        if (label < 0) {
            if (std::sqrt(w) * (std::abs(sum) - error) >= floor) return true;
        } else {
            auto& g = groups[label];
            if (sum - error >= g.lower) {
                g.lower = sum - error;
                g.lower_weight = w;
            }
            if (sum + error <= g.upper) {
                g.upper = sum + error;
                g.upper_weight = w;
            }
        }
        return false;
    }
    bool group_anchor() const {
        for (const auto& [id, g] : groups) {
            const auto mass = std::min(g.lower_weight, g.upper_weight);
            if (std::sqrt(mass) * ((g.lower - g.upper) / std::sqrt(2.0)) >= floor) return true;
        }
        return false;
    }
};

template<class Precision = double, class Coefficients>
bool absolute_witness(std::size_t rows, const double* weights, const std::int64_t* labels,
                      Coefficients coefficients, bool padded = false) {
    AbsoluteWitness<Precision> witness;
    for (std::size_t i = 0; i < rows; ++i) {
        if (weights[i] && witness.observe(weights[i], labels[i], coefficients(i), padded)) return true;
    }
    return witness.group_anchor();
}
}  // namespace wf
