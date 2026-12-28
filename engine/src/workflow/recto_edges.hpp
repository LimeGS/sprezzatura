#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>

namespace wf::flow::recto_edges {

// The profile runs along the increasing-field normal. Coordinates here are
// offsets in minimum CT spacings, independent of field resolution.
using Profile = std::array<double, 31>;
struct Pair {
    double recto;
    double verso;
    double gap_lower_bound;
    bool contains_origin;
};

// Choose one unambiguous band before testing its quality. Do not replace a
// rejected central band by a brighter, more distant candidate.
inline std::optional<Pair> measure(const Profile& x, double threshold) {
    if (!std::all_of(x.begin(), x.end(), [](double v) { return std::isfinite(v); })) return {};
    int l = 0, h = 0, closest = 7;
    bool tie = false;
    const auto at = [&](int k) { return x[static_cast<std::size_t>(k)]; };
    for (int k = 0; k < 31;) {
        if (at(k) < threshold) {
            ++k;
            continue;
        }
        const int start = k;
        while (k < 31 && at(k) >= threshold) ++k;
        if (k - start < 3) continue;
        const int dist = std::abs(start + k - 31);
        if (dist == closest) tie = true;
        if (dist < closest) {
            l = start;
            h = k;
            closest = dist;
            tie = false;
        }
    }
    if (closest > 6 || tie || h - l > 14 || l < 2 || h > 29 ||
        at(l - 2) >= threshold || at(h + 1) >= threshold) return {};
    auto edge = [&](int first, int step) {
        const double low = std::min(at(first - step), at(first - 2 * step));
        const double high = std::max({at(first), at(first + step), at(first + 2 * step)});
        // Contrast is expressed in the intensity units of the configured scan.
        if (high - low >= 0.4375 * threshold) {
            const double middle = 0.5 * (high + low);
            for (int j = -2; j <= 1; ++j) {
                const int i = first + j * step;
                const double a = at(i), b = at(i + step);
                if (a < middle && b >= middle) {
                    return i - 15 + step * (middle - a) / (b - a);
                }
            }
        }
        return std::numeric_limits<double>::quiet_NaN();
    };
    const double left = edge(l, 1), right = edge(h - 1, -1);
    if (!(right - left >= 2 && right - left <= 14)) return {};
    // Distance between the first and last observed dark samples on each
    // side. An absent adjacent band gives only a lower bound on its distance.
    int low = l - 1, high = h;
    while (low > 0 && at(low - 1) < threshold) --low;
    while (high < 30 && at(high + 1) < threshold) ++high;
    return Pair{left, right, static_cast<double>(std::min(l-1-low, high-h)),
                l <= 15 && h > 15 && left <= 0 && right >= 0};
}

struct Report {
    bool guarded = false;
    double threshold = 80;
    std::size_t pairs = 0;
    std::size_t hv_conflicts = 0;
    std::size_t outside = 0;
    std::size_t perimeter = 0;
    std::size_t moved = 0;
    double thickness_median_um = 0;
    double gap_lower_median_um = 0;
};
} // namespace wf::flow::recto_edges
