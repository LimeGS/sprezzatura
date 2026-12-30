#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>

namespace wf::slim_probe {

// Host-side policy for both implementations of wf_cuda_fibre_slim_v1.
// A stationary iterate or a small energy change does not certify a distortion limit.
class FibreStop {
    double ideal_energy_;
    unsigned streak_ = 0;

public:
    FibreStop(const double* area2, int faces)
        : ideal_energy_(4.0 * std::max(std::accumulate(area2, area2 + faces, 0.0), 1e-12)) {}

    static bool stationary(double gradient_squared, double energy) {
        return std::isfinite(energy) && std::isfinite(gradient_squared) && gradient_squared >= 0.0 &&
               std::sqrt(gradient_squared) <= 1e-10 * std::max(1.0, energy);
    }

    // Only call after accepting a strictly decreasing step. An extreme Tutte
    // triangle can make the first relative changes small even far from a minimum.
    bool accepted(std::uint32_t iter, double previous, double current, double rtol) {
        const double rel = (previous - current) / std::max(previous, 1.0);
        if (!(rel <= rtol)) {
            streak_ = 0;
            return false;
        }
        ++streak_;
        return current <= 16.0 * ideal_energy_ || (iter >= 80 && streak_ >= 8);
    }
};

}  // namespace wf::slim_probe
