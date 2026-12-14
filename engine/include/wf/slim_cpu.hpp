#pragma once

#include "wf/workflow.hpp"

namespace wf::flow {
struct SlimReport {
    std::size_t iterations{};
    double initial_energy{}, final_energy{};
    bool converged{}, metric_pass{};
    std::size_t accepted{}, clipped{}, backtracks{};
    std::vector<double> history;
};

// Twenty element ARAP iterations on a validated disk. Returns the fixed pins.
std::array<std::size_t,2> refine_arap(Mesh& mesh, std::span<const std::size_t> boundary);

// Input UVs must already form valid oriented charts, e.g. from seed_lscm.
// Use 1 to 10,000 iterations and finite rtol in [0,1). Zero disables early stopping.
// Both routes preserve all input arrays on failure. Rasterization requires
// metric_pass even if the energy iteration converged. CUDA has no CPU fallback.
SlimReport refine_slim(Mesh& mesh, std::size_t iterations, double rtol);
SlimReport refine_cudss(Mesh& mesh, std::size_t iterations, double rtol, const Path& absolute_library);
} // namespace wf::flow
