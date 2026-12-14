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

// Input UVs must already form valid oriented charts, e.g. from seed_lscm.
// Zero rtol disables early stopping. Both routes preserve all input arrays
// on failure. Intermediate UVs with metric_pass=false cannot be rasterized.
SlimReport refine_slim(Mesh& mesh, std::size_t iterations, double rtol);
SlimReport refine_cudss(Mesh& mesh, std::size_t iterations, double rtol, const Path& absolute_library);
} // namespace wf::flow
