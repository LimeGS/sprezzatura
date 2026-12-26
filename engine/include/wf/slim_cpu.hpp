#pragma once
/// @file
/// @brief SLIM refinement of a UV map on the CPU.
///
/// Guide: docs/guides/surfaces/native-slim-cpu.md

#include "wf/workflow.hpp"

namespace wf::flow {
/// Result of a SLIM refinement.
struct SlimReport {
    std::size_t iterations{};    ///< Iterations performed.
    double initial_energy{};     ///< Energy of the input chart.
    double final_energy{};       ///< Energy of the returned chart.
    bool converged{};            ///< True if the relative stopping rule triggered.
    bool metric_pass{};          ///< True if the 95th percentile distortion gate passes.
    std::size_t accepted{};      ///< Accepted steps.
    std::size_t clipped{};       ///< Steps limited by the flip bound.
    std::size_t backtracks{};    ///< Rejected trial steps.
    std::vector<double> history; ///< Energy after each iteration.
};

/// Twenty element ARAP iterations on a validated disk. Returns the fixed pins.
std::array<std::size_t,2> refine_arap(Mesh& mesh, std::span<const std::size_t> boundary);

/// Input UVs must already form valid oriented charts, e.g. from seed_lscm.
/// Use 1 to 10,000 iterations and finite rtol in [0,1). Zero disables early stopping.
/// Both routes preserve all input arrays on failure. Rasterization requires
/// metric_pass even if the energy iteration converged. CUDA has no CPU fallback.
SlimReport refine_slim(Mesh& mesh, std::size_t iterations, double rtol);
/// SLIM with the trusted cuDSS library at absolute_library. Same contract as refine_slim.
SlimReport refine_cudss(Mesh& mesh, std::size_t iterations, double rtol, const Path& absolute_library);
/// GPU SLIM via libwf_surface_cuda.so (cuDSS when present or cuSOLVER GPU Cholesky),
/// supporting FP32-factored / FP64-refined iterative refinement ("auto", "fp64", or "mixed")
/// and GPU LBVH chart overlap validation.
SlimReport refine_surface_cuda(Mesh& mesh, std::size_t iterations, double rtol,
                               const Path& surface_cuda_library,
                               const std::string& precision = "auto");
} // namespace wf::flow
