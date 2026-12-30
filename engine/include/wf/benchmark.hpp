#pragma once
/// @file
/// @brief Multi-stage performance benchmark and whole-scroll ETA extrapolation.
///
/// Guide: docs/guides/operations/benchmark.md
#include "wf/pipeline.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace wf::flow {

/// Options controlling the native multi-stage performance benchmark.
struct BenchmarkOptions {
    std::string mode = "synthetic";  ///< "synthetic" or "real".
    /// Nonempty list of distinct stages in execution order.
    std::vector<std::string> stages{"winding", "fibres", "field", "mesh", "slim"};
    double seconds = 120.0;  ///< Target measurement duration per stage in seconds.

    Path ct;  ///< Real CT volume (required when mode is "real" and winding/fibres run).
    std::optional<std::array<std::size_t, 3>> at;  ///< Optional real-crop centre Z,Y,X.
    double voxel_um = 8.64;  ///< CT voxel spacing in micrometres.
    std::optional<double> field_spacing_um;  ///< Field grid spacing in micrometres (defaults to wsm_ratio * voxel_um).
    std::array<std::size_t, 3> scroll_shape{12750, 9376, 9376};  ///< Target scroll ZYX CT shape for ETA scaling.
    std::size_t scroll_turns = 50;  ///< Target scroll turn count for surface/SLIM ETA scaling.
    std::optional<double> occupied;  ///< Optional fixed scroll occupancy fraction in (0, 1].
    int air = 0;  ///< Air threshold for uint8 CT windows.

    Path provider;  ///< Model worker executable (required when wsm or fibres_model is provided).
    std::string device = "cpu";  ///< Inference device list (cpu, cuda:0[,cuda:1...]).
    std::string solver_device = "cpu";  ///< Field solver device ("cpu" or "cuda:0").

    Path wsm;  ///< Optional WSM checkpoint path (skips winding stage if empty).
    std::string wsm_sha256;  ///< WSM checkpoint SHA-256 or alias "wsm-v3".
    std::size_t wsm_window = 192;  ///< WSM window side in CT voxels.
    std::size_t wsm_stride = 160;  ///< WSM window stride in CT voxels.
    std::size_t wsm_ratio = 2;  ///< CT voxels per field node.
    std::size_t wsm_batch = 2;  ///< WSM windows per worker batch.

    Path fibres_model;  ///< Optional fibre model checkpoint path (skips fibres stage if empty).
    std::string fibres_sha256;  ///< Fibre checkpoint SHA-256 or alias "fibre-v2".
    std::string tracer = "ridge";  ///< Fibre tracer ("ridge" or "qual").
    std::size_t fibres_crop = 384;  ///< Fibre crop side in CT voxels.
    std::size_t fibres_window = 128;  ///< Fibre window side in CT voxels.
    std::size_t fibres_border = 16;  ///< Fibre window border in CT voxels.
    std::size_t fibres_batch = 4;  ///< Fibre windows per worker batch.
    std::string fibres_precision;  ///< Fibre precision ("bf16" or "fp32"; empty selects auto).

    std::optional<std::size_t> field_nodes;  ///< Optional XY node extent of field benchmark grid (auto by backend).
    std::string preconditioner;  ///< Field solver method: "amg", "geometric", "jacobi", "schwarz", "schwarz-cuda", or empty (auto).
    Path cuda_solver;  ///< Optional path to paris4_wsm_ridge_global_cuda (or "none" to force libwf_cuda.so).
    std::optional<std::size_t> scroll_iterations;  ///< Assumed whole-scroll iterations (defaults by preconditioner).

    std::size_t mesh_nodes = 64;  ///< XY node extent of synthetic mesh/SLIM benchmark grid.
    bool sheet_lock = false;  ///< Include bounded CT sheet locking in the mesh stage.
    std::string flattening = "fibre-slim";  ///< Flattening method: "fibre-slim", "slim", "cuda-slim", or "lscm".
    Path cudss;  ///< Optional cuDSS shared library for cuda-slim / fibre-slim.
    Path surface_cuda;  ///< Optional libwf_surface_cuda.so plugin for GPU Surface Nets, sheet-lock, LSCM, SLIM, fibre-SLIM, LBVH overlap & rasterization.
    std::string surface_precision = "auto";  ///< GPU sparse direct precision: "auto", "fp64", or "mixed".
    std::optional<double> pitch_um;  ///< Output raster pitch in micrometres (defaults to voxel_um).

    bool keep = false;  ///< Retain temporary synthetic arrays and stage workspaces on disk.
};

/// Run the selected stages in a fresh output directory. Borrow both arguments until return.
/// Write `BENCHMARK.json` under `run.output` and print the time estimates to standard error.
/// Return the JSON report by value. Check each stage for cancellation or skipped work.
/// Invalid options and execution errors throw. A failed stage can leave a published report.
std::string benchmark(const BenchmarkOptions& options, const RunOptions& run);

}  // namespace wf::flow
