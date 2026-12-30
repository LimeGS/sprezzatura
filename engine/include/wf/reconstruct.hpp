#pragma once
/// @file
/// @brief Flag-driven end-to-end reconstruction workflow.
///
/// Guide: docs/guides/field/native-reconstruct.md
#include "wf/pipeline.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace wf::flow {

/// Flag-driven options for a single-command reconstruction spanning fibre
/// tracing, WSM inference, field solving, spiral calibration, surface
/// extraction, flattening, rendering, and audit.
struct ReconstructOptions {
    Path ct;  ///< Input rank-3 ZYX CT volume (NPY or Zarr v2).
    double voxel_um = 0;  ///< Isotropic CT voxel spacing in micrometres.

    std::optional<std::array<std::size_t, 2>> z_range;  ///< Optional half-open Z slice [z0, z1).
    std::optional<std::array<std::size_t, 6>> crop;  ///< Optional half-open crop [z0, z1, y0, y1, x0, x1).
    Vec origin_xyz{0, 0, 0};  ///< XYZ origin of the full CT volume in micrometres.
    std::string frame = "local/ct";  ///< Coordinate frame label.
    std::string calibration;  ///< Calibration label (defaults to voxel spacing text).
    double sheet_step = 1;  ///< Field change per sheet.
    std::optional<double> threshold;  ///< Optional classical CT threshold (empty selects Otsu).

    Path provider;  ///< Executable model worker path (required when using models).
    std::string device = "cpu";  ///< Inference device selection (cpu, auto, cuda:0[,cuda:1...]).
    std::string solver_device = "cpu";  ///< Field solver device selection.

    Path wsm;  ///< Optional WSM checkpoint path.
    std::string wsm_sha256;  ///< WSM pin or alias ("wsm-v3").
    std::size_t wsm_window = 192;  ///< Nominal WSM window side in CT voxels.
    std::size_t wsm_overlap = 32;  ///< Nominal WSM window overlap in CT voxels.
    std::size_t wsm_batch = 1;  ///< WSM windows per worker batch.
    std::size_t wsm_ratio = 2;  ///< CT voxels per field node when field_spacing_um is unset.
    std::optional<double> wsm_air_max = 0.0;  ///< Air threshold for WSM windows (default 0 skips all-zero uint8 windows; negative disables).

    Path fibres_model;  ///< Optional Qual V2 / fibre U-Net checkpoint path.
    std::string fibres_sha256;  ///< Fibre model pin or alias ("fibre-v2").
    std::string tracer = "ridge";  ///< Fibre tracer: "ridge" or "qual".
    std::size_t fibres_window = 0;  ///< Fibre window side (0 selects 64 or 128 from crop size).
    std::size_t fibres_border = 16;  ///< Fibre window border in voxels.
    std::size_t fibres_batch = 0;  ///< Fibre batch size (0 selects 1 on CPU, 4 otherwise).
    std::string fibres_precision;  ///< Fibre precision (empty selects fp32 on CPU, bf16 otherwise).
    std::optional<double> sheet_spacing_um;  ///< Optional sheet spacing for ridge consensus cut.
    std::vector<double> pair_lags_um;  ///< Optional ridge pair arc lengths in micrometres.
    Path fibres_afv;  ///< Optional existing AFV fibre archive.
    Path fibres_geometry;  ///< Optional AFV geometry JSON.

    std::optional<double> field_spacing_um;  ///< Optional field node spacing in micrometres.
    std::size_t chunk = 0;  ///< Optional Schwarz chunk width in field nodes.
    std::size_t halo = 0;  ///< Optional Schwarz halo width in field nodes.
    std::string preconditioner;  ///< Optional solver preconditioner.
    std::optional<double> rtol;  ///< Optional global solver relative tolerance.
    std::optional<std::size_t> maxiter;  ///< Optional global solver sweep budget.
    std::optional<double> local_rtol;  ///< Optional local solve relative tolerance.
    std::optional<std::size_t> local_maxiter;  ///< Optional local solve iteration limit.
    bool spill_rows = false;  ///< Page solver constraint rows to disk.

    std::string guards = "off";  ///< Sheet-jump guard preset: "off" or "safe".
    std::optional<double> robust_delta;  ///< Optional Huber sweep delta.
    std::optional<double> min_normal_rate;  ///< Optional monotonicity floor in (0, 0.9].
    std::optional<double> unobserved_weight;  ///< Optional weight of unobserved nodes in (0, 1].
    std::optional<double> jump_guard_turns;  ///< Optional cell jump guard in sheets.
    std::optional<double> min_target_cosine;  ///< Optional target-normal alignment cosine floor.
    std::optional<double> max_sheet_fraction;  ///< Optional render offset clearance fraction.

    std::optional<double> level;  ///< Optional single surface level.
    std::vector<double> levels;  ///< Optional multi-level surface list.
    std::optional<std::array<std::int64_t, 2>> level_range;  ///< Optional inclusive integer level range [start, end] (uses extract-sheet).
    std::size_t batch_size = 0;  ///< Optional batch size when extracting multiple levels via extract-sheet.
    bool spiral = false;  ///< Enable spiral calibration and open-turn extraction.
    std::size_t turns = 2;  ///< Number of consecutive integer turns when levels is empty.
    std::vector<Vec> umbilicus;  ///< Optional measured XYZ axis points in micrometres.
    std::optional<int> handedness;  ///< Optional spiral handedness (+1 or -1).
    std::optional<double> phase;  ///< Optional spiral phase offset.
    std::size_t columns = 256;  ///< Columns per spiral turn.
    bool stitch = false;  ///< Stitch consecutive turns or levels.
    double stitch_tolerance_um = 0.2;  ///< Stitch cut tolerance in micrometres.
    std::string flattening = "lscm";  ///< Flattening method: "lscm", "slim", "cuda-slim", "fibre-slim", "turn-slim", or "isospiral".
    bool sheet_lock = false;  ///< Use Surface Nets extraction and bounded CT sheet locking.
    std::string surface_side = "mid";  ///< Target sheet layer for sheet-lock: "mid", "recto", or "verso".
    bool pixel_lock = false;  ///< Enable Stage-2 pixel-level CT refinement during sheet locking.
    std::string recto_edges;  ///< Optional recto-edge sheet-lock mode: "pair" or "guarded" (requires turn-slim).
    std::optional<double> recto_threshold;  ///< Optional CT threshold for recto-edges.
    std::optional<double> turn_metric_limit;  ///< Optional turn-metric stretch limit in (0, 1) for turn-slim.
    bool turn_metric_strict = false;  ///< Fail turn-slim if turn-metric stretch exceeds turn_metric_limit.
    Path cudss;  ///< Optional cuDSS library for cuda-slim / fibre-slim.
    Path surface_cuda;  ///< Optional libwf_surface_cuda.so plugin for GPU surface extraction & flattening.
    std::string surface_precision = "auto";  ///< GPU sparse direct precision: "auto", "fp64", or "mixed".
    std::optional<double> pitch_um;  ///< Optional output raster pitch in micrometres.
    std::vector<double> offsets_um{0.0};  ///< CT render offsets along normal in micrometres.
    int tiff_compression_level = 6;  ///< Zlib deflate level in [1, 9] for TIFXYZ export.
    bool write_npy = true;  ///< Write xyz/normals/mask NPY arrays alongside TIFXYZ when using extract-sheet.
    std::optional<std::size_t> slab_cells;  ///< Optional Z slab height in cells.

    bool audit = false;  ///< Run surface audit or spiral quality checks.
    std::optional<double> max_error_sheets;  ///< Optional surface audit error threshold in sheets.
    std::optional<double> max_stretch;  ///< Optional surface audit stretch threshold.
};

/// Run a flag-driven reconstruction into run.output by generating immutable
/// per-stage configs under configs/ and executing each native stage in order.
/// Re-running the same command resumes or verifies completed stages.
/// A COMPLETE receipt leaves physical review unassessed.
std::string reconstruct(const ReconstructOptions& options, const RunOptions& run);

} // namespace wf::flow
