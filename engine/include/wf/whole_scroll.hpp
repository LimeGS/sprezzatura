#pragma once
/// @file
/// @brief Native whole-scroll Phase A (solve) and Phase B (extract) orchestration.
///
/// Guide: docs/guides/field/native-whole-scroll-cuda.md

#include "wf/pipeline.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace wf::flow {

/// Options for Phase A whole-scroll compact `SPZOBS1` packing and multi-GPU Schwarz solve.
struct WholeScrollSolveOptions {
    Path ct;  ///< Input CT Zarr v2/v3 or NPY volume.
    Path plan;  ///< Input `winding-surface-scroll-v1` `PLAN.json`.
    Path winding_manifest;  ///< Existing `winding_tiles.json` (`v1` or `paged-v1`).
    Path compact_dir;  ///< Existing `SPZOBS1` directory to skip inference and packing.
    Path pairs;  ///< Optional `SPZPAIR1` fibre constraints file.
    std::optional<double> alpha_fib;  ///< Fibre weight (`50.0` with `pairs`, `0.0` otherwise).
    double min_pair_weight = 0.0;  ///< Minimum pair weight filter for `pairs`.
    double huber_wsm = 0.0;  ///< Huber threshold on WSM residuals (`0` selects quadratic).
    double huber_pairs = 0.0;  ///< Huber threshold on fibre pair residuals (`0` selects quadratic).
    std::size_t max_lag = 255;  ///< Maximum pair lag index to include from `pairs` (`0..255`).
    std::size_t irls_steps = 1;  ///< IRLS outer iterations when Huber thresholds are positive.
    std::optional<double> ct_voxel_um;  ///< CT voxel spacing in micrometres (required without `plan`).
    Vec ct_origin_xyz{0.0, 0.0, 0.0};  ///< CT physical origin in micrometres (XYZ).
    std::string frame;  ///< Optional scan frame label override.
    Path checkpoint;  ///< WSM checkpoint path (required with `plan`).
    std::string checkpoint_sha256;  ///< Trusted 64-hex SHA-256 of `checkpoint`.
    Path provider;  ///< Trusted `sprezzatura-nn` worker executable (required with `plan`).
    Path cuda_solver;  ///< Executable `sprezzatura-scroll-cuda` (or legacy compatible solver).
    std::string devices = "0";  ///< Comma-separated CUDA device ordinals (for example `0,1`).
    std::size_t superband_z = 0;  ///< Field planes per super-band (`0` selects monolithic mode).
    std::size_t superband_halo = 64;  ///< Z halo in field planes between super-bands.
    bool overlap_pack = true;  ///< Overlap CPU `SPZOBS1` packing of band `k` with inference of `k+1`.
    bool delete_raw_npz = false;  ///< Delete raw `.npz` tiles after each `SPZOBS1` pack step.
    bool prob_peaks = true;  ///< Enable 1D `surface_prob` peak-density pitch scaling during pack.
    std::size_t inpaint_passes = 32;  ///< Harmonic inpaint passes for unobserved gaps.
    std::size_t schwarz_sweeps = 1;  ///< Red-Black 2-level Schwarz sweeps.
    std::size_t coarse_ds = 0;  ///< Coarse downsample factor (`0` selects automatic).
    std::string out_dtype = "fp32";  ///< Stitched field dtype (`fp32` or `fp64`).
    std::optional<double> rtol;  ///< Relative residual tolerance (`1e-6` fp32, `1e-8` fp64).
    double vram_util = 0.78;  ///< Target fraction of free VRAM per GPU for band sizing.
    std::string precision = "bf16";  ///< WSM inference precision (`bf16` or `fp32`).
    std::string layout = "first";  ///< WSM tensor layout (`first` or `last`).
    std::string algorithms = "heuristic";  ///< cuDNN algorithm mode (`heuristic` or `shared`).
    bool grad_fp32 = true;  ///< Store WSM `grad_phi_xyz` in float32.
    std::size_t batch = 2;  ///< WSM inference batch size (`1..64`).
    std::size_t readers = 8;  ///< WSM reader threads (`1..64`).
    std::size_t writers = 4;  ///< WSM writer threads (`1..16`).
    bool resume = false;  ///< Skip super-bands already covered by `compact_manifest.json`.
};

/// Options for Phase B multi-level sheet extraction and optional numerical audit.
struct WholeScrollExtractOptions {
    Path run_dir;  ///< Phase A run directory containing `PHASE_A_RECEIPT.json`.
    std::string levels;  ///< Comma-separated target levels or `auto:N` across `[p05, p95]`.
    std::size_t z_band_planes = 72;  ///< Extraction Z-band height in field planes (`0` monolithic).
    std::size_t z_overlap_planes = 16;  ///< Overlap between Z extraction bands in field planes.
    bool sheet_lock = true;  ///< Enable bounded CT sheet locking during extraction.
    std::optional<double> pitch_um;  ///< Output raster pitch in micrometres (defaults to CT spacing).
    std::vector<double> offsets_um;  ///< Normal sampling offsets in micrometres (defaults to `-p,0,+p`).
    double sheet_step = 1.0;  ///< Raw field units per turn.
    bool audit = false;  ///< Run `verify_tifxyz` and `audit_surface` on every extracted sheet or tile.
    double max_error_sheets = 0.05;  ///< Surface audit projection tolerance in sheets.
    double max_stretch = 2.0;  ///< Surface audit stretch tolerance.
};

/// Sample observed finite values from a 3D scalar field and optional binary mask.
/// Returns JSON with `shape`, `sampled_planes`, `count`, `min`, `p05`, `p50`, `p95`, `max`, and `span`.
Json compute_observed_field_range(const Path& field_path, const Path& mask_path);

/// Execute Phase A: optional WSM streaming inference, `SPZOBS1` packing, multi-GPU Schwarz solve,
/// observed field-range calculation, and atomic `PHASE_A_RECEIPT.json` publication.
/// Leaves `physical_acceptance` false and `physical_review` set to `"unassessed"`.
std::string whole_scroll_solve(const WholeScrollSolveOptions& options, const RunOptions& run);

/// Execute Phase B: resolve target levels, run `extract_sheet` in-process, optionally run
/// `verify_tifxyz` and `audit_surface`, and atomically publish `EXTRACT_SUMMARY.json`.
/// Throws if `options.audit` is true and any sheet audit fails.
std::string whole_scroll_extract(const WholeScrollExtractOptions& options, const RunOptions& run);

} // namespace wf::flow
