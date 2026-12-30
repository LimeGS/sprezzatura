#pragma once
/// @file
/// @brief Classical and prediction-based field observations.
///
/// Guide: docs/ref/native-observations.md

#include "wf/workflow.hpp"

namespace wf::flow {

/// CT and prediction lattices are ZYX. XYZ origin and spacing are in micrometres.
/// One turn spans sheet_step raw field units. The target has units of raw field
/// per micrometre. Masked-out nodes carry zero target and the background weight.
Observations classical(const Array& ct, const Geometry& geometry, double sheet_step);
/// Classical observations with an explicit CT threshold.
Observations classical(const Array& ct, const Geometry& geometry, double sheet_step,
                       double threshold);
/// Otsu threshold of a CT volume.
double classical_threshold(const Array& ct);

/// Orient calibrated XYZ unit normals on a ZYX grid using the global axis.
/// The raw weights and mask carry physical density and support, respectively.
Observations orient_maps(Observations raw, const Geometry& geometry, double sheet_step);

/// Aligned, frozen winding-surface predictions. ZYX probability is dimensionless
/// in [0, 1]. ZYX phase uses turns. Normals are ZYX by 3, XYZ last.
/// Supply sign +1 or -1. When `confidence_weights` is true, valid nodes carry
/// continuous probability- and vector-coherence weights instead of unit weight.
/// Unsupported nodes carry `unobserved_weight`, which must lie in (0, 1]. A
/// smaller value decouples air and gaps from the gradient prior.
/// When `out_probability` is non-null, it receives the blended ZYX surface
/// probability map (`<f4`) on the output grid.
Observations winding(const Array& probability, const Array& normal, const Array& phase,
                     const Geometry& geometry, double sheet_step, int sign = 1,
                     bool confidence_weights = false, double unobserved_weight = 1.e-3f,
                     Array* out_probability = nullptr);

/// One aligned winding-surface prediction tile.
struct WindingTile {
    const Array& probability;  ///< Surface probability, ZYX.
    const Array& normal;       ///< Unit normals, ZYX by 3, XYZ last.
    const Array& phase;        ///< Phase in turns, ZYX.
    Shape offset_zyx;          ///< Tile origin in the output grid, ZYX.
    /// Reduced whole-scroll tiles: stored phase gradient [Z,Y,X,3] XYZ, with the
    /// normals already oriented. Null for a full tile.
    const Array* gradient = nullptr;
    const Array* feather = nullptr;  ///< Stored blend feather [Z,Y,X] of a reduced tile, or null.
    /// A global sign (+1 or -1), or 0. When every tile has one, no synchronisation runs.
    int sign = 0;
};

/// The first tile of each connected component fixes its phase gauge.
/// All tiles must lie on this same lattice and jointly cover every output node.
/// Borrowed arrays stay valid throughout the call. The optional signs vector
/// receives one sign per input tile, in input order, only after assembly succeeds.
/// When `robust_sync` is true, sign agreement ignores overlap nodes with a
/// probability below 0.2, squares the probability weights and ties tiles with
/// a strong outward XY coherence to a shared gauge. Unsupported nodes carry
/// `unobserved_weight`, which must lie in (0, 1].
/// When `out_probability` is non-null, it receives the blended ZYX surface
/// probability map (`<f4`) on the output grid.
Observations winding_tiles(std::span<const WindingTile> tiles, Shape output_shape,
                           const Geometry& geometry, double sheet_step,
                           std::vector<int>* signs = nullptr,
                           bool confidence_weights = false,
                           bool robust_sync = false,
                           double unobserved_weight = 1.e-3f,
                           Array* out_probability = nullptr);

/// Propagate observed target gradients into unobserved gaps (`mask == 0`) via
/// `passes` iterations of masked 6-neighbour harmonic averaging. Observed nodes
/// (`mask != 0`) stay bit-for-bit unchanged. `passes == 0` is a no-op.
void inpaint_target(Observations& obs, std::size_t passes);

/// Options for blind CT-guided local pitch correction of winding targets.
struct CtPitchOptions {
    double min_pitch_um = 60.0;       ///< Minimum physical sheet pitch in micrometres.
    double max_pitch_um = 400.0;      ///< Maximum physical sheet pitch in micrometres.
    double window_um = 1200.0;        ///< Total 1D CT autocorrelation window length in micrometres.
    double probe_spacing_um = 192.0;  ///< Coarse probe lattice spacing in micrometres.
    double min_prominence = 0.20;     ///< Minimum autocorrelation peak prominence above prior trough.
    double min_coherence = 0.85;      ///< Minimum mean signed alignment (n_i . n_probe) along window.
    double min_obs_fraction = 0.15;   ///< Minimum observed WSM fraction along window.
    double min_scale = 0.60;          ///< Minimum accepted multiplicative scale (<= 1; out-of-range probes rejected).
    double max_scale = 1.80;          ///< Maximum accepted multiplicative scale (>= 1; out-of-range probes rejected).
    std::size_t smooth_passes = 6;    ///< Damped log-scale diffusion passes on coarse probe grid (0..64).
    double prior_weight = 0.05;       ///< Weak regularization weight toward scale=1 on unmeasured probes.
};

/// Diagnostics returned by CT-guided local pitch correction.
struct CtPitchReport {
    std::size_t probes_total = 0;  ///< Number of sites in the coarse probe lattice.
    std::size_t probes_valid = 0;  ///< Number of probes that supplied an accepted raw scale.
    double median_scale = 1.0;  ///< Median raw scale before smoothing, or one if no probe qualifies.
    double p10_scale = 1.0;  ///< 10th percentile of accepted raw scales, or one for an empty set.
    double p90_scale = 1.0;  ///< 90th percentile of accepted raw scales, or one for an empty set.
    double median_pitch_um = 0.0;  ///< Median accepted CT pitch in micrometres, or zero for an empty set.
};

/// Validate CtPitchOptions; throws std::invalid_argument on invalid values.
void validate_ct_pitch_options(const CtPitchOptions& options);

/// Rescale observed target magnitudes (preserving unit direction, mask and weights)
/// using local 1D CT periodicity measured along observed WSM normals on a coarse
/// probe lattice. Runs strictly on observed nodes (`mask != 0`); unobserved nodes
/// stay unchanged. Call BEFORE `inpaint_target()`.
CtPitchReport correct_target_pitch_from_ct(Observations& obs, const Geometry& geometry,
                                           double sheet_step, const Array& ct,
                                           const Geometry& ct_geometry,
                                           const CtPitchOptions& options = {});

/// Same algorithm backed by an ArrayReader CT source (NPY / Zarr v2 / Zarr v3),
/// reading bounded 3D CT crops on demand (works when CT is finer than `obs`).
CtPitchReport correct_target_pitch_from_ct(Observations& obs, const Geometry& geometry,
                                           double sheet_step, const Path& ct_path,
                                           const Geometry& ct_geometry,
                                           const CtPitchOptions& options = {});

/// Options for blind 1D surface_prob peak-density pitch correction of winding targets.
struct ProbPeaksOptions {
    double window_um = 1000.0;          ///< Total 1D surface_prob ray length in micrometres.
    double sample_step_um = 0.0;        ///< Step along ray in um (0 selects half of min field spacing).
    double probe_spacing_um = 192.0;    ///< Coarse probe lattice spacing in micrometres.
    double min_height = 0.20;           ///< Minimum peak height in surface_prob.
    double min_prominence = 0.10;       ///< Minimum peak prominence above local trough.
    double min_peak_distance_um = 48.0; ///< Minimum spacing between counted peaks in micrometres.
    double min_coherence = 0.85;        ///< Minimum mean signed alignment along ray.
    double min_obs_fraction = 0.15;     ///< Minimum observed fraction along ray.
    double min_scale = 0.60;            ///< Minimum accepted multiplicative scale (<= 1).
    double max_scale = 1.80;            ///< Maximum accepted multiplicative scale (>= 1).
    std::size_t smooth_passes = 12;     ///< Damped log-scale diffusion passes on coarse probe grid (0..64).
    double prior_weight = 0.0;          ///< Regularization weight toward scale=1 on unmeasured probes (0 extrapolates).
};

/// Diagnostics returned by 1D surface_prob peak-density pitch correction.
struct ProbPeaksReport {
    std::size_t probes_total = 0;  ///< Number of sites in the coarse probe lattice.
    std::size_t probes_valid = 0;  ///< Number of probes that supplied an accepted raw scale.
    double median_scale = 1.0;  ///< Median raw scale before smoothing, or one if no probe qualifies.
    double p10_scale = 1.0;  ///< 10th percentile of accepted raw scales, or one for an empty set.
    double p90_scale = 1.0;  ///< 90th percentile of accepted raw scales, or one for an empty set.
};

/// Validate ProbPeaksOptions; throws std::invalid_argument on invalid values.
void validate_prob_peaks_options(const ProbPeaksOptions& options);

/// Rescale observed target magnitudes (preserving direction, mask and weights)
/// by counting prominent 1D peaks in `probability` along local observed target
/// normals on a coarse probe lattice. Call BEFORE `inpaint_target()`.
ProbPeaksReport correct_target_pitch_from_prob(Observations& obs, const Array& probability,
                                               const Geometry& geometry, double sheet_step,
                                               const ProbPeaksOptions& options = {});

} // namespace wf::flow
