#pragma once
/// @file
/// @brief Sheet-locked Surface Nets extraction and fibre-aligned flattening.
///
/// Guide: docs/guides/surfaces/native-sheet-extract.md

#include "wf/turn.hpp"
#include "wf/workflow.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace wf::flow {

class ZarrCache;

/// Options controlling dual Surface Nets extraction from a ZYX winding field.
struct SurfaceNetsOptions {
    bool require_mask = false;  ///< When true, skip cells lacking full corner mask support.
    std::optional<TurnOptions> turn;  ///< Optional spiral turn parameterization.
    std::optional<double> turn_end;  ///< Inclusive final integer turn when multi_turn is true.
    bool multi_turn = false;  ///< Extract a continuous branch-cut-free multi-turn spiral sheet.
    double core_radius_cells = 1.5;  ///< Excluded umbilicus core radius in XY field cells.
    std::size_t newton_steps = 4;  ///< Damped trilinear Newton projection steps per dual vertex.
    std::size_t normal_smooth_passes = 2;  ///< Number of 1-ring vertex normal smoothing passes.
    double guide_smooth_sigma = 0.0;  ///< Optional separable 3D Gaussian guide pre-smoothing sigma in field cells (0 disables).
    std::size_t min_component_faces = 0;  ///< Discard connected components with fewer faces when > 0 (keeps largest).
    double min_component_fraction = 0.0;  ///< Discard connected components below ceil(fraction * max_faces), in [0, 1].
    double jump_guard_turns = 0.0;  ///< When > 0, veto cells whose 8-corner unwrapped winding span exceeds this turn threshold.
    std::size_t max_vertices = 16'000'000;  ///< Maximum emitted vertex count.
    std::size_t max_faces = 32'000'000;  ///< Maximum emitted triangle count.
    Path cuda_surface;  ///< Optional libwf_surface_cuda.so path for GPU Surface Nets.
};

/// Surface mesh together with smooth unit normals and field mask support.
struct ExtractedSurface {
    Mesh mesh;  ///< Extracted triangle mesh in physical XYZ micrometres.
    std::vector<Vec> normals;  ///< Smooth unit normals aligned with +grad W, one per vertex.
    std::vector<double> observed_support;  ///< Trilinear mask support fraction in [0, 1] per vertex.
};

/// One traced fibre polyline in physical XYZ micrometres.
struct FibrePolyline {
    std::uint8_t family = 0;  ///< Fibre family: 0 for V (vertical), 1 for H (horizontal).
    std::vector<Vec> points_um;  ///< Ordered polyline samples in physical XYZ micrometres.
};

/// Physical evidence used to lock an extracted sheet onto the real papyrus layer.
struct SheetEvidence {
    const Array* ct = nullptr;  ///< Optional resident rank-3 ZYX CT volume.
    Path ct_path;  ///< Optional disk CT path (NPY or Zarr v2/v3) used when ct is null.
    ZarrCache* ct_cache = nullptr;  ///< Optional remote streaming cache backing ct_path.
    Geometry ct_geometry;  ///< Physical XYZ origin and spacing of the CT volume.
    const Array* surface_prob = nullptr;  ///< Optional resident rank-3 ZYX surface probability volume.
    Path surface_prob_path;  ///< Optional disk surface probability path used when surface_prob is null.
    ZarrCache* surface_prob_cache = nullptr;  ///< Optional remote streaming cache backing surface_prob_path.
    Geometry surface_prob_geometry;  ///< Physical XYZ origin and spacing of surface_prob.
    std::vector<FibrePolyline> fibres;  ///< Optional traced V/H fibre polylines in physical micrometres.
};

/// Parameters controlling bounded sheet locking at mesh and pixel resolution.
struct SheetLockOptions {
    bool enabled = true;  ///< Enable sheet locking.
    double max_shift_sheets = 0.35;  ///< Hard maximum shift in winding sheets around the initial surface.
    double max_shift_um = 120.0;  ///< Hard maximum shift magnitude in micrometres.
    double min_pitch_um = 40.0;  ///< Lower clamp on estimated local sheet pitch in micrometres.
    double max_pitch_um = 600.0;  ///< Upper clamp on estimated local sheet pitch in micrometres.
    double ct_sigma_um = 14.0;  ///< Gaussian matched-filter sigma for CT peak localization in micrometres.
    double sample_step_um = 0.0;  ///< Normal scan spacing in micrometres (0 uses half the minimum CT spacing).
    double ct_weight = 1.0;  ///< Relative weight of the CT matched-filter peak.
    double prob_weight = 1.0;  ///< Relative weight of the surface probability peak.
    double fibre_weight = 2.0;  ///< Relative weight of local V/H fibre depth medians.
    double smoothness = 4.0;  ///< Scale-invariant mesh Laplacian smoothing weight.
    double huber_um = 15.0;  ///< Huber transition threshold in micrometres for IRLS smoothing.
    std::size_t irls_iterations = 4;  ///< Number of outer Huber-IRLS passes.
    double anchor_weight = 1e-3;  ///< Weak anchor toward zero shift for unsupported regions.
    std::string surface_side = "mid";  ///< Target sheet layer: "mid", "recto" (H fibres, inner written face) or "verso" (V fibres, outer back face).
    double side_offset_um = 0.0;  ///< Constant signed normal offset added after locking, in micrometres.
    double fibre_lateral_radius_um = 0.0;  ///< Spatial search radius for fibres (0 uses 2.5x min field spacing).
    bool pixel_lock = true;  ///< Run Stage-2 pixel-level refinement after rasterization.
    double pixel_max_shift_um = 25.0;  ///< Maximum per-pixel refinement shift in micrometres.
    double pixel_smoothness = 2.0;  ///< Red-Black Gauss-Seidel smoothness weight during pixel refinement.
    std::size_t pixel_iterations = 24;  ///< Number of Red-Black Gauss-Seidel Huber-IRLS sweeps.
    std::size_t pixel_lock_stride = 1;  ///< Subsampling stride in pixels for Stage-2 CT/prob pixel_lock profile scan and Huber-IRLS solve (1 = full resolution, valid [1, 8]; when > 1, shifts and contiguous bounds are bilinearly upsampled to full resolution).
    double anti_fold_min_cos = 0.35;  ///< Minimum cosine between displaced and pre-lock face normals (0 disables).
    double pixel_max_stretch = 1.45;  ///< Maximum allowed Stage-2 grid triangle stretch relative to pitch_um (0 disables; valid 0 or [1.05, 10.0]).
    double mesh_max_stretch = 1.45;  ///< Maximum allowed Stage-1 relative triangle stretch during mesh locking (0 disables; valid 0 or [1.05, 10.0]).
    Path cuda_surface;  ///< Optional libwf_surface_cuda.so path for GPU CT ray-marching & Screened-Poisson PCG.
};

/// Diagnostics produced by mesh- and pixel-level sheet locking.
struct SheetLockReport {
    std::size_t vertices_total = 0;  ///< Total mesh vertices visited.
    std::size_t ct_profiles_attempted = 0;  ///< Vertices where a CT/probability normal profile scan was attempted.
    std::size_t ct_profiles_measured = 0;  ///< Vertices whose normal profile had >= 3 valid CT/probability samples.
    bool ct_lock_active = false;  ///< True when CT/probability profiles were effectively measured.
    std::size_t vertices_ct_locked = 0;  ///< Vertices with valid CT or probability peak contrast.
    std::size_t vertices_fibre_locked = 0;  ///< Vertices matched to nearby fibre samples.
    std::size_t vertices_clamped = 0;  ///< Vertices clamped to the contiguous sheet-shift bound.
    double shift_um_median = 0.0;  ///< Median absolute vertex shift in micrometres.
    double shift_um_p95 = 0.0;  ///< 95th-percentile absolute vertex shift in micrometres.
    double shift_um_max = 0.0;  ///< Maximum absolute vertex shift in micrometres.
    double max_abs_delta_sheets = 0.0;  ///< Maximum realized winding change in sheets.
    double ct_gain_mean = 0.0;  ///< Mean change in sampled CT intensity after mesh locking.
    std::size_t pixels_refined = 0;  ///< Covered raster pixels refined in Stage 2.
    double pixel_shift_um_p95 = 0.0;  ///< 95th-percentile absolute Stage-2 pixel shift in micrometres.
    std::string surface_side = "mid";  ///< Effective target sheet layer ("mid", "recto", or "verso").
    std::size_t hv_paired_vertices = 0;  ///< Vertices with both H and V local fibre evidence.
    double hv_normal_offset_um_median = 0.0;  ///< Median signed normal offset (H_depth - V_depth) in micrometres.
    double normal_inward_fraction = 0.0;  ///< Fraction of vertices whose normal points toward the umbilicus (0 when no turn axis).
    std::string side_orientation_status = "unassessed";  ///< Side/normal consistency: "consistent", "inverted", or "unassessed".
};

/// Options controlling fibre-aligned, right-handed SLIM flattening.
struct FibreAlignOptions {
    double align_weight = 0.25;  ///< Quadratic weight pulling the UV Jacobian toward the local (H, V) frame.
    std::size_t iterations = 80;  ///< Maximum SLIM local-global iterations per component.
    double rtol = 1e-6;  ///< Relative energy decrease stopping tolerance.
    std::vector<Vec> umbilicus;  ///< Optional axis samples in XYZ micrometres defining the +V direction.
    double fibre_search_radius_um = 0.0;  ///< Search radius for fibre tangents (0 uses 3x median edge length).
    std::size_t frame_smooth_passes = 6;  ///< Dual-graph Jacobi smoothing passes for the (cos 2a, sin 2a) frame field.
    std::optional<double> max_p95_stretch;  ///< Optional upper bound gate on p95 Jacobian stretch.
    std::string solver = "auto";  ///< Linear solver for flattening: "auto", "direct", or "amg".
    Path cudss;  ///< Optional libwf_cudss.so path for GPU cuDSS fibre-aligned SLIM.
    Path cuda_surface;  ///< Optional libwf_surface_cuda.so path for GPU fibre-aligned SLIM.
    std::string precision = "auto";  ///< GPU solver precision: "auto", "fp64", or "mixed".
    bool adaptive_hv = false;  ///< Weight H/V observations by local axial agreement and coverage.
    double border_weight = 0;  ///< Local metric penalty on edges crossing the positive X ray.
    double max_edge_ratio = 0.0;  ///< Optional pre-SLIM bridge-face excision ratio vs median edge length (0 disables).
    bool outer_scaffold = true;  ///< Surround outer chart boundary with a low-weight SCAF barrier ring during SLIM.
    bool check_uv_overlaps = true;  ///< Run global 2D UV triangle self-overlap check after flattening.
    bool anderson = true;  ///< Enable safeguarded Anderson Acceleration AA(5) inside SLIM.
    bool allow_bisect = true;  ///< Allow Tier-3 geodesic bisection as a last-resort seed fallback.
};

/// Quality metrics produced by fibre-aligned flattening.
struct FibreAlignReport {
    std::size_t components = 0;  ///< Connected components flattened.
    std::size_t iterations = 0;  ///< Total SLIM iterations across components (maximum per component).
    std::size_t flipped_faces = 0;  ///< Number of faces with nonpositive UV Jacobian determinant.
    bool used_poisson_seed = false;  ///< True when every component used the flip-free Poisson seed.
    double initial_energy = 0.0;  ///< Sum of initial component energies.
    double final_energy = 0.0;  ///< Sum of final component energies.
    double stretch_median = 0.0;  ///< Median per-face max(|sigma_1 - 1|, |sigma_2 - 1|).
    double stretch_p95 = 0.0;  ///< 95th-percentile per-face stretch.
    double stretch_max = 0.0;  ///< Maximum per-face stretch.
    double ortho_error_deg_p95 = 0.0;  ///< 95th-percentile departure of mapped (H, V) axes from 90 degrees.
    double aspect_error_p95 = 0.0;  ///< 95th-percentile |(|J e_H| / |J e_V|) - 1|.
    double frame_angle_deg_p95 = 0.0;  ///< 95th-percentile alignment error of mapped (H, V) axes to (+U, +V), in degrees.
    bool converged = false;  ///< True when every component met the convergence tolerance or verified stationary minimum.
    std::string stop_reason = "not_run";  ///< Stopping reason: "rtol", "stationary", "step_exhausted", or "max_iterations".
    double grad_norm = 0.0;  ///< Final RMS gradient norm across flattened vertices.
    std::size_t h_faces = 0;  ///< Faces with local H evidence in the alignment frame.
    std::size_t v_faces = 0;  ///< Faces with local V evidence in the alignment frame.
    std::size_t border_faces = 0;  ///< Faces in the constrained turn boundary strips.
    double weight_sum = 0;  ///< Sum of effective H/V alignment weights across faces.
    std::size_t pruned_bridge_faces = 0;  ///< Long-edge bridge faces excised before SLIM.
    std::size_t bisected_charts = 0;  ///< Charts split by Tier-3 geodesic bisection.
    std::size_t anderson_accepted = 0;  ///< Safeguarded Anderson Acceleration steps accepted.
    bool uv_overlap_detected = false;  ///< True if any flattened chart had global 2D UV self-overlaps.
    std::size_t uv_overlap_charts = 0;  ///< Number of flattened charts with detected UV self-overlaps.
    std::string seed_method = "none";  ///< Seed path used: "poisson", "cylindrical", "tutte", "bisected", or "mixed".
};

/// Read a binary SPZFIBR1 fibre file and convert voxel XYZ coordinates to micrometres.
/// family filters by "V" (0), "H" (1), or "HV" (both).
std::vector<FibrePolyline> read_spzfibr1(const Path& path, const Geometry& ct_geometry,
                                         const std::string& family = "HV",
                                         std::size_t max_fibres = 200000);

/// Extract a manifold dual Surface Nets mesh from a ZYX winding field.
/// When require_mask is false, extraction continues smoothly across unobserved gaps
/// where the solved field is finite and records mask coverage in observed_support.
ExtractedSurface extract_surface_nets(const Array& field, const Array& mask,
                                      const Geometry& geometry, double level,
                                      const SurfaceNetsOptions& opt = {});

/// Lock mesh vertices onto the local papyrus sheet along their smooth normals
/// using bounded CT, surface probability, and V/H fibre evidence.
SheetLockReport lock_mesh_to_sheet(Mesh& mesh, std::vector<Vec>& normals,
                                   const Array& field, const Geometry& field_geometry,
                                   double sheet_step, const SheetEvidence& evidence,
                                   const SheetLockOptions& opt = {},
                                   const std::optional<TurnOptions>& turn = std::nullopt,
                                   std::optional<double> target_level = std::nullopt);

/// Flatten every connected component with a right-handed (H -> +U, V -> +V)
/// fibre-aligned SLIM solve and translation-only packing.
FibreAlignReport flatten_fibre_aligned(Mesh& mesh, const std::vector<Vec>& normals,
                                       const FibreAlignOptions& opt = {},
                                       const std::vector<FibrePolyline>& fibres = {});

/// Rasterize a UV-parameterized mesh in parallel row strips while interpolating
/// and renormalizing smooth per-vertex normals.
Grid rasterize_smooth_grid(const Mesh& mesh, const std::vector<Vec>& normals,
                           double pitch_um, std::size_t max_pixels = 67'108'864,
                           const Path* cuda_surface = nullptr);

/// Perform Stage-2 bounded pixel-level sheet refinement and Red-Black Gauss-Seidel
/// Huber-IRLS smoothing on a rasterized surface grid.
void refine_grid_to_sheet(Grid& grid, const Array& field, const Geometry& field_geometry,
                          double sheet_step, const SheetEvidence& evidence,
                          const SheetLockOptions& opt, SheetLockReport& report,
                          const std::optional<TurnOptions>& turn = std::nullopt,
                          std::optional<double> target_level = std::nullopt,
                          double pitch_um = 0.0);

/// Options controlling post-lock masked Gaussian XYZ smoothing and continuous normal propagation.
struct GridSmoothOptions {
    double sigma_px = 0.0;  ///< Separable masked 2D Gaussian XYZ smoothing sigma in pixels (0 disables; valid [0, 64]).
    bool orient_normals = false;  ///< Propagate globally continuous outward normal orientation (JSON config defaults true when sigma_px > 0 unless explicitly set false).
    double radial_seed_min_cos = 0.3;  ///< Minimum |n . r_hat| radial alignment for umbilicus outward voting in [0, 0.99].
    double max_normal_shift_um = 0.0;  ///< Optional cap in micrometres on |dot(xyz_smooth - xyz_orig, n_orig)| during XYZ smoothing (0 disables; valid >= 0).
};

/// Diagnostics produced by masked grid smoothing and continuous normal orientation.
struct GridSmoothReport {
    double sigma_px = 0.0;  ///< Effective Gaussian sigma in pixels.
    bool normals_oriented = false;  ///< True when continuous normal orientation ran.
    int uv_normal_sign = 1;  ///< Expected sign (+1 or -1) of dot(du x dv, n) after orientation (-1 when outward orientation flips an inward-wound UV chart).
    std::size_t pixels_smoothed = 0;  ///< Valid covered grid pixels processed.
    double displacement_um_median = 0.0;  ///< Median 3D |xyz_smooth - xyz_orig| displacement in micrometres.
    double displacement_um_p95 = 0.0;  ///< 95th-percentile 3D displacement in micrometres.
    std::size_t negative_edges_before = 0;  ///< Valid 4-neighbor normal pairs with dot < 0 before orientation.
    std::size_t negative_edges_after = 0;  ///< Valid 4-neighbor normal pairs with dot < 0 after orientation.
    double normal_outward_fraction = 0.0;  ///< Fraction of valid pixels with normals pointing away from the umbilicus (0 without axis).
    double d_normal_5x_median = 0.0;  ///< Median 5 * sqrt(|du n|^2 + |dv n|^2) centered normal variation.
    double d_normal_5x_p95 = 0.0;  ///< 95th-percentile 5 * sqrt(|du n|^2 + |dv n|^2) centered normal variation.
    double max_normal_shift_um = 0.0;  ///< Effective normal-displacement cap in micrometres (0 when uncapped).
    std::size_t normal_clamped_pixels = 0;  ///< Valid smoothed pixels whose normal displacement magnitude exceeded max_normal_shift_um.
};

/// Apply exact separable masked 2D Gaussian smoothing G_sigma(mask * XYZ) / G_sigma(mask)
/// in UV space, recompute unit geometric normals via centered finite differences, and
/// propagate globally continuous outward normal orientation (d < 0 toward umbilicus/recto,
/// d > 0 outward/verso) via bucketed maximum-spanning-tree traversal.
GridSmoothReport smooth_grid_and_orient_normals(Grid& grid, const GridSmoothOptions& opt,
                                                const std::vector<Vec>* umbilicus = nullptr);

/// Explicit 3D physical anchor constraining unwrapped winding level independently of ink.
struct PhaseAnchor {
    Vec xyz{0.0, 0.0, 0.0};     ///< Physical 3D anchor coordinate in micrometres.
    double target_level = 0.0;  ///< Unwrapped target sheet level k_a + phase at xyz.
    double weight = 1.0;        ///< Positive anchor weight (> 0).
};

/// Options controlling 3D complex-harmonic CT + H/V quadrature phase calibration and weighted
/// phase unwrapping on the winding field prior to surface extraction and sheet locking.
struct PhaseCalibrationOptions {
    bool enabled = false;  ///< Enable 3D CT/HV phase calibration.
    std::string mode = "ct";  ///< Phase evidence mode: "ct", "validate" (CT + H/V audit), "fuse" (CT + H/V fusion), or "hv" (H/V quadrature only).
    std::string lattice_type = "cartesian";  ///< Calibration lattice topology: "cartesian" (default) or "scroll" (sheet-adapted W_turns contour graph).
    double lattice_spacing_um = 1000.0;  ///< Coarse 3D Cartesian calibration lattice spacing in micrometres ([40, 20000]).
    std::optional<std::array<double, 3>> lattice_spacing_xyz_um;  ///< Optional per-axis [sx, sy, sz] Cartesian spacing in micrometres ([40, 20000]), overriding lattice_spacing_um.
    double scroll_step_turns = 1.0;  ///< Radial level step in turns for "scroll" contour extraction ([0.25, 4.0]).
    double scroll_tangent_step_um = 500.0;  ///< Tangential arc-length resampling step in micrometres for "scroll" ([20, 20000]).
    double scroll_z_step_um = 250.0;  ///< Axial Z-slice spacing in micrometres for "scroll" ([20, 20000]).
    std::size_t max_lattice_nodes = 250'000;  ///< Hard node budget for the calibration lattice ([8, 2'000'000]).
    double band_turns = 6.0;  ///< Half-width in turns around the requested level range to probe (0 probes full field).
    std::optional<std::pair<double, double>> level_band;  ///< Optional fixed [L_lo, L_hi] calibration level domain independent of requested extraction levels.
    double min_pitch_um = 40.0;  ///< Minimum valid local sheet pitch in micrometres.
    double max_pitch_um = 600.0;  ///< Maximum valid local sheet pitch in micrometres.
    double min_coherence = 0.15;  ///< Minimum 1st-harmonic R^2 coherence in (0, 0.99] to accept a CT probe.
    double hv_min_coherence = 0.15;  ///< Minimum 1st-harmonic R^2 coherence in (0, 0.99] to accept an H/V quadrature probe.
    double hv_weight = 0.5;  ///< Relative weight of H/V quadrature vs CT density in "fuse" mode ([0, 10]).
    double hv_min_radial_cos = 0.3;  ///< Minimum global mean |g_hat . r_hat| radial polarity cosine for H/V quadrature and reinforced open-sheet anchors ([0, 0.99]).
    std::size_t hv_patch_radius = 4;  ///< Half-width in CT voxels of tangent Scharr patch for H/V anisotropy ([2, 8]).
    double smoothness = 1.0;  ///< Laplacian smoothness weight on the calibration lattice ([0.01, 1e6]).
    std::optional<double> radial_smoothness_scale;  ///< Optional anisotropic cross-sheet radial coupling scale in [0.01, 1.0] (defaults to 1.0 cartesian, 0.25 scroll).
    std::optional<double> max_edge_dphi_turns;  ///< Optional MST edge-inconsistency veto |wrap(phi_v - phi_u)| in (0.05, 0.50] (defaults to 0.50 cartesian, 0.30 scroll).
    double huber_turns = 0.15;  ///< Huber transition threshold in turns for robust IRLS phase fitting (> 0).
    std::size_t irls_iterations = 4;  ///< Outer re-wrapped Huber-IRLS passes ([1, 16]).
    double max_correction_turns = 1.5;  ///< Maximum allowed |delta_phi| correction magnitude in turns ((0, 10]).
    double max_slope_ratio = 0.25;  ///< Maximum allowed |grad(delta_phi) . g_hat| / |grad(L)| ratio in (0, 0.5].
    bool tangent_rays = true;  ///< Average complex 1st harmonic over a 5-ray tangent bundle to suppress fibre-pore noise.
    bool open_sheet_anchors = true;  ///< Detect reinforced multi-ray air-material-air open-sheet anchors to keep components on the nearest-to-raw-W integer branch.
    double anchor_air_ct_max = 80.0;  ///< Maximum CT intensity for flanking air troughs in open-sheet anchors ([0, 255]).
    double anchor_material_ct_min = 100.0;  ///< Minimum peak CT intensity inside an open-sheet anchor ([anchor_air_ct_max, 255]).
    double anchor_min_contrast = 25.0;  ///< Minimum peak-to-trough CT contrast for an open-sheet anchor ([1, 255]).
    double anchor_min_coherence = 0.35;  ///< Minimum 1st-harmonic R^2 for an open-sheet anchor ((0, 0.99]).
    std::vector<PhaseAnchor> anchors;  ///< Optional explicit 3D geometric anchor constraints fixing absolute integer turn identity independently of ink.
    std::string unanchored_policy = "extrapolate";  ///< Handling of components without physical anchors: "extrapolate", "zero" (zeroes driving weights on unanchored components; yields delta_phi=0 if none are anchored, smoothly extends anchored components in mixed volumes), or "fail".
    Path lattice_path;  ///< Optional frozen phase_lattice.json bundle path to load instead of re-solving.
    Path lattice_out_path;  ///< Optional directory where the solved phase lattice bundle is published atomically immediately after calibration.
    bool save_lattice = false;  ///< Write frozen phase-lattice array files and phase_lattice.json manifest into the output directory.
};

/// Sheet-adapted 3D contour lattice extracted from W / sheet_step isocontours on Z slices.
struct ScrollPhaseLattice {
    std::size_t nz = 0;  ///< Number of Z slices.
    std::size_t nw = 0;  ///< Number of radial W_turns contour levels.
    double z_origin = 0.0;  ///< Z coordinate of slice 0 in micrometres.
    double z_step = 0.0;  ///< Axial spacing between consecutive Z slices in micrometres.
    double w_origin = 0.0;  ///< W / sheet_step level of index 0 in turns.
    double w_step = 1.0;  ///< Radial level spacing in turns.
    double tangent_step_um = 500.0;  ///< Effective tangential arc-length resampling step in micrometres.
    double max_pitch_um = 600.0;  ///< Maximum valid local sheet pitch in micrometres used for edge gating.
    std::vector<double> node_xyz;  ///< Flat [M * 3] node XYZ coordinates in micrometres.
    std::vector<double> node_g_xy;  ///< Flat [M * 2] unit 2D contour normal (gx, gy) from W_2d gradient per node.
    std::vector<double> node_dp;  ///< Flat [M] solved phase corrections delta_phi in turns.
    std::vector<std::uint8_t> node_mask;  ///< Flat [M] node mask (0=unprobed, 1=unanchored, 2=anchored, 3=anchor).
    std::vector<std::uint32_t> slice_level_offsets;  ///< CSR offsets of length (nz * nw + 1) per (iz, iw).
};

/// Calibrated 3D phase-shift lattice delta_phi in turns, applied as
/// W_cal(p) = W(p) - sheet_step * delta_phi(p) (or L_cal(p) = L(p) - delta_phi(p)).
/// Automatic open_sheet_anchors anchor MST components to the nearest-to-raw-W integer branch
/// on clean open sheets, whereas external anchors (anchors_external) fix absolute integer turn
/// identity independently of ink.
struct PhaseCalibrationLattice {
    std::string lattice_type = "cartesian";  ///< Active lattice topology ("cartesian" or "scroll").
    Array delta_phi;  ///< Rank-3 ZYX float64 lattice of unwrapped phase corrections (cartesian mode).
    Array anchor_mask;  ///< Rank-3 ZYX uint8 lattice (0=unprobed, 1=unanchored component, 2=anchored component, 3=anchor node).
    Geometry geometry;  ///< Physical XYZ origin and spacing of the coarse Cartesian lattice.
    ScrollPhaseLattice scroll;  ///< Sheet-adapted contour lattice data (scroll mode).
    std::string mode = "ct";  ///< Active mode ("ct", "validate", "fuse", or "hv").
    std::size_t probes_attempted = 0;  ///< Active in-band lattice nodes probed.
    std::size_t probes_accepted = 0;  ///< Active driving probes passing monotonicity, pitch, and coherence gates.
    std::size_t ct_probes_accepted = 0;  ///< Probes passing CT 1st-harmonic coherence & contrast gates.
    std::size_t hv_probes_attempted = 0;  ///< Probes with strong radial polarity where H/V quadrature was evaluated.
    std::size_t hv_probes_accepted = 0;  ///< Probes passing H/V quadrature coherence & amplitude gates.
    std::size_t hv_ct_paired = 0;  ///< Nodes where both CT and H/V probes passed independently.
    std::size_t hv_rescued_nodes = 0;  ///< Nodes where CT failed coherence/contrast and H/V passed (rescued in "fuse", rescuable in "validate").
    std::size_t anchors_detected = 0;  ///< Reinforced automatic open-sheet air-material-air anchors accepted.
    std::size_t anchors_external = 0;  ///< External 3D geometric anchors resolved against the field.
    std::size_t anchored_components = 0;  ///< MST components anchored by external or open-sheet physical anchors.
    std::size_t unanchored_components = 0;  ///< MST components lacking any physical anchor.
    std::size_t mst_edges_rejected_dphi = 0;  ///< Unique undirected active MST edges vetoed by max_edge_dphi_turns.
    double unanchored_probe_fraction = 0.0;  ///< Fraction of unwrapped driving probes belonging to unanchored components.
    double anchor_integer_residual_rms = 0.0;  ///< RMS (L_raw - delta_phi - target_level) over resolved external anchors.
    double coherence_r2_median = 0.0;  ///< Median 1st-harmonic R^2 across accepted driving probes.
    double contrast_median = 0.0;  ///< Median 1st-harmonic peak-to-peak CT contrast (2 * |z1|) across accepted CT probes.
    double hv_coherence_r2_median = 0.0;  ///< Median H/V quadrature 1st-harmonic R^2 across accepted H/V probes.
    double hv_ct_agreement_rms = 0.0;  ///< Circular RMS of wrap(phi_hv - phi_ct) in turns over paired nodes.
    double hv_ct_bias_turns = 0.0;  ///< Circular mean signed bias wrap(phi_hv - phi_ct) in turns over paired nodes.
    double hv_consistent_fraction = 0.0;  ///< Fraction of paired nodes with |wrap(phi_hv - phi_ct)| <= 0.15 turns.
    double wrapped_error_before_rms = 0.0;  ///< Weighted circular RMS phase error (turns) before calibration.
    double wrapped_error_after_rms = 0.0;  ///< Weighted circular RMS phase error (turns) after calibration.
    double correction_turns_median = 0.0;  ///< Median signed delta_phi (turns) across accepted probes.
    double correction_turns_p95_abs = 0.0;  ///< 95th-percentile |delta_phi| (turns) across accepted probes.
    double correction_turns_max_abs = 0.0;  ///< Maximum |delta_phi| (turns) across the lattice.
    double max_grad_turns_per_mm = 0.0;  ///< Maximum |grad(delta_phi)| in turns/mm across the lattice.
    double max_slope_ratio = 0.0;  ///< Cartesian: max |grad(delta_phi) . g_hat| / |grad(L)| across accepted probes; scroll: max one-sided positive compression ratio across connected lap_has_data edges.
    std::size_t components = 0;  ///< Connected unwrapped probe components.
    bool damped = false;  ///< True when monotonicity or max-correction safeguard damped delta_phi.
    std::size_t irls_int_jumps = 0;  ///< Non-anchor nodal integer branch reassignments during IRLS.
    std::size_t irls_anchor_int_jumps = 0;  ///< Open-sheet anchor integer reassignments during IRLS (always 0 when protected).
    std::size_t unwrapped_outside_limit_nodes = 0;  ///< Active probes with |u_cur| > max_correction_turns after Stage-1 unwrapping.
    std::size_t slope_edges_clamped = 0;  ///< Unique edges touched by local one-sided monotonicity stiffening/projection.
    std::size_t tail_nodes_clamped = 0;  ///< Nodes locally clamped to +/- max_correction_turns.
    double unwrapped_min = 0.0;  ///< Minimum Stage-1 unwrapped target u_cur across active probes.
    double unwrapped_max = 0.0;  ///< Maximum Stage-1 unwrapped target u_cur across active probes.
    double irls_wrapped_error_rms = 0.0;  ///< Weighted circular RMS error right after Stage-2 IRLS (before guards/recenter).
    double recenter_r_bar = 0.0;  ///< Circular mean phase residual r_bar applied by recentering.
    double recenter_k_pick = 0.0;  ///< Global integer branch k_pick subtracted by recentering.
    double open_anchor_dp_median = 0.0;  ///< Median final delta_phi across active open-sheet anchors.
    double open_anchor_dp_p05 = 0.0;  ///< 5th-percentile final delta_phi across active open-sheet anchors.
    double open_anchor_dp_p95 = 0.0;  ///< 95th-percentile final delta_phi across active open-sheet anchors.
    double open_anchor_abs_gt_half_frac = 0.0;  ///< Fraction of active open-sheet anchors with |delta_phi| > 0.5 turns.
    bool loaded_from_file = false;  ///< True when loaded from a frozen phase_lattice.json bundle.
    std::string lattice_sha256;  ///< SHA-256 hex digest of delta_phi array file when saved or loaded.
    std::optional<std::pair<double, double>> level_band;  ///< Provenance calibration level band [L_lo, L_hi] when recorded or loaded.
    std::optional<std::pair<std::size_t, std::size_t>> z_range;  ///< Provenance Z slice range [z_lo, z_hi) when recorded or loaded.
};

/// Save a frozen phase-lattice bundle (phase_lattice.npy, optional phase_anchor_mask.npy,
/// and SHA-256-verified phase_lattice.json manifest) into dir.
void save_phase_lattice_bundle(const Path& dir, const PhaseCalibrationLattice& lattice,
                               double sheet_step, const TurnOptions& turn,
                               std::optional<std::pair<double, double>> level_band = std::nullopt,
                               std::optional<std::pair<std::size_t, std::size_t>> z_range = std::nullopt);

/// Load and strictly verify a frozen phase_lattice.json bundle against sheet_step and turn
/// (umbilicus, h, phase), optionally recording all bundle file hashes in pins.
PhaseCalibrationLattice load_phase_lattice_bundle(const Path& manifest_path,
                                                  double sheet_step,
                                                  const TurnOptions& turn,
                                                  std::map<Path, std::string>* pins = nullptr);

/// Estimate a globally continuous 3D phase-shift lattice delta_phi(x, y, z) from 1st-harmonic
/// CT intensity oscillations along grad(W), unwrapped via quality-guided MST + re-wrapped
/// 3D Huber-IRLS smoothing.
PhaseCalibrationLattice calibrate_field_phase_3d(
    const Array* resident_field, const Path& field_path, ZarrCache* field_cache,
    const Geometry& field_geo, const Shape& full_field_shape,
    std::size_t z_lo, std::size_t z_hi, double sheet_step,
    const TurnOptions& turn, const SheetEvidence& evidence,
    const PhaseCalibrationOptions& opt,
    const Array* coarse_filter = nullptr, const Geometry* coarse_geo = nullptr,
    std::optional<std::pair<double, double>> level_band = std::nullopt,
    const Array* resident_mask = nullptr, const Path& mask_path = {}, ZarrCache* mask_cache = nullptr,
    bool require_mask = false);

/// Subtract value_scale * delta_phi(p) from every finite node of a rank-3 ZYX field array
/// using trilinear interpolation on the calibrated phase lattice (pass value_scale = sheet_step
/// for raw W arrays, or 1.0 for pre-scaled W / sheet_step arrays).
void apply_phase_calibration(Array& field, const Geometry& field_geo,
                             const PhaseCalibrationLattice& lattice,
                             double value_scale);

namespace sheet_detail {
/// Separate masked grid neighbor pairs that collapse to identical float32 TIFXYZ voxel
/// coordinates (matching render.cpp encoding: min_element(ct_geo.spacing) and
/// min(ct_geo.origin, min_covered_xyz)). Returns the count of unique pixels nudged.
std::size_t separate_float32_collapsed_neighbors(Grid& grid, const Geometry& ct_geo,
                                                   std::size_t* passes_out = nullptr,
                                                   double* max_nudge_um_out = nullptr);
}  // namespace sheet_detail

/// Run the transactional extract-sheet workflow configured by a
/// sprezzatura-sheet-extract-v1 JSON file and publish outputs into output.
std::string extract_sheet(const Path& config, const Path& output);

}  // namespace wf::flow
