#pragma once
/// @file
/// @brief Sheet-locked Surface Nets extraction and fibre-aligned flattening.
///
/// Guide: docs/guides/surfaces/native-sheet-extract.md

#include "wf/turn.hpp"
#include "wf/workflow.hpp"

#include <cstddef>
#include <cstdint>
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
};

/// Apply exact separable masked 2D Gaussian smoothing G_sigma(mask * XYZ) / G_sigma(mask)
/// in UV space, recompute unit geometric normals via centered finite differences, and
/// propagate globally continuous outward normal orientation (d < 0 toward umbilicus/recto,
/// d > 0 outward/verso) via bucketed maximum-spanning-tree traversal.
GridSmoothReport smooth_grid_and_orient_normals(Grid& grid, const GridSmoothOptions& opt,
                                                const std::vector<Vec>* umbilicus = nullptr);

/// Run the transactional extract-sheet workflow configured by a
/// sprezzatura-sheet-extract-v1 JSON file and publish outputs into output.
std::string extract_sheet(const Path& config, const Path& output);

}  // namespace wf::flow
