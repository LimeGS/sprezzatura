/// @file
/// @brief Host C interface of the optional CUDA surface plugins.
///
/// Initialize each input and output structure to zero. Set both struct_size fields
/// to the size of their respective structures in bytes. The caller owns the
/// structures. Keep all input arrays and caller-supplied output buffers alive
/// until return. Use separate contiguous host buffers. Validate array sizes
/// and zero-based triangle indices before calling. Volumes use C order ZYX.
/// Mesh positions and physical spacing use XYZ in micrometres.
///
/// Each integer function returns zero on success and one on failure. Discard
/// output on failure. Pass NULL and zero for no diagnostic, or supply a writable
/// error buffer with its byte capacity, including space for the terminating NUL.
/// Error text can be truncated. Check convergence and budget flags separately.
///
/// A nonnegative compute device selects a CUDA ordinal on the calling thread.
/// A negative ordinal leaves its selection unchanged for computation. The
/// device query uses ordinal zero for a negative argument. No concurrent use
/// guarantee is specified. Keep the plugin loaded while using its functions
/// and until all returned Surface Nets allocations have been released.
#ifndef WF_SURFACE_CUDA_H
#define WF_SURFACE_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Sparse direct solver precision policy. Inspect the effective precision in the result.
typedef enum {
    WF_SURFACE_PREC_AUTO = 0,  ///< Select by backend policy and device characteristics.
    WF_SURFACE_PREC_FP64 = 1,  ///< Use double precision for factorization and solution.
    WF_SURFACE_PREC_MIXED_FP32_FP64 = 2  ///< Try FP32 factors with FP64 refinement and FP64 fallback.
} wf_surface_precision_t;

/// Properties of one visible CUDA device and the available solver backend.
typedef struct {
    uint32_t struct_size;  ///< Set to sizeof this structure in bytes before calling.
    int32_t device;  ///< Visible ordinal of the queried device.
    int32_t cc_major;  ///< Major compute capability version.
    int32_t cc_minor;  ///< Minor compute capability version.
    int32_t fp32_to_fp64_ratio;  ///< Single-to-double precision performance ratio reported by CUDA.
    int32_t has_cudss;  ///< One if the plugin can load the cuDSS API.
    int32_t recommended_precision;  ///< Recommended wf_surface_precision_t value for this device.
    char device_name[128];  ///< NUL-terminated CUDA device name, possibly truncated.
} wf_surface_cuda_info_v1;

/// Query a visible ordinal, or device zero for a negative ordinal.
/// Return zero with device properties or one on query failure. This does not run a solve.
int wf_surface_cuda_info(int device, wf_surface_cuda_info_v1* out,
                         char* error, size_t error_bytes);

/// Release one host allocation returned by wf_cuda_surface_nets_v1. NULL is harmless.
/// Call once per non-null buffer using the plugin that allocated it.
void wf_surface_cuda_free(void* ptr);

/// Surface Nets extraction on a scalar field. Supply at least two samples per axis.
typedef struct {
    uint32_t struct_size;  ///< Set to sizeof this structure in bytes before calling.
    int32_t device;  ///< Visible device ordinal. A negative value keeps the current device.
    uint64_t nz,  ///< Number of field samples along Z.
             ny,  ///< Number of field samples along Y.
             nx;  ///< Number of field samples along X.
    const double* field;  ///< Raw field values, one per field node.
    const double* mask;  ///< One value per node. Positive means observed. NULL selects full support.
    double origin[3];  ///< XYZ coordinates of the first field node in micrometres.
    double spacing[3];  ///< Positive XYZ field spacing in micrometres.
    double level;  ///< Isovalue in raw field units.
    uint32_t newton_steps;  ///< Maximum Newton projection steps per dual vertex.
    uint32_t normal_smooth_passes;  ///< Number of smoothing passes for vertex normals.
    uint32_t require_mask;  ///< If nonzero with a mask, require all eight corners to be observed.
    uint64_t max_vertices;  ///< Limit before vertex compaction. Zero omits this explicit limit.
    uint64_t max_faces;  ///< Maximum triangle count. Zero uses the active-cell allocation bound.
} wf_cuda_surface_nets_in_v1;

/// Compact mesh. On success, release each of the four arrays with wf_surface_cuda_free.
typedef struct {
    uint32_t struct_size;  ///< Set to sizeof this structure in bytes before calling.
    uint64_t num_vertices;  ///< Number of referenced output vertices.
    uint64_t num_faces;  ///< Number of output triangles.
    double* vertices;  ///< Three XYZ coordinates per vertex in micrometres.
    double* normals;  ///< Three XYZ normal components per vertex.
    double* observed_support;  ///< Interpolated binary mask in [0, 1] for each returned vertex.
    int32_t* faces;  ///< Three zero-based vertex indices per triangle.
    double kernel_ms;  ///< Elapsed host time for the operation in milliseconds, including transfers.
} wf_cuda_surface_nets_out_v1;

/// Extract the requested isosurface and smooth its normals.
/// Return zero with four allocated host arrays or one on failure.
/// Release each returned array separately with wf_surface_cuda_free.
int wf_cuda_surface_nets_v1(const wf_cuda_surface_nets_in_v1* in,
                            wf_cuda_surface_nets_out_v1* out,
                            char* error, size_t error_bytes);

/// Normal displacement of a mesh using a field and optional CT or probability evidence.
typedef struct {
    uint32_t struct_size;  ///< Set to sizeof this structure in bytes before calling.
    int32_t device;  ///< Visible device ordinal. A negative value keeps the current device.
    uint64_t nv,  ///< Number of mesh vertices.
             nf;  ///< Number of mesh triangles.
    const double* vertices;  ///< Three XYZ coordinates per vertex in micrometres.
    const double* normals;  ///< Three XYZ normal components per vertex.
    const int32_t* faces;  ///< Three zero-based vertex indices per triangle.
    uint64_t f_nz,  ///< Number of field samples along Z.
             f_ny,  ///< Number of field samples along Y.
             f_nx;  ///< Number of field samples along X.
    const double* field;  ///< Raw field values, one per field node.
    double f_origin[3];  ///< XYZ position of the first field node in micrometres.
    double f_spacing[3];  ///< Positive XYZ field spacing in micrometres.
    double sheet_step;  ///< Positive change in raw field units per sheet.
    uint64_t ct_nz,  ///< Number of CT samples along Z.
             ct_ny,  ///< Number of CT samples along Y.
             ct_nx;  ///< Number of CT samples along X.
    const double* ct;  ///< Optional CT intensity per voxel. NULL omits CT sampling.
    double ct_origin[3];  ///< XYZ position of the first CT voxel centre in micrometres.
    double ct_spacing[3];  ///< Positive XYZ CT spacing in micrometres.
    uint64_t pr_nz,  ///< Number of probability samples along Z.
             pr_ny,  ///< Number of probability samples along Y.
             pr_nx;  ///< Number of probability samples along X.
    const double* prob;  ///< Optional surface probability per sample. NULL omits probability sampling.
    double pr_origin[3];  ///< XYZ position of the first probability sample in micrometres.
    double pr_spacing[3];  ///< Positive XYZ probability grid spacing in micrometres.
    double max_shift_sheets;  ///< Bound on field change along the normal in sheets.
    double max_shift_um;  ///< Maximum displacement along the normal in micrometres.
    double min_pitch_um;  ///< Lower bound on local sheet pitch in micrometres.
    double max_pitch_um;  ///< Upper bound on local sheet pitch in micrometres.
    double ct_sigma_um;  ///< Gaussian profile width in micrometres.
    double sample_step_um;  ///< Profile step in micrometres. Zero selects half the minimum CT or field spacing.
    double ct_weight;  ///< Contribution of the CT profile to the evidence score.
    double prob_weight;  ///< Contribution of the probability profile to the evidence score.
    double smoothness;  ///< Weight for smoothing displacement across mesh edges.
    double huber_um;  ///< Huber scale for differences in displacement in micrometres.
    uint32_t irls_iterations;  ///< Iteratively reweighted least squares passes. The plugin runs at least one.
    double anchor_weight;  ///< Regularization weight for anchoring the displacement.
    double side_offset_um;  ///< Signed offset from the profile peak in micrometres.
    double anti_fold_min_cos;  ///< Face orientation threshold. The device entry point does not enforce it.
    double mesh_max_stretch;  ///< Mesh stretch limit. The device entry point does not enforce it.
    uint32_t has_target_level;  ///< Nonzero enables an additional check against target_level.
    double target_level;  ///< Requested level in raw field units when enabled.
} wf_cuda_sheet_lock_in_v1;

/// Displaced mesh and vertex diagnostics. Supply all six output buffers.
typedef struct {
    uint32_t struct_size;  ///< Set to sizeof this structure in bytes before calling.
    double* out_vertices;  ///< Three displaced XYZ coordinates per vertex in micrometres.
    double* out_normals;  ///< Three recomputed XYZ normal components per vertex.
    double* out_shifts;  ///< Signed displacement per vertex in micrometres.
    double* out_ct_gain;  ///< CT intensity change at the detected peak per vertex, or zero if unavailable.
    uint8_t* out_ct_hit;  ///< One byte per vertex. One indicates a detected profile peak.
    uint8_t* out_clamped;  ///< One byte per vertex. One marks a boundary peak or a limited displacement.
    double max_abs_delta_sheets;  ///< Largest absolute field change or enabled target deviation in sheets.
    uint32_t pcg_converged;  ///< Zero if any PCG solve required the direct fallback. Otherwise one.
    double kernel_ms;  ///< Elapsed host time for the operation in milliseconds, including transfers.
} wf_cuda_sheet_lock_out_v1;

/// Fit bounded normal shifts and recompute normals. Return zero on success or one on failure.
/// Supply all vertex buffers. Inspect pcg_converged for fallback and check mesh quality separately.
int wf_cuda_sheet_lock_v1(const wf_cuda_sheet_lock_in_v1* in,
                          wf_cuda_sheet_lock_out_v1* out,
                          char* error, size_t error_bytes);

/// Mesh and sampling lattice for rasterization. Use positive dimensions and pitch.
typedef struct {
    uint32_t struct_size;  ///< Set to sizeof this structure in bytes before calling.
    int32_t device;  ///< Visible device ordinal. A negative value keeps the current device.
    uint64_t nv,  ///< Number of mesh vertices.
             nf;  ///< Number of mesh triangles.
    const double* vertices;  ///< Three XYZ coordinates per vertex in micrometres.
    const double* normals;  ///< Three XYZ normal components per vertex.
    const double* uv;  ///< Two UV coordinates per vertex.
    const int32_t* faces;  ///< Three zero-based vertex indices per triangle.
    double min_u,  ///< U origin of the raster in micrometres.
           min_v;  ///< V origin of the raster in micrometres.
    double pitch_um;  ///< Physical distance between adjacent pixels in micrometres.
    uint64_t width,  ///< Number of pixel columns.
             height;  ///< Number of pixel rows.
} wf_cuda_rasterize_in_v1;

/// Caller-owned row-major raster buffers. Each plane contains width times height pixels.
typedef struct {
    uint32_t struct_size;  ///< Set to sizeof this structure in bytes before calling.
    double* out_xyz;  ///< Three XYZ position components per pixel in micrometres.
    double* out_normals;  ///< Three interpolated XYZ normal components per pixel.
    double* out_mask;  ///< One double per pixel. One indicates coverage and zero indicates a hole.
    uint64_t covered_pixels;  ///< Number of pixels with a valid surface sample.
    double kernel_ms;  ///< Elapsed host time for the operation in milliseconds, including transfers.
} wf_cuda_rasterize_out_v1;

/// Interpolate the UV mesh onto a regular grid. Return zero on success or one on failure.
/// Check the returned pixel mask before reading a position or normal.
int wf_cuda_rasterize_v1(const wf_cuda_rasterize_in_v1* in,
                         wf_cuda_rasterize_out_v1* out,
                         char* error, size_t error_bytes);

/// UV triangles to check for conflicts using a bounding volume hierarchy.
typedef struct {
    uint32_t struct_size;  ///< Set to sizeof this structure in bytes before calling.
    int32_t device;  ///< Visible device ordinal. A negative value keeps the current device.
    uint64_t nv,  ///< Number of mesh vertices.
             nf;  ///< Number of mesh triangles.
    const int32_t* faces;  ///< Three zero-based vertex indices per triangle.
    const double* uv;  ///< Two UV coordinates per vertex.
    uint64_t pair_budget;  ///< Candidate pair limit. Zero selects the plugin default.
} wf_cuda_overlap_in_v1;

/// Overlap detection and traversal budget diagnostics.
typedef struct {
    uint32_t struct_size;  ///< Set to sizeof this structure in bytes before calling.
    int32_t has_overlap;  ///< One if traversal detected a conflicting pair.
    int32_t budget_exceeded;  ///< One if the pair budget was exceeded. A negative finding is then inconclusive.
    uint64_t total_pairs;  ///< Candidate pairs counted by completed traversals. Early exits can omit pairs.
    double kernel_ms;  ///< Elapsed host time for the operation in milliseconds, including transfers.
} wf_cuda_overlap_out_v1;

/// Check UV triangles for overlap. Return zero on a reported outcome or one on failure.
/// Check both has_overlap and budget_exceeded before accepting the result.
int wf_cuda_overlap_check_v1(const wf_cuda_overlap_in_v1* in,
                             wf_cuda_overlap_out_v1* out,
                             char* error, size_t error_bytes);

/// Least squares conformal map with prescribed UV values at pinned vertices.
typedef struct {
    uint32_t struct_size;  ///< Set to sizeof this structure in bytes before calling.
    int32_t device;  ///< Visible device ordinal. A negative value keeps the current device.
    int32_t precision_mode;  ///< Requested wf_surface_precision_t policy.
    uint64_t nv,  ///< Number of mesh vertices.
             nf;  ///< Number of mesh triangles.
    const double* vertices;  ///< Three XYZ coordinates per vertex in micrometres.
    const int32_t* faces;  ///< Three zero-based vertex indices per triangle.
    uint32_t num_pins;  ///< Number of pinned vertices. Supply two per connected component.
    const int32_t* pin_vertices;  ///< One zero-based vertex index per pin.
    const double* pin_uv;  ///< Two prescribed UV values per pin.
} wf_cuda_lscm_in_v1;

/// Conformal coordinates and linear solver diagnostics.
typedef struct {
    uint32_t struct_size;  ///< Set to sizeof this structure in bytes before calling.
    double* out_uv;  ///< Caller-owned buffer of two UV values per vertex.
    int32_t used_cudss;  ///< One if the solver reports cuDSS use.
    int32_t used_mixed_precision;  ///< One if the solver reports mixed precision use.
    double relative_residual;  ///< Linear solve residual ratio. Zero when every vertex is pinned.
    double kernel_ms;  ///< Elapsed host time for the operation in milliseconds, including transfers.
} wf_cuda_lscm_out_v1;

/// Fit UV coordinates with fixed pins. Return zero on success or one on failure.
/// Supply the pin indices and values along with space for every vertex in out_uv.
int wf_cuda_lscm_v1(const wf_cuda_lscm_in_v1* in,
                    wf_cuda_lscm_out_v1* out,
                    char* error, size_t error_bytes);

/// Fibre-aligned SLIM problem in the local horizontal and vertical fibre frame.
typedef struct {
    uint32_t struct_size;  ///< Set to sizeof this structure in bytes before calling.
    int32_t device;  ///< Visible device ordinal. A negative value keeps the current device.
    int32_t precision_mode;  ///< Requested wf_surface_precision_t policy.
    uint64_t nv,  ///< Number of mesh vertices.
             nf;  ///< Number of mesh triangles.
    const int32_t* faces;  ///< Three zero-based vertex indices per triangle.
    const double* grad;  ///< Six basis gradient components per face, one horizontal and vertical pair per corner.
    const double* area2;  ///< Twice the physical area per face in square micrometres.
    const double* seed_uv;  ///< Two initial UV values per vertex. NULL requests a Poisson seed.
    double align_weight;  ///< Weight of the fibre alignment term.
    uint32_t max_iterations;  ///< Upper bound on refinement iterations.
    double rtol;  ///< Relative energy decrease threshold for fibre refinement.
} wf_cuda_fibre_slim_in_v1;

/// Refined UV coordinates, energy and stopping diagnostics for fibre-aligned SLIM.
typedef struct {
    uint32_t struct_size;  ///< Set to sizeof this structure in bytes before calling.
    double* out_uv;  ///< Caller-owned buffer of two UV values per vertex.
    uint32_t iterations;  ///< Number of completed refinement iterations.
    int32_t converged;  ///< One if the stopping criterion was met. Zero on budget exhaustion.
    int32_t used_poisson_seed;  ///< One if the solver constructed the Poisson seed.
    int32_t used_cudss;  ///< One if the solver reports cuDSS use.
    int32_t used_mixed_precision;  ///< One if the solver reports mixed precision use.
    double initial_energy;  ///< Energy at the input or computed seed.
    double final_energy;  ///< Energy of the returned coordinates.
    double kernel_ms;  ///< Elapsed host time for the operation in milliseconds, including transfers.
} wf_cuda_fibre_slim_out_v1;

/// Refine a fibre-aligned parameterization with the surface or cuDSS plugin.
/// Return zero on a completed call or one on failure. Check converged separately.
/// The surface plugin can stop when its line search finds no improving step.
int wf_cuda_fibre_slim_v1(const wf_cuda_fibre_slim_in_v1* in,
                          wf_cuda_fibre_slim_out_v1* out,
                          char* error, size_t error_bytes);

/// Symmetric Dirichlet SLIM problem. Supply a nondegenerate mesh and a valid seed.
typedef struct {
    uint32_t struct_size;  ///< Set to sizeof this structure in bytes before calling.
    int32_t device;  ///< Visible device ordinal. A negative value keeps the current device.
    int32_t precision_mode;  ///< Requested wf_surface_precision_t policy.
    int32_t max_iterations;  ///< Upper bound on refinement iterations.
    double tolerance;  ///< Relative energy decrease threshold after at least two steps.
    double timeout_s;  ///< Timeout in seconds. The current surface plugin does not enforce it.
    const double* xyz;  ///< Three XYZ coordinates per vertex in micrometres.
    const int32_t* faces;  ///< Three zero-based vertex indices per triangle.
    const double* seed;  ///< Two initial UV values per vertex.
    uint64_t xyz_count,  ///< Number of doubles in xyz, three per vertex.
             face_index_count,  ///< Number of indices in faces, three per triangle.
             seed_count;  ///< Number of doubles in seed, two per vertex.
} wf_cuda_slim_in_v2;

/// Caller-owned coordinate and energy buffers with iteration and backend diagnostics.
typedef struct {
    uint32_t struct_size;  ///< Set to sizeof this structure in bytes before calling.
    int32_t iterations,  ///< Number of completed refinement iterations.
            converged,  ///< One if the stopping criterion was met. Zero on budget exhaustion.
            nnz;  ///< Number of stored entries in the sparse refinement matrix.
    int32_t used_cudss,  ///< One if the solver reports cuDSS use.
            used_mixed_precision;  ///< One if the solver reports mixed precision use.
    double* uv;  ///< Two UV values per vertex with the minimum of each axis translated to zero.
    double* history;  ///< Initial energy and one energy per completed iteration, normalized by area.
    uint64_t uv_capacity,  ///< Available doubles in uv. Allocate at least two per vertex.
             history_capacity;  ///< Available doubles in history. Allocate at least max_iterations plus one.
    uint64_t backtracks,  ///< Number of trial step halvings.
             accepted,  ///< Number of accepted steps that reduced the energy.
             clipped;  ///< Number of initial steps restricted by the flip bound.
    double seconds;  ///< Elapsed host time for the operation in seconds.
} wf_cuda_slim_out_v2;

/// Refine UV coordinates by minimizing symmetric Dirichlet energy. Use a positive iteration limit.
/// Validate input lengths and both output capacities before the call. The plugin assumes sufficient space.
/// Return zero on a completed call or one on failure. Check converged separately.
int wf_cuda_slim_v2(const wf_cuda_slim_in_v2* in,
                    wf_cuda_slim_out_v2* out,
                    char* error, size_t error_bytes);

#ifdef __cplusplus
}
#endif
#endif
