#ifndef WF_SURFACE_CUDA_H
#define WF_SURFACE_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Precision selection for GPU direct sparse Cholesky solvers (cuDSS / cuSOLVER):
 * - AUTO: FP64 on datacenter 1/2-FP64 GPUs (A100/H100/B200); diagonal-scaled
 *         FP32-factor + FP64 iterative refinement (with exact FP64 fallback)
 *         on 1/32 and 1/64 FP64 GPUs (RTX 5090 / RTX PRO 6000 / GTX 1660).
 * - FP64: Pure FP64 factorization and solve.
 * - MIXED_FP32_FP64: Force diagonal-scaled FP32 factorization + FP64 iterative
 *                    refinement (with automatic FP64 fallback if ill-conditioned).
 */
typedef enum {
    WF_SURFACE_PREC_AUTO = 0,
    WF_SURFACE_PREC_FP64 = 1,
    WF_SURFACE_PREC_MIXED_FP32_FP64 = 2
} wf_surface_precision_t;

typedef struct {
    uint32_t struct_size;
    int32_t device;
    int32_t cc_major;
    int32_t cc_minor;
    int32_t fp32_to_fp64_ratio;
    int32_t has_cudss;
    int32_t recommended_precision;
    char device_name[128];
} wf_surface_cuda_info_v1;

/* Query active CUDA device capabilities and cuDSS availability. */
int wf_surface_cuda_info(int device, wf_surface_cuda_info_v1* out,
                         char* error, size_t error_bytes);

/* Free buffers returned by wf_cuda_surface_nets_v1. */
void wf_surface_cuda_free(void* ptr);

/* ---------------------------------------------------------------------------
 * 1. GPU Surface Nets Extraction + Smooth Normals
 * ------------------------------------------------------------------------- */
typedef struct {
    uint32_t struct_size;
    int32_t device;
    uint64_t nz, ny, nx;
    const double* field;          /* nz * ny * nx */
    const double* mask;           /* optional nz * ny * nx (NULL = full support) */
    double origin[3];
    double spacing[3];
    double level;
    uint32_t newton_steps;
    uint32_t normal_smooth_passes;
    uint32_t require_mask;
    uint64_t max_vertices;
    uint64_t max_faces;
} wf_cuda_surface_nets_in_v1;

typedef struct {
    uint32_t struct_size;
    uint64_t num_vertices;
    uint64_t num_faces;
    double* vertices;             /* num_vertices * 3 (free with wf_surface_cuda_free) */
    double* normals;              /* num_vertices * 3 (free with wf_surface_cuda_free) */
    double* observed_support;     /* num_vertices     (free with wf_surface_cuda_free) */
    int32_t* faces;               /* num_faces * 3    (free with wf_surface_cuda_free) */
    double kernel_ms;
} wf_cuda_surface_nets_out_v1;

int wf_cuda_surface_nets_v1(const wf_cuda_surface_nets_in_v1* in,
                            wf_cuda_surface_nets_out_v1* out,
                            char* error, size_t error_bytes);

/* ---------------------------------------------------------------------------
 * 2. GPU CT / Surface-Prob Ray-Marching & Screened-Poisson Sheet Locking
 * ------------------------------------------------------------------------- */
typedef struct {
    uint32_t struct_size;
    int32_t device;
    uint64_t nv, nf;
    const double* vertices;       /* nv * 3 */
    const double* normals;        /* nv * 3 */
    const int32_t* faces;         /* nf * 3 */
    uint64_t f_nz, f_ny, f_nx;
    const double* field;          /* f_nz * f_ny * f_nx */
    double f_origin[3];
    double f_spacing[3];
    double sheet_step;
    uint64_t ct_nz, ct_ny, ct_nx;
    const double* ct;             /* optional resident CT (NULL if absent) */
    double ct_origin[3];
    double ct_spacing[3];
    uint64_t pr_nz, pr_ny, pr_nx;
    const double* prob;           /* optional resident surface prob (NULL if absent) */
    double pr_origin[3];
    double pr_spacing[3];
    double max_shift_sheets;
    double max_shift_um;
    double min_pitch_um;
    double max_pitch_um;
    double ct_sigma_um;
    double sample_step_um;
    double ct_weight;
    double prob_weight;
    double smoothness;
    double huber_um;
    uint32_t irls_iterations;
    double anchor_weight;
    double side_offset_um;
    double anti_fold_min_cos;
    double mesh_max_stretch;
    uint32_t has_target_level;
    double target_level;
} wf_cuda_sheet_lock_in_v1;

typedef struct {
    uint32_t struct_size;
    double* out_vertices;         /* caller-owned nv * 3 */
    double* out_normals;          /* caller-owned nv * 3 */
    double* out_shifts;           /* caller-owned nv */
    double* out_ct_gain;          /* caller-owned nv */
    uint8_t* out_ct_hit;          /* caller-owned nv */
    uint8_t* out_clamped;         /* caller-owned nv */
    double max_abs_delta_sheets;
    uint32_t pcg_converged;
    double kernel_ms;
} wf_cuda_sheet_lock_out_v1;

int wf_cuda_sheet_lock_v1(const wf_cuda_sheet_lock_in_v1* in,
                          wf_cuda_sheet_lock_out_v1* out,
                          char* error, size_t error_bytes);

/* ---------------------------------------------------------------------------
 * 3. GPU Smooth UV-to-Grid Rasterization
 * ------------------------------------------------------------------------- */
typedef struct {
    uint32_t struct_size;
    int32_t device;
    uint64_t nv, nf;
    const double* vertices;       /* nv * 3 */
    const double* normals;        /* nv * 3 */
    const double* uv;             /* nv * 2 */
    const int32_t* faces;         /* nf * 3 */
    double min_u, min_v;
    double pitch_um;
    uint64_t width, height;
} wf_cuda_rasterize_in_v1;

typedef struct {
    uint32_t struct_size;
    double* out_xyz;              /* caller-owned height * width * 3 */
    double* out_normals;          /* caller-owned height * width * 3 */
    double* out_mask;             /* caller-owned height * width */
    uint64_t covered_pixels;
    double kernel_ms;
} wf_cuda_rasterize_out_v1;

int wf_cuda_rasterize_v1(const wf_cuda_rasterize_in_v1* in,
                         wf_cuda_rasterize_out_v1* out,
                         char* error, size_t error_bytes);

/* ---------------------------------------------------------------------------
 * 4. GPU LBVH 2D Triangle Overlap Check (Morton + Karras LBVH + Exact SAT)
 * ------------------------------------------------------------------------- */
typedef struct {
    uint32_t struct_size;
    int32_t device;
    uint64_t nv, nf;
    const int32_t* faces;         /* nf * 3 */
    const double* uv;             /* nv * 2 */
    uint64_t pair_budget;
} wf_cuda_overlap_in_v1;

typedef struct {
    uint32_t struct_size;
    int32_t has_overlap;
    int32_t budget_exceeded;
    uint64_t total_pairs;
    double kernel_ms;
} wf_cuda_overlap_out_v1;

int wf_cuda_overlap_check_v1(const wf_cuda_overlap_in_v1* in,
                             wf_cuda_overlap_out_v1* out,
                             char* error, size_t error_bytes);

/* ---------------------------------------------------------------------------
 * 5. GPU Two-Pin LSCM Solver (cuDSS / cuSOLVER + Mixed FP32/FP64 IR)
 * ------------------------------------------------------------------------- */
typedef struct {
    uint32_t struct_size;
    int32_t device;
    int32_t precision_mode;       /* wf_surface_precision_t */
    uint64_t nv, nf;
    const double* vertices;       /* nv * 3 */
    const int32_t* faces;         /* nf * 3 */
    uint32_t num_pins;            /* 2 * num_components */
    const int32_t* pin_vertices;  /* num_pins */
    const double* pin_uv;         /* num_pins * 2 */
} wf_cuda_lscm_in_v1;

typedef struct {
    uint32_t struct_size;
    double* out_uv;               /* caller-owned nv * 2 */
    int32_t used_cudss;
    int32_t used_mixed_precision;
    double relative_residual;
    double kernel_ms;
} wf_cuda_lscm_out_v1;

int wf_cuda_lscm_v1(const wf_cuda_lscm_in_v1* in,
                    wf_cuda_lscm_out_v1* out,
                    char* error, size_t error_bytes);

/* ---------------------------------------------------------------------------
 * 6. GPU Fibre-Aligned SLIM (Real Poisson Seed + Block2x2 Fibre-SLIM)
 *    Exported by BOTH libwf_surface_cuda.so AND libwf_cudss.so!
 * ------------------------------------------------------------------------- */
typedef struct {
    uint32_t struct_size;
    int32_t device;
    int32_t precision_mode;       /* wf_surface_precision_t */
    uint64_t nv, nf;
    const int32_t* faces;         /* nf * 3 */
    const double* grad;           /* nf * 6 (local orthonormal (tH, tV) gradients) */
    const double* area2;          /* nf     (2 * triangle area) */
    const double* seed_uv;        /* optional nv * 2 (NULL => run GPU Real Poisson seed) */
    double align_weight;
    uint32_t max_iterations;
    double rtol;
} wf_cuda_fibre_slim_in_v1;

typedef struct {
    uint32_t struct_size;
    double* out_uv;               /* caller-owned nv * 2 */
    uint32_t iterations;
    int32_t converged;
    int32_t used_poisson_seed;
    int32_t used_cudss;
    int32_t used_mixed_precision;
    double initial_energy;
    double final_energy;
    double kernel_ms;
} wf_cuda_fibre_slim_out_v1;

int wf_cuda_fibre_slim_v1(const wf_cuda_fibre_slim_in_v1* in,
                          wf_cuda_fibre_slim_out_v1* out,
                          char* error, size_t error_bytes);

/* ---------------------------------------------------------------------------
 * 7. GPU Mixed-Precision SLIM (FP32-Factor / FP64-Refined IR or FP64)
 * ------------------------------------------------------------------------- */
typedef struct {
    uint32_t struct_size;
    int32_t device;
    int32_t precision_mode;       /* wf_surface_precision_t */
    int32_t max_iterations;
    double tolerance;
    double timeout_s;
    const double* xyz;
    const int32_t* faces;
    const double* seed;
    uint64_t xyz_count, face_index_count, seed_count;
} wf_cuda_slim_in_v2;

typedef struct {
    uint32_t struct_size;
    int32_t iterations, converged, nnz;
    int32_t used_cudss, used_mixed_precision;
    double* uv;
    double* history;
    uint64_t uv_capacity, history_capacity;
    uint64_t backtracks, accepted, clipped;
    double seconds;
} wf_cuda_slim_out_v2;

int wf_cuda_slim_v2(const wf_cuda_slim_in_v2* in,
                    wf_cuda_slim_out_v2* out,
                    char* error, size_t error_bytes);

#ifdef __cplusplus
}
#endif
#endif
