#pragma once
/// @file
/// @brief Host coarse space of the two-level block solver: assembly, factorization and correction.
///
/// Part of the versioned C SDK. The comments below state the buffer,
/// ownership and status rules of each call.

#include "wf/field.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Coarse operators live on the host, even for a CUDA local solve. Calls
/// with const handles may run in parallel. Serialize assembly, import,
/// export and setup. Discard a handle after a failed mutating operation.
/// The caller owns all array storage. Error buffers, if supplied, have 256 bytes.
typedef struct wf_coarse_v1 wf_coarse_v1;
/// Global half-open ZYX box [lo, hi) in fine nodes.
typedef struct {
    size_t lo[3];  ///< First node of the box, ZYX.
    size_t hi[3];  ///< One past the last node of the box, ZYX.
} wf_coarse_box_v1;

/// Constraint coefficients that couple a crop to nodes outside it.
/// Each array has count entries.
typedef struct {
    size_t count;                ///< Number of exterior terms.
    const size_t* rows;          ///< Local constraint row of each term.
    const size_t* nodes;         ///< Global flat ZYX node of each term.
    const uint8_t* free_nodes;   ///< 1 if the exterior node is free, 0 if fixed.
    const double* coefficients;  ///< Coefficient of each term.
} wf_coarse_exterior_v1;

/// Report of wf_coarse_factor_v1.
typedef struct {
    size_t active;   ///< Coarse unknowns kept after the diagonal floor.
    size_t nnz;      ///< Nonzeros of the reduced symmetric operator.
    size_t dropped;  ///< Unknowns with a positive diagonal removed by the floor.
    int iterative;   ///< 1 if active exceeds direct_limit and a cycle replaces the direct factor.
} wf_coarse_setup_v1;

/// Report of wf_coarse_solve_v1.
typedef struct {
    size_t iterations;  ///< Iterations of the iterative coarse solve. Zero for a direct solve.
    int converged;      ///< Nonzero if the coarse solve met its tolerance.
    double step;        ///< Scale applied to the correction. 1 unless energy_step chose another.
} wf_coarse_result_v1;

/// Create an empty coarse space for a fine grid of the given ZYX shape.
/// factor is the coarsening ratio. coarse_shape receives the coarse ZYX shape.
WF_NODISCARD int wf_coarse_create_v1(const size_t shape[3], size_t factor, wf_coarse_v1** out,
                                     size_t coarse_shape[3], char error[256]);
/// Free a coarse space. NULL is ignored.
void wf_coarse_destroy_v1(wf_coarse_v1* space);

/// Either box or an array of count ZYX triples gives the evaluation points.
WF_NODISCARD int wf_coarse_prolong_v1(const wf_coarse_v1* space, const wf_coarse_box_v1* box,
                                      const size_t* zyx, const double* correction, size_t size,
                                      double* output, size_t count, char error[256]);

/// Restrict the owned core to its compact coarse window. A worker needs just
/// one window of scratch. Reduce in original block order.
WF_NODISCARD int wf_coarse_window_v1(const wf_coarse_v1* space, const wf_coarse_box_v1* core,
                                     size_t* count, char error[256]);
/// Restrict the residual of one owned core into part, which has count
/// entries from wf_coarse_window_v1. norms receives the free-node L2 norms
/// of residual and reference, in that order. A NULL reference gives zero.
WF_NODISCARD int wf_coarse_restrict_v1(const wf_coarse_v1* space, const wf_coarse_box_v1* core,
                                       size_t nodes, const double* residual, const uint8_t* free_nodes,
                                       const double* reference, double* part, size_t count,
                                       double norms[2], char error[256]);
/// Add one restricted part into the global coarse right-hand side rhs of
/// size entries and update each totals[i] with hypot(totals[i], norms[i]).
/// Start both totals at zero.
WF_NODISCARD int wf_coarse_reduce_v1(const wf_coarse_v1* space, const wf_coarse_box_v1* core,
                                     const double* part, size_t count, const double norms[2],
                                     double* rhs, size_t size, double totals[2], char error[256]);

/// Only the shape, node count, weights and constraint CSR/weights/groups of
/// field are read. Free flags cover its crop starting at origin. The core owns
/// complete operator rows, including their halo and exterior couplings.
WF_NODISCARD int wf_coarse_add_v1(wf_coarse_v1* space, const size_t origin[3],
                                  const wf_coarse_box_v1* core, const wf_field_input_v1* field,
                                  const uint8_t* free_nodes, const wf_coarse_exterior_v1* exterior,
                                  char error[256]);

/// Streaming residual pass. The provider is called on the coordinator in
/// ascending block order and supplies one crop, including field.fixed and
/// optional field.initial. Its buffers remain valid until the next call or
/// return. Workers operate on immutable native snapshots. A NULL reference
/// skips the zero-free-state norm. Set reference=field to reuse the cold
/// residual or supply another descriptor for independently restricted rows.
typedef struct {
    size_t origin[3];                        ///< Global ZYX origin of the crop.
    wf_coarse_box_v1 core;                   ///< Owned core of the block.
    const wf_field_input_v1* field;          ///< Crop of the current field and its rows.
    const wf_field_input_v1* reference;      ///< Rows for the zero-free reference, or NULL.
    const wf_coarse_exterior_v1* exterior;   ///< Exterior couplings of the crop.
} wf_coarse_job_v1;

/// The provider returns 0 when ready, 1 to stop or another value on failure.
/// The pass returns 0 on completion, 1 on failure or 2 on a controlled stop.
/// On failure or stop discard the partial operator and output. The pass
/// joins all workers before returning.
/// Supplies the job for one block. See wf_coarse_pass_v1.
typedef int (*wf_coarse_provider_v1)(void* context, size_t block, wf_coarse_job_v1* out);
/// Run the streaming residual pass over blocks with workers threads. When
/// assemble is nonzero, also assemble the coarse operator.
WF_NODISCARD int wf_coarse_pass_v1(wf_coarse_v1* space, size_t blocks, size_t workers, int assemble,
                                   wf_coarse_provider_v1 provider, void* context, double* rhs,
                                   size_t size, double norms[2], char error[256]);

/// Reading the assembled CSR seals it. Alternatively load a validated saved
/// operator into an empty space. Offsets hold size+1 entries, other buffers nnz.
WF_NODISCARD int wf_coarse_seal_v1(wf_coarse_v1* space, size_t* nnz, char error[256]);
/// Copy the sealed CSR operator into caller buffers.
WF_NODISCARD int wf_coarse_export_v1(const wf_coarse_v1* space, size_t size, size_t nnz, size_t* offsets,
                                     size_t* columns, double* values, char error[256]);
/// Load a saved CSR operator into an empty space.
WF_NODISCARD int wf_coarse_import_v1(wf_coarse_v1* space, size_t size, size_t nnz, const size_t* offsets,
                                     const size_t* columns, const double* values, char error[256]);
/// Factor the sealed operator. Unknowns whose diagonal is at most floor times
/// the median positive diagonal are dropped; floor is in [0, 1). Up to
/// direct_limit unknowns use a direct factor, more use an iterative cycle.
WF_NODISCARD int wf_coarse_factor_v1(wf_coarse_v1* space, size_t direct_limit, double floor,
                                       wf_coarse_setup_v1* report, char error[256]);
/// Solve for the coarse correction of rhs (size entries). With energy_step
/// set to 1, scale the correction by the step that minimizes the energy.
WF_NODISCARD int wf_coarse_solve_v1(const wf_coarse_v1* space, const double* rhs, size_t size,
                                      int energy_step, double* correction, wf_coarse_result_v1* report,
                                      char error[256]);

/// Decide whether the next sweep needs the local guard, and stop a diverging
/// run. relative receives norm / reference. guard receives 1 to guard.
/// The call fails when the relative residual exceeds 100 * rtol and rose in
/// each of the last divergence_sweeps sweeps.
/// History values are relative residuals. NaN denotes an undefined ratio.
/// Local mode: 0 off, 1 on, 2 auto. A missing reference gives a NaN ratio.
WF_NODISCARD int wf_coarse_guard_v1(double norm, double reference, const double* history,
                                    const uint8_t* active, size_t sweeps, size_t divergence_sweeps,
                                    double rtol, int local_mode, size_t halo, double* relative,
                                    int* guard, char error[256]);

#ifdef __cplusplus
}
#endif
