#pragma once

#include "wf/field.h"

#ifdef __cplusplus
extern "C" {
#endif

// Coarse operators live on the host, even for a CUDA local solve. Calls
// with const handles may run in parallel. Serialize assembly, import,
// export and setup. Discard a handle after a failed mutating operation.
// The caller owns all array storage. Error buffers, if supplied, have 256 bytes.
typedef struct wf_coarse_v1 wf_coarse_v1;
typedef struct {
    size_t lo[3], hi[3];  // global half-open ZYX box
} wf_coarse_box_v1;

typedef struct {
    size_t count;
    const size_t *rows, *nodes;  // local constraint row, global flat node
    const uint8_t* free_nodes;
    const double* coefficients;
} wf_coarse_exterior_v1;

typedef struct {
    size_t active, nnz, dropped;
    int iterative;
} wf_coarse_setup_v1;

typedef struct {
    size_t iterations;
    int converged;
    double step;
} wf_coarse_result_v1;

int wf_coarse_create_v1(const size_t shape[3], size_t factor, wf_coarse_v1** out,
                        size_t coarse_shape[3], char error[256]);
void wf_coarse_destroy_v1(wf_coarse_v1* space);

// Either box or an array of count ZYX triples gives the evaluation points.
int wf_coarse_prolong_v1(const wf_coarse_v1* space, const wf_coarse_box_v1* box,
                         const size_t* zyx, const double* correction, size_t size,
                         double* output, size_t count, char error[256]);

// Restrict the owned core to its compact coarse window. A worker needs just
// one window of scratch. Reference may be NULL. Reduce in original block order.
int wf_coarse_window_v1(const wf_coarse_v1* space, const wf_coarse_box_v1* core,
                        size_t* count, char error[256]);
int wf_coarse_restrict_v1(const wf_coarse_v1* space, const wf_coarse_box_v1* core,
                          size_t nodes, const double* residual, const uint8_t* free_nodes,
                          const double* reference, double* part, size_t count,
                          double norms[2], char error[256]);
int wf_coarse_reduce_v1(const wf_coarse_v1* space, const wf_coarse_box_v1* core,
                        const double* part, size_t count, const double norms[2],
                        double* rhs, size_t size, double totals[2], char error[256]);

// Only the shape, node count, weights and constraint CSR/weights/groups of
// field are read. Free flags cover its crop starting at origin. The core owns
// complete operator rows, including their halo and exterior couplings.
int wf_coarse_add_v1(wf_coarse_v1* space, const size_t origin[3], const wf_coarse_box_v1* core,
                     const wf_field_input_v1* field, const uint8_t* free_nodes,
                     const wf_coarse_exterior_v1* exterior, char error[256]);

// Streaming residual pass. The provider is called on the coordinator in
// ascending block order and supplies one crop, including field.fixed and
// optional field.initial. Its buffers remain valid until the next call or
// return. Workers operate on immutable native snapshots. A NULL reference
// skips the zero-free-state norm. Set reference=field to reuse the cold
// residual or supply another descriptor for independently restricted rows.
typedef struct {
    size_t origin[3];
    wf_coarse_box_v1 core;
    const wf_field_input_v1 *field, *reference;
    const wf_coarse_exterior_v1* exterior;
} wf_coarse_job_v1;

// The provider returns 0 when ready, 1 to stop or another value on failure.
// The pass returns 0 on completion, 1 on failure or 2 on a controlled stop.
// On failure or stop discard the partial operator and output. The pass
// joins all workers before returning.
typedef int (*wf_coarse_provider_v1)(void* context, size_t block, wf_coarse_job_v1* out);
int wf_coarse_pass_v1(wf_coarse_v1* space, size_t blocks, size_t workers, int assemble,
                      wf_coarse_provider_v1 provider, void* context, double* rhs,
                      size_t size, double norms[2], char error[256]);

// Reading the assembled CSR seals it. Alternatively load a validated saved
// operator into an empty space. Offsets hold size+1 entries, other buffers nnz.
int wf_coarse_seal_v1(wf_coarse_v1* space, size_t* nnz, char error[256]);
int wf_coarse_export_v1(const wf_coarse_v1* space, size_t size, size_t nnz, size_t* offsets,
                        size_t* columns, double* values, char error[256]);
int wf_coarse_import_v1(wf_coarse_v1* space, size_t size, size_t nnz, const size_t* offsets,
                        const size_t* columns, const double* values, char error[256]);
int wf_coarse_factor_v1(wf_coarse_v1* space, size_t direct_limit, double floor,
                        wf_coarse_setup_v1* report, char error[256]);
int wf_coarse_solve_v1(const wf_coarse_v1* space, const double* rhs, size_t size,
                       int energy_step, double* correction, wf_coarse_result_v1* report,
                       char error[256]);

// History values are relative residuals. NaN denotes an undefined ratio.
// Local mode: 0 off, 1 on, 2 auto. A missing reference gives a NaN ratio.
int wf_coarse_guard_v1(double norm, double reference, const double* history, const uint8_t* active,
                       size_t sweeps, size_t divergence_sweeps, double rtol, int local_mode,
                       size_t halo, double* relative, int* guard, char error[256]);

#ifdef __cplusplus
}
#endif
