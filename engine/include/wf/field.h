#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Query the physical device currently bound to a visible CUDA ordinal.
// Only libwf_cuda exports this function. On failure discard the result.
// Runtime and driver versions use CUDA's integer encoding. The caller owns
// the result and an optional 256-byte error buffer.
typedef struct {
    unsigned char uuid[16];
    int major, minor, runtime_version, driver_version;
} wf_cuda_identity_v1;

int wf_cuda_get_identity_v1(int ordinal, wf_cuda_identity_v1* result, char error[256]);

// One field solve. Caller owns all contiguous host buffers until
// return. Flatten ZYX in C order. All node arrays have nodes entries except
// target_xyz (3 * nodes interleaved triples). fixed uses NaN for free nodes.
// The caller declares the gauge, including any implicit zero anchor. No
// backend adds an anchor. Optional initial is zero when NULL. reference and
// reference_weight are either both NULL or both dense nodal arrays.
typedef struct {
    size_t shape_zyx[3], nodes;
    double spacing_xyz[3];
    const double *target_xyz, *weights, *fixed, *initial;
    const double *reference, *reference_weight;
    size_t pair_count;
    const size_t* pairs;  // 2 * pair_count
    double pair_weight;
    // CSR with sorted unique columns in each row. For nonzero rows, indptr
    // has rows+1 entries. indices and data have nnz entries. The remaining
    // arrays have rows entries. Group -1 denotes an absolute observation.
    size_t rows, nnz;
    const size_t *indptr, *indices;
    const double *data, *row_weights, *targets;
    const int64_t* groups;
    double rtol;
    size_t maxiter;
    int device;  // -1 for libwf_solver, explicit CUDA ordinal for libwf_cuda
} wf_field_input_v1;

// The fresh residual and right-hand side norms use free equations only.
// A zero right-hand side gives residual_scale = 1. A zero iteration budget
// evaluates the initial field. Check the call status before using this report.
typedef struct {
    size_t iterations;
    double residual_norm, residual_scale;
    int converged;  // zero means budget exhausted, one means true residual passed
} wf_field_report_v1;

// Zero on success, including budget exhaustion. On failure return nonzero
// and discard outputs. Output buffers must not overlap inputs or each other.
// capacity is measured in doubles. A non-NULL error buffer holds 256 bytes.
int wf_field_solve_v1(const wf_field_input_v1* input, double* output,
                      size_t capacity, wf_field_report_v1* report, char error[256]);

// Same buffer contract. Jacobi-PCG uses binary32 for the reduced iterate,
// preconditioner, operator application and vector updates. Binary64 setup,
// reductions and a fresh binary64 residual check bind convergence to the
// original system. Outputs are doubles to preserve hard anchors exactly.
int wf_field_solve_fp32_v1(const wf_field_input_v1* input, double* output,
                           size_t capacity, wf_field_report_v1* report, char error[256]);

// Optional CPU-only choices. The Jacobi ABI above stays unchanged on both
// backends. A spectral solve needs one fixed point, all six faces or all
// nodes fixed. AMG accepts the same fixed masks as Jacobi.
enum { WF_FIELD_JACOBI = 0, WF_FIELD_AMG = 1, WF_FIELD_SPECTRAL = 2 };
enum { WF_SPECTRAL_POINT = 1, WF_SPECTRAL_FACES = 2, WF_SPECTRAL_ALL_FIXED = 3 };
typedef struct {
    int spectral_kind;  // zero unless spectral
    int projected_groups;  // AMG setup included group-mean rank-one terms
    double alpha;  // mean nodal weight for spectral
} wf_field_preconditioner_v1;

// Same buffer and error contract as wf_field_solve_v1. The metadata pointer
// must be non-NULL. Unknown choices and unsupported masks fail explicitly.
int wf_field_solve_preconditioned_v1(const wf_field_input_v1* input, int policy,
                                     double* output, size_t capacity, wf_field_report_v1* report,
                                     wf_field_preconditioner_v1* metadata, char error[256]);

// CPU-only absolute field-error gate. Report the ordinary residual test and
// the extra gate independently. The field passes only if both gates pass.
// The finite positive field_atol uses field units. The residual threshold
// can tighten relative to ordinary PCG. Check accuracy.accepted because a
// passing PCG report alone cannot certify a rounded physical flux residual.
// Infinity in a bound means there is no finite certificate.
typedef struct {
    double factor, residual_upper, error_upper, threshold, nominal;
    int accepted;
} wf_field_accuracy_v1;
int wf_field_solve_certified_v1(const wf_field_input_v1* input, int policy, double field_atol,
                                double* output, size_t capacity, wf_field_report_v1* report,
                                wf_field_preconditioner_v1* metadata, wf_field_accuracy_v1* accuracy,
                                char error[256]);

#ifdef __cplusplus
}
#endif
