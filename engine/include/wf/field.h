#pragma once
/// @file
/// @brief One resident field solve on the CPU (libwf_solver) or a CUDA device (libwf_cuda).
///
/// Part of the versioned C SDK. The comments below state the buffer,
/// ownership and status rules of each call.

#include "wf/attributes.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Query the physical device currently bound to a visible CUDA ordinal.
/// Only libwf_cuda exports this function. On failure discard the result.
/// Runtime and driver versions use CUDA's integer encoding. The caller owns
/// the result and an optional 256-byte error buffer.
typedef struct {
    unsigned char uuid[16];  ///< Device UUID.
    int major;               ///< Compute capability major version.
    int minor;               ///< Compute capability minor version.
    int runtime_version;     ///< CUDA runtime version.
    int driver_version;      ///< CUDA driver version.
} wf_cuda_identity_v1;

/// Fill result for the device at a visible CUDA ordinal. See wf_cuda_identity_v1.
WF_NODISCARD int wf_cuda_get_identity_v1(int ordinal, wf_cuda_identity_v1* result, char error[256]);

/// One field solve. Caller owns all contiguous host buffers until
/// return. Flatten ZYX in C order. All node arrays have nodes entries except
/// target_xyz (3 * nodes interleaved triples). fixed uses NaN for free nodes.
/// The caller declares the gauge, including any implicit zero anchor. No
/// backend adds an anchor. Optional initial is zero when NULL. reference and
/// reference_weight are either both NULL or both dense nodal arrays.
typedef struct {
    size_t shape_zyx[3];              ///< Grid shape, ZYX.
    size_t nodes;                     ///< Number of nodes, product of shape_zyx.
    double spacing_xyz[3];            ///< Positive grid spacing, XYZ.
    const double* target_xyz;         ///< Target gradient, three doubles per node.
    const double* weights;            ///< Nodal weights of the gradient term.
    const double* fixed;              ///< Fixed values. NaN marks a free node.
    const double* initial;            ///< Starting field, or NULL for zero.
    const double* reference;          ///< Reference field, or NULL.
    const double* reference_weight;   ///< Weight of the reference term, or NULL.
    size_t pair_count;                ///< Number of node pairs.
    const size_t* pairs;  ///< 2 * pair_count
    double pair_weight;               ///< Weight of every pair term.
    /// CSR with sorted unique columns in each row. For nonzero rows, indptr
    /// has rows+1 entries. indices and data have nnz entries. The remaining
    /// arrays have rows entries. Group -1 denotes an absolute observation.
    size_t rows;
    size_t nnz;                       ///< Nonzeros of the CSR rows.
    const size_t* indptr;             ///< Row offsets, rows + 1 entries.
    const size_t* indices;            ///< Column (node) of each nonzero.
    const double* data;               ///< Coefficient of each nonzero.
    const double* row_weights;        ///< Weight of each row.
    const double* targets;            ///< Target of each row.
    const int64_t* groups;            ///< Consensus group of each row. -1 is absolute.
    double rtol;                      ///< Relative residual tolerance of PCG.
    size_t maxiter;                   ///< PCG iteration budget.
    int device;  ///< -1 for libwf_solver, explicit CUDA ordinal for libwf_cuda
} wf_field_input_v1;

/// The fresh residual and right-hand side norms use free equations only.
/// A zero right-hand side gives residual_scale = 1. A zero iteration budget
/// evaluates the initial field. Check the call status before using this report.
typedef struct {
    size_t iterations;       ///< PCG iterations performed.
    double residual_norm;    ///< Fresh residual norm over free equations.
    double residual_scale;   ///< Right-hand side norm over free equations, or 1 if it is zero.
    int converged;  ///< zero means budget exhausted, one means true residual passed
} wf_field_report_v1;

/// Zero on success, including budget exhaustion. On failure return nonzero
/// and discard outputs. Output buffers must not overlap inputs or each other.
/// capacity is measured in doubles. A non-NULL error buffer holds 256 bytes.
WF_NODISCARD int wf_field_solve_v1(const wf_field_input_v1* input, double* output,
                                   size_t capacity, wf_field_report_v1* report, char error[256]);

/// Same buffer contract. Jacobi-PCG uses binary32 for the reduced iterate,
/// preconditioner, operator application and vector updates. Binary64 setup,
/// reductions and a fresh binary64 residual check bind convergence to the
/// original system. Outputs are doubles to preserve hard anchors exactly.
WF_NODISCARD int wf_field_solve_fp32_v1(const wf_field_input_v1* input, double* output,
                                        size_t capacity, wf_field_report_v1* report,
                                        char error[256]);

/// CUDA accepts Jacobi and FP64 geometric. The Jacobi ABI stays unchanged on both
/// backends. A spectral solve needs one fixed point, all six faces or all
/// nodes fixed. AMG accepts the same fixed masks as Jacobi.
/// Preconditioner policy.
enum {
    WF_FIELD_JACOBI = 0,   ///< Diagonal (Jacobi) preconditioner.
    WF_FIELD_AMG = 1,      ///< Algebraic multigrid.
    WF_FIELD_SPECTRAL = 2, ///< Spectral solve of the constant-weight Laplacian.
    WF_FIELD_GEOMETRIC = 3, ///< Geometric V-cycle on the reduced grid.
    WF_FIELD_AUTO = 4 ///< Spectral for a uniform point-gauged grid, Jacobi otherwise.
};
/// Fixed mask kind of a spectral solve.
enum {
    WF_SPECTRAL_POINT = 1,     ///< One fixed point.
    WF_SPECTRAL_FACES = 2,     ///< All six faces fixed.
    WF_SPECTRAL_ALL_FIXED = 3  ///< All nodes fixed.
};
/// Metadata reported by a preconditioned solve.
typedef struct {
    int spectral_kind;  ///< zero unless spectral
    int projected_groups;  ///< AMG setup included group-mean rank-one terms
    double alpha;  ///< mean nodal weight for spectral
} wf_field_preconditioner_v1;

/// Same buffer and error contract as wf_field_solve_v1. The metadata pointer
/// must be non-NULL. Unknown choices and unsupported masks fail explicitly.
WF_NODISCARD int wf_field_solve_preconditioned_v1(const wf_field_input_v1* input, int policy,
                                                  double* output, size_t capacity,
                                                  wf_field_report_v1* report,
                                                  wf_field_preconditioner_v1* metadata,
                                                  char error[256]);

/// CPU-only absolute field-error gate. Report the ordinary residual test and
/// the extra gate independently. The field passes only if both gates pass.
/// The finite positive field_atol uses field units. The residual threshold
/// can tighten relative to ordinary PCG. Check accuracy.accepted because a
/// passing PCG report alone cannot certify a rounded physical flux residual.
/// Infinity in a bound means there is no finite certificate.
typedef struct {
    double factor;          ///< Factor that turns a residual bound into a field-error bound.
    double residual_upper;  ///< Upper bound of the rounded physical residual.
    double error_upper;     ///< Upper bound of the field error, in field units.
    double threshold;       ///< Residual threshold used by PCG.
    double nominal;         ///< Nominal residual norm.
    int accepted;           ///< Nonzero if PCG converged and error_upper <= field_atol.
} wf_field_accuracy_v1;
/// Preconditioned solve with the absolute field-error gate described above.
WF_NODISCARD int wf_field_solve_certified_v1(const wf_field_input_v1* input, int policy,
                                             double field_atol, double* output, size_t capacity,
                                             wf_field_report_v1* report,
                                             wf_field_preconditioner_v1* metadata,
                                             wf_field_accuracy_v1* accuracy, char error[256]);

#ifdef __cplusplus
}
#endif
