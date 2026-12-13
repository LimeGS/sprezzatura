#ifndef WF_CUDSS_SLIM_H
#define WF_CUDSS_SLIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Private comparison ABI, on the calling thread's current CUDA device.
 * Input and output arrays are disjoint, contiguous, caller-owned host memory.
 * All counts are in elements. Set both struct_size fields to sizeof(struct).
 * xyz, faces and seed are respectively N x 3, F x 3 (zero based) and N x 2.
 * The iteration limit must be positive. Zero tolerance disables early stopping.
 */
typedef struct {
    uint32_t struct_size;
    int32_t max_iterations;
    double tolerance, timeout_s;
    const double* xyz;
    const int32_t* faces;
    const double* seed;
    uint64_t xyz_count, face_index_count, seed_count;
} wf_slim_input_v1;

typedef struct {
    uint32_t struct_size;
    int32_t iterations, converged, nnz;
    double *uv, *history, *trace;
    uint64_t uv_capacity, history_capacity, trace_capacity;
    uint64_t backtracks, accepted, clipped, analyses, factorizations;
    uint64_t array_bytes, upload_bytes, download_bytes, sampled_device_delta_bytes;
    double host_setup_s, compile_s, setup_s, assembly_s, factor_s, search_s, iteration_s, seconds;
} wf_slim_output_v1;

/* uv has room for N x 2 values translated to the nonnegative quadrant.
 * history holds the initial energy and up to max_iterations more entries.
 * trace is optional, only for one-step diagnostics. If supplied it holds
 * [upper CSR values, RHS, solution, last trial UV, last trial face energies].
 * Leave trace NULL and trace_capacity zero for resident operation.
 * Returns zero on success. Discard all outputs on error. If provided, error
 * is a caller-owned buffer of error_bytes bytes, including the terminator.
 */
int wf_slim_solve_v1(const wf_slim_input_v1* input, wf_slim_output_v1* output,
                     char* error, size_t error_bytes);

#ifdef __cplusplus
}
#endif
#endif
