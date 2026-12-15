#pragma once
/// @file
/// @brief Single-writer block sweep plan: ordering, hazards and the event-driven runner.
///
/// Part of the versioned C SDK. The comments below state the buffer,
/// ownership and status rules of each call.

#include "wf/attributes.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// One single-writer ZYX traversal. Keys and ordered hold blocks * 3 integers.
/// The visitor table has product(ceil(shape / chunk)) entries. Keep it alive
/// until destroy. Readers may inspect it during a sweep but must not edit it.
/// Outputs do not alias inputs. Error buffers, if provided, hold 256 bytes.
typedef struct wf_plan_v1 wf_plan_v1;
/// Create a plan for blocks of edge chunk with the given halo. keys lists the
/// block keys to visit. partial allows fewer keys than the grid has blocks.
/// colours is 0 for sequential order or 8 for eight-colour batches. ordered
/// receives the visiting order and visit the visitor table of cells entries.
WF_NODISCARD int wf_plan_create_v1(const int64_t shape[3], int64_t chunk, int64_t halo,
                                   const int64_t* keys, int64_t blocks, int partial, int colours,
                                   int64_t* ordered, int64_t* visit, size_t cells,
                                   wf_plan_v1** out, char error[256]);
/// Free a plan. NULL is ignored.
void wf_plan_destroy_v1(wf_plan_v1* plan);

/// Four ZYX triples: low, high (owned), lo, hi (crop). Upper bounds are exclusive.
WF_NODISCARD int wf_plan_bounds_v1(const wf_plan_v1* plan, const int64_t key[3],
                                   int64_t bounds[12], char error[256]);
/// Check that (sweep, block) is a valid cursor under the sweep budget.
WF_NODISCARD int wf_plan_cursor_v1(const wf_plan_v1* plan, int64_t budget, int64_t sweep,
                                   int64_t block, char error[256]);

/// A bit per nonempty colour, in order. Opaque providers couple every batch
/// with more than one block. Otherwise nodes and coefficients have rows * width
/// entries, weights and groups have rows. Group -1 is an independent row.
WF_NODISCARD int wf_plan_coupling_v1(const wf_plan_v1* plan, int opaque, size_t rows, size_t width,
                                     const int64_t* nodes, const double* coefficients,
                                     const double* weights, const int64_t* groups,
                                     unsigned* mask, char error[256]);

/// Detect exterior reads of in-flight cores with timestamps in [first, block).
WF_NODISCARD int wf_plan_hazard_v1(const wf_plan_v1* plan, int64_t first, int64_t block,
                                   const int64_t* nodes, size_t count, int* hazard, char error[256]);

/// Event passed to wf_plan_callback_v1.
enum wf_plan_event_v1 {
    WF_PLAN_STOP,     ///< Ask whether to stop.
    WF_PLAN_POLICY,   ///< Apply the caller's sweep policy.
    WF_PLAN_BEGIN,    ///< Start a sweep and run the coarse phase.
    WF_PLAN_PREPARE,  ///< Load an immutable job.
    WF_PLAN_REFRESH,  ///< Rebuild the job rows after retirement.
    WF_PLAN_SUBMIT,   ///< Start a solve.
    WF_PLAN_COLLECT,  ///< Wait for a solve and release crop buffers.
    WF_PLAN_COMMIT    ///< Publish a solve.
};

/// Events run synchronously on the calling thread. BEGIN runs the coarse phase.
/// PREPARE loads an immutable job with a correction stamp. If first < block,
/// report any exterior read hazard. REFRESH rebuilds its rows after retirement.
/// SUBMIT starts a solve. COLLECT waits for it and releases crop buffers. Only
/// COMMIT may publish it. Callers must join outstanding jobs even on error.
/// Return 0 to proceed, 1 to stop, 2 for an active guard (BEGIN) or hazard
/// (PREPARE), and -1 for failure. A failure or stop terminates all callbacks.
typedef int (*wf_plan_callback_v1)(void* context, int event, int64_t sweep,
                                   int64_t block, int64_t stamp, int64_t first);

/// The plan runner returns 0 for completion, 1 for failure or 2 for a
/// requested stop. These codes differ from the event callback responses.
WF_NODISCARD int wf_plan_run_v1(wf_plan_v1* plan, int64_t budget, int64_t sweep, int64_t block,
                                int64_t workers, unsigned coupled, int has_policy,
                                wf_plan_callback_v1 callback, void* context, char error[256]);

#ifdef __cplusplus
}
#endif
