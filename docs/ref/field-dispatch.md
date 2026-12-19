# Native block sweeps and dispatch

The native workflow schedules [global sweeps](../guides/field/native-sweeps.md)
through the C++20 engine. `solver.chunk`, `solver.halo`, `solver.device` and
`solver.sweeps` select the block partition and update order. The
[SDK blocks binding](../../python/sprezzatura/src/sprezzatura/blocks.py)
exposes the same low-level crop geometry to Python callers.

## What runs where

- The [host scheduler](../../engine/include/wf/plan.h) validates traversal and
  orders preparation, worker submission and commits. It checks whether
  a constraint crosses an active batch and refreshes stale exterior reads.
- C++ builds the halo and fixed masks, [restricts stencils](../../engine/include/wf/restrict.h)
  to local CSR and shifts targets using the current exterior field. It keeps
  all members of a touched group, including rows with no local columns.
- Local PCG uses [CPU Jacobi or AMG](../explanation/field-preconditioners.md) or
  [CUDA Jacobi](field-cuda.md). The optional [coarse correction](../../engine/include/wf/coarse.h)
  runs on the host. C++ assembles the trilinear Galerkin operator, reduces
  residuals in block order, solves by direct factorization or AMG-PCG and
  prolongs the correction. Set `coarse_factor` to an integer of at least
  two on a full domain to enable it.
- The host evaluates energy safeguards and previews the decoded candidate
  before a guarded commit. The [checkpoint writer](../../engine/include/wf/checkpoint.h)
  handles the exclusive lease, chunk encoding, hashes, durable publication
  and recovery of the last committed generation.

## CPU example

Use the [native sweeps guide](../guides/field/native-sweeps.md) with a native
recipe and the `sprezzatura scroll solve` command. The standalone CPU
executable and `libsprezzatura` use the same C++ implementation and receipt.

## CUDA workers

Follow the [CUDA build instructions](field-cuda.md) for both `wf_solver`
and `wf_cuda`. Set `WF_SOLVER_LIBRARY` and `WF_CUDA_LIBRARY` in the
environment inherited by workers. The host engine is required even when
every local solve runs on CUDA. Select `solver.device` as `"cuda:0"` or a
list of two visible devices such as `["cuda:0", "cuda:1"]`. Workers rotate
through the selected devices. All local solves must share one backend and
binary. Native dispatch never retries with another backend.

## Identity and recovery

The native recipe and execution identity bind the binary digest, device
UUIDs, CUDA library digest, configuration and input artifacts. A changed
device assignment requires a new workspace. Checkpoints are committed at
complete sweep boundaries. A resumed workspace continues from the last
committed sweep and discards unpublished work. Keep the recipe, inputs and
binary unchanged across restart.

## Check the saved field

The native verifier reopens the saved field and checks the original free
equations, fixed anchors and complete stencil groups. It compares against a
reference field that keeps prescribed values and sets every free node to zero.
A zero reference requires zero residual. The streamed and exact checks are
also described in [saved-field verification](../guides/field/native-stream-verify.md)
and [field recovery](../guides/field/native-recovery.md).
