# Native block sweeps and dispatch

The native workflow schedules [global sweeps](../guides/field/native-sweeps.md)
through the C++20 engine. `solver.chunk` sets the core width. `solver.halo`
is one. `solver.device` selects the backend. `solver.maxiter` sets the
absolute sweep target. Override it with `--sweeps` on `scroll solve`. The
[SDK blocks binding](../../python/sprezzatura/src/sprezzatura/blocks.py)
exposes the same low-level crop geometry to Python callers.

## What runs where

- The [sweep implementation](../../engine/src/workflow/sweeps.cpp) orders
  window solves and commits. See [parallel windows](../guides/field/native-sweeps.md#parallel-windows-and-cuda)
  for the restrictions on coupled rows.
- C++ builds the halo and fixed masks, [restricts stencils](../../engine/include/wf/restrict.h)
  to local CSR and shifts targets using the current exterior field. It keeps
  all members of a touched group, including rows with no local columns.
- Local FP64 PCG accepts `jacobi`, `amg`, `geometric`, `spectral` or `auto`
  on [CPU](../explanation/field-preconditioners.md), subject to window geometry.
  [CUDA](field-cuda.md) accepts `jacobi` and, with resident window rows,
  `geometric`. The disk sweep recipe rejects `coarse_factor` and `sweeps`.
- The host reopens the FP64 field and measures the global residual for
  each committed sweep. It seals the workspace on convergence.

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
