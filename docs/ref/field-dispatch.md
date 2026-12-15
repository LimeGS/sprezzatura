# Native block sweeps in Core

For sweeps with the C++20 host library, set `kernel="native"` in
`block_solver.solve_blocks`. Jacobi supports FP64 and FP32 iterations.
Core defaults to `eager`. The Python `eager` and `fused` paths retain
their checkpoint formats. The [SDK contracts](../specs/sdk.md) distinguish
this block interface from the standalone prepared session.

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

Python connects the scheduler to observation and boundary providers, custom
constraint callbacks, device admission, stop requests and sweep policies.
Python also serializes JSON, NPY and NPZ records. Keep provider results
deterministic for a given request. Pin the inputs in the caller's identity.
The observation callback receives lower and exclusive upper ZYX bounds.
Return the XYZ target channels, weights, support mask and metadata for
that crop. A solver visit can request the same crop again.

## CPU example

Use a Python 3.12 scientific environment with the matching Core and Sprezzatura
SDK installed. Build the shared library from the same checkout. On Linux run

```sh
cmake -S . -B build/field -DCMAKE_BUILD_TYPE=Release
cmake --build build/field --target wf_solver
export WF_SOLVER_LIBRARY="$PWD/build/field/libwf_solver.so"
```

This synthetic ramp has a unit gradient along X and a zero gauge at the
first node. The final residual check measures the saved field.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from block_solver import solve_blocks


def observations(lo, hi):
    shape = tuple(hi - lo)
    target = np.zeros((*shape, 3), dtype=np.float32)
    target[..., 0] = 1
    return target, np.ones(shape, np.float32), np.ones(shape, bool), {}


with TemporaryDirectory() as work:
    result = solve_blocks(
        Path(work) / "field", [1, 1, 4], 4, {"example": "unit-ramp-v1"}, observations,
        origin_xyz=[0, 0, 0], spacing_xyz=[1, 1, 1], order=[[0, 0, 0]],
        kernel="native", device="cpu", dtype="float64", preconditioner="jacobi",
        prepared_cache_bytes=0, verify_final_residual=True,
    )
    assert result["solver_kernels"] == {"native-cpu-v1": 1}
    assert result["global_converged"]
```

For real runs, use a persistent directory and include observation, calibration,
coordinate and boundary identities. Choose `dtype="float64"` or `"float32"` for Jacobi. A positive
`prepared_cache_bytes` caps retained native observation buffers, including
an overhead allowance per entry. The default zero disables reuse. A content
digest detects changes even when the caller updates the same storage.
The solver always rebuilds exterior values and row targets for each visit.
This budget is separate from chunk caches, transient buffers and peak RSS.
For CPU AMG, change the example to `preconditioner="amg"`. Block
workflows reject spectral preconditioning because a crop can have a
partially fixed boundary.

## CUDA workers

Follow the [CUDA build instructions](field-cuda.md) for both `wf_solver`
and `wf_cuda`. Set `WF_SOLVER_LIBRARY` and `WF_CUDA_LIBRARY` in the
environment inherited by workers. The host engine is required even when
every local solve runs on CUDA. Select `device="cuda:0"` and
`preconditioner="jacobi"`. Unindexed `"cuda"` selects visible ordinal zero.
The SDK passes host arrays to each device and returns a host FP64 crop.

For two visible GPUs use `colours=8`, `checkpoint="sweep"`, `local_workers=2`
and `local_devices=["cuda:0", "cuda:1"]`. The halo must fit within a chunk.
Budget memory for a full sweep and the open colour batch. Workers use their
assigned devices round robin. All local solves must share one backend and
binary. Native dispatch never retries with PyTorch.

## Identity and recovery

`native_solver_identity(device, local_devices)` probes every distinct worker
device. Use `probe=False` to hash the files without loading either library.
When `solve_blocks` receives an `admit` callback, the local device probe
waits for the first successful admission and checks the hashes again before
computing a block. The host library is needed earlier for planning.

`CHECKPOINT.json` records `identity.kernel="native"` and
`identity.native_solver`. The latter identifies the host engine and local
kernel, with SHA-256 digests for the host library (`engine_sha256`), local
solver (`library_sha256`), field adapter (`adapter_sha256`), host bindings
(`bindings_sha256`) and Core integration (`core_sha256`). `STATUS.json`
includes the same `native_solver` and per-invocation `solver_kernels` counts.

Keep the same implementation, preconditioner and problem when resuming.
Start a new workspace for a changed binary, adapter or kernel. A block
checkpoint resumes with the next unfinished block. A sweep checkpoint
resumes from the last complete sweep, discarding unpublished work.

## Check the saved field

`progress.solver` describes the last local solve before storage encoding.
Use `verify_final_residual=True` to check the decoded field after the sweep
budget. The verifier reads each saved core, compares the decoded anchors to
their declarations, and evaluates the free equations with the original grid
observations and complete stencil groups. The reference field keeps prescribed
values and sets every free node to zero. A zero reference requires zero residual.

With `partial_order=True`, inspect `final_residual.converged` for the
`saved_owned_free_node_equations` scope. Only a full-domain check can set
`global_converged`. A proper subdomain needs a positive halo. The fixed provider
must supply consistent finite values on unowned halos and the unowned endpoints
of active rows or groups that reach an owned node. The verifier uses these
boundary values in both fields, even when the endpoint is outside all crops.
Missing exterior data produce `missing_exterior_values`. A missing halo or an
opaque partial provider leaves the check unavailable with `partial_domain`.
Treat either result as unavailable evidence of convergence.

A custom provider can expose the entire objective as a `verification_stencil`
attribute of type `StencilConstraints`. The bound `stencil.restrict` method
also qualifies. The solver snapshots those rows, binds their digest to the
checkpoint and checks the provider's matrix, weights, groups and conditional
targets against the snapshot on each call. A mismatch fails the run.
Verifying a resumed checkpoint repeats these comparisons for the physical
and reference exterior values. The convergence test uses the original rows
before exterior subtraction. Other callbacks can still solve, with verification
unavailable. This opt-in declaration costs memory proportional to the complete
stencil inventory.

With at most 4,096 nodes and 8,192 stencil slots, C++ compares the residual
using exact arithmetic on the binary inputs. Larger problems use outward
rounding bounds. A `precision_limited` result leaves global convergence
unconfirmed. Inspect `global_converged` separately from local convergence
and from physical acceptance of a reconstruction.
