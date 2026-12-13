# Native local solves in Core

Set `kernel="native"` in `block_solver.solve_blocks` to run each local FP64
Jacobi PCG solve in C++. Core continues to read the current halo, restrict the
constraint rows, apply coarse corrections and energy checks, and publish owned
cores in order. Existing eager and fused runs keep their checkpoint formats.
The default kernel remains eager.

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

For real runs, use a persistent directory and bind the observation, calibration,
coordinate and boundary identities in the caller's identity. Native runs reject
FP32, AMG and nonzero `prepared_cache_bytes`. The chunk and observation caches
remain available.

## CUDA workers

Configure a CUDA build with `-DWF_CUDA=ON`, build the `wf_cuda` target and set
`WF_CUDA_LIBRARY` to the resulting shared library. Select `device="cuda:0"`.
Unindexed `"cuda"` selects visible ordinal zero for the local solver. Each
call passes host arrays to the SDK and returns a host FP64 crop. Surrounding
PyTorch operations on CUDA require CUDA-enabled PyTorch.

For two visible GPUs use `colours=8`, `checkpoint="sweep"`, `local_workers=2`
and `local_devices=["cuda:0", "cuda:1"]`. The halo must fit within a chunk.
Budget memory for a full sweep and the open colour batch. Workers use their
assigned devices round robin. All local solves must share one backend and
binary. Native dispatch never retries with PyTorch.

## Identity and recovery

`native_solver_identity(device, local_devices)` probes every distinct worker
device. Use `probe=False` to hash the files without loading the library before
acquiring a device lease. When `solve_blocks` receives an `admit` callback,
the probe waits for the first successful admission and checks the hashes
again before computing a block.

`CHECKPOINT.json` records `identity.kernel="native"` and
`identity.native_solver` with the backend, versioned kernel, library SHA-256
and SDK field adapter SHA-256. `STATUS.json` includes the same `native_solver`
and per-invocation `solver_kernels` counts. Keep the same implementation and
problem when resuming. A different kernel, binary or adapter requires a new
run. The last committed `progress.solver` describes the local solve before
storage encoding. Sweep exhaustion alone establishes neither global numerical
convergence nor physical acceptance.
