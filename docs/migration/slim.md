# Native GPU SLIM for sheet and chart export

New native sheet and chart exports use the project's symmetric Dirichlet solver by default. It keeps
FP64 working arrays on the device, assembles the normal equations in CUDA and
performs sparse factorization and solution with cuDSS. The historical Flatboi
executable supplies a CPU control for equivalence experiments. Keep existing
runs bound to their original backend and create a fresh output directory when
switching. Matrix, patch and constant-sheet checkpoint formats have their own
compatibility requirements.

## Recorded L4 runs

On December 10, 2026 the upstream team measured the following warm medians
from three alternating runs per backend on public 18,432-face crops. Both
backends use the same improved storage implementation. The CPU used one PaStiX
thread. The sheet measurement includes chart preparation, flattening and
durable writes. CT sampling, TIFXYZ and interpreter startup are separate.

| Input | CPU sheet | GPU sheet | Speedup |
|---|---:|---:|---:|
| PHerc 1447 | 12.185 s | 1.124 s | 10.84× |
| PHerc 0306B | 23.389 s | 2.334 s | 10.02× |

The reported maximum corner UV difference was 2.41029084e-5 µm, with matching
face correspondence and zero inverted triangles. Both backends reached the
200-step limit with the native 0306B seed. These results apply to the recorded
L4 system. Candidate timing, peak memory and performance on a complete roll
await a comparable run. The JSON identifies each measured input and numerical
implementation. The candidate preserves the recorded CUDA kernel. Its Python
adapter and cuDSS binding now distinguish device failures from numerical
failures so a lost device aborts the job. Its SHA-256 is
`0c0373326eae4b34705feda1c935395321ca2ea997619179f491cdcc497cfc99`.

See the [source observations](../../components/cli/tools/flatboi-recovery/slim-cuda-observations.json)
and [reproduction procedure](../../components/cli/tools/flatboi-recovery/slim-cuda.md).

## Check the candidate on a GPU

In a Linux x86-64 CUDA environment with the matching CLI wheel and dependencies
installed, remove any explicit backend override and run from the monorepo root.

```sh
env -u WINDING_SLIM_BACKEND make test-slim-cuda PYTHON=/path/to/cli/bin/python
```

The command verifies the installed dispatch and solver files against the checkout, exercises the default selection, performs a fresh solve through
the CLI's chart adapter, and checks a decoded triangle against its known
minimum. A rigid planar embedding has energy 8 in the CLI's normalization.
The test uses a stretched seed so returning its input cannot pass. It prints
the solver identity and decoded UV coordinates. Full export qualification
also requires the upstream real-mesh comparisons, original inputs and
iteration limits. For the legacy CPU comparator, provision the reference
separately. Capture candidate measurements and GPU peak memory before deployment.

## Validation order

The CLI checks the selected recipe before opening a run. It defers the GPU
probe until the native worker needs flattening. This preserves CT input
change detection and the failure record for an empty volume on a CPU host.
The worker verifies or records CUDA-SLIM.json before consuming a new GPU
result. A mesh-only request leaves the runtime unbound. A failed CUDA
probe cannot switch the run to the historical executable.
