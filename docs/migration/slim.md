# Native GPU SLIM for sheet and chart export

**Historical interface.** This guide covers the retired Python CLI and its resident CUDA backend.
For the standalone C++ workflow, see [native SLIM](../guides/surfaces/native-slim-cpu.md).

On Linux x86-64, new native CLI sheet and chart exports default to the project's CUDA symmetric Dirichlet solver.
An explicit solver or backend can override that selection.
On other platforms the integrated CLI defaults to LSCM.
See the [solver selection](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/src/winding_field/flattening/selection.py)
and [backend selection](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/src/winding_field/flattening/flatboi.py).
The CUDA solver keeps FP64 working arrays on the device,
assembles normal equations in CUDA and uses cuDSS for sparse factorization
and solution. The comparison below reads
frozen reference arrays offline. Keep existing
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
failures so a lost device aborts the job. The observations JSON has SHA-256
`0c0373326eae4b34705feda1c935395321ca2ea997619179f491cdcc497cfc99`.

See the [source observations](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/tools/flatboi-recovery/slim-cuda-observations.json)
and [reproduction procedure](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/tools/flatboi-recovery/slim-cuda.md).

## Check the candidate on a GPU

In a Linux x86-64 CUDA environment with the matching CLI wheel and dependencies
installed, remove any explicit backend override and run from the monorepo root.

```sh
env -u WINDING_SLIM_BACKEND bash tools/ci/replay_slim.sh cuda /path/to/cli/bin/python
```

The command checks the installed solver sources against the
[pinned CLI tree](slim-direct.md#pinned-comparisons),
requires the resident FP64 runtime identity, calls `slim_cuda.solve` directly
and checks a decoded triangle against its known
minimum. A rigid planar embedding has energy 8 in the CLI's normalization.
The test uses a stretched seed so returning its input cannot pass.
Check for exit zero and JSON `status` equal to `PASS`.
Retain the solver identity, decoded UV coordinates and `candidate_files_sha256`.
If the installed files differ, rebuild the wheel from the reviewed revision. Full export qualification
also requires the upstream real-mesh comparisons, original inputs and
iteration limits. Use the archived outputs for comparison.
Capture candidate measurements and GPU peak memory before deployment.

## Validation order

The CLI checks the selected recipe before opening a run. It defers the GPU
probe until the native worker needs flattening. This preserves CT input
change detection and the failure record for an empty volume on a CPU host.
The worker verifies or records CUDA-SLIM.json before consuming a new GPU
result. A mesh-only request leaves the runtime unbound. A failed CUDA
probe cannot switch the run to the historical executable.

## Replay frozen scroll crops without the historical executable

Use a clean checkout and the installed scientific interpreter for that revision.
The existing no-argument planar check remains unchanged. For the real crop
comparison, obtain the original `1447`, `0306B`, `1447-native` and
`0306B-native` OBJ seeds and the matching archived FP64
`<case>-historical-<rep>.npy` UV outputs of the original benchmark. Preserve
their trusted SHA-256 values and the approved absolute UV bound in micrometres
before executing the candidate. The tool accepts finite, nonnegative
`ATOL_UM` values. The checked-in observations contain summary metrics only.
**UNRESOLVED** The observations do not specify an approved campaign bound.
Missing raw inputs or a missing approved bound leave this check outstanding.
Do not derive the limit from the observed maximum.

For each case, set `CASE`, `SEED`, `SEED_SHA`, `REFERENCE`, `REFERENCE_SHA`
and `ATOL_UM` from the frozen campaign. Select an isolated GPU in
`CUDA_VISIBLE_DEVICES`. Save stdout separately per case outside the checkout.

```bash
env -u WINDING_SLIM_BACKEND bash tools/ci/replay_slim.sh cuda "$SCIENCE_PYTHON" \
  --case "$CASE" --seed "$SEED" --seed-sha256 "$SEED_SHA" \
  --reference "$REFERENCE" --reference-sha256 "$REFERENCE_SHA" --atol-um "$ATOL_UM"
```

Add `--preflight` to validate the inputs on CPU with NumPy. It reports
`NOT_RUN` even on exit zero. For hardware acceptance, omit `--preflight`.
Check exit zero, `status` equal to `PASS`, the candidate commit and both input hashes.
The hardware path sends two fresh solves through the installed
native CUDA solver with the original 200-step cap and 1e-6 tolerance. The
historical rows supply the expected step count, stop reason and energies.
The check reconstructs symmetric Dirichlet energy from XYZ and UV, rejects
inversions, compares each coordinate to the reference and requires identical
FP64 output bytes between both solves. The recorded energy relative tolerance
is 1e-8, as in the planar check. A matched cap on 0306B-native is still
unconverged. Synchronized timings are diagnostics. CuPy pool reservation
excludes other GPU allocators and does not measure peak VRAM.

## Compare interrupted and uninterrupted sheet exports

Use separate workspaces for the same mesh bundle, scan, runtime and settings.
Some multi-level, rescaled or decimated inputs include the absolute path
of a derived mesh in its identity. Mount each isolated workspace at the
same absolute path for its run. After stopping both writers, expose their
results at distinct paths for read-only comparison. Retain the original
mesh identities. The checker rejects any faces set aside for fallback.
Follow the [SDK handoff](../ref/sdk.md) for native
`export-sheets`. Finish one uninterrupted run, then freeze its product digest.

```bash
make build/compare_sheet_exports
build/compare_sheet_exports --reference "$CONTINUOUS"
```

Record `reference_sha256` as `REFERENCE_SHA` and keep the reference read-only.
This first command reports `NOT_RUN`. Interrupt the other run at a committed
checkpoint and continue with the same arguments plus `--resume`. Keep both
command logs and the checkpoint receipt as evidence of interruption. Once
both writers have exited, compare their products.

```bash
build/compare_sheet_exports --reference "$CONTINUOUS" \
  --reference-sha256 "$REFERENCE_SHA" --candidate "$RESUMED"
```

This strict replay covers completed, fully mapped native sheet bundle exports
with CUDA SLIM, CT texture, no fallback, and TIFXYZ for every component.
It checks nested receipts and hashes all committed files against each
read-only SQLite journal. The comparison includes identities and the exact
chart UV, tile, mask, image and TIFXYZ payload bytes. Elapsed times and
database layout may differ. Keep the effective scan and mesh IDs, installed
build receipt and CT snapshot verification alongside the comparison.
A matching digest alone cannot establish independent source authenticity,
interruption, physical validity or full release qualification. The two
tools produce scoped evidence for review and leave the release matrix intact.
