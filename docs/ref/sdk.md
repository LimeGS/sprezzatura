# Sprezzatura SDK

[Choose an entry point](#choose-an-entry-point) before installing a profile.

The private wheel supplies a typed Python interface and the `sprezzatura-sdk`
command. The [SDK contracts](../specs/sdk.md) cover the session, scientific
adapters and prediction inputs. The distribution name is `sprezzatura`.
The standalone workflow executable uses that name. The Python console is `sprezzatura-sdk`.

For the arrays SDK, install NumPy in a Python 3.12 environment. From the
package output directory run:

```sh
python -m pip install --no-index --no-deps --require-hashes -r science.txt
export WF_SOLVER_LIBRARY=/absolute/path/to/libwf_solver.so
```

Use the host library built from the same revision. Historical Core
comparison installs are no longer built.

## Native scientific workflows

Set `SPREZZATURA_LIBRARY` to the absolute path of the matching
`libsprezzatura.so` on Linux or `libsprezzatura.dylib` on macOS.
The [workflow SDK](workflow-sdk.md) runs commands in the Python process.
The Python scientific handles use the C++ recipe and receipt formats.
Existing scripts that pass Python CLI flags or use its result schemas
require changes. The source passed to `Reconstruction` is a recipe file.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from sprezzatura import Reconstruction, commands

with TemporaryDirectory() as directory:
    root = Path(directory)
    commands.demo(output=root / "demo")
    job = Reconstruction(root / "demo/recipe.json", root / "run")
    assert job.prepare()["status"] == "PAUSED"
    saved = Reconstruction.load(job.workspace)
    assert saved.run(resume=True)["status"] == "COMPLETE"
    assert saved.verify(chunk=4)["streamed"]["global_converged"]
```

Use `PreparedRun(config, workspace).execute("build", 0)` with a native
observations recipe in CPU session mode. Use the same handle for `execute("resume", 1000)` and
`execute("verify")`. Configure spill storage and solver controls in the recipe.
For global sweeps use `field = GlobalField(workspace)`, then
`field.solve(recipe, max_sweeps=1)`, `field.resume(max_sweeps=2)` and
`field.verify()`. Keep the initial recipe and referenced inputs immutable.
Examine the returned status and global convergence before accepting a field.

The `scroll` and `surfaces` modules export typed native commands.
Use `commands.mesh`, `commands.flatten` and `commands.export_sheets` with
native recipes. Earlier `Spiral`, `extract` and `ScrollPlan` adapters are
outside this interface. See the [compatibility review](../migration/native-studio.md).

For `sampling.sample_zarr` use the arrays extra, the workflow library and
the matching CT sampling library. Supply one OME-Zarr v2 image with ZYX
axes in micrometres, a scale and an optional translation. Keep the source
immutable. Use a private cache per dataset version. A changed cache entry
or missing input chunk aborts sampling. The reader pins metadata and
touched chunks and reports the C++ decoder digest.

The C function `sz_read_crop_f64_v1` takes a local array path, half-open ZYX bounds and a caller-owned buffer.
Supply exactly one double per sample in the buffer.

The C function `sz_abi_version_v1` returns `SZ_ABI_VERSION`.
For persistent local or remote Zarr reads, open an opaque `sz_zarr_session_t` handle with `sz_zarr_open_v1`.
Pass a local directory or an HTTPS Vesuvius S3 or HuggingFace URL with `cache_dir`, `format` (`"auto"`, `"v2"` or `"v3"`), `online` and optional `metadata_sha256`.
When `online` is nonzero without `WF_CURL`, `sz_zarr_open_v1` returns `SZ_UNSUPPORTED` (`-7`).

Use `sz_zarr_info_v1` to read provenance, geometry, cache counts and touched chunk SHA-256 pins as JSON.
Use `sz_zarr_crop_f64_v1` to decode a half-open ZYX crop into a caller-owned C-order `double` buffer.
Remote crops download missing chunks concurrently, pin each chunk once by SHA-256 and decode sparse HTTP 404 chunks as the fill value.
Use `sz_zarr_verify_v1` to check metadata and all touched chunk SHA-256 pins again.
Calls to `sz_zarr_info_v1`, `sz_zarr_crop_f64_v1` and `sz_zarr_verify_v1` are thread-safe on one open session.

Persistent Zarr calls return `SZ_NOT_FOUND` (`-5`) for missing objects or chunks, `SZ_TAMPERED` (`-6`) for SHA-256 mismatches and `SZ_UNSUPPORTED` (`-7`) without `WF_CURL`.
Release `out_json` and `out_error` strings with `sz_free_v1`.
Close the session with `sz_zarr_close_v1`.

## Choose an entry point

| Task | Entry point | State |
| --- | --- | --- |
| Solve prepared WFROWS1 rows | `Session` or SDK command `sprezzatura-sdk` | The separate [native pilot](native.md) manages durable state. |
| Build from scientific NPY arrays | [`PreparedRun`](#native-scientific-workflows) | The adapter binds the scientific inputs to the native state. |
| Solve resident arrays | [`solve_field`](field-sdk.md) | The caller owns the returned array and receipt. |
| Prepare CT with the scientific stack | [`Reconstruction`](#native-scientific-workflows) | The workflow publishes stage receipts. |
| Run native CT workflows | [C++ executable](../tutorials/native-workflow.md) | The executable reads native recipes and writes its own workspace. |

`Session` starts `sprezzatura-native` as a subprocess. The native engine
handles parsing, planning, numerical work and durable state. The default path
uses WFROWS1 and WFPCG1 with CPU Jacobi PCG and FP64. For ordered Schwarz
and WFSCHWARZ1, set `block_size=4` on `Session` or put `--block-size 4`
before the SDK subcommand. Keep the same partition on resume and verification.
The SDK rejects unsupported configurations without switching solvers.

For the separate in-process field solver, use
[`sprezzatura.field.solve_field`](field-sdk.md). It accepts NumPy arrays and
a matching [CPU](field-cpu.md) or [CUDA](field-cuda.md) library. For volumes
that need multiple blocks use [field dispatch](field-dispatch.md) or the
[native sweep workflow](../guides/field/native-sweeps.md) to manage windows and persistent state.

## Install and check the standalone session

Use Python 3.11 or 3.12 on POSIX. From the repository root, build and
install the native pilot as documented. Then install the SDK in a new
environment. The wheel has no mandatory Python runtime dependencies.

The build requires Setuptools 84.2.1. Keep the virtual environment first
on `PATH`. The full CMake install can also put a native `sprezzatura` in
`build/runtime/bin` beside `sprezzatura-native`.

```sh
python -m venv /tmp/sprezzatura-sdk
. /tmp/sprezzatura-sdk/bin/activate
python -m pip install ./python/sprezzatura
export PATH="$VIRTUAL_ENV/bin:$PWD/build/runtime/bin:$PATH"
sprezzatura-sdk --help
sprezzatura-sdk --backend cpu plan tests/fixtures/oracle/coupled.rows
python -I python/sprezzatura/tests/sdk_integration.py tests/fixtures/oracle
```

Install only the adapters you use. The base package and `[solver]` keep
the standard-library path. Use `python -m pip install './python/sprezzatura[arrays]'`
for NumPy buffers, block adapters and checkpoint arrays. Select
`python -m pip install './python/sprezzatura[sparse]'` for NumPy and SciPy
to exchange SciPy CSR matrices.

The paged verifier projects each stencil
page with NumPy in CSR traversal order. The host library folds repeated
stencil nodes, checks the gauge and validates decoded checkpoints. The
arrays SDK runs without the Python Core, SciPy or Torch. The two options
require a matching native library for solver calls. Use the workflow library for
`Reconstruction` and `scroll`.

Use `sprezzatura.coarse.CoarseSpace` to restore and solve a coarse system
with Python's standard library and the native solver. Set `WF_SOLVER_LIBRARY`
to the matching shared library. Supply one-dimensional contiguous buffers
in native byte order. Use unsigned `size_t` indices and binary64 values.
Sort each row by column and omit duplicate indices.

The native solver
copies the input. The exported arrays stay valid after the space closes.

```python
from array import array
from sprezzatura.coarse import INDEX_CODE, CoarseSpace

space = CoarseSpace((1, 1, 3), 2)
space.import_csr(array(INDEX_CODE, [0, 2, 4]),
                 array(INDEX_CODE, [0, 1, 0, 1]),
                 array("d", [4, -1, -1, 3]))
snapshot = space.export_csr()
space.setup(10, 0.0)
correction, step = space.solve_buffer(array("d", [2, 5]), False)
```

Use `new_space.import_csr(*snapshot)` with the same grid and factor.
The snapshot contains the operator. Keep the grid, factor and solver
settings independently. The NumPy block and interpolation adapters still
require the arrays profile.

The native checkpoint identity includes the adapter source. Resume an
existing native run with its initial SDK. If you change the binding, use a new workspace.

For full-support observations, supply gradients in turns per micrometre,
flattened with X fastest. Use positive weights and positive XYZ spacing in
micrometres. Each edge uses the arithmetic means of endpoint weights and
gradients with physical axis spacing. Supply at least one hard anchor in
turns. Anchor indices must be unique.

Each optional pair connects distinct
nodes with a positive equality weight. The bounded converter supports up to
65,536 nodes and 131,072 rows. It rejects subnormal inputs and underflowing
edge targets. It publishes to a new path via a local hard link.

```python
import sprezzatura as sp

problem = sp.FieldProblem.from_observations(
    gradients_xyz=[(0.125, 0, 0)] * 3, weights=[1, 1, 1],
    shape_zyx=(1, 1, 3), spacing_xyz_um=(2, 3, 5), anchors=[(0, 0)],
)
rows = problem.write("ramp.rows")
```

## Solve, resume and verify

The session accepts integer budgets from 0 through 1,000,000.
The cursor counts PCG iterations or committed Schwarz sweeps.
For an ordered parallel run, set `block_size=4, workers=3, spill_rows=True`
on a new CPU session. Worker count and temporary storage affect execution
only.

After a solve, `session.snapshot()` returns one immutable report with
the generation SHA-256. `session.extend_budget(128)` advances to at most
cursor 128 with a single locked request. `session.resume(128)` adds 128
units to the committed cursor. The CLI equivalents are `snapshot`,
`resume-to` for an absolute target and `resume` for an increment.
The native executable exposes event streaming and batch inspection.
See [native recovery](native.md) for interrupted runs.

Use a new session directory under an existing private parent. Keep the
input and executable immutable during a run. Use the same trusted build
across processes. The optional `executable=` argument accepts a specific path.

A new session records SHA-256 identities for that process. Reopening a
directory alone cannot establish binary continuity. Store the initial
binary digest independently. Compare that digest with `session.binary_sha256`
before resuming.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import sprezzatura as sp

with TemporaryDirectory() as parent:
    session = sp.Session(
        "tests/fixtures/oracle/coupled.rows",
        workspace=Path(parent) / "run",
        backend="cpu",
    )
    print(session.plan, session.binary_sha256)
    stopped = session.solve(iterations=1)
    assert not stopped.converged
    assert stopped == session.verify()
    finished = session.resume(additional_iterations=99)
    assert finished.converged and finished == session.verify()
    print(finished.field, finished.relative_residual, finished.physical_review)
```

The SDK session commands follow the native argument order. Both `plan` and
`inspect` request the selected strategy through native inspection.

| Outcome | SDK CLI | Python |
| --- | --- | --- |
| Solve or resume reaches its budget before convergence | Exit 0 with a JSON receipt | Return the checkpoint report with `converged=False`. |
| Verify an incomplete session | Exit 2 with a JSON receipt | Return the incomplete report. |
| Native execution or response validation fails | Exit 1 with an error on stderr | Raise `EngineError`. |

Argument parsing can also return exit 2. Examine the receipt and `converged`
before using the field. Numerical convergence leaves physical review open.
The engine can publish a checkpoint before the SDK detects a receipt error.
On failure, keep the directory and examine a copy before proceeding.

## Selecting the solver

The `solver` extra names the standard-library WFROWS1 capability already
included in the minimal installation. It has no additional Python requirements.
The executable is installed independently. Use `amg=True` on `Session` or
`--amg` before the SDK command to request smoothed-aggregation AMG-PCG.

Only resident anchored graphs within the [native limits](native.md) qualify.
Use the same solver on resume. The AMG receipt includes its hierarchy depth.
An unsupported graph, spill request or partition fails explicitly.
Use `spill_rows=True` and a block width for paged Schwarz.

### Memory and solver profiles

| Entry point | Supported request | Boundary |
| --- | --- | --- |
| Prepared WFROWS1 AMG | Anchored resident graph, at most 8,192 nodes and 32,768 rows | Reject spill, blocks, coarse factor and worker options. See [AMG](native.md) and SDK-006. |
| Prepared Schwarz | Explicit block width, optional row spill | The prepared AMG restriction still applies. |
| Global sweeps, CPU | FP64 windows with Jacobi, AMG, geometric, automatic selection or supported spectral masks | Row pages bound the stream. The local AMG hierarchy and projections stay resident. |
| Global sweeps, CUDA | Jacobi or geometric with the CUDA plugin. Geometric requires resident window rows. | With row spill, CPU streams sparse rows. GPU handles grid products, PCG updates and reductions. |

See [window storage](../guides/field/native-sweeps.md) for the page index and group costs.
A page limit does not bound memory for the full process.
Use a device run to qualify CUDA. A CPU refusal only verifies admission control.

## Scientific NPY recipes

> Historical interface. The following section documents the old NPY adapter
> and checkpoint importer. For the candidate use the [native handles](#native-scientific-workflows).

For a checkout, first install the CPU executable as in [native.md](native.md).
Use a Python 3.12 test environment with NumPy and SciPy.
Set `BUNDLE` to a new build directory. The SDK wheel installs without
a historical Core environment. Use `science.txt` from `make test-packages`.

```sh
make test-packages OUT="$BUNDLE/packages"
(cd "$BUNDLE/packages" && python -m pip install --no-index --no-deps --require-hashes -r science.txt)
PYTHON=python bash tools/qualification/installed_identity.sh --root "$PWD"
python -I python/sprezzatura/tests/sdk_rollback.py
```

Use a new workspace for this example. Supply the original local
[winding-field-run-v1 recipe](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/docs/PREPARED.md). The
adapter accepts eager CPU FP64 data. Use `solver.preconditioner` equal to
`amg` only for the bounded graph case. The default is Jacobi.

Before it opens the observation arrays, the admission check counts grid nodes and forward edges. The resident limits are 65,536 nodes and 131,072 rows.
With `spill_rows=True` they are 16,777,216 nodes and 67,108,864 rows. A
32 × 32 × 64 grid has 65,536 nodes and 191,488 edges, so it needs spill
even before constraints. AMG is limited to 8,192 resident nodes.

Each positive-weight plain constraint reserves one additional row and each
group of k positive-weight members reserves k(k−1)/2. A group of 11,586
already exceeds the full spill budget even before charging grid edges.
The adapter checks the NPZ members and normalized array sizes against the
24 MiB or 8,704 MiB limit before loading constraints. The converter refuses the complete
request when limits are exceeded. See [storage limits](../explanation/prepared-spill.md)
for term, byte and temporary space requirements.

```python
from pathlib import Path
from sprezzatura import PreparedRun

run = PreparedRun("field.json", "native-run")
initial = run.execute("build", iterations=1)
if initial["status"] == "PAUSED":
    run.execute("resume", iterations=128)
receipt = run.execute("verify", chunk=32)
if receipt["status"] == "COMPLETE" and receipt["streamed"]["global_converged"]:
    field_path = Path(run.workspace) / "field/data/field.npy"
```

The new iteration limit is absolute, with one unit per PCG iteration or
committed Schwarz sweep. It replaces the reference solver's local sweep and
iteration schedules. The native global objective has no local halo. Supply
the same input, block width and coarse factor on each invocation. Do not
reuse a saved Python request, resource override or supervisor setting.

The adapter keeps positive-weight gradients even where the observation
mask is false. The mask travels independently. Each pair of positive-weight
members in a group contributes one contrast with weight `a * b / W`.
Here `a` and `b` are the member weights and `W` is the group weight sum.
This expansion keeps the weighted objective in exact arithmetic.
Floating-point evaluation order can change low bits.

The native solver
checks its own residual. The adapter independently checks the decoded field
against the initial constraints and recipe tolerance.
The [adapter decision](../adr/0008-prepared-cpu.md) defines the
integrity and storage guarantees. The SDK command uses exit 2 on incomplete
verification. The scientific CLI's `prepared verify` returns 3 in this case.

### From a verified field to CT and TIFXYZ

The [CPU mesh notebook](../../python/sprezzatura/examples/prepared_mesh.ipynb) builds its own
synthetic observations and checks the reconstructed field against an
analytic ramp. Its demonstration stops at the mesh.

Continue the prepared example with an explicit raw field level.
For a normalized winding number `w` in turns, use `w * sheet_step`.
Select a level that intersects your supported field.
Use the native [mesh command](../guides/surfaces/native-mesh.md) or
`commands.prepared_mesh` with a native surface recipe containing the field
and mask.

`PreparedRun` publishes the field only when the field stage succeeds.
If the build pauses, it reports `status="PAUSED"` on `execute("verify")` and publishes
no field directory. Keep the mesh directory separate from the solver
workspace. Geometry previews are optional. CT sampling requires the initial
scan in the same spatial frame.

For sheet export, use the native recipe and CLI described in the
[native sheets guide](../guides/surfaces/native-sheets.md):

```sh
CUDA_VISIBLE_DEVICES="GPU-..." \
  sprezzatura sheets --config sheets.json --output sheets-run
```

The recipe selects the scan inputs, levels and CUDA SLIM settings. If the recipe specifies CUDA and CUDA is unavailable, the export fails.
The native workflow does not select another solver. Examine the exit code and `sheets-run/SHEETS.json` together.
Exit 4 means a pause or insufficient coverage.

Examine each
`sheet-*/render/receipt.json` and the component TIFXYZ files before use.
Numerical convergence and a completed export leave physical acceptance open.

### Prepared storage and concurrent reads

This section describes the internal Python conversion path.
For `PreparedRun.execute`, set `solver.spill_rows` in the native session recipe.
For the standalone solver, use `--spill-rows`.

With `spill_rows=True` the converter visits at most 8,192 contiguous core
nodes per batch. It reads a positive halo of one sample to keep the
three forward edges. The loader validates each source crop, including
unobserved gradients. Fixed values are read in the same order without
a halo. Conversion keeps the exact WFROWS1 bytes across batch sizes.

The observation mask and FP64 field use temporary file mappings. The adapter reads each native JSON receipt in batches of at most 64 KiB.
It verifies each field value against the locked snapshot and publishes standard NPY products.

The standalone `Session` methods `solve`, `resume` and `verify` return a `VerificationReport` with a field tuple. Examine the native recipe for storage limits. The adapter streams archive
members to temporary file mappings. Validation and projections use bounded
source windows.

The verification chunk in the recipe bounds local grid arrays.
See [constraint storage](../explanation/prepared-spill.md) and [native memory budgets](native.md#file-backed-jacobi-pcg-and-schwarz).
Reserve temporary space for the row file and a native JSON receipt.
Allow one byte per mask entry and eight bytes per field value.
Reserve more space for published products.

If RAM is limited, use a disk-backed temporary directory. Memory mappings
can still contribute to the process working set.

Verification keeps a shared native state lock from the snapshot through
independent residual evaluation and publication. A competing native writer
must wait until the caller releases its lock or retry after a lock error.
Use the initial SDK and native binary for older NPY workspaces. Their
implementation hashes change when the adapter changes. A new run uses
a separate output directory.

See [managed sweep recovery](../explanation/recovery.md) for a durable policy consumer on
standalone Schwarz sessions.

Prepared builds stage the input identity and [initial native cursor](native.md)
in a private sibling directory. A short parent lock protects a single rename
before any solve steps. Keep the parent private and use a local filesystem
with directory locks, atomic rename and fsync. If interrupted before the
workspace appears, retry the build.

A hard stop can leave an orphaned
`.prepared-init-*` staging tree. Examine it only after all writers stop.
Once the workspace appears, examine the source identity and `state/CURRENT`,
then use `run.execute("resume", iterations=N)` with the initial absolute
target. A missing or damaged cursor in an existing workspace requires
investigation. Keep the directory and start a separate run.
The initial checkpoint does not imply numerical convergence.

## In-process CPU solve

Activate the SDK virtual environment. Build from the same checkout as the
installed SDK. Use `libwf_solver.dylib`
on macOS. Select only a trusted local library. The doctor command compares
the executable and the library on a fixed problem.

```sh
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpu --parallel 2
export PATH="$VIRTUAL_ENV/bin:$PWD/build/cpu:$PATH"
export WF_SOLVER_LIBRARY="$PWD/build/cpu/libwf_solver.so"
sprezzatura-sdk doctor --library "$WF_SOLVER_LIBRARY"
python -I python/sprezzatura/tests/solver_binding.py
```

```python
import os
from pathlib import Path
from sprezzatura.solver import solve_rows

rows = Path("tests/fixtures/oracle/coupled.rows").read_bytes()
report = solve_rows(rows, 100, library=os.environ["WF_SOLVER_LIBRARY"])
print(report.converged, report.relative_residual)
```

Pass a `FieldProblem` or prepared bytes. Optional `amg=True` selects AMG.
For ordered Schwarz, use `block_size` with optional `workers` and `coarse_factor`.
Each solve starts over. See the [ABI decision](../adr/0009-solver-binding.md)
and [notebook](../../python/sprezzatura/examples/prepared_cpu.ipynb).

## Optional operators and profiles

The shared library also exposes [physical grids and interpolation](grid.md)
and [sparse consensus](consensus.md). They can be used independently of a
solver session. The [CT API](../guides/surfaces/native-ct.md) uses a separate sampler library
built with `-DWF_CT=ON`. See [storage limits](../explanation/prepared-spill.md) for the
prepared workflow and [profile diagnostics](diagnostics.md) for package
discovery in the current interpreter.

## Scientific workflow from CT

The current scientific handles consume a C++ recipe. Start with the small
native demo recipe and let `Reconstruction` publish the preparation stage:

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from sprezzatura import GlobalField, Reconstruction, commands

with TemporaryDirectory() as directory:
    root = Path(directory)
    commands.demo(output=root / "demo")
    job = Reconstruction(root / "demo/recipe.json", root / "run")
    assert job.plan()["shape_zyx"] == [6, 8, 32]
    assert job.prepare()["status"] == "PAUSED"
    saved = Reconstruction.load(job.workspace)
    assert saved.config == job.config
    assert saved.run(resume=True)["status"] == "COMPLETE"
    assert saved.verify(chunk=4)["streamed"]["global_converged"]

    config = job.config.copy()
    del config["ct"], config["surface"]
    config["observations"] = {
        key: str(job.workspace / "prepare/data" / f"{key}.npy")
        for key in ("target", "observed", "weights")
    }
    config["grid"]["origin_xyz"] = [0, 0, 0]
    config["solver"] = {"method": "schwarz", "maxiter": 1000}
    observations = root / "observations.json"
    observations.write_text(json.dumps(config))
    field = GlobalField(root / "global")
    assert field.solve(observations, max_sweeps=0)["status"] == "PAUSED"
    assert field.resume(max_sweeps=1, keep_sweeps=1)["status"] == "COMPLETE"
    assert field.verify()["global_converged"]
```

`PreparedRun(config, workspace).execute("build", iterations)` accepts a native
observations recipe and returns the native status and generation receipts.
Only a CPU session accepts an absolute iteration budget. Omit the budget for other modes.

Use the same CPU session handle for `execute("resume", iterations)` and
`execute("verify")`. Spill storage and solver controls are recipe fields.
`GlobalField` manages a separate sweep workspace. Keep the initial recipe
and referenced inputs immutable and check global convergence before accepting
a field.

### Import a stopped block checkpoint

**Blocked in the native candidate.** `migration.migrate` refuses historical
`winding-block-solve-v1` input before writing. The manifest alone does not
reconstruct the observation operator for an independent residual check.
Keep the source and its inputs. Use
[archive and rollback](../guides/field/checkpoint-migration.md#preserve-a-stopped-generation)
with independent checkpoint and run digests to keep a committed
generation with the native checkpoint codec.

### Existing AFV and surface observations

Use the native recipe fields for external AFV files and Lasagna v2 surface
manifests. A Lasagna manifest needs scalar `grad_mag`, `nx`, `ny` and `cos`
channels. Supply compatible external products. Classical demo exports lack the `cos` channel. See the [native AFV guide](../guides/field/native-afv.md) and the
[workflow SDK](workflow-sdk.md) for the recipe keys.

### Spiral extraction and sheet export

Use `commands.spiral_quality`, `commands.calibrate_spiral`,
`commands.correct_field`, `commands.export_spiral_crossings` and
`commands.export_sheets` with native recipes. The
[native spiral guide](../guides/surfaces/native-spiral.md) and
[native sheets guide](../guides/surfaces/native-sheets.md) document the
geometry and output contracts. The SDK exports the same Python functions
through `sprezzatura.scroll` and `sprezzatura.surfaces`.

For the offline scientific integration check, run:

```sh
SPREZZATURA_LIBRARY=/path/to/libsprezzatura.so \
  python -I python/sprezzatura/tests/workflow_sdk.py /new/scratch
```

## Whole-scroll reconstruction in Colab or Jupyter

The current SDK exposes the native scroll commands through `sprezzatura.scroll`
and `sprezzatura.surfaces`. See [the workflow SDK](workflow-sdk.md) and the
notebook index in [notebooks/README.md](../notebooks/README.md). The
historical standalone Python notebook comparison was removed with the
historical Core runtime. Use `tests/unit/notebooks_test.sh` for notebook
structure checks and `workflow_sdk.py` for the in-process scientific workflow.
