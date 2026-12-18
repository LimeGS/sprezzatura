# Sprezzatura SDK

The private wheel supplies a typed Python interface and the `sprezzatura-sdk`
command. The [SDK contracts](../specs/sdk.md) cover the session, scientific
adapters and prediction inputs. The wheel and the native workflow executable
share the name `sprezzatura`. Check the executable path before running examples.

For the arrays SDK, install NumPy in a Python 3.12 environment. From the
package output directory run:

```sh
python -m pip install --no-index --no-deps --require-hashes -r science.txt
export WF_SOLVER_LIBRARY=/absolute/path/to/libwf_solver.so
```

Use the host library built from the same revision. The comparison install
below adds the historical reference.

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
observations recipe. Use the same handle for `execute("resume", 1000)` and
`execute("verify")`. Configure spill storage and solver controls in the recipe.
For global sweeps use `field = GlobalField(workspace)`, then
`field.solve(recipe, max_sweeps=1)`, `field.resume(max_sweeps=2)` and
`field.verify()`. Keep the original recipe and referenced inputs immutable.
Check the returned status and global convergence before accepting a field.

The `scroll` and `surfaces` modules export typed native commands.
Use `commands.mesh`, `commands.flatten` and `commands.export_sheets` with
native recipes. Earlier `Spiral`, `extract` and `ScrollPlan` adapters are
outside this interface. See the [compatibility review](../migration/native-studio.md).

For `sampling.sample_zarr` use the arrays extra, the workflow library and
the matching CT sampling library. Supply one OME-Zarr v2 image with ZYX
axes in micrometres, a scale and an optional translation. Keep the source
immutable. Use a private cache per dataset version. A changed cache entry
or missing input chunk aborts sampling. The reader pins metadata and
touched chunks and reports the C++ decoder digest. The new C function
`sz_read_crop_f64_v1` takes a local array path, half-open ZYX bounds and a
caller-owned buffer with exactly one double per sample.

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
that need multiple blocks use [Core dispatch](field-dispatch.md) or the
[native sweep workflow](../guides/field/native-sweeps.md) to manage windows and persistent state.

## Install and check the standalone session

Use Python 3.11 or 3.12 on POSIX. From the repository root, build and
install the native pilot as documented. Then install the SDK in a fresh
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
for NumPy buffers, block adapters and checkpoint arrays. Choose
`python -m pip install './python/sprezzatura[sparse]'` for NumPy and SciPy
to exchange SciPy CSR matrices. The paged verifier projects each stencil
page with NumPy in CSR traversal order. The host library folds repeated
stencil nodes, checks the gauge and validates decoded checkpoints. The
arrays SDK runs without the Python Core, SciPy or Torch. Both options
require a matching native library for solver calls. Use the workflow library for
`Reconstruction` and `scroll`.

Use `sprezzatura.coarse.CoarseSpace` to restore and solve a coarse system
with Python's standard library and the native solver. Set `WF_SOLVER_LIBRARY`
to the matching shared library. Supply one-dimensional contiguous buffers
in native byte order. Use unsigned `size_t` indices and binary64 values.
Sort each row by column and omit duplicate indices. The native solver
copies the input. The exported arrays remain valid after the space closes.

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
settings separately. The NumPy block and interpolation adapters still
require the arrays profile.

The native checkpoint identity includes the adapter source. Resume an
existing native run with its original SDK. Use a fresh workspace when
moving to a different binding.

For full-support observations, supply gradients in turns per micrometre,
flattened with X fastest. Use positive weights and positive XYZ spacing in
micrometres. Each edge uses the arithmetic means of endpoint weights and
gradients with physical axis spacing. Supply at least one hard anchor in
turns. Anchor indices must be unique. Each optional pair connects distinct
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
only. After a solve, `session.snapshot()` returns one immutable report with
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
directory alone cannot establish binary continuity. Store the original
binary digest separately. Compare that digest with `session.binary_sha256`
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

Argument parsing can also return exit 2. Check the receipt and `converged`
before using the field. Numerical convergence leaves physical review open.
The engine can publish a checkpoint before the SDK detects a receipt error.
On failure, preserve the directory and inspect a copy before proceeding.

## Selecting the solver

The `solver` extra names the standard-library WFROWS1 capability already
included in the minimal installation. It has no additional Python requirements.
The executable is installed separately. Use `amg=True` on `Session` or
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
| Global sweeps, CPU | FP64 windows with Jacobi, local AMG or supported spectral masks | Row pages bound the stream. The local AMG hierarchy and projections remain resident. |
| Global sweeps, CUDA | Jacobi with the requested CUDA plugin | With row spill, CPU streams sparse rows. GPU handles grid products, PCG updates and reductions. |

See [window storage](../guides/field/native-sweeps.md) for the page index and group costs.
A page limit does not bound memory for the full process.
Use a device run to qualify CUDA. A CPU refusal only verifies admission control.

## Scientific NPY recipes

> Historical interface. The following section documents the old NPY adapter
> and checkpoint importer. For the candidate use the [native handles](#native-scientific-workflows).

For a checkout, first install the CPU executable as in [native.md](native.md).
Use a Python 3.12 comparison environment with the locked external requirements.
Set `BUNDLE` to a new comparison directory. `reference.txt` installs the
SDK and archived Core. Tests that import the former Python CLI also require
its pinned historical checkout.

```sh
make reference-packages OUT="$BUNDLE/packages"
(cd "$BUNDLE/packages" && python -m pip install --no-index --no-deps --require-hashes -r reference.txt)
PYTHON=python bash tools/qualification/installed_identity.sh --root "$PWD"
python -I python/sprezzatura/tests/sdk_rollback.py
```

Run the following example in a new workspace using an original local
[winding-field-run-v1 recipe](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/docs/PREPARED.md). The
adapter accepts eager CPU FP64 data. Use `solver.preconditioner` equal to
`amg` only for the bounded graph case. The default is Jacobi.

Admission counts both grid nodes and forward edges before opening the
observation arrays. The resident limits are 65,536 nodes and 131,072 rows.
With `spill_rows=True` they are 16,777,216 nodes and 67,108,864 rows. A
32 × 32 × 64 grid has 65,536 nodes and 191,488 edges, so it needs spill
even before constraints. AMG is limited to 8,192 resident nodes.
Each positive-weight plain constraint reserves one additional row and each
group of k positive-weight members reserves k(k−1)/2. A group of 11,586
already exceeds the entire spill budget even before charging grid edges.
The adapter checks the NPZ members and normalized array sizes against the
24 MiB or 8,704 MiB limit before loading constraints. The converter refuses the complete
request when limits are exceeded. See [storage limits](../explanation/prepared-spill.md)
for term, byte and temporary space requirements.

```python
from sprezzatura import PreparedRun

run = PreparedRun("field.json", "native-run")
initial = run.execute("build", iterations=1)
if not initial["converged"]:
    run.execute("resume", iterations=128)
receipt = run.execute("verify")
if receipt["converged"]:
    surface_input = {key: receipt[key] for key in ("field", "geometry")}
```

The new iteration limit is absolute, with one unit per PCG iteration or
committed Schwarz sweep. It replaces the reference solver's local sweep and
iteration schedules. The native global objective has no local halo. Supply
the same input, block width and coarse factor on every invocation. Do not
reuse a saved Python request, resource override or supervisor setting.
The adapter preserves positive-weight gradients even where the observation
mask is false. The mask travels separately. Each pair of positive-weight
members in a group contributes one contrast with weight `a * b / W`.
Here `a` and `b` are the member weights and `W` is the group weight sum.
This expansion preserves the weighted objective in exact arithmetic.
Floating-point evaluation order can change low bits. The native solver
checks its own residual. The adapter independently checks the decoded field
against the original constraints and recipe tolerance.
The [adapter decision](../adr/0008-prepared-cpu.md) defines the
integrity and storage guarantees. The SDK command uses exit 2 on incomplete
verification. The scientific CLI's `prepared verify` returns 3 in this case.

### From a verified field to CT and TIFXYZ

The [CPU mesh notebook](../../python/sprezzatura/examples/prepared_mesh.ipynb) builds its own
synthetic observations and checks the reconstructed field against an
analytic ramp. Its demonstration stops at the mesh.

Continue the prepared example with an explicit raw field level. For winding
number `W`, use `W * sheet_step`. The value 1.7 below is from the installed
integration fixture. Choose a level that intersects your supported field.

```python
from sprezzatura.surfaces import extract

surface = extract(run, "mesh-run", levels=[1.7], render=False)
if surface["status"] != "MESH_READY" or not surface["levels"][0]["faces"]:
    raise RuntimeError("No completed mesh at the requested level")
```

Extraction verifies the saved generation read-only and requires native and
global convergence. It uses the published mask and geometry. Keep the
mesh directory separate from the solver workspace. Geometry previews are
optional. CT sampling requires the original scan in the same spatial frame.

For the [native sheet route](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/docs/FLATTENING.md), use
Linux x86-64 with CUDA 12 and the matching CLI's `cuda-slim` dependencies.
This example selects the UUID of GPU 0 and assumes an isotropic level-zero
scan at 8.64 µm per voxel. Set `CT_ZARR` to its path and adjust both scales
for your scan. Pass the entire indexed bundle, including `MESH.json` and
`mesh.sqlite`. The bundle already identifies the mesh levels.

```sh
(
  set -eu
  [ "$(uname -sm)" = "Linux x86_64" ] || exit 1
  gpu=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
  CUDA_VISIBLE_DEVICES="${gpu:?missing GPU UUID}" WINDING_SLIM_BACKEND=cuda \
    winding-field export-sheets --mesh-bundle mesh-run \
      --source "${CT_ZARR:?set the original CT path}" --level 0 \
      --voxel-um 8.64 --pitch-um 17.28 --output sheets-run
)
```

Missing CUDA fails the export. There is no CPU solver fallback in this
example. The sheet quality gate can retry individual pieces as charts.
Check the exit code and `sheets-run/SHEETS.json` together. Exit 4 means
a pause or insufficient coverage. Inspect each `level-*/LEVEL.json` and
the component TIFXYZ files before use. Numerical convergence and a
completed export leave physical acceptance open.

### Prepared storage and concurrent reads

With `spill_rows=True` the converter visits at most 8,192 contiguous core
nodes per batch. It reads a positive halo of one sample to preserve the
three forward edges. The loader validates each source crop, including
unobserved gradients. Fixed values are read in the same order without
a halo. Conversion preserves the exact WFROWS1 bytes across batch sizes.
The observation mask and FP64 field use temporary file mappings. The adapter
reads each native JSON receipt in batches of at most 64 KiB, verifies every
field value against the locked snapshot and publishes standard NPY products.
The public standalone `Session` still returns a tuple. Use `PreparedRun`
with spill enabled for bounded readback. The adapter streams archive
members to temporary file mappings. Validation and projections use bounded
source windows. The verification chunk in the recipe bounds local grid arrays.
See [constraint storage](../explanation/prepared-spill.md) and [native memory budgets](native.md#file-backed-jacobi-pcg-and-schwarz).
Budget temporary disk space for the row file, a native JSON receipt, one byte
per mask entry and eight bytes per field value, plus published products.
Use a disk-backed temporary directory when RAM is limited. Memory mappings
can still contribute to the process working set.

Verification keeps a shared native state lock from the snapshot through
independent residual evaluation and publication. A competing native writer
must wait until the caller releases its lock or retry after a lock error.
Use the original SDK and native binary for older NPY workspaces. Their
implementation hashes change when the adapter changes. A fresh run uses
a separate output directory.

See [managed sweep recovery](../explanation/recovery.md) for a durable policy consumer on
standalone Schwarz sessions.

Prepared builds stage the input identity and [initial native cursor](native.md)
in a private sibling directory. A short parent lock protects a single rename
before any solve steps. Keep the parent private and use a local filesystem
with directory locks, atomic rename and fsync. If interrupted before the
workspace appears, retry the build. A hard stop can leave an orphaned
`.prepared-init-*` staging tree. Inspect it only after all writers stop.
Once the workspace appears, check the source identity and `state/CURRENT`,
then use `run.execute("resume", iterations=N)` with the original absolute
target. A missing or damaged cursor in an existing workspace requires
investigation. Preserve the directory and start a separate run.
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

> Historical interface. The remaining examples describe the retired CLI
> environment. For the candidate use the [native handles](#native-scientific-workflows).

Install Core, CLI and SDK wheels built together as in the
[field build instructions](field-pipeline.md). Point `WF_SOLVER_LIBRARY` to the
matching CPU or host library. For local CUDA solves also set `WF_CUDA_LIBRARY`.
These operations load the scientific stack on demand. Importing the SDK on
the standalone profile still requires only the standard library.

The following notebook cells use one new directory in the current working
directory. The first cell builds a local demonstration volume and reads its
selected CT level. The reader closes on leaving the context. Use an explicit
device and a positive disk reserve for a production request.

```python
from pathlib import Path
from tempfile import mkdtemp

import sprezzatura as sp
from sprezzatura.surfaces import Spiral, export_sheets, extract
from winding_field.demo import synthetic

root = Path(mkdtemp(prefix="science-", dir=".")).resolve()
source = synthetic(root / "ct.zarr")
job = sp.Reconstruction(
    source, root / "observations", cache=root / "cache",
    prediction="classical", offline=True, threads=1,
    seed_stride=4, device="cpu", reserve_gib=0,
    field_kernel="native", prepared_cache_bytes=0,
    surface_output="atlas", sweeps=1,
)
estimate = job.plan()
with job.open_volume() as volume:
    assert volume.identity == estimate["source"]
    assert tuple(volume.shape) == (24, 32, 56)
state = job.prepare()
assert {"prepare", "fibres"} <= set(state["stages"])
```

The preparation stage stops at a checkpoint and can report `PAUSED`. Check
both receipts before starting an independent global solve. The solver reads
a fixed snapshot of the observations and global fibre pairs. It uses the
automatic Jacobi policy with its own sweep limit and global tolerance.
Local arithmetic defaults to FP64 and inherits an explicit `field_dtype`
from the preparation request. The call below exercises an interruption. On a later process, construct
`GlobalField` with the same path and call `resume()` directly.

```python
field = sp.GlobalField(root / "global")
initial = field.solve(
    job, kernel="native", max_sweeps=4, global_rtol=1e-3, stop=lambda: True,
)
assert initial["reason"] == "PAUSED"
finished = field.resume()
assert finished["reason"] == "VERIFIED_CONVERGED"
receipt = field.verify()
print(receipt["verification"]["relative_residual"])
mesh = extract(field, root / "mesh", levels=[3.15])
assert mesh["status"] == "MESH_READY" and mesh["levels"][0]["faces"] > 0
```

`verify()` checks a published generation read-only. It checks the input
inventory, solver identity, verification journal, checkpoint chunks and the
residual measured on the decoded snapshot. It does not rerun PCG or assess
physical correctness. A run that stopped with `SWEEP_LIMIT` can continue
with `field.extend_budget(root / "next", max_sweeps=8)`. The original
generation remains intact. An interrupted mesh can resume with
`extract(field, root / "mesh", levels=[3.15], resume=True)`.

To use the ordinary stage sequence instead, run `job.run()` on a fresh
request, or `sp.Reconstruction.load(job.workspace).run(resume=True)` after
preparation. The latter example finishes a separate CPU atlas. That sequence
uses its own solver controls, including optional AMG, a coarse correction
and local devices. Check the published numerical status separately. A
completed atlas alone gives no global convergence guarantee.

### Import a stopped block checkpoint

**Blocked in the native candidate.** `migration.migrate` refuses historical
`winding-block-solve-v1` input before writing. The manifest alone does not
reconstruct the observation operator for an independent residual check.
Keep the source and its inputs. Use [archive and rollback](../guides/field/checkpoint-migration.md#preserve-a-stopped-generation)
with independent checkpoint and run digests to preserve a committed
generation with the native checkpoint codec. The following conversion procedure is historical.

The [checkpoint migration guide](../guides/field/checkpoint-migration.md) covers the supported
CPU inputs, required receipts, independent residual comparison and rollback.
Use a fresh destination for a warm start. Keep the original generation and
its matching environment for any continuation of the old trajectory.

The [bounded Qual kernels](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/docs/NATIVE_QUAL.md) and
[surface and spiral kernels](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/docs/NATIVE_GEOMETRY.md)
each accept an explicit library path. Keep the same binaries across a
restart. The reference implementations remain available.

### Existing AFV and surface observations

Supply the original CT, an AFV file with its coordinate frame, and a complete
Lasagna v2 manifest. The latter needs scalar grad_mag, nx, ny and cos channels.
Classical demo exports lack cos. The [integration case](../../python/sprezzatura/tests/scientific_sdk.py)
uses a synthetic cosine of known period to exercise the full import.
Replace the two input paths below with compatible products. For external
winding-surface predictions use `winding_tiles` in place of `lasagna_input`.

```python
imported = sp.Reconstruction(
    source, root / "import", cache=root / "cache",
    fibres="observations/curves.afv",
    lasagna_input="observations/surface.lasagna.json",
    device="cpu", offline=True, field_kernel="native", prepared_cache_bytes=0,
)
imported.prepare()
```

`Reconstruction.from_options(values)` resolves the complete set of CLI run
options, including catalog selections, through the same declarations as the
command. Pass sparse JSON values with underscore keys. Use `run(until="mesh")`
for a stage limit. The `config` property returns a detached copy of the
resolved settings. Use `Reconstruction.from_config(config)` for that exact
format, with no new defaults.

### Spiral extraction and sheet export

The synthetic axis below uses XYZ world coordinates. Inspect the turn files
and supported area in `SPIRAL.json`. A cylindrical grid is an intermediate
geometry product. `Spiral.correct` can write a separate correction from
AFV fibres. Supply the resulting directory to `Spiral.extract` with
`correction=...` only after a `GAIN` result for the same field and axis.

```python
spiral = Spiral(umbilicus=((100., 102., 60.), (100., 102., 190.)), h=1)
turns = spiral.extract(
    field, root / "turns", turns=(2, 3), nth=64, min_area_mm2=0, smoothing_um=1,
)
assert turns["status"] == "SPIRAL_READY"
```

Use the indexed mesh bundle from the global solve for CT rendering and
TIFXYZ. On a Linux x86-64 GPU host, set `CUDA_VISIBLE_DEVICES` to the
intended GPU UUID and `WINDING_SLIM_BACKEND=cuda` before starting Python.
The native sheet path uses the existing resident CUDA SLIM dispatcher.
A request for native sheets rejects the historical backend. Inspect the
per-level results and coverage before consuming the export.

```python
sheets = export_sheets(
    root / "mesh", root / "sheets", source=source,
    pitch_um=4.0, cache=root / "cache", solver="native",
)
print(sheets["levels"])
```

For an explicit CPU comparison use `solver="lscm"` and
`scope="patches"` or `scope="sheet"`. Use `stages="uv"` first and
`stages="ct"` later with the same mesh, settings and output directory
to avoid a second UV solve. The CPU export checks the memory limit and disk reserve.
Expose the memory limit to the process. Leave the configured disk reserve
available for each stage. Run `python -I python/sprezzatura/tests/scientific_sdk.py`
for the offline scientific integration check. Add `--sheets` on a suitable
Linux runner to exercise the separate CPU UV and CT stages.

## Whole-scroll reconstruction in Colab or Jupyter

> Historical interface. Use the native scroll commands in the current SDK.

The [scroll notebook](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/notebooks/scroll_winding_surface_to_spiral.ipynb)
uses the installed scientific SDK by default. In a fresh kernel with the matching
Core, CLI and SDK wheels, set `CHECKOUT` to an absolute path to a clean, trusted
monorepo checkout. Alternatively, export `SPREZZATURA_CHECKOUT` before launching
the kernel. Keep `WORK_DIRECTORY` outside the checkout. You can set
`EXPECTED_REVISION` to the reviewed 40-character Git commit. With that pin and
no path, the notebook locates the Git root from the current working directory.

Stage 2 verifies the active kernel and isolated worker against the checkout.
The resolved revision enters the plan identity. Changing the active native field
library creates a different plan. Restart the kernel after changing wheels or
native libraries. A successful merge describes the observed overlaps and still
requires physical review.

For hosted Colab without a private checkout, choose `RUNTIME="published"` before
running the cells. This separate historical route installs the pinned public CLI
and Core v2.1.1. It keeps the public model and AFV digest checks. Use a fresh
runtime to change profiles.

The classes in `sprezzatura.scroll` are the same request classes the CLI executes.
`ScrollPlan`, `ScrollTiles` and `ScrollMerge` each expose `execute()`. A
`SpiralRecipe` loads a field descriptor or the calibrated recipe with relative
paths resolved against the source file. The notebook uses `calibrate()`,
`correct()` and `extract()` on that object, then `sprezzatura.surfaces.export_sheets`
when CUDA export is selected. Tile workers still use separate Python processes.

To exercise all nine cells without downloading CT or model weights, use the
installed CPU science environment and set `WF_SOLVER_LIBRARY` to the matching
C++ library. The test writes a synthetic ring CT, registered AFV and analytical
`winding-tiles-v1` predictions into a temporary directory. It compares turn
coordinates and masks with the installed CLI, checks restart and rejects a
damaged turn. The optional CUDA export remains disabled for this CPU check.

```sh
SPREZZATURA_REFERENCE_CHECKOUT="$CHECKOUT" "$SCIENCE_PYTHON" -I python/sprezzatura/tests/sdk_notebook.py
```
