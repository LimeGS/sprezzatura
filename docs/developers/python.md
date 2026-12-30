# Python SDK

Use Python 3.12 on POSIX for this guide. Select the adapter by its input and the state you need to keep.

## Install a matching package

Start at the repository root. Use the [four-client build](first-workflow.md) for the workflow library.
For a package installation, open a new shell and replace `/absolute/path/to/sdk` with that installation prefix.
Use Linux for these commands. Use `.dylib` for the workflow library on macOS.

```sh
envdir=$(mktemp -d)
python3.12 -m venv "$envdir"
. "$envdir/bin/activate"
python -m pip install ./python/sprezzatura
export SPREZZATURA_LIBRARY=/absolute/path/to/sdk/lib/libsprezzatura.so
python -c 'from sprezzatura import workflow as w; print(w.identity(), len(w.catalogue()["commands"]))'
```

Compare the printed SHA-256 digest with the digest of the expected library. The catalogue count comes from the loaded library.
For a private wheel, use the [isolated installation procedure](../migration/isolated-products.md).
The package installs `sprezzatura-sdk`. The workflow command `sprezzatura` comes from the native build.

## Choose a Python interface

| Input or task | Interface | Important state |
| --- | --- | --- |
| Command arguments | `commands` or `workflow.run` | Keep `Result.code`, `Result.output` and `Result.error`. |
| Native recipe file | `Reconstruction` | The workspace records the effective recipe and producer. |
| Native observations recipe | `PreparedRun` | The recipe selects resident or session execution. |
| Prepared global grid | `GlobalField` | The initial recipe and sweep workspace govern recovery. |
| WFROWS1 problem | `Session` | The external CPU solver manages a generation and cursor. |
| Dense numerical arrays | `field.solve_field` | The caller owns the field and receipt. |
| Staged project inputs | [`WorkerQueue`](services.md#use-a-private-queue) | The queue records an attempt for each accepted submission. |

## Call typed commands

Use keyword arguments. A Python underscore in `keep_sweeps` maps to the hyphen in `--keep-sweeps`.
Pass a boolean for a flag. Pass a path or a mapping for a recipe where the wrapper supports it.

A mapping makes a content-addressed JSON file in `config_dir`. Relative paths resolve from that directory.
For sweep verification, keep the initial file, mapping and directory.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from sprezzatura import commands

with TemporaryDirectory() as folder:
    scan = Path(folder) / "scan"
    result = commands.demo(output=scan)
    if result.code or result.data["status"] != "COMPLETE":
        raise RuntimeError(result.output)
    plan = commands.plan(config=scan / "recipe.json")
    if plan.code:
        raise RuntimeError(plan.output)
    print(plan.data["stages"])
```

The example removes its temporary products on exit. Use a persistent private directory for a real run.

- Code 1 raises `workflow.WorkflowError` by default. Read `exc.result` for the diagnostic and raw output.
- With `check=False`, examine the code yourself. A busy library can still raise `EngineError`.
- A paused workflow can return code 3. Before you continue, examine the state for the command.
- `Result.data` can be `None` for empty or multi-record output. Keep `Result.output` for inspection.
- Ctrl-C requests cancellation during an active command. Python waits for the native call to finish. Another thread can call `workflow.cancel()`.

See [workflow commands](../ref/workflow-sdk.md) for positional WFROWS1 actions and command-specific results.

## Resume a reconstruction

The synthetic recipe permits a stop after preparation. Use this example to test a process boundary in your own integration.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from sprezzatura import Reconstruction, commands

with TemporaryDirectory() as folder:
    root = Path(folder)
    commands.demo(output=root / "scan")
    job = Reconstruction(root / "scan/recipe.json", root / "second")
    if job.prepare()["status"] != "PAUSED":
        raise RuntimeError("Expected a pause after preparation")
    saved = Reconstruction.load(job.workspace)
    if saved.run(resume=True)["status"] != "COMPLETE":
        raise RuntimeError("Incomplete workflow")
    check = saved.verify(chunk=4)
    if not check["streamed"]["global_converged"]:
        raise RuntimeError("Global convergence check failed")
```

`load` reopens and verifies a committed workspace. To plan again, construct a handle with the initial recipe.
For an unfinished CPU session, supply an absolute iteration target at least as large as the committed cursor.
If inputs or producer identity change, use a new workspace.

## Run a prepared recipe

1. Make `job = PreparedRun(config, workspace)` with the initial observations file and an unused path.
2. Call `job.execute("build")`. Supply an iteration budget only for a CPU session.
3. For an incomplete session, call `job.execute("resume", target)` with the absolute target.
4. Call `job.execute("verify", chunk=4)` for a streamed check on a suitable grid.
5. Before you use the product, read the status and convergence fields.

For disk-backed global sweeps, make `field = GlobalField(workspace)`.
Keep the handle separate from the returned receipt.
Call `receipt = field.solve(observations, max_sweeps=1)`.

If necessary, use `field.resume(max_sweeps=2)` to increase the total to two sweeps.
Call `field.verify()` to examine the retained sweep state. Require global convergence before extraction.
Before you set `keep_sweeps`, read the [retention policy](../guides/field/native-sweeps.md).
An increase in this value cannot recover pruned fields.

## Manage a prepared row session

Install the matching `sprezzatura-native` binary on `PATH`. For this example, run Python at the repository root.
The fixture contains assembled equations. It needs no model or CT reader.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from sprezzatura import Session

with TemporaryDirectory() as folder:
    job = Session("tests/fixtures/oracle/coupled.rows",
                  Path(folder) / "session", backend="cpu")
    print(job.binary_sha256)
    first = job.solve(iterations=1)
    if first.converged or first != job.verify():
        raise RuntimeError("Unexpected fixture checkpoint")
    final = job.extend_budget(100)
    if not final.converged or final != job.verify():
        raise RuntimeError("Check the session receipt")
    print(final.relative_residual)
```

`extend_budget(100)` sets an absolute target. `resume(100)` adds up to 100 units.
With ordered Schwarz, each unit is a complete sweep. Keep the same partition and trusted executable on resume.

If a receipt fails validation, keep the workspace. Look for a generation that the engine already published.
See [session recovery](../ref/sdk.md#solve-resume-and-verify).

## Solve arrays in memory

Install the [arrays extra](../../python/sprezzatura/pyproject.toml) for NumPy or the sparse extra for SciPy exchange.
Use a matching `WF_SOLVER_LIBRARY` for CPU field calls. Use the [CUDA field guide](../ref/field-cuda.md) for the optional device path.

Run the [four-node ramp example](../ref/field-sdk.md#cpu-example) first.
Its fixed first value is 7. The X gradient of 2 and spacing of 0.5 produce a unit step.
Examine the expected values 7, 8, 9 and 10 within the example tolerance.
Even if the function returns a field, examine `converged` and `reason`.
For durable progress on large volumes, return to [global sweeps](../guides/field/native-sweeps.md).
