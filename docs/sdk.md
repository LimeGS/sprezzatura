# Prepared CPU SDK pilot

The private wheel supplies the typed Python facade and the `sprezzatura` command. It calls the separately installed [native pilot](native.md) as a subprocess. The executable owns parsing, planning, all numerical work and durable state. The SDK uses WFROWS1 and WFPCG1 with CPU Jacobi PCG and FP64. Use `block_size=4` on `Session` or `--block-size 4` before the CLI command to select ordered Schwarz and WFSCHWARZ1. Keep the same partition on resume and verification. There is no fallback. This pilot does not implement CT preparation, the legacy CLI, Studio, GPU, tensor bindings or production checkpoints.

Use Python 3.11 or 3.12 on POSIX. From the repository root, build and install the native pilot as documented, then install the SDK in a fresh environment. The wheel has no Python runtime dependencies. Setuptools 84.2.1 is a build dependency.

```sh
python -m venv /tmp/sprezzatura-sdk
. /tmp/sprezzatura-sdk/bin/activate
python -m pip install ./python/sprezzatura
export PATH="$PWD/build/runtime/bin:$PATH"
sprezzatura --help
sprezzatura --backend cpu plan fixtures/oracle/coupled.rows
python -I tests/sdk_integration.py fixtures/oracle
```

For full-support observations, supply gradients in turns per micrometre, flattened
with X fastest. Each edge uses the arithmetic mean of endpoint weights and
gradients with physical axis spacing. Hard anchors use turns. Optional pairs
carry a positive equality weight. The bounded converter supports up to 65,536
nodes and 131,072 rows. It rejects subnormal inputs and underflowing edge targets. It publishes to a new path via a local hard link.

```python
import sprezzatura as sp

problem = sp.FieldProblem.from_observations(
    gradients_xyz=[(0.125, 0, 0)] * 3, weights=[1, 1, 1],
    shape_zyx=(1, 1, 3), spacing_xyz_um=(2, 3, 5), anchors=[(0, 0)],
)
rows = problem.write("ramp.rows")
```

For an ordered parallel run, set `block_size=4, workers=3, spill_rows=True`
on a new CPU session. Worker count and temporary storage affect execution
only. After a solve, `session.snapshot()` returns one immutable report with
the generation SHA-256. `session.extend_budget(128)` advances to at most
iteration 128 with a single locked request. `session.resume(128)` adds 128
iterations to the committed cursor. On CLI use `snapshot` or `resume-to`.
The native executable exposes event streaming and batch inspection.
See [native recovery](native.md) for interrupted runs.

Use a new session directory under an existing private parent. Keep the input and executable immutable during a run. Use the same trusted build across processes. The optional `executable=` argument accepts a specific path. A new session records SHA-256 identities for that process. Opening an existing directory with a different build does not independently prove binary continuity. Preserve the original binary digest externally and check it before resuming.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import sprezzatura as sp

with TemporaryDirectory() as parent:
    session = sp.Session(
        "fixtures/oracle/coupled.rows",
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

The CLI has the same argument order as the native commands. The `plan` and `inspect` commands both request the selected native strategy via inspection. A budget stop is a successful checkpoint. Before consuming any output, inspect `converged`. CLI verification of an incomplete session returns 2 and emits its JSON receipt. The Python method returns the incomplete report. The scientific result remains physically unassessed. A failed or incompatible native response raises `EngineError`. An engine may already have published before a receipt check fails. Preserve the directory and inspect a copy before proceeding.
