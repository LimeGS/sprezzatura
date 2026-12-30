# Monitor, pause and reopen a run

Use these instructions for local C++ commands. In the Web UI, use [Attempt history](studio.md) instead.
First identify the command that created the workspace. Recovery differs by command.

## Watch the current attempt

Open a second terminal on the same host. Set `JOB` to the original output path.
For `demo --output scan`, set `JOB=scan`. The log belongs to the demo, outside its nested `scan/run` workspace.
Use the same executable on `PATH`. The default event log is beside that path, with the suffix `.events.jsonl`.

```sh
sprezzatura monitor --output "${JOB:?}" --once
sprezzatura report --output "${JOB:?}"
sprezzatura logs --output "${JOB:?}" --level WARN
```

- `monitor` shows the latest attempt. Omit `--once` to follow it.
- `report` summarizes the attempts and their first errors.
- `logs` filters diagnostic records. Examine the report for watchdog conditions as well.

A heartbeat means that the process is alive. Look for a change in the progress count or stage.
A total of zero means the total is unknown. A missing log can indicate disabled logging.
Examine the writer terminal before you assume that a job stopped.

## Pause a standard workflow

Use this procedure only for `sprezzatura run`. Wait until the workspace exists.
Create a stop marker in that workspace.

```sh
touch "${JOB:?}/STOP"
```

1. Wait for the writer to exit at a supported boundary.
2. Keep the executable, initial inputs and output directory at their existing paths.
3. Examine the saved status.
4. Use `verify` to do the numerical checks on the committed work.

```sh
sprezzatura status --output "${JOB:?}"
sprezzatura verify --output "${JOB:?}"
```

`status` reads the saved state without a numerical recheck. For `verify`, exit 3 with `PAUSED` means the workflow is incomplete.
Exit 0 with `COMPLETE` means the workflow passed verification. On other errors, keep the workspace for diagnosis.

For a valid pause, remove only the `STOP` marker you created. Then continue.

```sh
sprezzatura resume --output "${JOB:?}"
```

If the session reached its iteration limit, supply a larger absolute `--iterations` target.
For example, after 100 committed iterations, a target of 150 allows up to 50 more.
Repeat `verify` after completion.

## Reopen other workflows

| Original command | Continuation or check |
| --- | --- |
| `demo` | Use `verify` on the nested `run` directory. Select another unused path for a new demo. |
| `reconstruct` | Repeat the [same command](../guides/field/native-reconstruct.md). Examine the latest JSON status, stop stage and sweep budget. |
| `scroll run` | Remove your stop marker after the writer exits. Repeat the [volume command](../tutorials/native-volume.md) with the original recipe. |
| `scroll solve` | Use [sweep verification](../guides/field/native-sweeps.md#verify-a-sweep-workspace). Increase the absolute sweep target if necessary. |
| `sheets` | Repeat the [batch command](../guides/surfaces/native-sheets.md) with the same recipe, executable and output path. |

If a solve exhausted its budget in `reconstruct` or `scroll run`, increase the absolute `--sweeps` target.
Repeating an exhausted target cannot add sweeps. Keep the scientific options unchanged.
If `reconstruct` stopped during fibre tracing and left `fibres/` without a completed `fibres.json`,
keep the attempt. Select a new output path for the next attempt.

Do not start another writer while one is active. After an interruption, keep hidden staging directories and receipts.
A missing publication or a broken history needs [recovery checks](../tutorials/native-workflow.md#recover-a-workflow).

For process signals, monitor exit codes and private log handling, see the [event guide](../guides/operations/native-events.md).
