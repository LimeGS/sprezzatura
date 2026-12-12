# Run page

Open a run from the runs list ([[WF Builder]] or expert **Runs**): `/runs/<run id>`.

## What it shows

- Header: name, state, who started it and when, revision.
- **Activity**: progress per stage (prepare, fibres, field sweeps and residuals, mesh, flatten, render), CPU, RAM,
  GPU and disk while it runs.
- **Attempts**: each try of the run (first run, resume, retry, stage) with exit code and receipt.
- **Event stream** and **Worker output** (searchable logs).
- **Results & validation**: published artifacts and downloads. The badge reports artifact integrity only; it is not
  numerical or scientific validation.

## Actions

Shown only to operators and admins, and only when the run's state allows them:

| Action | When | What it does |
|---|---|---|
| Cancel | Queued | removes it from the queue |
| Stop | Running, if the command supports it | asks the CLI to stop cleanly at a checkpoint |
| Force kill | after Stop was requested | kills the job container |
| Resume | Stopped, Paused, Failed, Blocked (commands that can resume) | continues from the saved state; see below |
| Retry | Stopped, Paused, Failed, Blocked | starts the same command again as a new attempt |
| Clone | stopped, failed, finished or cancelled runs | queues a new run named "… (clone)" with the same inputs and variables, in a new output directory |
| Mark terminated | Reconciliation required | records that the job is gone |
| Run a CLI stage | finished or stopped host runs | runs another CLI command on this run's output ([[Stage actions and resume]]) |

**Resume with changed options**: a resume may change only `device`, `offline`, `extra_surface_seconds` and `set`
(`key=value` settings, one per entry). An `export-sheets` run resumes with `--resume` and accepts only
`extra_surface_seconds`.

**Continue from the saved field checkpoint**: on a run whose field finished without converging, *Additional sweeps*
adds sweeps to the same checkpoint. Inputs, precision and tolerance stay unchanged.

API / MCP: `run_action` (`POST /v1/projects/{project_id}/runs/{run_id}/actions`) with
`{"action": "stop" | "resume" | "retry" | "cancel" | "clone" | "stage" | …, "expected_revision": <revision>,
"payload": {…}}`; `run_monitoring`, `run_events`, `run_logs`, `run_outputs`, `list_artifacts`.
