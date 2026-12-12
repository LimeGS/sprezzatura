# Run options

## Reuse completed preparation and fibres

For a field retry using imported AFV and Lasagna, supply
`"reuse_run_id": "<previous-run-id>"` in `parameters` to MCP `create_plan`, then
send the same parameters and returned `plan_id` to `create_run`. Keep the input
revisions, ROI, geometry and preparation settings identical; use `"until": "field"`
to stop after the field. For example:

```json
{"reuse_run_id": "<previous-run-id>", "until": "field", "device": "cuda:0"}
```

Add those keys to the original request parameters, rather than replacing them.
Studio pins a terminal same-project attempt and assigns a fresh output. A compatible
CLI copies and verifies its complete preparation/fibre stages, preserves their
producer provenance, and calculates a new field. Monitoring labels inherited stages
**Reused**. Incomplete, changed or incompatible products fail admission; they do not
silently trigger another import. Initially this supports unbounded external-AFV and
external-Lasagna runs only, and requires the CLI's `--reuse-from` interface.
Select the original producer run, not a run that itself reused these stages.

## Field convergence policy

At run creation, choose **On nonconvergence** in Simple mode or
`nonconvergence_policy` in Expert/MCP parameters:

- `fail` (default): stop at the first block that misses the tolerance, retaining
  the last committed checkpoint and the failing solve's diagnostics.
- `continue`: finish all scheduled blocks and sweeps when local iterations run
  out, retaining the approximate field and reporting nonconvergence. Numerical
  breakdowns still fail.

Set `rtol`, `maxiter` (per block) and `sweeps` for the run. Tolerance measures
equation residual, not geometric error. Completion, local/global convergence and
physical quality are separate; a completed approximate field is not labeled
converged. Policy cannot be changed on resume; create a new run instead (compatible
prepared-stage reuse can avoid repeating preparation).

CLI equivalent: `--nonconvergence-policy continue --rtol 1e-3 --maxiter 50 --sweeps 2`.
This requires the matching updated core/CLI runtime; it does not deploy that runtime.

## Run monitoring

Open a run's **Run monitor** to inspect the selected attempt's actual CLI stages,
imported-input reuse, measured counters, stage timings, heartbeat and resource
sample freshness. Field checkpoint counters and local solver metrics are
observations, not proof of convergence or resumability. Missing metrics stay
unavailable; a quiet process is not automatically marked stuck.

**Activity → Logs** shows bounded tails from stdout/stderr and available Lasagna,
fibre-generator and surface-worker logs. Select an attempt or stream, search,
pause/follow, or download the displayed tail. Combined output is grouped by
source, not chronological. New workers isolate stdout/stderr per attempt; legacy
shared logs and missing historical snapshots are explicitly identified.
Events, attempts, action history and configuration have separate Activity tabs;
expand **Resources** for available samples and **Stage details** for diagnostics.
Worker resource sampling is optional and does not block heartbeats or controls.
Process-group CPU/RAM/I/O requires Linux `/proc`; NVIDIA metrics require
`nvidia-smi`. Host GPU utilization and disk space include other workloads.

## Every CLI command from Studio

Each frozen CLI operation has exactly one Studio route, shared by the web UI, the
API and MCP (`tests/contract/test_cli_parity.py` enforces it; `coverage-matrix.csv`
is generated from it):

| Route | Operations | UI | API / MCP |
|---|---|---|---|
| Recipe | stand-alone commands (`run`, `plan`, `inspect`, `prepared …`, `export-…`, `field-converge`, `scroll counted-density/plan/merge/render-ct/site`, …) | Plan screen | `POST /v1/projects/{id}/plans`, then `/runs` (`create_plan`, `create_run`) |
| Stage action | `prepare`, `fibres`, `field`, `mesh`, `flatten`, `assemble`, `render`, `status`, `field-advice` on a CT run; `field-advice` on a prepared-build run; `scroll tiles` on a scroll-plan run | Run screen, "Run a CLI stage" | `POST …/runs/{run_id}/actions` with `{"action": "stage", "payload": {"operation_id": "wf.mesh", "parameters": {}}}` (`run_action`) |
| Lifecycle action | `resume` | Run screen | `run_action` with `resume` |

A stage runs on the run's own output directory as a new attempt (the route `resume`
takes), only while the run is not queued or active, and never while another queued
or active run reads that output.

**Run references.** Some steps read earlier runs: `scroll plan --coarse`
(a CT run), `scroll merge PLAN` (a scroll-plan run), `scroll render-ct --mesh`
(one level of a prepared-mesh run, `run:<id>/level-0000`), `scroll site RENDERS`
(a render-ct run), `field-converge SOURCE` (a CT run) and `--lasagna-input` of
`run` and `scroll plan` (the manifest of a counted-density run,
`run:<id>/counted.lasagna.json`; an uploaded Lasagna resource still works). Pass
them as `input_revisions: {"plan": "run:<id>"}`; Studio resolves the completed
run's output server-side, and a subpath must name a directory or a regular file
inside it. Paths for these parameters, `--cli-config`, `scroll tiles --executable`
and `field-converge --resume` (it would continue another run's workspace) are
refused from clients.
