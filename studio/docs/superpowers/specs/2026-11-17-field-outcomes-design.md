# Field execution outcomes and additional sweeps

## User intent

Finishing the requested field sweeps and the global verification successfully is
different from reaching the numerical tolerance. The UI must show a completed
execution with no convergence, not an interruption, and offer additional sweeps.
When verification finishes, its bar is complete and ETA says **Finished**.
Replace the sparse convergence/checkpoint footnotes with an always-visible field
specifications/results table.

The user requested existing Studio styling, no mockups. No computation is
authorized by this UI request: only the user submitting additional sweeps starts
new scientific work. Cache-directory configuration and producer-side verification
telemetry remain separate pending requests, not silently cancelled.

## Verified current case

Run `0f81c207-4579-405e-8635-da3b3fab58b7`, revision14, attempt8 exited0.
All4 sweeps/1024 block solves completed, followed by `GLOBAL_RESIDUAL.json`
statusNONCONVERGED, relative residual0.35864852490356036, rtol1e-6.
The result's checkpoint SHA matches `field/CHECKPOINT.json`; no `FIELD.json`.
The CLI deliberately saved PAUSED on numerical nonconvergence. No operator stop
was requested. Retain the lifecycle record and all provenance; do not relabel the
field as qualified/published-ready or edit its scientific receipts.

## Completion and results UI

- Expose a bounded, attempt-bound field report through existing monitoring.
  Distinguish execution finished, numerical convergence and field readiness.
- For the verified case, header/overview say **Completed · not converged**.
  Current-stage text explains requested work finished normally but did not meet
  tolerance. Raw PAUSED lifecycle remains available in technical/history details.
- Completed verification gets a full bar and completed milestone, even when its
  answer is NONCONVERGED. Completion of a check does not mean it passed.
- ETA becomes **Finished**, with no remaining counters or ongoing animation.
- Show a results/specifications table: global status; relative/absolute residual;
  RHS norm; requested relative tolerance and derived absolute threshold; fixed
  value storage error; completed/target sweeps and block solves; blocks per sweep;
  grid shape ZYX and XYZ spacing/origin with units; node counts; stored field
  payload bytes; reported dtype/device/GPU; maxiter/halo; reported solve time,
  current attempt duration and total run wall time (including pauses).
- Only report recorded/legitimately derived values. In particular, this runtime
  does not record precise verification elapsed time: say **Not recorded**.
  Stored field payload size excludes unrelated cache/catalog/workspace files.
- Live runs keep existing progress/ETA, last-value retention, warning dismissal,
  reduced-motion support and always-visible CT/fibres overview.
- Never classify an operator pause, missing/malformed/stale result, mismatched
  checkpoint, incomplete budget or nonzero exit as successful completion.
  Historical attempts must not borrow the current output's report.

## Explicit additional sweeps

- Operator/admin sees a positive-integer **Additional sweeps** control, a summary
  such as **4 completed + 4 additional = 8 total**, and a submit button.
  The displayed count is a user choice, not a claim that it will converge.
- Reuse the existing revision-checked, idempotent Studio resume action, with
  explicit `payload.additional_field_sweeps`. Reject booleans, fractions, zero,
  negative/oversized values, active runs, missing checkpoints, already-published
  fields, stale revisions and unsupported runtime/continuation conditions.
- Compute the absolute target from the actual saved effective sweep budget,
  not the original4 default or a client-supplied completed count. Revalidate at
  dispatch and preserve existing storage admission and concurrency fencing.
  Bound the resulting total to2**20 sweeps,matching the monitoring counter bound.
- Continue the same run/output, original inputs/preparation/fibres/catalog,
  float64,rtol1e-6,maxiter2000,halo2,GPU UUID and until=field. No mesh/SLIM/render.
- Never silently retry from scratch, relax tolerance or rewrite implementation
  identity to admit a different scientific program.

## Continuation implementation boundary

The installed `winding_field.workflow.run(config,resume=True,until='field',
field_sweeps=absolute_target)` already supports exactly this continuation.
The CLI parser exposes the target only for generic resume, which could continue
downstream. Its implementation hash includes every package .py/.json file:
even a parser-only CLI patch would change the scientific implementation identity.

Builder choice: use a small Studio-owned launcher script outside the scientific
package, calling that existing workflow API with until='field'. Compile it through
Studio's existing admitted CUDA interpreter/argv/env handling, preserving GPU and
process-group/stop behavior. Arguments are separate validated argv values, never
shell interpolation. Record launcher identity and absolute target in the compiled
attempt. Keep the installed scientific package unchanged. Unsupported interpreter,
module/API or path admission fails closed before queuing/running.

## Activation and exclusions

Implement and test in the existing isolated Studio worktree; preserve unrelated
dirty files. No commits, broad cleanup or rerun of completed scientific suites.
Deploy static assets safely. Backend activation requires checking **all** Studio
science/claims idle and preventing new claims during a short controlled activation;
otherwise leave the backend staged and explicitly disclose the blocker.
Do not launch additional sweeps as a deployment test. End-to-end execution tests
use isolated small fixtures, never the real run or its receipts.
