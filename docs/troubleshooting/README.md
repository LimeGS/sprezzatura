# Diagnose a failed or paused job

If the engine stops or gives no result, use this guide.
If an image looks wrong, start with the [illustrated failure atlas](atlas.md).

## Protect the evidence first

1. Identify the original operation, workspace and latest attempt.
2. Identify active writers.
3. Keep the initial inputs, executable, recipes, receipts and diagnostics.
4. Read the first error for that attempt. Later messages can be consequences.
5. Use the relevant verification command before you resume.

Do not edit a receipt. Do not copy a checkpoint between different builds.
Use a new workspace for a changed recipe or new input bytes.

## Read the status in context

| Observation | First check | Action and expected outcome |
| --- | --- | --- |
| `demo` is unknown | Examine the executable path. Run `sprezzatura doctor`. | Select the native workflow command from the [CPU installation](../tutorials/quick-start.md). Make sure that the demo ends with `COMPLETE`. |
| Input rejected | Read the field or path in the diagnostic. Examine shape, axis order and the recipe parent. | Correct a copy. For a native recipe, check the stages with `plan` before another run. |
| The output path exists | Identify the earlier writer and its operation. | [Reopen the original](../operator/monitor.md) for a continuation. Select an unused path for a new job. |
| `run` exits 0 with `PAUSED` | Examine `reason` and `last_stage`. | Resolve a stop request, stage limit or budget limit. Examine the next committed stage. |
| `verify` exits 3 | Look for `PAUSED` in the workflow JSON. | Resume the incomplete workflow when valid. Repeat verification after completion. |
| `scroll verify --config` exits 3 | Examine the committed sweep and global residual. | Increase the absolute sweep target within the study budget. Recheck the [saved solve](../guides/field/native-sweeps.md#verify-a-sweep-workspace). |
| `scroll verify` without a config exits 4 | The merged or refined field failed the global check. | Examine the [merge audit](../guides/field/native-scroll.md) and tile overlaps before you use the field. |
| `wfrows verify` exits 2 | The prepared solver has not converged. | Use the [prepared session controls](../ref/native.md). Examine the independent result. |
| Identity mismatch or damaged checkpoint | Compare input, recipe, executable and library identities with the original records. | Restore the exact trusted inputs when possible. Keep a damaged workspace for investigation. |
| `COMPLETE` but no image | Examine the requested stop stage, CT input and surface options. | A field-only request stops at the field stage. [Select a surface](../advanced/surfaces.md). Examine the product path for that workflow. |

## Diagnose resource pressure

Read [the latest event report](../guides/operations/native-events.md). Match the run ID and attempt.
A `warning` describes a condition. Examine its action and any later `recovered` event.

- **Low disk space.** Examine free bytes, quota and scratch space. Before you resume, make sure you have space for the next complete generation.
- **High memory use.** Examine decoded tile size and the number of concurrent windows. Try a smaller region in a new run.
- **No progress.** Examine heartbeats, the last stage change and the writer process on the execution host. Avoid a second writer.
- **GPU idle.** Examine the effective backend and [sweep schedule](../advanced/compute.md). A stage can use CPU while a GPU remains visible.
- **Nonfinite residual.** Keep the last committed result. Examine input finiteness, weights, calibration, anchors and the failing window before further work.

## Diagnose Studio

| Symptom | Next check |
| --- | --- |
| The input is absent from the list | Examine the project, completed import and latest available revision. |
| A job stays queued | Ask the administrator to check the [worker lease and shared queue](../guides/studio/runbook.md). |
| A model option is unavailable | Examine the authorized provider and checkpoint on this deployment. |
| Studio rejects the request | Read the field hint. If an attempt ID exists, record it. Match each filename to a project revision. |
| A download fails verification | Keep the error. Reopen the run. Before you try again, examine the published product and the attempt. |

## Request help

Send the project maintainer a redacted report through an authorized private channel.
Include the revision, operation, platform, stage, exit code, effective backend, first diagnostic and expected result.
Provide a synthetic reproduction where possible.
Remove credentials, paths, hostnames, scan identifiers, coordinates and private data from shared logs.
Use the [security policy](../../SECURITY.md) for suspected vulnerabilities.
