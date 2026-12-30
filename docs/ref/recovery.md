# Recovery by interface

Read the result for the exact operation. Keep the input identities, workspace, receipts and producer.
Start a new workspace for changed scientific inputs.

| Operation | Observation | Action |
| --- | --- | --- |
| Native workflow | `run` or `resume` returned 0 | Read `status`. For `PAUSED`, examine `reason` and `last_stage` before [continuing](../tutorials/native-workflow.md#solve-stop-and-resume). |
| Native verification | `verify` returned 3 | The workflow is paused. Keep the checkpoint. |
| Sweep verification | `scroll verify --config` returned 3 | Continue the [original solve](../guides/field/native-sweeps.md) with an adequate absolute target. |
| Merge verification | `scroll verify` returned 4 | Examine [global agreement](../guides/field/native-scroll.md) before accepting the field. |
| Prepared rows | `wfrows verify` returned 2 | Examine the [solver cursor](native.md) and convergence report before selecting a budget. |
| In-process workflow | A second call returned `SZ_BUSY` | Serialize calls in that process. See [workflow configuration](workflow-sdk.md#commands-and-configuration). |
| Python commands | A command returned code 1 | Handle `WorkflowError` or examine the result with `check=False`. Examine other result codes explicitly. |
| Worker queue | The request was accepted | Examine the [consumer and attempt](native-worker.md). Submission alone does not establish execution. |
| Studio remote call | A mutation lost its connection | Read project state before a retry. A transport interruption can leave work running. |

Use [events](../guides/operations/native-events.md) to locate the last reported step.
Check durable state independently. Keep logs and project files private.
For visual defects, use the [diagnostic atlas](../troubleshooting/atlas.md).
