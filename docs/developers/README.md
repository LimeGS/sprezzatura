# Developer portal

Select an interface for the open-source research build. Start with the product you want to make and the process that owns it.

## Choose an interface

| Goal | Entry point | Execution and state |
| --- | --- | --- |
| Run a recipe from a script | [Native CLI](../tutorials/native-workflow.md) | A new process uses its executable identity and a local workspace. |
| Embed complete commands | [C or C++ workflow SDK](native.md) | `libsprezzatura` runs one command at a time in the host. |
| Automate commands or reopen a workspace | [Python workflow SDK](python.md) | Typed commands and scientific handles call the shared library. |
| Solve arrays in memory | [Python arrays](../ref/field-sdk.md) or [C field API](../../engine/include/wf/field.h) | The caller holds the buffers. A resident solve makes no checkpoint. |
| Use individual algorithms | [C++ engine](native.md#call-the-engine-directly) | The application links the static workflow library and owns the pipeline. |
| Continue a prepared row solve | [Python Session](python.md#manage-a-prepared-row-session) | A separate `sprezzatura-native` process advances the durable solver state. |
| Integrate a project service | [Studio HTTP API or MCP](services.md) | Studio authorizes requests and stages project revisions for a worker. |
| Connect a local assistant | [Local MCP](../ref/native-mcp.md) | A private stdio process exposes a limited set of CPU tools. |
| Supply predictions or run a notebook | [Models and notebooks](models.md) | Select frozen files, batch inference or a streaming worker. |

## Build your first integration

1. [Compare the same synthetic run](first-workflow.md) in the CLI, Python, C and C++.
2. Locate your starting data in the [pipeline](../pipeline/README.md).
3. Examine the [technical reference](../ref/README.md) for options, units, formats and failure responses.
4. Replace the demo with a calibrated input in a new workspace.
5. Before you start research, use disposable data for interruption and refusal tests.

Keep the initial recipe, referenced files, paths and producer available for recovery.
An executable and a library built from the same revision can have different identities.
Match the SDK and native code by revision. Record the effective device and precision for each computation.

Read the [SDK contracts](../specs/sdk.md) for acceptance criteria. Use the [engineering manual](../engineering/README.md) to change the implementation.
The [release checklist](../migration/native-studio.md) tracks open qualification work.
