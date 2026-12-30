# Technical reference

Select the interface that produced the file or ran the job. Record the build and the effective device.

| Question | Reference |
| --- | --- |
| Which commands should I start with? | [Repository map, CLI tiers, and maturity](../getting-started/overview.md) |
| Which options does a native command expose? | [Command catalogue](commands.md) and [workflow exit codes](../tutorials/native-workflow.md#interpret-process-results) |
| Which values belong in a recipe or in the process environment? | [Native recipe fields](recipe.md) and [environment variables](environment.md) |
| Which Python function or class do I call? | [Python signatures](python.md), [SDK selection](sdk.md#choose-an-entry-point) and [array operations](field-sdk.md) |
| How do I link a host application? | [Workflow ABI](workflow-sdk.md#c-and-c) and [C and C++ headers](../api.md) |
| What can I submit to a worker? | [Worker operations](native-worker.md) and [deployment capabilities](../guides/studio/architecture.md) |
| Which MCP tools are available? | [Local stdio](native-mcp.md) or [Studio HTTP](../../studio/README.md#direct-api-and-mcp) |
| What do the arrays and files mean? | [Recipes and products](formats.md) and [glossary](../glossary.md) |
| Can I continue this run? | [Recovery by interface](recovery.md) and [diagnostics](diagnostics.md) |
| What is guaranteed? | [Specification authorities](../specification.md#find-the-authority) and [qualification](../qualification/README.md) |

The published pages derive option tables and signatures from the checkout.
Use the linked guides for conditions that depend on input data or deployment policy.
The [numerical contracts](../specs/science.md) define the scope of each scientific claim.
