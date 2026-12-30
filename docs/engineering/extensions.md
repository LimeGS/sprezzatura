# Extend the native workflow

Use this procedure for a reviewed change in the integration checkout. Keep source repositories, vendor files and pinned fixtures intact.

## Select a change boundary

Use a separate command for a transformation with independent inputs, output and verification.
A new stage in `run` changes planning, history and restart behavior for each affected route.
Before you edit the code, identify an applicable [interface contract](../specs/interfaces.md) or request a decision for a new obligation.
Document units, coordinate order, publication point, failures and compatibility.
Select a small synthetic success case and a refusal that preserves existing work.

## Add a processing stage

1. Define the public inputs and result in a documented header under [`engine/include/wf`](../../engine/include/wf).
2. Add the implementation to the relevant target in the [workflow build](../../engine/src/workflow/CMakeLists.txt).
3. For recipe fields, update [`Recipe`](../../engine/include/wf/pipeline.hpp) and the [reader](../../engine/src/workflow/recipe.cpp).
   Reject unknown keys and unsupported combinations. Preserve the meaning of an omitted existing key.
4. For an ordered stage, update stage selection and execution in the [pipeline](../../engine/src/workflow/pipeline.cpp).
   Check `plan`, `until`, `status`, `verify` and `resume` on each affected route.
5. Reuse the staging and receipt sequence from [architecture](architecture.md#read-the-publication-sequence).
   Include new source inputs in identity checks before reuse.
6. Check independent coordinators such as [volume](../../engine/src/workflow/volume.cpp) and [sheets](../../engine/src/workflow/sheets.cpp) for affected products.
7. Register focused tests in the [engine test build](../../engine/tests/CMakeLists.txt).
   Add a stop before publication and a restart after publication. Compare each result with the result of uninterrupted execution.
8. Review [Python stage types](../../python/sprezzatura/src/sprezzatura/science.py), [prepared operations](../../python/sprezzatura/src/sprezzatura/prepared.py) and [worker admission](../../python/sprezzatura/src/sprezzatura/worker.py).
   Update only clients authorized for the new route.

For a standalone example, trace `audit-surface` from the [audit guide](../guides/surfaces/native-surface-audit.md)
through the [public declaration](../../engine/include/wf/surface_audit.hpp) to the [implementation](../../engine/src/workflow/surface_audit.cpp).
It uses a dedicated command and output directory. Its existence leaves the ordinary `run` stage sequence unchanged.

## Expose a command to clients

1. Add the command to the [dispatcher](../../apps/native/workflow.cpp).
2. Check argument consumption, diagnostics and exit codes.
3. Record the exact words, option types, requirements, defaults, configuration and guide in the [catalogue](../../apps/native/catalogue.json).
4. For a valueless flag, examine the [Python option encoder](../../python/sprezzatura/src/sprezzatura/workflow.py) and the [C++ options overload](../../engine/include/sprezzatura/sdk.hpp).
   Test the absent flag and the explicit flag. Check rejection of an invalid value.
5. Regenerate the bindings at the repository root.
6. Examine the two generated files.

```sh
python3.12 python/sprezzatura/generate_commands.py
python3.12 python/sprezzatura/generate_commands.py --check
git diff -- python/sprezzatura/src/sprezzatura/commands.py python/sprezzatura/src/sprezzatura/_queue_catalogue.py
```

The [generator](../../python/sprezzatura/generate_commands.py) derives the typed functions and queue metadata.
The [native build](../../apps/native/CMakeLists.txt) embeds catalogue data and computes the worker digest.
After an update, rebuild the client and worker artifacts. Compare CLI and library outcomes in separate directories.
Preserve the [documented comparison exceptions](../ref/workflow-sdk.md).

### Review service exposure separately

A local command does not grant permission to invoke it through a project service.
For an approved queue operation, specify its inputs, products, budgets, continuation and verification controls.
Examine the catalogue queue entries, [native queue](../../apps/native/worker_queue.cpp), Python admission and [Studio integration tests](../../studio/tests/integration/native_queue.py).
Verify refusal for an unauthorized request and unchanged project state.
Review [local MCP](../../apps/native/mcp.cpp) independently. Keep its private root and restricted tool set intact.

## Add a numerical binding

Choose a versioned C symbol for a new numerical boundary.
Document the exact shape, capacity, aliasing, ownership, precision, status and concurrency rules.
Keep existing ABI signatures stable. Examine the build and export lists for the intended library and platform.
For `libsprezzatura`, examine the [Linux map](../../apps/native/sdk.map) and [macOS export list](../../apps/native/sdk.exports).

Use the [field header](../../engine/include/wf/field.h) and [Python field adapter](../../python/sprezzatura/src/sprezzatura/field.py) as a paired example.
Declare argument and return types in the binding. Retain all borrowed inputs until return.
Test invalid sizes, the smallest legal problem and budget exhaustion.
Compare the result with an independent reference under the [numerical contract](../specs/science.md).

## Add model support

Start with the [provider guide](../developers/models.md). Select frozen exchange, a batch provider or a streaming worker.

| Boundary | Implementation | Regression case |
| --- | --- | --- |
| Single window | [Inference](../../engine/src/workflow/inference.cpp) | Reject an extra file from the [test provider](../../engine/tests/provider.cpp). |
| Tiled batch | [Tile coordinator](../../engine/src/workflow/infer_tiles.cpp) | Reject a damaged tile or identity change. Check [recovery](../../engine/tests/infer_tiles.cpp). |
| Fibre stream | [Coordinator](../../engine/src/workflow/fibre_stream.cpp) | Check ownership across window overlaps with the [stream fixture](../../engine/tests/fibre_stream.cpp). |
| Winding stream | [Coordinator](../../engine/src/workflow/winding_stream.cpp) | Check retained windows and corrupt output refusal with the [winding fixture](../../engine/tests/winding_stream.cpp). |
| Native worker | [Worker implementation](../../engine/src/nn/serve.cpp) | Exercise synthetic weights through the [inference chain](../../engine/tests/native_inference_chain.cpp). |

Pin the model identity and describe the input scale, normalization, output layout and effective arithmetic.
Use synthetic fixtures for integration checks.
For scientific claims, define an independent [evaluation split](../guides/models/native-evaluation.md). Before you take measurements, record the risks of data leakage.
Finish with [verification and handoff](verification.md).
