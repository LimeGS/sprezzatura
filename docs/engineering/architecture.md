# Architecture and state

Trace a native recipe from dispatch to a committed product. This page describes the current standalone workflow and the interfaces that call it.

## Process boundaries

```text
Shell ───────────────────► sprezzatura CLI ─────────┐
Local MCP client ────────► stdio server in CLI ────┤
Studio API ──► queue ────► C++ worker in CLI ──────┤
                                                   ├──► wf_workflow
Python commands ─┐                                 │      ├── observations
C or C++ host ───┴───────► libsprezzatura ─────────┘      ├── field solve
                                                          └── surface products
Python Session ──────────► sprezzatura-native ─────────► prepared CPU solver
Python field arrays ─────► libwf_solver or libwf_cuda ─► resident solve
Multi-GPU runner ────────► sprezzatura scroll whole-solve ─► sprezzatura-scroll-cuda
```

Arrows show call paths. The executable and shared library each link workflow code.
The [native build](../../apps/native/CMakeLists.txt) compiles the command dispatcher in each target.

The standalone whole-scroll tools live in [engine/src/scroll](../../engine/src/scroll/CMakeLists.txt) (`sprezzatura-scroll-cuda`, `sprezzatura-scroll-pairs`, `sprezzatura-scroll-audit`, and optional `sprezzatura-scroll-cpu`).
The `sprezzatura scroll whole-solve` and `sprezzatura scroll whole-extract` subcommands run Phase A and Phase B directly in C++.
Core `sprezzatura` keeps zero compile-time or link-time CUDA dependencies.
The shared library binds its own identity to receipts. The executable owns CLI signal handling.

[Studio](../guides/studio/architecture.md) schedules work through a queue. The worker checks the assignment before execution.
The standalone engine runs without Python. A full integration checkout also has Python adapter tests.

## Follow a synthetic recipe

Use the [synthetic demo](../tutorials/quick-start.md) to locate each input and result.
Before you use a stage name as a stop condition, check `plan`.

```text
recipe.json + ct.npy
        │
        ▼
   prepare ──► field ──► mesh ──► flatten ──► render
                  │                              │
           session state                    TIFXYZ bundle
```

| Boundary | Source to read | Observable behavior |
| --- | --- | --- |
| Parse client arguments | [Dispatcher](../../apps/native/workflow.cpp) | Command words select options, an operation and a result code. |
| Resolve a recipe | [Recipe reader](../../engine/src/workflow/recipe.cpp) | Relative sources use the recipe base. Invalid combinations fail validation. |
| Select stages | [Pipeline](../../engine/src/workflow/pipeline.cpp) | A mesh input can skip the field. A TIFXYZ input can go directly to rendering. |
| Assemble a problem | [Observations](../../engine/src/workflow/observations.cpp) and [solve](../../engine/src/workflow/solve.cpp) | Inputs become solver terms with declared units and support. |
| Materialize geometry | [Mesh](../../engine/src/workflow/mesh.cpp) and [SLIM](../../engine/src/workflow/slim_cpu.cpp) | Extraction and parameterization have separate validity checks. |
| Sample the CT | [Renderer](../../engine/src/workflow/render.cpp) | The product records coordinates, normals, masks and intensity layers. |

The [stage coordinator](../../engine/src/workflow/pipeline.cpp) selects a path for `run`.
[`scroll run`](../../engine/src/workflow/volume.cpp) coordinates preparation, global sweeps and surface products in child workspaces.
[`reconstruct`](../../engine/src/workflow/reconstruct.cpp) constructs configurations from flags and coordinates optional model steps.
Before you change a receipt or continuation rule, examine the coordinator that controls it.

## Read the publication sequence

This sequence applies to the ordinary `run` workspace.

1. The runner records the validated recipe and producer in `RUN.json`.
2. The stage loop checks for gaps in the existing history.
3. The selected operation writes its payload into a staging directory.
4. The coordinator records the parent digest, payload digest, stage name and result in `receipt.json`.
5. It writes the receipt digest to `COMMITTED` and publishes the directory through the [transaction helper](../../engine/src/workflow/transactions.hpp).
6. The next stage uses the validated identity of its predecessor.

A paused session can have a committed solver cursor without a published field stage.
Check `reason`, `last_stage` and the optional `session_cursor`.
For read-only diagnosis, `status` inspects history. `verify` checks the applicable numerical results and exported product.
A valid receipt chain cannot establish physical sheet identity.

## Track memory ownership

- [Workflow arrays](../../engine/include/wf/workflow.hpp) own their vectors. Scalar arrays use ZYX order. Physical vectors use XYZ components.
- The [field C ABI](../../engine/include/wf/field.h) borrows contiguous caller buffers until return.
  Before you use the output, examine the capacity in doubles. Make sure that the report is valid.
- The [command ABI](../../engine/include/sprezzatura/sprezzatura.h) returns text through two slots. Release those strings with the matching library.
- For [global sweeps](../guides/field/native-sweeps.md), budget space for scratch storage, active windows and retained fields.
  Streaming field reads can still lead to resident geometry and raster allocations.

When you change a boundary, examine the [SDK contracts](../specs/sdk.md) and [volume contracts](../specs/volume.md).
Preserve the independent [physical review](../science/README.md) of the resulting sheet.
