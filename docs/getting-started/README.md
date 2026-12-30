# Get started

Sprezzatura turns a calibrated computed tomography (CT) volume into candidate surfaces and flat images.
Each mapped pixel retains a position in the scan. Use the source CT to review the sheet.

## Choose a first task

| I have | I want | Start here |
| --- | --- | --- |
| Linux and the source | A complete example without weights or scan data | [Install and reconstruct on CPU](../tutorials/quick-start.md) |
| A running Studio project | A walkthrough of the native Web UI | [Load a revision and examine a run](../operator/studio.md) |
| A small real CT fixture | A reproducible comparison with known sampling | [Replay PHerc0139](../tutorials/native-real-crop.md) |
| My own scan | A first calibrated crop | [Examine the inputs](../operator/scan.md) |
| A GPU host | A device-specific smoke test | [Examine the GPU path](../tutorials/native-gpu.md) |
| A notebook environment | Interactive stages with explicit handoffs | [Select a notebook](../notebooks/README.md) |
| An application | An example in Python, C or C++ | [Run the same workflow](../developers/first-workflow.md) |

## Read your first result

1. Examine the process result and its JSON status. A workflow can pause with a successful process exit.
2. Open the zero-offset layer in a floating-point TIFF viewer. Find the offset order in the recipe.
3. Compare the geometry mask with the layer mask. A geometry point can lack a supported CT sample.
4. Use the [frame metadata](../ref/native-render.md) to locate a mapped pixel in physical space.
5. Before you interpret a mark on a real sheet, use the [review procedure](../operator/review.md).

The CPU demo uses a synthetic plane. Its pitch, voxel spacing and field level belong to that fixture.
The real crop requires a separate download or an existing verified copy.
Neither exercise establishes performance or accuracy on a complete roll.

## Choose what to learn next

Read the [repository map, CLI tiers, and maturity](overview.md) to orient yourself in the checkout.
Read the [operator manual](../operator/README.md) for daily tasks.
Follow the [pipeline](../pipeline/README.md) to study intermediate products.
Use the [scientific handbook](../science/README.md) to investigate assumptions.
When you report results, include the [research limits](../qualification/README.md).
