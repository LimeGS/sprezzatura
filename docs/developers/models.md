# Integrate models and notebooks

First, select the exchange format. Then select the inference runtime. The native workflow can consume frozen predictions without a model process.

## Select the boundary

| Input or goal | Route | Handoff |
| --- | --- | --- |
| Existing probabilities or orientation maps | [Frozen prediction adapter](../guides/models/native-prediction.md) | Supply a validated layout and grid description. |
| One calibrated CT window | [`infer`](../guides/models/native-infer.md) | Use the published `recipe.json` and prediction receipt. |
| Overlapping windows | [`infer-tiles`](../guides/models/native-infer-tiles.md) | If available, use `complete/prepare.json` or the resident recipe. |
| Fibre presence and tracing | [`fibres`](../guides/field/native-fibres.md) | Before you apply constraints, examine the fibre products and receipt. |
| Whole-scroll orientation | [`winding`](../guides/field/native-winding.md) | Import the published tile manifest with its calibrated geometry. |

The batch commands require a trusted external provider.
The native [`sprezzatura-nn` worker](../guides/field/native-networks.md) implements the streaming protocols.
Examine the supported checkpoint, device, precision and input normalization for the selected model.
Keep trained weights and data outside Git. Model compatibility leaves qualification and physical accuracy open.

## Implement a batch provider

For `infer`, the coordinator starts the executable with the model, device, absolute checkpoint path and private staging directory.
The child inherits the caller's privileges. Select the executable through a trusted absolute path.

1. Read `ct.npy` in C order with ZYX dimensions. Keep the staged input.
2. For `winding-surface`, write `surface_prob.npy`, `phase.npy` and `normal_xyz.npy`.
3. Use scalar ZYX maps for probability and phase. Put XYZ normal components on the final axis.
4. For `sd2`, read uint8 CT and write `presence.npy` instead.
5. Write only the allowed regular files. Exit successfully after all writes complete.
6. Run the [single-window example](../guides/models/native-infer.md) against a synthetic input.
7. Make sure that a wrong shape or extra file prevents publication.

Use the [batch fixture](../../engine/tests/provider.cpp) and [tiled checks](../../engine/tests/infer_tiles.cpp) to distinguish the two protocols.
For a cropped prediction, keep the initial `ct_grid` for rendering.
If input lattices differ, [resample in the calibrated frame](../guides/models/native-resample.md) before you start the solver.

## Plan recovery

- For `infer-tiles`, keep the tile workspace and initial inputs. Repeat the command to validate reusable windows.
- For `winding`, keep the plan directory. Examine the [window records and publication rules](../guides/field/native-winding.md#recovery-and-publication).
- For a stopped `fibres` stream, select a new output directory. An incomplete stream lacks a resumable receipt.

Examine prediction provenance, measured coverage and the solver's observation support independently.
A matching hash establishes a byte comparison against the expected artifact. It cannot establish model accuracy.

## Choose a notebook

| Exercise | Kernel preparation | Expected observation |
| --- | --- | --- |
| [Three-voxel CPU solve](../../python/sprezzatura/examples/prepared_cpu.ipynb) | Install the SDK. Set `WF_SOLVER_LIBRARY`. | Examine the field and convergence report for the anchored input. |
| [Prepared mesh](../../python/sprezzatura/examples/prepared_mesh.ipynb) | Install the SDK and NumPy. Set `SPREZZATURA_LIBRARY`. | Follow a synthetic ramp through field verification and mesh extraction. |
| [Colab or Jupyter workflows](../notebooks/README.md) | Match the notebook revision to the native source. Check storage and runtime requirements. | Before you start the next notebook, examine the handoff. |

Before you start the kernel, set the library paths.
If you change the native build, start the kernel again.
For a reproducible handoff, record the revision, parameters, input digests, effective device, precision and result paths.
Keep the initial receipts with the products.
The [local notebook check](../../tests/integration/colab_workflow.sh) exercises Bash cells on CPU. Cloud storage and trained inference need separate evidence.
