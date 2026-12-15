# Ridge-graph fibre tracer

The ridge-graph tracer is the default tracer of the
[fibre stream](native-fibres.md). It measures the centres of the fibres
and links them. It integrates no path. The pinned Qual tracer advances
step by step from a seed, so one wrong step moves the rest of its path.
The ridge graph has no step that depends on an earlier step.

Select the tracer with the recipe key `tracer`. `ridge` is the default.
`qual` selects the [pinned Qual tracer](native-qual-workflow.md) on the
pooled lattice.

## Measure the nodes

The PyTorch worker measures each window on its device, directly after the
network. It reads the vertical and the horizontal fibre probability of
the whole window at the source pitch. All lengths are samples.

1. The worker blurs both probabilities with a sigma of 1.
2. The fibre direction is the least axis of the structure tensor of one
   family, with a sigma of 2.
3. The sheet normal is the main axis of the structure tensor of the
   vertical minus the horizontal probability, with a sigma of 6. The main
   axis must dominate the next axis by a factor of 2. The worker makes the
   normal perpendicular to the direction.
4. A node is a sample of the core whose blurred probability is at least
   0.25 and is a maximum along the normal and along the lateral axis. A
   quadratic fit moves the node to the ridge.
5. The worker reads the profile along the normal up to 5.2 samples. A
   second rise marks a contact with another fibre of the family. A profile
   1.5 times wider than the median of the window marks fused fibres.
6. The worker drops a node that has no normal, a contact, a fused
   profile or a stronger probability of the other family.

A node holds its position, direction, normal and strength as ten FP32
values. The dense probabilities stay on the device.

## Link the nodes

`ridge_chains` in `wf/ridge.hpp` links the nodes of one family.

| Option | Default | Meaning |
| --- | --- | --- |
| `thin` | 0.6 | A weaker node this near to a stronger node is dropped. |
| `reach` | 2.6 | Largest distance of a link. |
| `lateral` | 0.35 | Lateral offset for each sample of advance along the fibre. |
| `off_plane` | 0.1 | Offset along the sheet normal for each sample of advance. |
| `slack` | 0.1 | Measurement noise that both offsets allow. |
| `turn_degrees` | 25 | Largest angle between the two directions. |
| `normal_degrees` | 20 | Largest angle between the two normals. |

Each node has two sides along its direction. On each side it picks the
nearest node that meets every limit. A link exists only if both nodes
pick each other. Each node then has at most one link on each side, so
the links form open chains. A chain is a fibre. No link crosses a gap
wider than the reach, and no rule joins two chain ends.

The chains depend on the nodes and their order only. They do not depend
on the sign of a direction or of a normal.

## Trace a block

The stream keeps the nodes of each window that lie in the samples that
the window owns. A trace block reads the nodes of its cells and its halo,
builds the chains of each family and drops chains shorter than
`min_length` of the sheet lock, 150 micrometres. With `sheet_lock` the
[neighbour consensus](native-qual-workflow.md#lock-traces-to-a-sheet)
cuts a chain that shifts along the normal against its neighbours. The
normal at a point is the normal of the nearest node within 6 samples.

## Limits

* The sample pitch of the three axes must agree within 5 percent.
* The window border must hold at least 8 samples.
* The measuring options are constants of the provider. The recipe does
  not set them or the link options.
* A fibre that crosses a block face becomes two fibres.
* The tracer bridges no gap. Weak signal gives shorter fibres.
* The median width of step 5 is a value of one window.
* On seven synthetic scenes with known layers (outside this repository)
  the stream gave no sheet change. No real scan, real checkpoint or GPU
  supports the tracer.

## Checks

`tests/native/ridge.cpp` covers the links. `tests/native/fibre_stream.cpp`
streams a fixture with a stand-in worker. `providers/pytorch/smoke.py`
measures crossed synthetic layers. [Contract C-SDK-020](specs/sdk.md#c-sdk-020-ridge-graph-fibre-tracer)
lists the requirements.
