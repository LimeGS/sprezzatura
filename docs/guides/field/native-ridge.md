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
   vertical minus the horizontal probability, with a sigma of 6. The worker
   makes the normal perpendicular to the direction. A main axis that does
   not dominate the next axis by a factor of 2 gives a weak normal.
4. A node is a sample of the core whose blurred probability is at least
   0.25 and is a maximum along the normal and along the lateral axis. A
   quadratic fit moves the node to the ridge.
5. The worker reads the profile along the normal up to 5.2 samples. A
   second rise marks a contact with another fibre of the family. A profile
   1.5 times wider than the median of the window marks fused fibres.
6. The worker drops a node that has a contact, a fused profile or a
   stronger probability of the other family. The native worker keeps a
   node with a weak normal and sends that normal. The PyTorch worker
   drops it.

On the Paris 4 crop of the [benchmark](../models/fibre-quality.md), nodes
with a weak normal were a third of all nodes. Without them the nodes lay
within 2 samples of 53 % of the human fibre length. With them they lay
within 2 samples of 84 %.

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
wider than the reach.

Further options change the links. All are off by default. The fibre
stream sets them to the values in the right column.

| Option | Stream | Meaning |
| --- | --- | --- |
| `greedy` | on | Every link that both nodes admit, cheapest first. A side takes its first link. The cost is the length times 2 minus the confidence. |
| `reach`, `lateral`, `off_plane` | 3.5, 0.5, 0.2 | As above. |
| `turn_degrees`, `normal_degrees` | 35, 30 | As above. |
| `thin_lateral` | 1.5 | A weaker node within this lateral distance and half a sample along a stronger parallel node is dropped. |
| `dedup` | 2 | Chains are taken longest first. A node within this distance of a kept chain is removed. This splits duplicate tracks of one fibre. |
| `bridge_reach` | 24 | A bridge joins two chain ends across a gap up to this length. 0 disables bridges. |
| `bridge_turn_degrees` | 45 | Largest angle between the two end directions. |
| `bridge_lateral`, `bridge_off_plane`, `bridge_slack` | 0.6, 0.3, 2 | Largest offset across the end direction and along the end normal: the share of the gap plus the slack. |
| `bridge_tail` | 12 | Arc length of the chain that gives the direction of an end. |
| `bridge_normal_degrees` | 89 | Largest angle between the two end normals. |
| `bridge_kink_degrees` | 90 | Largest angle between an end direction and the gap. |

Both ends must admit a bridge. The bridges are a greedy matching, cheapest
first, and a bridge never closes a loop.

The chains depend on the nodes and their order only. They do not depend
on the sign of a direction or of a normal.

`ridge_chains` can also return a confidence for each chain node. Each of
the four limits of a link leaves a share between 0, at the limit, and 1,
for a straight link in the sheet plane. The confidence of a link is the
least share. The confidence of a node is the least confidence of its
links.

## Trace a block

The stream keeps the nodes of each window that lie in the samples that
the window owns. A trace block reads the nodes of its cells and its halo,
builds the chains of each family and drops chains shorter than
`min_length` of the sheet lock, 150 micrometres. `ridge_kink_cut` then
splits a fibre where the chords over 69.12 micrometres before and after
a point turn by more than 50 degrees.

With `sheet_lock`, `ridge_consensus_cut` cuts each fibre where its
neighbours of both families shift along the sheet normal. It follows
the consensus of the benchmark. The normal at a sample is the cross
product of the fibre direction and the main axis of the directions of
the crossing neighbours within 2.5 sheet spacings. The shift is the
median change of the offsets of the common neighbours over 3 sheet
spacings of arc. A shift above half a sheet spacing, sustained over one
spacing, is a sheet change. The cut checks both directions of each
fibre and lies where the shift over 4 samples is largest. It runs three
passes. The result does not depend on the order or the direction of the
fibres. The recipe key `sheet_spacing_um` sets the
spacing, by default 105.6 micrometres (11 samples of 9.6 micrometres
on Paris 4).

## Join the blocks

Each chain point belongs to the block that owns its tracing cell. A block
keeps the runs of its own points. A run whose chain goes on in another
block has an open end. The stream keeps such a run in memory, by the link
of its open end. When the other block gives the run with the same link,
the stream joins both runs. It writes a fibre when no end is open, so a
fibre can cross any number of blocks. Both blocks see the same link if
the halo is wider than the reach of the filters and of the links. An end
stays open if the other block cut the chain at that link. The stream
writes such a run at the end of the run and counts the end in
`block_faces.open_ends`. A long fibre stays in memory until its last
block ends.

## Write same-fibre pairs

A field solver can use two distant points of one fibre as one constraint
of equal winding. The stream writes such pairs to `pairs.bin` for each
arc length of the recipe key `pair_lags_um`. The default lags are 250,
500, 1,000 and 2,000 micrometres. An empty list writes no file. The
stream walks each fibre from its first point and closes a pair at the
first point that is at least one lag away along the fibre. The next pair
of that lag starts at that point, so the pairs of one lag do not overlap.
The weight of a pair is the least node confidence between its two
points. It lies between 0 and 1.

`pairs.bin` starts with the eight bytes `SPZPAIR1`. Each record holds 32
bytes: two XYZ points as little-endian FP32 in source sample coordinates,
the FP32 weight and a uint32 tag. The low byte of the tag is the family.
The next byte is the index of the lag in `pairs.lags_um` of the receipt.

## Limits

* The sample pitch of the three axes must agree within 5 percent.
* The window border must hold at least 8 samples.
* The measuring options are constants of the provider. The recipe does
  not set them or the link options.
* The pair weight has no calibration against real sheet changes.
* No field solver reads `pairs.bin` yet.
* The link and bridge values were tuned on one Paris 4 crop of 512
  samples at 9.6 micrometres. Other scrolls and pitches have no
  measurement.
* Bridges, dedup and the cuts act inside one trace block and its halo.
  The halo of 16 cells (32 samples) is narrower than the consensus
  reach of 2.5 sheet spacings plus 3 spacings of arc. Near block faces
  the cut sees fewer neighbours and the joins can leave more open ends.
* The consensus cut uses the same measurement as the benchmark's
  consensus jumps. That benchmark key then no longer checks the tracer
  independently. On the human fibres the same measurement found 145 to
  168 jumps per metre, see the [benchmark](../models/fibre-quality.md).
* The median width of step 5 is a value of one window.
* On seven synthetic scenes with known layers (outside this repository)
  the stream gave no sheet change.

## Checks

`engine/tests/ridge.cpp` covers the links. `engine/tests/fibre_stream.cpp`
streams a fixture with a stand-in worker. `providers/pytorch/smoke.py`
measures crossed synthetic layers. [Contract C-SDK-020](../../specs/sdk.md#c-sdk-020-ridge-graph-fibre-tracer)
lists the requirements.
