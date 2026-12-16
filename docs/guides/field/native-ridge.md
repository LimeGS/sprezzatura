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

## Measure ambiguous peaks in native Qual profiles

The optional [precision study](native-precision.md) can select
`adaptive.metric` equal to `ridge-margin-v1`. In this mode the native
worker copies the probability maps to the host to check their range.
It measures the gap between each eligible centre and its strongest
competitor on either axis or a diagonal. Narrow wins and narrow losses
both raise the risk. The comparison and subvoxel fit stay unchanged.

For each family, sum `1 / (1 + (gap / 0.0001)^2)` over candidates
that reach the peak test. Call this sum `E` and the retained node count
`N`. The score is the larger of the two values of `E / (E + max(1, N))`,
rounded to six decimal places. This statistic measures ambiguity in a
window. A BF16 window can also contain ambiguous peaks.

The diagnostic `sprezzatura-nn ridge-risk DEVICE WIDTH BORDER` takes
the same two FP32 maps as `ridge` and prints the score. A stream retries
the entire window in BF16 at or above the calibrated threshold.
A profile without a metric uses the earlier mean probability uncertainty.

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

`ridge_chains` can also return a confidence for each chain node. Each of
the four limits of a link leaves a share between 0, at the limit, and 1,
for a straight link in the sheet plane. The confidence of a link is the
least share. The confidence of a node is the least confidence of its
links.

## Trace a block

The stream keeps the nodes of each window that lie in the samples that
the window owns. A trace block reads the nodes of its cells and its halo,
builds the chains of each family and drops chains shorter than
`min_length` of the sheet lock, 150 micrometres. With `sheet_lock` the
[neighbour consensus](native-qual-workflow.md#lock-traces-to-a-sheet)
cuts a chain that shifts along the normal against its neighbours. The
normal at a point is the normal of the nearest node within 6 samples.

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
* The tracer bridges no gap. Weak signal gives shorter fibres.
* The median width of step 5 is a value of one window.
* On seven synthetic scenes with known layers (outside this repository)
  the stream gave no sheet change. No real scan, real checkpoint or GPU
  supports the tracer.

## Checks

`engine/tests/ridge.cpp` covers the links. `engine/tests/fibre_stream.cpp`
streams a fixture with a stand-in worker. `providers/pytorch/smoke.py`
measures crossed synthetic layers. [Contract C-SDK-020](../../specs/sdk.md#c-sdk-020-ridge-graph-fibre-tracer)
lists the requirements.
