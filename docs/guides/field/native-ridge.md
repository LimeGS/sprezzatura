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

The native worker measures each window on its device, directly after the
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
   quadratic fit moves the node to the ridge. A zero flank can shift
   the blurred maximum away from the centre. At a cut in the raw profile
   or a neighbouring profile, the worker fits a quadratic to the logarithms
   of three positive samples along the dominant normal axis. It accepts
   the vertex only for a concave fit inside the raw peak voxel. Otherwise
   it keeps the blurred estimate.
5. The worker reads the profile along the normal up to 5.2 samples. A
   second rise marks a contact with another fibre of the family. A profile
   1.5 times wider than the median of the window marks fused fibres.
6. The native worker drops a node that has a contact,
   a fused profile or a stronger probability of the other family.
   The native worker keeps a node with a weak normal by default
   (`weak_normal` enabled) and regularise its normal from reliable
   neighbours of both families on a coarse 8-sample 3D orientation
   tensor grid.

On the Paris 4 crop of the [benchmark](../models/fibre-quality.md), nodes
with a weak normal were a third of all nodes. Without them the nodes lay
within 2 samples of 53 % of the human fibre length. With them they lay
within 2 samples of 84 %.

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

The retained count includes weak normals when the tracer keeps them.
Measure both builds with the same tracer and settings. Recalibrate the
threshold if the weak-normal policy changes. The margin measurement
leaves the node positions, directions, normals and strengths unchanged.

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
wider than the reach.

Further options change the links. All are off by default. The fibre
stream sets them to the values in the right column.

| Option | Stream | Meaning |
| --- | --- | --- |
| `greedy` | on | Every link that both nodes admit, cheapest first. A side takes its first link. The cost is the length times 2 minus the confidence. |
| `reach`, `lateral`, `off_plane` | 3.5, 0.5, 0.2 | As above. |
| `turn_degrees`, `normal_degrees` | 35, 30 | As above. |
| `thin_lateral` | 1.5 | A weaker node within this lateral distance and half a sample along a stronger parallel node is dropped. |
| `dedup` | 1.8 | Chains are taken longest first. A co-directional intra-sheet duplicate node within this distance and `min(1.0, 0.55 * radius)` along the sheet normal is removed. |
| `bridge_reach` | 24 | A bridge joins two chain ends across a gap up to this length. 0 disables bridges. |
| `bridge_turn_degrees` | 45 | Largest angle between the two end directions and circular-arc chord match. |
| `bridge_lateral`, `bridge_off_plane`, `bridge_slack` | 0.35, 0.15, 1.2 | Largest offset along the in-sheet binormal and along the bisector sheet normal: the share of the gap plus the slack. |
| `bridge_tail` | 8 | Arc length of the chain that gives the direction of an end (`24 + 8 = 32` fits the block halo). |
| `bridge_normal_degrees` | 55 | Largest angle between the two end normals. |
| `bridge_kink_degrees` | 40 | Largest angle between an end direction and the gap. |

Both ends must admit a bridge. The bridges are a greedy matching, cheapest
first, and a bridge never closes a loop.
The turn limit applies to the two end directions at every gap. The kink
and circular-arc checks apply only when the Euclidean gap exceeds 1.5
samples. The comparison uses the original coordinates near that boundary.
For the arc check, reflect the incoming direction about the chord and
compare it with the outgoing direction.

The chains depend on the nodes and the geometry only (ties break
lexicographically by 3D position). They do not depend on the sign of a
direction or of a normal.

`ridge_chains` can also return a confidence for each chain node. Each of
the limits of a link or bridge leaves a share between 0, at the limit,
and 1, for a straight link in the sheet plane. The confidence of a node
is the least confidence of its incident links and bridges. Nodes from
different families retain separate confidence and bridge data even
when their XYZ coordinates coincide.

## Trace a block

The stream keeps the nodes of each window that lie in the samples that
the window owns. A trace block reads the nodes of its cells and its halo,
builds the chains of each family and interpolates bridges with canonical
clamped Cubic Hermite segments. `ridge_kink_cut` then
splits a fibre where the chords over 69.12 micrometres before and after
a point turn by more than 50 degrees.

With `sheet_lock`, `ridge_consensus_cut` cuts each fibre where its
neighbours shift along the sheet normal. It follows the consensus of
the benchmark. The normal at a sample is the cross product of the
fibre direction and the main axis of the crossing neighbours within
2.5 sheet spacings, oriented along the curve by parallel transport
and filtered with a 5-tap Gaussian kernel. Offsets come from
neighbour samples within the cross-sectional slab around the normal
plane. The shift is the median change of the offsets of the common
neighbours over 3 sheet spacings of arc. A shift above half a sheet
spacing, sustained over one spacing, is a sheet change. One pass
checks both backward and forward windows along each canonical curve,
and cuts split between vertices without dropping points when `drop` is
zero. It runs three passes. The result does not depend on the order or
the direction of the fibres. The recipe key `sheet_spacing_um` sets
the spacing, by default 105.6 micrometres (11 samples of 9.6
micrometres on Paris 4).

## Join the blocks

Each chain point belongs to the block that owns its tracing cell.
Weak-normal candidates whose slab eigenvalue ratio falls below
`slab_ratio` are kept when `weak_normal` is enabled and receive a
regularised sheet normal from a coarse 8-sample 3D orientation tensor
grid. Bridges test cross-sheet offset in the bisector sheet normal and
lateral offset along the in-sheet binormal, require circular-arc
tangent consistency, write bridge confidence into `trust`, and fit
within the 32-sample block halo (`bridge_reach` 24 plus `bridge_tail`
8). When a bridge gap exceeds `reach`, `fibre_stream` inserts canonical
clamped Cubic Hermite points between the two endpoints. Length
filtering against `min_length` runs in `publish` after fragments join
across block faces.

A run whose chain goes on in another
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
The initial weight is the minimum point confidence on the closed pair
interval. A bridge with confidence `b` and `n` interpolated points assigns
each of those points a survival factor `b^(1/n)`. When the pair spans
at least two runs of interpolated points, multiply the initial weight by
the product of survival factors after the first endpoint through the last
endpoint, divided by the smallest bridge confidence in that range. Cap
the multiplier at 1 and use zero for a zero denominator. Two complete
bridges of confidence 0.5 with otherwise perfect links yield weight 0.25.
An adjacent ordinary link with confidence 0.25 lowers the initial weight
to 0.25. The two bridge confidences remain 0.5, yielding weight 0.125.
Confidence belongs to each occurrence of a point on its own chain.

`pairs.bin` starts with the eight bytes `SPZPAIR1`. Each record holds 32
bytes: two XYZ points as little-endian FP32 in source sample coordinates,
the FP32 weight and a uint32 tag. The low byte of the tag is the family.
The next byte is the index of the lag in `pairs.lags_um` of the receipt.

## Limits

* The sample pitch of the three axes must agree within 5 percent.
* The window border must hold at least 8 samples.
* The provider fixes the measuring options. The recipe's `tracing-v1`
  profile controls links, bridges and cuts.
* The pair weight combines link and bridge margin shares and has no
  calibration against real sheet changes.
* [`fibre_pairs`](../../../engine/src/workflow/fibre_pairs.cpp) reads
  `pairs.bin` as weighted field constraint rows and filters rows below
  `min_weight`.
* The link and bridge values were tuned on one Paris 4 crop of 512
  samples at 9.6 micrometres. Other scrolls and pitches have no
  measurement.
* Bridges, dedup and the cuts act inside one trace block and its halo.
  The halo of 16 cells (32 samples) covers the bridge reach plus tail
  (24 plus 8 samples), but is narrower than the consensus reach of 2.5
  sheet spacings plus 3 spacings of arc. Near block faces the consensus
  cut sees fewer neighbours.
* Anisotropic dedup removes only co-directional intra-sheet duplicates
  within `min(1.0, 0.55 * radius)` along the sheet normal, leaving
  adjacent compressed sheets and collinear continuations ahead of tips
  intact.
* The consensus cut uses the same measurement as the benchmark's
  consensus jumps. That benchmark key then no longer checks the tracer
  independently. On the human fibres the same measurement found 145 to
  168 jumps per metre, see the [benchmark](../models/fibre-quality.md).
* The median width of step 5 is a value of one window.
* On seven synthetic scenes with known layers (outside this repository)
  the stream gave no sheet change.

## Checks

`engine/tests/ridge.cpp` covers the links, anisotropic dedup, Darboux
bridges, permutation invariance and curved consensus cuts.
`engine/tests/fibre_stream.cpp` streams a fixture with a stand-in worker.
The retired Python adapter measured crossed synthetic layers. The native
fixture alone cannot establish equivalence with those historical measurements.
[Contract C-SDK-020](../../specs/sdk.md#c-sdk-020-ridge-graph-fibre-tracer)
lists the requirements.
