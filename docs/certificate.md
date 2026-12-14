# Native exact-minimum witnesses

Run `python -I tools/native_certificate.py /path/to/sprezzatura-native`
with the installed Core verifier and its pinned Lean toolchain on PATH.
The executable must support `seed`. The root `make verify-lean` campaign
checks the wheel and source distribution independently. Each invocation
requires ten accepted fields and ten rejected perturbations. It emits a
JSON summary and uses temporary proof ZIPs. Preserve the summary together
with the distribution hashes.

## Fixed objectives and exact trajectories

| Witness | Native sessions | Weighted energy by cursor | Squared free residual by cursor |
| --- | --- | --- | --- |
| Anchored differences | Jacobi PCG, AMG PCG, both paged Schwarz variants | 50 → 0 | 50 → 0 |
| Coupled three-term row | Jacobi PCG | 48 → 30 → 24 | 144 → 36 → 0 |
| Conflicting differences | AMG PCG, both paged Schwarz variants | 18 → 2 | 80 → 0 |
| Grid, CT and centre sample | Paged Jacobi PCG | 151 → 88 | 441 → 0 |
| Same grid with nonzero seed | Paged Jacobi PCG | 95 → 88 | 49 → 0 |

The first case anchors node zero at 2 and prescribes differences of 1, 2
and 3. The exact field is (2, 3, 4, 5). The next case couples two free
nodes in separate proof owners through their sum relative to the anchor.
The first PCG update reaches (1, 1.5, 0). At (1, 2, −1), three nonzero
misfits cancel in the normal equations. The edge case exercises a graph
accepted by AMG with two conflicting measurements and a difference of −2
across owners. Its minimum is (1, 2, 0).

The last two cases give the verifier original NPY operands and geometry.
It reconstructs twelve directed differences on a 2 × 2 × 2 grid from an
FP32 vector field, FP64 weights and XYZ spacings (2, 4, 6). Native-resolution
integer CT samples anchor seven dark exterior nodes at 1. A trilinear
sample at the cell centre averages all eight nodes with target 5/4 and
weight 64. The native solver receives a separately specified WFROWS1 table.
The checker compares its rows, hard anchors and decoded field to the
concrete sparse declarations in the published Lean model, including the
common factor of eight that clears the fractional coefficients and target.

The last node starts at 0 or at the imported WFSEED1 value 2. Both reach 3.
The seeded relative residual starts at 1/3 because its norm is 7 and the
problem's anchor-only norm remains 21. The terminal reports agree. Their
generations differ because PCG retains the last search direction, 3 for
the ordinary start and 1 for the imported start.

## Recovery and proof boundaries

Before native execution the verification request binds the objective,
prepared rows, seed if used, expected reports and events, final CURRENT
pointers and all 21 checkpoint payloads across the five fixtures. The
ordinary and seeded starts have separate requests. Each recovery record
contains the native report, commit events and generation digest by cursor.
A rational reference checks the complete field, free residual and direction
for these dyadic trajectories, including the intermediate PCG update.
Norm and relative residual comparisons use the reported binary64 precision.
Fresh processes check `snapshot`, `verify` and repeated absolute targets
at every cursor. The verifier exit must distinguish an unfinished state
from a converged one.

Each session also exercises a lost event after a durable commit, a retry,
relative resume with stale staging, and a continuous run from the same
initial state. All journal bytes must match. A changed objective or a
rewind must fail without altering the journal. The installed verifier
must reject changed prepared inputs, reports, original grid operands or
seed, a different objective, a stale request digest and incomplete support.
A unit perturbation of the last field value must fail at the expected
proof owner. The checker validates the exact ZIP inventory, hashes, owner
ranges and receipt.

Lean checks the global minimum of the decoded field under the declared
quadratic objective through the owner proofs and their composition.
The Python harness checks the concrete translations, receipts and recovery
histories. These examples do not prove C++ execution, general floating
point recurrence, arbitrary checkpoint integrity, data provenance outside
the fixtures or physical accuracy. AMG uses one coarse level here. See
`tools/amg_oracle.py` for larger multilevel numerical comparisons.
