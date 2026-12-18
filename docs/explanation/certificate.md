# Native exact-minimum witnesses

Install the historical Core distribution in a separate virtual environment.
Put its pinned Lean toolchain on `PATH`. Use a native executable that supports `seed`.
Build the independent C++20 checker with Boost.Multiprecision headers for exact
rationals, nlohmann/json, OpenSSL 3 and zlib. Run from the repository root.

```sh
make -f tools/qualification/native_certificate.mk all test BINARY=/path/to/sprezzatura-native
build/certificate/native_certificate /path/to/sprezzatura-native --historical-core /path/to/venv
```

The `test` target checks witness integrity. With `BINARY`, it also replays
the native solver. Only the explicit `--historical-core` comparison runs the
installed Python proof generator and Lean. The checker builds a temporary
copy of the installed Lean project for each distribution.

The root `make verify-lean` campaign checks the wheel and source distribution
independently. Each invocation requires ten accepted fields and ten rejected
perturbations. The verifier reports `certified` for the accepted witnesses.
For each perturbation, the harness increases the last value by one.
It expects `inconclusive` and a failed owner check. The campaign emits a
JSON summary and uses temporary proof ZIPs. Preserve the summary together
with the distribution hashes. See the [witness contract](../specs/science.md#c-num-010-exact-minimum-witnesses).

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
The verifier reconstructs twelve directed differences on a 2 × 2 × 2 grid.
It uses an FP32 vector field, FP64 weights and XYZ spacings (2, 4, 6). Native-resolution
integer CT samples anchor seven dark exterior nodes at 1. A trilinear
sample at the cell centre averages all eight nodes with target 5/4 and
weight 64. The native solver receives a separately specified WFROWS1 table.
The checker compares the rows, hard anchors and decoded field with the
sparse declarations in the published Lean model. This comparison includes
the common factor of eight that clears fractional coefficients and target.

The last node starts at 0 or at the imported WFSEED1 value 2. Both reach 3.
The seeded relative residual starts at 1/3 because its norm is 7 and the
problem's anchor-only norm remains 21. The terminal reports agree. Their
generations differ because PCG retains the last search direction, 3 for
the ordinary start and 1 for the imported start.

## Recovery and proof boundaries

Before native execution, the verification request binds the objective,
prepared rows, optional seed, expected reports and events. The requests
also bind final `CURRENT` pointers and all 21 checkpoint payloads across
the five fixtures. The ordinary and seeded starts have separate requests. Each recovery record
contains the native report, commit events and generation digest by cursor.
A rational reference checks the complete field, free residual and direction
for these dyadic trajectories, including the intermediate PCG update.
Norm and relative residual comparisons use the reported binary64 precision.
Fresh processes check `snapshot`, `verify` and repeated absolute targets
at every cursor. The harness checks that exit codes distinguish unfinished
states from converged states.

Each session tests a retry after a lost event following a durable commit.
It also tests relative resume with stale staging and continuous execution
from the same initial state. The harness requires identical journal bytes.
It requires rejection of a changed objective or rewind without journal
mutation. The negative cases require rejection of changed prepared inputs,
reports, original grid operands or seed. They also cover a different
objective, a stale request digest and incomplete support. For a unit
perturbation of the last field value, check the expected failing proof owner. The checker validates the exact ZIP inventory, hashes, owner
ranges and receipt.

## Proven proposition

The Lean [owner proofs](../../components/core/lean-verification/WindingPilot/Owned.lean)
use the same declared problem and decoded rational field x for every owner.
The owners cover the declared nodes exactly once. Fixed entries satisfy
the anchors. Each free normal equation vanishes exactly. Each sparse row
has nonnegative weight w, coefficients a and target t.

For the [declared quadratic objective](../../components/core/lean-verification/WindingPilot/Optimality.lean),
`E(x) = Σᵢ wᵢ (aᵢᵀ x − tᵢ)²`. The composition establishes feasibility
of x and `E(x) ≤ E(y)` for every rational field y satisfying the same
anchors. The fields can have different positive denominators. This
proposition does not assert uniqueness.

The C++ harness checks the concrete translations, receipts and recovery
histories. These examples do not prove C++ execution, general floating
point recurrence, arbitrary checkpoint integrity, data provenance outside
the fixtures or physical accuracy. AMG uses one coarse level here. See
the [native and historical AMG checks](../ref/native.md#resident-smoothed-aggregation-pcg)
for larger multilevel numerical comparisons.
