# Native exact-minimum witnesses

Use a native executable that supports `seed`. Build the C++20 checker with Boost.Multiprecision headers for exact rationals, nlohmann/json, OpenSSL 3 and zlib.
The checker operates independently of the solver.

Start the commands at the repository root.
For replay with `BINARY`, put Lake on the search path.
Use the [pinned toolchain](../../components/core/lean-verification/lean-toolchain).
Build the proofs before the replay.

```sh
(cd components/core/lean-verification && lake --wfail build)
```

```sh
make -f tools/qualification/native_certificate.mk test BINARY=/path/to/sprezzatura-native
```

The `test` target examines witness integrity and rejects malformed bundles and altered Lean declarations.
If you set `BINARY`, the target replays the native solver.
It compares decoded fields, receipts and journals with the rational reference.

For each of ten witness fields, the pinned Lean project uses generated owner proofs and a global composition theorem.
The negative test increases the last entry in each field by one.
It expects a nonzero result. Examine the diagnostic to make sure that the owner proof failed.
The checker has no Python runtime dependency.

The root `make verify-lean` campaign uses Lake to build the proofs with the pinned toolchain.
It also runs the native axiom audit, the native certificate checks and packaging.
These operations use no Python Core environment.
The `native-certificate` job depends on the proof build and supplies the native executable to the checker.
Refer to the [witness contract](../specs/science.md#c-num-010-exact-minimum-witnesses).

## Fixed objectives and exact trajectories

| Witness | Native sessions | Weighted energy by cursor | Squared free residual by cursor |
| --- | --- | --- | --- |
| Anchored differences | Jacobi PCG, AMG PCG, both paged Schwarz variants | 50 → 0 | 50 → 0 |
| Coupled three-term row | Jacobi PCG | 48 → 30 → 24 | 144 → 36 → 0 |
| Conflicting differences | AMG PCG, both paged Schwarz variants | 18 → 2 | 80 → 0 |
| Grid, CT and center sample | Paged Jacobi PCG | 151 → 88 | 441 → 0 |
| Same grid with nonzero seed | Paged Jacobi PCG | 95 → 88 | 49 → 0 |

The first case anchors node zero at 2 and prescribes differences of 1, 2
and 3. The exact field is (2, 3, 4, 5).

The next case couples two free nodes in different proof owners through their sum relative to the anchor.
The first PCG update reaches (1, 1.5, 0).
At (1, 2, −1), three nonzero misfits cancel in the normal equations.

The edge case uses a graph that AMG accepts.
The graph has two conflicting measurements and a difference of −2 across owners.
Its minimum is (1, 2, 0).

The last two cases give the verifier the source NPY operands and geometry.
The verifier reconstructs twelve directed differences on a 2 × 2 × 2 grid.
It uses an FP32 vector field, FP64 weights and XYZ spacings (2, 4, 6). Native-resolution
integer CT samples anchor seven dark exterior nodes at 1. A trilinear
sample at the cell center averages all eight nodes with target 5/4 and
weight 64.

The native solver receives a WFROWS1 table with its own specification.
The checker compares the rows, hard anchors and decoded field with the
sparse declarations in the published Lean model. This comparison includes
the common factor of eight that clears fractional coefficients and target.

The last node starts at 0 or at the imported WFSEED1 value 2.
In each case, the node reaches 3.
The seeded relative residual starts at 1/3 because its norm is 7 and the
problem's anchor-only norm remains 21. The terminal reports agree.
The generations differ because PCG keeps the last search direction.
That direction is 3 for the ordinary start and 1 for the imported start.

## Recovery and proof boundaries

Before native execution, the verification request binds the objective,
prepared rows, optional seed, expected reports and events. The requests
also bind the final `CURRENT` pointers and all 21 checkpoint payloads across
the five fixtures. The ordinary and seeded starts have different requests.
Each recovery record
contains the native report, commit events and generation digest by cursor.

For these dyadic trajectories, a rational reference evaluates the full field, free residual and direction.
This includes the intermediate PCG update.
Norm and relative residual comparisons use the reported binary64 precision.
New processes examine `snapshot`, `verify` and repeated absolute targets
at each cursor.
The harness makes sure that the exit codes distinguish unfinished states from converged states.

In each session, the harness simulates a lost event after a durable commit and tries again.
It also includes relative resume with stale staging and continuous execution from the same initial state.
The journal bytes must be the same for these cases.
If the objective changes or the caller requests a rewind, the solver must reject the request without a journal change.

The tests include changed sources and malformed or altered Lean models, owner partitions, bundles and receipts.
The checker validates the exact ZIP inventory, hashes, owner ranges and receipt.
The `proofs` job builds the Lean library. The `axioms` job audits its transitive axioms.

## Proven proposition

The Lean [owner proofs](../../components/core/lean-verification/WindingPilot/Owned.lean)
use the same declared problem and decoded rational field x for each owner.
Each declared node has one owner. Fixed entries satisfy
the anchors. Each free normal equation vanishes exactly. Each sparse row
has nonnegative weight w, coefficients a and target t.

For the [declared quadratic objective](../../components/core/lean-verification/WindingPilot/Optimality.lean),
`E(x) = Σᵢ wᵢ (aᵢᵀ x − tᵢ)²`. The composition establishes feasibility
of x and `E(x) ≤ E(y)` for each rational field y that satisfies the same anchors. The fields can have different positive denominators. This
proposition does not assert uniqueness.

The C++ harness checks the concrete translations, receipts and recovery
histories. These examples do not prove C++ execution, general floating-point recurrence or the integrity of arbitrary checkpoints.
They do not prove data provenance outside the fixtures or physical accuracy. AMG uses one coarse level here. Refer to
the [native AMG checks](../ref/native.md#resident-smoothed-aggregation-pcg)
for larger multilevel numerical comparisons.
