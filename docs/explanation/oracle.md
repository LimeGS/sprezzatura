# Exact CPU pilot

Run the [standalone C++20 oracles](../../tools/oracles/README.md) from the repository root.
Set `exe` to the prepared-row solver.

```sh
exe=build/cpp/sprezzatura-native
bash tools/oracles/run.sh oracle_test
bash tools/oracles/run.sh oracle --native "$exe"
bash tools/oracles/run.sh schwarz_oracle "$exe"
```

For `oracle`, select one fixture with `--case ramp`, `--case coupled` or
`--case constant`. Without `--native`, the native checker validates the
fixtures and reports `NOT_RUN` for solver execution. If a comparison fails, the checker returns a nonzero exit code.

## Fixture domain

Each full-support ZYX grid has shape 2 × 2 × 3. The XYZ spacing is
(2, 3, 5) µm. At index (z, y, x), the weight is 1 + x + 2y + z.
Row targets equal the physical gradient component times the corresponding
step. The field unit is the turn.

| Fixture | Distinguishing input |
| --- | --- |
| `ramp` | Start at 1.25 turns |
| `coupled` | Fix the far corner at −1.75 turns. Include three cross-plane pair rows of weight 2.5 with one repeated pair |
| `constant` | Use zero gradient and a zero right-hand side. This case cannot establish layer separation |

The case manifests fix full support and units by construction.
WFROWS1 cannot express partial masks. These cases exercise global Jacobi
PCG only. They cover no block, codec, model, CT or physical validation claims.

## Independent comparison

The [checker](../../tools/oracles/exact.cpp) eliminates hard anchors and assembles the
reduced normal matrix A and right-hand side b independently. It calculates the reference with exact rational Gauss-Jordan elimination. Define
`scale = ‖b‖₂` for nonzero b and 1 otherwise. For residual r, the field
error satisfies `e = A⁻¹r`. Apply the [oracle contract](../specs/science.md#c-num-009-rational-cpu-oracle)
to each selected implementation.

| Quantity | Decision rule |
| --- | --- |
| Declared anchors | Exact equality |
| Free residual | ‖r‖₂ / scale ≤ 1e-12 |
| Each node | Absolute error ≤ ‖A⁻¹‖∞ × 1e-12 × scale. Relative tolerance is zero |
| Native energy receipt | Relative tolerance 1e-12 or absolute tolerance 1e-20 near a zero-energy optimum |

The checker gives the maximum difference between implementations in a separate result. Percentiles use nearest rank. Norms and output statistics use
binary64 rounding. For the limits of the formal proof, refer to [exact-minimum witnesses](certificate.md).
This pilot supplies regression evidence.

## Persistence checks

The native run uses temporary copies of the prepared files. The evidence
distinguishes input bytes from canonical problem hashes. The verifier
decodes the published WFPCG1 field independently. It validates the SHA-256 digest and compares the field with the receipt. For each nonconstant case, the
verifier compares two full checkpoint payloads byte for byte.

One run uses one iteration and then has a budget of 99 more iterations.
The continuous run has a budget of 100. No checkpoint persists outside
the temporary work directory.
