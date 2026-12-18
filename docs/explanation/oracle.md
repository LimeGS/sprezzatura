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
fixtures and reports `NOT_RUN` for solver execution. Any failed comparison
exits nonzero.

## Historical Core comparison

The [replay script](../../tools/oracles/replay.sh) reads the Python oracles
and fixtures from Git commit `0bd9397f5c50de377e88e714e9d41ccfaec51acb`.
Use a full checkout or set `ORACLE_HISTORY` to a local repository with
the pinned objects. Set `CORE_PYTHON` to the absolute path of a Python 3.12
interpreter with CPU PyTorch, NumPy and SciPy. Set `CORE` to a clean upstream
checkout at tree `cf323dfb88c853c37ab8455d35453526a6cca561`. The eager
result omits the kernel key in that tree.

```sh
ORACLE_PYTHON="$CORE_PYTHON" bash tools/oracles/replay.sh oracle --core "$CORE" --native "$exe"
ORACLE_PYTHON="$CORE_PYTHON" bash tools/oracles/replay.sh schwarz_oracle "$exe" --core "$CORE"
```

The historical `oracle` checks imported paths and reports the actual commit
and versions. Omit `--native "$exe"` to check Core alone.

The tool only reads the [fixture manifests and inputs](../../tests/fixtures/oracle).
Review any modification independently against the original fixture commit.
Never regenerate the fixtures after a discrepancy.

## Fixture domain

Each full-support ZYX grid has shape 2 × 2 × 3. The XYZ spacing is
(2, 3, 5) µm. At index (z, y, x), the weight is 1 + x + 2y + z.
Row targets equal the physical gradient component times the corresponding
step. The field unit is turns.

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
reduced normal matrix A and right-hand side b independently. It computes
the reference with exact rational Gauss-Jordan elimination. Define
`scale = ‖b‖₂` for nonzero b and 1 otherwise. For residual r, the field
error satisfies `e = A⁻¹r`. Apply the [oracle contract](../specs/science.md#c-num-009-rational-cpu-oracle)
to each selected implementation.

| Quantity | Decision rule |
| --- | --- |
| Declared anchors | Exact equality |
| Free residual | ‖r‖₂ / scale ≤ 1e-12 |
| Every node | Absolute error ≤ ‖A⁻¹‖∞ × 1e-12 × scale. Relative tolerance is zero |
| Native energy receipt | Relative tolerance 1e-12 or absolute tolerance 1e-20 near a zero-energy optimum |

The checker reports the maximum difference between implementations
separately. Percentiles use nearest rank. Norms and output statistics use
binary64 rounding. For formal proof boundaries, see [exact-minimum witnesses](certificate.md).
This pilot supplies regression evidence.

## Persistence checks

The native run uses temporary copies of the prepared files. The evidence
distinguishes input bytes from canonical problem hashes. The verifier
decodes the published WFPCG1 field independently. It checks the SHA-256
digest and agreement with the receipt. For each nonconstant case, the
verifier compares two complete checkpoint payloads byte for byte.
One run uses one iteration followed by a budget of 99 more iterations.
The continuous run has a budget of 100. No checkpoint persists outside
the temporary work directory.
