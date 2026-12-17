# Sprezzatura integration · 20261212-main-01

**Private candidate. Hold production.** P00 and the P02 import are closed
for this cut. P01 is the first incomplete qualification gate. Consult the
[release checklist](native-studio.md) before interpreting local results.

## Current workflow

- [Reconstruct a synthetic sheet](../tutorials/quick-start.md) with the C++ CLI.
  The Python SDK installs `sprezzatura-sdk`. The former Python CLI is archived.
- [Studio](../guides/studio/architecture.md) dispatches through the SDK and a
  private native worker queue. Use the [runbook](../guides/studio/runbook.md)
  for local checks.
- [Native streams](../guides/field/native-networks.md) require compatible
  checkpoints with independent pins. The published Qual V2 and Atlas weights
  are retired. Replacement weights remain unqualified.
- [OpenCode](../guides/development/opencode.md) supports independent review,
  experiment records, handoff and documentation audits.

## Verification and limits

Run `make docs-audit` for the current guides and `make docs-site` for rendered
links. See [contributing](../../CONTRIBUTING.md) for isolated product checks.
The [qualification plan](qualification.md) separates pilot results from
installed products, hardware measurements and release approval.

Open work includes reviewing the [historical operation comparison](../../records/native-operations.csv),
testing the actual deployment and validating sheet identity against real scans.
Keep measured performance specific to the tested profile.

## Records

Use [machine-readable state](../../records/state.json) for individual results,
[December integration notes](december-2026.md) for dated investigations and
[the earlier archive](../../records/status-history.md) for the original handoffs.
The published site includes a navigable copy of the earlier archive.
