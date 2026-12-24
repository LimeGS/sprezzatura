# Migrating a scientific block checkpoint

**Current candidate: conversion unavailable.** `sprezzatura-sdk migrate`
refuses `winding-block-solve-v1` before writing. Keep the original generation,
recipe, inputs and historical environment. The archive does not establish
the observation operator needed for independent numerical verification.

### Preserve a stopped generation

Install the [arrays SDK](../../ref/sdk.md) with NumPy. Set `WF_SOLVER_LIBRARY`
to the matching native host library. Stop the writers and obtain the
SHA-256 values for `CHECKPOINT.json` and `RUN.json` from trusted records.
Use separate, new paths for the archive and restored generation.
The native console accepts `sprezzatura-native sdk archive` and
`sprezzatura-native sdk rollback` with the same arguments. The historical
writer uses uncompressed NPZ. The native console also accepts DEFLATE
with zlib and rejects BZIP2 and LZMA. The native reader limits JSON
documents to 16 MiB.

```sh
sprezzatura-sdk archive "$OLD" "$ARCHIVE" --checkpoint-sha256 "$PIN" --run-sha256 "$RUN_PIN"
sprezzatura-sdk rollback "$ARCHIVE" "$RESTORED" --checkpoint-sha256 "$PIN" --run-sha256 "$RUN_PIN"
```

`archive` holds shared leases, verifies the referenced chunks with the
native checkpoint decoder and publishes a copy marked `archive-only`. The copy covers
the committed chunks and the coarse operator and correction files named
by the checkpoint. A solver cursor with missing committed chunks prevents
publication. Preserve the recipe, original inputs and
historical software separately. Keep both pins outside the archive and
always supply them on restore. The checkpoint digest alone cannot detect
a coordinated change to the run record and the archive report.

The SDK checks the declared sweep budget even when the caller omits
`--order`. A coloured sweep may stop only at a batch boundary.
For an interrupted first sweep, the SDK verifies the committed coordinates
against the native block plan. It recognizes sequential ZYX order and its
reverse by SHA-256. For other traversals or partial domains, pass the original
integer N×3 array with `--order ORDER.npy` to both commands (Python:
`order=path`). Keep that file with your inputs. Traversal validation accepts
at most 1,048,576 grid blocks to bound memory for the native plan.

### Restore an older archive

For an existing `sprezzatura-block-migration-v1` archive, use the same SDK
and host library. Stop all writers. Obtain the original checkpoint digest
from a trusted record outside the archive. Use a fresh destination:

```sh
sprezzatura-sdk rollback "$ARCHIVE" "$NEW_DIRECTORY" --checkpoint-sha256 "$PIN" --run-sha256 "$RUN_PIN"
```

Older callers must now supply the run digest. Only for a legacy report
authenticated independently, `--trust-legacy-report` (Python:
`trust_legacy_report=True`) explicitly accepts the run digest from that
report in place of `--run-sha256`. Never use this option for an untrusted
archive or a new backup.

This restores committed bytes. It does not certify a residual or resume a
native session. Keep the source until independent verification is complete.

## Historical procedure

The former Python migrator imported a complete, stopped CPU sweep into a new
native run. The operation preserved the decoded field, observation support and
hard anchors. The solver started a fresh trajectory at cursor zero. Historical
sweeps, convergence claims and Krylov vectors belong to the old solver. The
current SDK refuses this conversion before writing; only archive and rollback
are available. Normal resume continues to enforce its exact implementation
identity.

## Prepare the source and destination

1. Stop the source writers and supervisors.
2. Preserve the old environment, configuration, external arrays and hashes.
3. Install the matching SDK wheel, native executable and CPU library.
4. Select the [SDK command](../../ref/sdk.md) for `migrate` and `rollback`.
5. Use a private local filesystem with advisory locks and atomic rename.

| Variable | Value |
| --- | --- |
| `OLD` | Stopped prepared CPU workspace with a complete sweep |
| `RECIPE` | Exact file from `config_path` in `RUN.json`, including any resolved CLI overrides |
| `PIN` | SHA-256 of the stopped `CHECKPOINT.json` from trusted storage |
| `NEW` or `NEW_ROWS` | New destination path outside the source |
| `RESTORED` | Separate new path for a rollback copy |

Verify the recorded recipe against its trusted SHA-256. Without a pin,
migration computes a local digest. That checksum alone cannot authenticate
an untrusted writer. Rollback requires the pin.

## Continue with the native scientific block solver

```sh
sprezzatura-sdk migrate "$RECIPE" "$OLD" "$NEW" --checkpoint-sha256 "$PIN"
sprezzatura prepared resume --output "$NEW/field"
sprezzatura prepared verify --output "$NEW/field"
```

The first command refuses the legacy conversion before writing. The last two
show the native continuation for a compatible destination.

The default target, `blocks`, preserves the recipe's chunk, halo, order, precision
and initial sweep budget. It uses the native block writer with exact encoding
for every imported node. The coordinator creates the real native identity and
validates a restart before publication. Historical budget extensions remain
with the old generation. For example, one original sweep extended to three
gives the new run **one new sweep**. Migration records both budgets.
Verification can return 3 when more work is needed. Migration success does
not imply convergence or physical acceptance.

## Continue with standalone WFROWS1

```sh
sprezzatura-sdk migrate "$RECIPE" "$OLD" "$NEW_ROWS" \
  --target prepared --checkpoint-sha256 "$PIN"
sprezzatura-native --spill-rows solve "$NEW_ROWS/problem.rows" "$NEW_ROWS/field" 128
sprezzatura-native --spill-rows verify "$NEW_ROWS/problem.rows" "$NEW_ROWS/field"
```

This path requires an equivalent CPU float64 [prepared problem](../../ref/sdk.md).
Its normal row, term, gauge and node limits apply. A custom block order,
legacy storage limits or incompatible preconditioner settings cause refusal.
Select resident PCG by omitting the spill flags. For Schwarz specify
`--block-size` and optional `--workers` and `--coarse-factor` before `migrate`.
Repeat the corresponding `--native-*` controls during resume and verification.
The new absolute budget counts PCG iterations or Schwarz sweeps. The raw
`problem.rows` and `field/state` also work with standalone verification.
The science-aware path above additionally checks the original unexpanded
constraints, observations and recipe.

The low-level command `sprezzatura-native seed INPUT DIRECTORY WFSEED1` reads
a regular file beginning with `WFSEED1 `, the lowercase 64-digit canonical
problem SHA-256 and a single LF. Exactly one little-endian IEEE binary64 per
ZYX node follows in C order. All anchors must match. Native code rebuilds the
projected residual and preconditioned direction against the selected operator,
retaining the original problem's convergence scale. It validates the field and
publishes a fresh generation. This command alone provides no scientific source
or rollback verification.

## What the migration verifies

The source must have a prepared CPU `winding-block-solve-v1` checkpoint and
matching construction record. Partial domains, partial sweeps, active
writers, pending coarse corrections, field advice, GPU runs, raw CT
workflows and unsupported revisions are refused. The migrator validates
the geometry, order, constraint digest, gauge, budget chain, every source
crop receipt, spatial coverage and every generation payload. Historical
implementation digests and numerical versions may differ from the installed
ones. Both historical records must agree. Their bytes remain in the rollback
copy and their digests are bound to the new recipe.

A private sibling staging tree contains `recipe.json`, `field/`,
`MIGRATION.json`, `rollback/` and, for standalone use, `problem.rows`.
Before publication, the migrator checks the decoded values for exact equality.
The free, observed and total node counts must match. The destination
fixed-value error must equal zero. The migrator recomputes both global
residuals. For each of `residual_l2` and `rhs_l2`, the old value `a` and
new value `b` pass when `abs(a-b) <= max(1e-12, 1e-10 * max(abs(a), abs(b)))`.
The migrator rechecks the inputs, implementation and original generation
under the source lease before publishing the tree. Reserve space for both outputs, the rollback payloads
and scratch storage for a float64 field and the optional native seed.
`--spill-rows` controls the standalone solve. Reading the legacy scientific
recipe still needs the original resident constraint representation.

## Roll back

The source is unchanged and can be resumed in its originating environment.
To recover a disposable copy after either trajectory has advanced, use the
original trusted checkpoint pin and a third new directory.

```sh
sprezzatura-sdk rollback "$NEW" "$RESTORED" --checkpoint-sha256 "$PIN"
```

If the pin differs or a referenced chunk fails verification, rollback rejects
the snapshot. The [archive and rollback tests](../../../python/sprezzatura/tests/sdk_rollback.py)
check that a wrong pin leaves no destination. On success, the command
restores the published manifest, RUN record and referenced chunks byte for byte. It creates an empty writer lock. Runtime
logs, derived products and stale generations are outside this snapshot.
Keep the original external arrays and recipe at their recorded paths.
The former Python field workflow is not available. Use the SDK rollback
command and native verification on supported native runs.

The SDK entry points are `sprezzatura.migration.migrate(recipe, source,
destination, target="blocks", checkpoint_sha256=pin)` and
`sprezzatura.migration.rollback(migration, destination, checkpoint_sha256=pin)`.
The returned migration receipt records the verified initial generation.
After resume, consult the current checkpoint for progress.
