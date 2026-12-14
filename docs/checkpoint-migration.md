# Migrating a scientific block checkpoint

Use `sprezzatura migrate` to import a complete, stopped CPU sweep into a new
native run. The operation preserves the decoded field, observation support and
hard anchors. The solver starts a fresh trajectory at cursor zero. Historical
sweeps, convergence claims and Krylov vectors belong to the old solver. Normal
resume continues to enforce its exact implementation identity.

Install matching CLI, Core and SDK wheels, the native executable and the CPU
library. Stop writers and supervisors first. Keep the old environment,
configuration, external arrays and hashes. Use private directories on a local
filesystem with advisory locks and atomic rename. The destination must be new
and outside the source. `RECIPE` is the **exact file recorded by RUN.json**
in `config_path`. For CLI runs this can be a saved request containing resolved
overrides. Use a trusted copy of the recorded recipe and verify its SHA-256.
`PIN` is the SHA-256 of the stopped `CHECKPOINT.json` from trusted storage.
Migration can compute the digest locally when the pin is omitted. A locally
computed checksum alone cannot authenticate an untrusted writer.

## Continue with the native scientific block solver

```sh
sprezzatura migrate "$RECIPE" "$OLD" "$NEW" --checkpoint-sha256 "$PIN"
python -m winding_field prepared resume --output "$NEW/field"
python -m winding_field prepared verify --output "$NEW/field"
```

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
sprezzatura --spill-rows migrate "$RECIPE" "$OLD" "$NEW_ROWS" \
  --target prepared --checkpoint-sha256 "$PIN"
python -m winding_field prepared resume --engine native --native-spill-rows \
  --config "$NEW_ROWS/recipe.json" --output "$NEW_ROWS/field" --native-iterations 128
python -m winding_field prepared verify --engine native --native-spill-rows \
  --config "$NEW_ROWS/recipe.json" --output "$NEW_ROWS/field"
```

This path requires an equivalent CPU float64 [prepared problem](sdk.md).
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
The migrator checks exact decoded values, recomputes both global residuals,
requires zero fixed-value error, and compares the residual and RHS norms
with relative tolerance 1e-10 and absolute tolerance 1e-12. It rechecks the
inputs, implementation and original generation under the source lease before
publishing the tree. Reserve space for both outputs, the rollback payloads
and scratch storage for a float64 field and the optional native seed.
`--spill-rows` controls the standalone solve. Reading the legacy scientific
recipe still needs the original resident constraint representation.

## Roll back

The source is unchanged and can be resumed in its originating environment.
To recover a disposable copy after either trajectory has advanced, use the
original trusted checkpoint pin and a third new directory.

```sh
sprezzatura rollback "$NEW" "$RESTORED" --checkpoint-sha256 "$PIN"
```

The command verifies and restores the published manifest, RUN record and
referenced chunks byte for byte. It creates an empty writer lock. Runtime
logs, derived products and stale generations are outside this snapshot.
Keep the original external arrays and recipe at their recorded paths.
For a saved request tied to the old output name, use the original Python
environment's `verify_field(RECIPE, RESTORED)` and
`run_field(RECIPE, RESTORED, resume=True)` from
`winding_field.field_workflow` on the copy.

The SDK entry points are `sprezzatura.migration.migrate(recipe, source,
destination, target="blocks", checkpoint_sha256=pin)` and
`sprezzatura.migration.rollback(migration, destination, checkpoint_sha256=pin)`.
The returned migration receipt records the verified initial generation.
After resume, consult the current checkpoint for progress.
