# Recovery and rollback

Stop all writers before snapshot or recovery. Use private copies on a trusted
host. Keep each copy with its original binary or image digest, inputs and
receipts. Restoring source alone cannot recover a running session.

## Recover the P02 source

Preserve the current checkout. Use a full Git clone and an unused worktree
path. The GitHub clone and the original bundle have different commit IDs.
Both commits have the same root tree pinned as `snapshot_tree` in
[import.json](../../provenance/import.json).

1. In a full GitHub clone, run `git worktree add --detach ../sp-import 83ebab5daced5f7d63dacfbe1218f7d8d579906c`.
   For the original bundle, substitute commit `6413a51647ddc15fd644cb1b91fb347265f32d90`.
2. Compare `git -C ../sp-import rev-parse HEAD^{tree}` with `snapshot_tree`.
3. Check each imported tree against [sources.lock.json](../../provenance/sources.lock.json).

```sh
git -C ../sp-import rev-parse HEAD:components/core
git -C ../sp-import rev-parse HEAD:components/cli
git -C ../sp-import rev-parse HEAD:studio
```

If the trees match, this checkout supplies the original software and its historical pins.

## Replay the repository layout migration

The [layout decision](../adr/0010-repository-layout.md) records a one-time migration.
Git preserves the [rename tool](https://github.com/LimeGS/sprezzatura/blob/c5ec3d119280508e00774d982c7fabbbadad0b45/tools/repo/moves.py)
and its [path map](../../records/path-moves.csv). The documentation build reads the map directly.

To inspect the proposed renames, use a full clone and an unused worktree path.
Run these commands from the repository root:

```sh
git worktree add --detach ../sp-layout 70c80b7fbfec4f7c17013b41d7ba3f608154e5b1
pin=c5ec3d119280508e00774d982c7fabbbadad0b45
git show "$pin:tools/repo/moves.py" > ../sp-layout/replay.py
git show "$pin:records/path-moves.csv" > ../sp-layout/replay.csv
python3.12 ../sp-layout/replay.py --map ../sp-layout/replay.csv --git-mv
```

This dry run leaves the tracked files unchanged. Use `--help` to inspect the rewrite options.
Review each phase before applying any changes in the disposable worktree.

## Select the recovery path

For a complete prepared CPU block sweep, use the
[checkpoint archive and rollback procedure](../guides/field/checkpoint-migration.md).
Historical conversion to a new native trajectory is unavailable; preserve a
byte-exact rollback generation with the SDK. Never point a standalone solver
directly at a historical scientific directory.
For a trusted, stopped pilot run make a private copy, retain the known-good
generation ID and exact binary, and follow [native recovery](../ref/native.md).
The test restored a paused CURRENT on a copy of a completed session.
It verified the paused field and resumed the session.
It compared CURRENT and the published result with the original. A checksum cannot authenticate an untrusted writer.

To start a separate prepared trajectory from a saved generation, use
[native restart](../ref/native.md#start-a-new-session-from-a-saved-generation).
The new build verifies the selected field and resets the solver cursor.
Retain the original directory and its executable for exact rollback.

For Studio, retain database, managed files, receipt versions and image digests
together. Run the original backup and restore-test in an isolated deployment
before attempting an upgrade. Do not auto-relaunch lost attempts. Production
recovery, old CT checkpoints and real-volume migration remain unqualified.

## Disposable database recovery

1. Stop all writers for the entire coordinated snapshot and recovery.
2. Set `STUDIO_DATA_ROOT` for the managed files. Set `STUDIO_DATABASE_URL` for the database.
3. In the isolated Studio checkout, run `make backup`.
4. Check the selected archive before running `make restore-test`.
   The target selects the newest timestamped archive by name.
5. To select a specific archive, run `.venv/bin/python tools/restore_test.py "$ARCHIVE"` from Studio.
6. Compare schema, row data, migration head and managed file hashes before switching any clients.

For PostgreSQL, install `pg_dump` and `psql`. Percent-encode reserved characters
in credentials. Keep secrets out of command arguments and logs. Prefer a
private passfile. The backup command converts the psycopg dialect to libpq
syntax and rejects an empty dump. For PostgreSQL, `restore-test` verifies
the archive contents without importing the database. Restore the extracted
`database/studio.sql` using `psql` with `ON_ERROR_STOP` in a fresh isolated database.

For SQLite, the restore test also requires `PRAGMA integrity_check` to return
`ok` and checks the required tables. Missing or corrupt payloads fail validation.

The historical private delivery under `evidence/postgres/hardened` records a synthetic restore,
including schema/data comparisons and physical checksum verification. The old
source checkout needs a libpq URL override just for backup. For SQLite the
restore-test also ran integrity_check and checked required tables. Corruption
of the synthetic payload was rejected. No live database was restored.

## CUDA SLIM and historical UV runs

Record the originating CLI revision, solver recipe and dependency versions
alongside the stopped run and any image or binary hashes. In the resident
CUDA exporter the first flattening step records the runtime in
`surfaces/CUDA-SLIM.json`. Later flattening checks it before reusing UVs.
Keep this file together with the rest of the export and journal. A mesh-only
run can resume to flattening when its original recipe can bind a compatible GPU.

The CLI changed the workflow compatibility epoch of `surfaces` from 1 to 2.
The `mesh` and `flatten` epochs remain at 1. An older run with pending
`surfaces` may therefore be refused even if its mesh is complete. Preserve
that refusal and its receipt. For recovery, use a copy of the stopped run,
the originating CLI and its actual runtime. Keep any historical Flatboi
receipts with the frozen input. The integrated product excludes the old
launcher and binary. A backend override cannot migrate an existing run.
For CUDA SLIM processing of the same data, create a fresh output and keep the
existing checked products available until both outputs have been compared.

## Integrated checkpoint

Stop writers first. Preserve the input, binary, hashes, CURRENT pointer,
referenced generations and the complete workspace on a private copy. For a
source rollback to the historical candidate below, use a new checkout.
Confirm the commit exists in your clone. Set `INPUT` to the original row
problem and `COPY` to the stopped workspace copy before verification.

```sh
git worktree add --detach ../sp-prior 20080768df917c9a6901d37308088cfd24a6523a
```

A source rollback does not migrate a session. Keep the matching executable for
each generation. For WFSCHWARZ1, verify the copy with the original width before
resuming. Use the width recorded for that run in place of 4.

```sh
sprezzatura-native --block-size 4 verify "$INPUT" "$COPY"
```

An incomplete verified iterate returns 2. Check the receipt and retained
generation identity before resuming. Keep older PCG workspaces separate.
Disable administrative dispatch on older Studio versions that lack the
requeue and experiment guards.

## Guarded execution

The historical private delivery includes the preceding `3343ea1` Linux executable under
`evidence/guarded`. The upgrade check creates test directories with the coupled fixture.
It duplicates each two-step session and resumes only the copy with the guarded executable.
It requires final generations identical in bytes to those from the preceding executable. It then restores the earlier generation in
the copy. This covers PCG and width-four Schwarz on this fixture and platform.
It gives no interchange guarantee for Python BlockStore or other architectures.
On an interrupted notification, read a snapshot before requesting an absolute
target. A failed event channel may leave a successful publication in CURRENT.
