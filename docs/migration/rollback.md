# Recovery and rollback

Preserve the current checkout. In a full GitHub clone, restore P02 with
`git worktree add --detach ../sp-import 83ebab5daced5f7d63dacfbe1218f7d8d579906c`.
In the original bundle use `6413a51647ddc15fd644cb1b91fb347265f32d90` instead.
Both commits have the same root tree pinned in `provenance/import.json` as
`snapshot_tree`. Check it with `git -C ../sp-import rev-parse HEAD^{tree}` before use.
Verify each imported tree with `git rev-parse HEAD:components/core`,
`git rev-parse HEAD:components/cli` and `git rev-parse HEAD:studio` in that worktree.
Compare against provenance/sources.lock.json. The original software and its
historical pins remain available in that checkout. This recovers source only.

For a complete prepared CPU block sweep, use the
[verified checkpoint migration](../checkpoint-migration.md) to start a
new native trajectory and preserve a byte-exact rollback generation. Never
point a standalone solver directly at a historical scientific directory.
For a trusted, stopped pilot run make a private copy, retain the known-good
generation ID and exact binary, and follow [native recovery](../native.md).
The tested procedure restored a paused CURRENT on a copy of a completed
session, verified the paused field, resumed it and compared CURRENT and the
published result with the original. A checksum cannot authenticate an untrusted writer.

For Studio, retain database, managed files, receipt versions and image digests
together. Run the original backup and restore-test in an isolated deployment
before attempting an upgrade. Do not auto-relaunch lost attempts. Production
recovery, old CT checkpoints and real-volume migration remain unqualified.

## Disposable database recovery

For PostgreSQL, use the Studio environment variable for the connection and
percent-encode reserved characters in credentials. The backup command converts
the psycopg dialect to libpq syntax. Keep secrets out of command arguments and
logs. Use a private passfile when possible. Empty dumps are rejected. A passing
restore-test for PostgreSQL checks archive hashes only. Restore the extracted
database/studio.sql using psql with ON_ERROR_STOP in a fresh isolated database.
Compare schema, row data, migration head and managed file hashes before switching
any clients. Keep all writers stopped during coordinated snapshots and recovery.
The delivered evidence/postgres/hardened directory records a synthetic restore,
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
source rollback to the preceding candidate use a new checkout.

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

The private delivery includes the preceding 3343ea1 Linux executable under
evidence/guarded. Its upgrade check creates new test directories using the
coupled fixture, duplicates each two-step session, resumes only that copy
with the guarded executable, and verifies byte-identical final generations
against the preceding executable. It then restores the earlier generation in
the copy. This covers PCG and width-four Schwarz on this fixture and platform.
It gives no interchange guarantee for Python BlockStore or other architectures.
On an interrupted notification, read a snapshot before requesting an absolute
target. A failed event channel may leave a successful publication in CURRENT.
