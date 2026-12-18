# Native scientific worker

Use `sprezzatura worker --root DIRECTORY --assignment FILE` to execute one
staged scientific job. The worker calls the same C++ functions as the
[CLI](../tutorials/native-workflow.md). It never launches a subprocess or an interpreter.
It accepts CPU workflows and frozen model products. It exposes no shell,
assignment environment overrides, downloads or inference.

## Optional CUDA field solver

CPU is the default. On a private host the supervisor can authorize one
field library. Set `WF_CUDA_LIBRARY` to the canonical absolute path of a
regular file outside the queue, without symbolic links or additional
hard links. Keep the library and its ancestors immutable to users and jobs.
Set `STUDIO_ENGINE_CUDA_SHA256` to its reviewed lowercase SHA-256 in both
the API and worker environments. Restrict device visibility to the reserved
GPU before launching the worker.

Only isolated `run`, `resume` and `verify` assignments with
`workspace_only: true` can carry `cuda_sha256`. The assignment, environment,
file digest and successful completion identify the same library. The worker
checks that digest before and after processing. Use a resident FP64 PCG
solver with Jacobi and `device: "cuda:0"`. The first visible device is the
only selectable device. CPU fallback, CUDA SLIM and external execution
providers are disabled on this queue. Run the [hardware check](../tutorials/native-gpu.md)
before using it with real data.

## First attempt

Use a dedicated local root. Keep the root, ancestors, mounts, inputs
and workspaces under the supervisor's exclusive control. Keep inputs
unchanged throughout execution. Allow only the documented stop requests
and queue operations during a run. The example uses a fresh `queue`
directory and the Linux `sha256sum` utility. To test the queue instead,
stop before the last command and follow [Private local queue](#private-local-queue).

```sh
mkdir -m 700 queue
sprezzatura demo --output queue/experiment
binary=$(sha256sum "$(command -v sprezzatura)" | cut -d' ' -f1)
recipe=$(sha256sum queue/experiment/recipe.json | cut -d' ' -f1)
cat > queue/first.json <<EOF
{
  "schema": "sprezzatura-attempt-v1",
  "attempt_id": "local-1",
  "workspace": "experiment",
  "output_path": "product",
  "binary_sha256": "$binary",
  "config_sha256": "$recipe",
  "argv": ["sprezzatura", "run", "--config", "recipe.json", "--output", "product"]
}
EOF
sprezzatura worker --root queue --assignment first.json
```

### Assignment format

Supply one JSON object of at most 1 MiB. Set `schema` to
`sprezzatura-attempt-v1`.
Use a regular, single-link file. Omit `env` or use an empty object.
The worker rejects unknown fields and options. Supply each required
digest as 64 lowercase hexadecimal SHA-256 digits.

| Field | Meaning |
| --- | --- |
| `attempt_id` | Use 1 to 128 ASCII letters, digits, dots, underscores or hyphens. Queue names have an additional restriction below. |
| `workspace` | Existing directory. The worker resolves this path and the assignment path from the root. |
| `output_path` | Direct child of the workspace. It must resolve to the same path as `--output`. |
| `argv` | Array of 4 to 64 nonempty strings. Each string holds at most 8,192 bytes without CR, LF or NUL. Pass each command, subcommand, flag and value separately. |
| `binary_sha256` | Lowercase hexadecimal SHA-256 of the executing file. |
| `config_sha256` | Digest of the config bytes. Supply this digest exactly when `--config` is present. |
| `source_sha256` | Digest of the inner source recipe. Supply this digest exactly for `scroll run`. |
| `manifest_sha256` | Digest of the workspace manifest bytes. Supply this digest exactly when the output exists. |

The worker resolves argument paths from the workspace. Recipes resolve
their own inputs. Absolute paths inside the root are valid. Do not use
parent traversal, symbolic links, hard-linked inputs or special files.
The supervisor controls authenticity, quotas, isolation and concurrent
access. The worker checks digests and paths. These checks cannot isolate
a job from another writer with access to the same files.

## Reopening and cancellation

For `run`, `prepared build` and `scroll merge`, choose an unused output.
For `resume`, `verify`, their prepared variants, `scroll verify` and
`cancel`, use an existing output. Other batch operations can create or
reopen their own outputs.

For an existing output, use the manifest digest from the last trusted
completion or pause record. The worker checks the manifest and executable.
For resume, it checks the stored recipe and sources. A supplied prepared
config must match the saved base and recipe. Repeating a completed batch
checks its recorded results. For `--chunk`, use an integer from 1 to
65,536. Use absolute session budgets as in the [workflow guide](../tutorials/native-workflow.md).

| Accepted argv after the executable name | Arguments beyond the required output | Manifest |
| --- | --- | --- |
| `run` | `--config FILE`, optional `--iterations N` and `--until STAGE` | RUN.json |
| `resume` | Optional `--iterations N` and `--until STAGE` | RUN.json |
| `verify` | Optional `--chunk N` | RUN.json |
| `prepared build`, `prepared resume`, `prepared verify` | `--engine native`, config required on build and checked if given on reopen. Use `--native-iterations N` on build or resume, `--chunk N` on verify | RUN.json |
| `sheets` | `--config FILE`, optional `--iterations N` | SHEETS.json |
| `scroll tiles` | `--config FILE`, optional `--iterations N` | SCROLL.json |
| `scroll verify` | Optional `--chunk N` | SCROLL.json |
| `scroll verify` | `--config FILE` with the [original sweep recipe](../guides/field/native-sweeps.md#verify-a-sweep-workspace) | receipt.json |
| `scroll merge` | `--config FILE` | RUN.json |
| `scroll prepare` | `--config FILE` | PREPARE.json |
| `scroll solve` | `--config FILE`, optional `--sweeps N` and `--keep-sweeps K` | receipt.json |
| `scroll run` | `--config FILE`, optional `--sweeps N` | VOLUME.json |
| `cancel` | No other arguments | Any manifest above |

To request a stop, issue a separate assignment with
`["sprezzatura","cancel","--output","product"]` and the manifest digest.
If the first attempt is still active, the supervisor can hash its
published manifest or send SIGTERM directly to its process. Cancellation
creates a private `STOP` file without replacing an existing file. Repeated
requests are safe. `STOP_REQUESTED` acknowledges the request. A running
workflow checks the request at its next supported checkpoint. Remove the marker after
the active process exits before resuming. The supervisor can also request
a stop for all jobs in a workspace via `workspace/STOP`.

## Completion and service boundaries

For a normal return, the worker writes one `sprezzatura-completion-v1`
JSON record to stdout. It includes `attempt_id`, `assignment_sha256`,
`manifest_sha256`, `process_identity`, `killed`, `stop_requested`,
`exit_code` and the native `result`. Hash the original assignment bytes.
For `process_identity.argv_sha256`, join the original tokens with NUL
bytes and omit a trailing separator. `process_identity.binary_sha256`
identifies the executable.

| Code | Direct assignment outcome |
| --- | --- |
| 0 | Completion or acknowledged cancellation |
| 1 | Rejection or execution failure. Read stderr. A completion record can be absent. |
| 3 | Paused with a completion record |
| 4 | Scroll audit outside tolerance |

Check the process return code even after receiving a record. For a caught
SIGINT or SIGTERM, result emission returns 128 plus the signal number.
The record still describes the workflow outcome. A stop flag alone gives
no final status. If execution fails after dispatch, inspect the workspace
for committed stages before retrying. The worker rechecks the assignment
and any config and inner source recipe digests after execution.

The attempt uses the Web UI worker's `attempt_id`, `workspace`,
`output_path` and tokenized `argv` conventions. `winding-field` is accepted
as a logical executable name only for the three native prepared operations.
Existing Web UI claims include credentials, runtime locks, mount policies
and other service metadata. They cannot be submitted directly. The
existing launcher still enforces its own pinned container policy and owns
registration, heartbeat, attempt fencing, logs, termination and publication.
This local adapter covers scientific computation only.

## Private local queue

Use a dedicated direct child of the worker root for a local queue. Relative
queue names resolve from the root. Use an operator-owned local filesystem
supporting exclusive rename, directory synchronization and advisory locks.
Use the worker account to own the root, queue and managed directories.
Set their mode to 0700. The worker creates the queue and managed
directories if absent. Put workspaces below the root, outside the queue.

The worker writes `runtime.json` under the queue lease. The
`sprezzatura-queue-runtime-v1` record contains `binary_sha256` and
`catalogue_sha256`. The SDK checks both before submission. A stopped
consumer leaves its last identity on disk. Readiness also checks the lease.
The SDK rejects duplicate JSON members and nonfinite numbers in receipts.
The SDK serializes submissions with an exclusive advisory lock on the
run directory. It rechecks the current receipt before a continuation and
publishes with exclusive rename. After a host crash, reconcile the
current attempt with the queue before issuing another request.

Use these commands instead of the direct assignment in the first example.
Start with an unused `product` path. The initial empty poll creates the
directories. The second poll claims the staged assignment.

```sh
umask 077
sprezzatura worker --root queue --queue pending --once
inbox=queue/pending/inbox
stage=$(mktemp "$inbox/.submit-XXXXXXXX")
cat queue/first.json > "$stage"
sync -f "$stage"
mv -n "$stage" "$inbox/local-1.json"
test ! -e "$stage" || exit 1
sync -f "$inbox"
sprezzatura worker --root queue --queue pending --once
cat queue/pending/results/local-1/result.json
```

1. Stage the assignment under a hidden name in `inbox`. Use a regular
   file with mode 0600, one link and the worker account as owner.
2. Sync the file. Publish it as `ID.json` without replacement.
   Use the `attempt_id` as the ID. Reserve leading dots for staging.
3. Sync the inbox. Never reuse a published ID in this queue.

Never alter claims, results or events. Unsafe entries and duplicate IDs
stop the consumer with a diagnostic. Inspect the inbox entry before restarting.

Omit `--once` to poll continuously. A single process holds the queue lock
throughout startup recovery and execution. It sorts each visible batch by ID
without the `.json` suffix. It processes one job at a time. Queued jobs
use the same assignment checks, digests, device restrictions and stop
checkpoints.

| Path under the queue | Meaning |
| --- | --- |
| `inbox/ID.json` | Published, unclaimed assignment |
| `claimed/ID.json` | Original assignment, moved and synced before dispatch |
| `events/ID/event.json` | Atomic claim receipt binding the assignment digest |
| `results/ID/event.json` | Terminal status, exit code and SHA-256 of the result file |
| `results/ID/result.json` | One-shot completion record or bounded failure diagnostic |
| `rejected/NAME/` | An inbox entry that was never claimed, with `event.json` giving the reason and the moved `entry` |

Both terminal files become visible together by exclusive directory rename.
A single poll prints the terminal `sprezzatura-queue-event-v1` event for
one attempt or one reconciliation. Continuous mode saves individual
results and continues after job failures. An inbox entry with an invalid
name, a link, a mode other than 0600, more than one MiB or a reused ID
moves to `rejected/` with its reason, and polling continues. Queue
integrity and publication errors stop the process. An exit code of 1 alone cannot distinguish a
job failure from a queue error. Check stderr and the terminal directory.

| Single poll outcome | Code | Supervisor action |
| --- | --- | --- |
| `IDLE` or `STOPPED` | 0 | Check the inbox or the stop marker. Neither result closes an attempt. |
| `SUCCEEDED` | 0 | Read the completion. A cancellation acknowledgment only confirms the request. |
| `FAILED` | 1 | Read the diagnostic in `result.json`. Inspect the workspace for changes. |
| `PAUSED` | 3 | Check the manifest and stop markers before resuming. |
| `AUDIT_FAILED` | 4 | Inspect the scroll residual and tolerance. |
| `RECONCILIATION_REQUIRED` | 5 | Follow interruption recovery below. |
| `REJECTED` | 6 | Read `rejected/NAME/event.json`. Fix the entry and publish it again. |

### Recover an interrupted queue

Studio stores the assignment digest and workspace in a `native-publication-v1`
record before the SDK publishes the assignment. Startup, scheduler ticks
and request retries reconcile committed records. After a submission error,
retry the same request with its original idempotency key. Without a key,
inspect the project audit first. A lost commit acknowledgement can leave
hidden staging even when the transaction did not commit.

The SDK locks the run directory and checks the previous attempt before
publishing. It verifies an existing assignment or claim without recreating
it. Studio retains conflicting records for inspection and logs their IDs.
An operator can investigate one conflict while other projects continue.

The SDK also reports `RECONCILIATION_REQUIRED` when the producer saved
`current.json` but the attempt has no visible assignment, claim, rejection
or result. This status has no worker exit code. Stop producers and inspect
the project audit and idempotency records before issuing another attempt.
Preserve hidden files for diagnosis. Never move them into the live queue.

At startup the worker checks retained claim and result digests. A claim
without a terminal directory may have changed scientific output before an
interruption. Recovery publishes `RECONCILIATION_REQUIRED` for that ID and
never replays the assignment. A missing initial claim event is recorded as
`RECOVERED` if no terminal directory exists. A terminal directory without
its claim event indicates inconsistent history. The worker stops.

1. Inspect the workspace. Verify its manifest and review durable progress.
2. If the workspace supports recovery, submit a new attempt with a fresh
   ID and the verified manifest digest. Use the appropriate resume or
   batch command.
3. Retain the entire queue history together. The worker ignores hidden
   staging directories left by an abrupt stop.

Create `queue/pending/STOP` to request a checkpoint stop and end polling.
The marker persists until the operator removes it. Use the direct
`--assignment` cancellation above to stop only the active workflow. A
queued cancellation waits its turn behind the active job.

## Web UI compatibility

The local queue has no network transport. The [Studio API](../guides/studio/architecture.md)
and native worker share a private filesystem. Studio uses the SDK to
validate assignments and published results. Use the [runbook](../guides/studio/runbook.md)
to check runtime identity and consumer readiness. Local queue events alone
cannot authorize updates to a project. The former CLI image deployment is
preserved in the [historical comparison](../migration/studio.md).
