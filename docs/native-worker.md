# Native scientific worker

Use `sprezzatura worker --root DIRECTORY --assignment FILE` to execute one
staged scientific job. The worker calls the same C++ functions as the
[CLI](native-workflow.md). It never launches a subprocess or an interpreter.
It accepts CPU workflows and frozen model products. It exposes no shell,
environment overrides, downloads, inference or CUDA plugin loading.

## First attempt

The supervisor chooses a private root, places the job inside it and keeps
the root, ancestors, inputs and workspaces under exclusive control. A local
example uses a fresh `queue` directory.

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

The maximum assignment size is 1 MiB. Paths to the assignment and
workspace resolve relative to the root. Argument paths resolve relative
to the workspace. Recipes resolve their own inputs. Absolute paths inside
the root are valid. The output must be a direct child of the workspace
and match `--output`. Path traversal, symbolic links, linked files,
special files and unknown options are rejected. Only empty `env` objects
are permitted. The supervisor is responsible for authenticity, resource
quotas, isolation and avoiding concurrent changes to files and paths.
The worker checks digests and private filesystem boundaries. It provides
no sandbox against local actors who can mutate those files.

## Reopening and cancellation

On any existing output, supply `manifest_sha256` from the original
completion or pause record. It binds the request to that run's manifest
and executable. The worker checks the stored recipe and sources before
resuming. It checks every supplied config against `config_sha256`.
`scroll run` also requires `source_sha256` for the volume's inner source
recipe. Repeating a completed batch checks its recorded results.

| Accepted argv after the executable name | Arguments beyond the required output | Manifest |
| --- | --- | --- |
| `run` | `--config FILE`, optional `--iterations N` and `--until STAGE` | RUN.json |
| `resume` | Optional `--iterations N` and `--until STAGE` | RUN.json |
| `verify` | Optional `--chunk N` | RUN.json |
| `prepared build`, `prepared resume`, `prepared verify` | `--engine native`, config required on build and checked if given on reopen. Use `--native-iterations N` on build or resume, `--chunk N` on verify | RUN.json |
| `sheets` | `--config FILE`, optional `--iterations N` | SHEETS.json |
| `scroll tiles` | `--config FILE`, optional `--iterations N` | SCROLL.json |
| `scroll verify` | Optional `--chunk N` | SCROLL.json |
| `scroll merge` | `--config FILE` | RUN.json |
| `scroll prepare` | `--config FILE` | PREPARE.json |
| `scroll solve` | `--config FILE`, optional `--sweeps N` | receipt.json |
| `scroll run` | `--config FILE`, optional `--sweeps N` | VOLUME.json |
| `cancel` | No other arguments | Any manifest above |

To stop an active job issue a separate assignment with
`["sprezzatura","cancel","--output","product"]` and the manifest digest.
If the first attempt is still active, the supervisor can hash its
published manifest or send SIGTERM directly to its process. Cancellation
creates a private `STOP` file without replacing an existing file. Repeated
requests are safe. `STOP_REQUESTED` acknowledges the request. A running
workflow stops at the next supported checkpoint. Remove the marker after
the active process exits before resuming. The supervisor can also request
a stop for all jobs in a workspace via `workspace/STOP`.

## Completion and service boundaries

The worker writes one JSON record to stdout with `attempt_id`, hash of
the original assignment, executable and NUL-delimited argv hashes,
manifest digest, stop flag, exit code and the native `result`. Code 0
means completion or an acknowledged cancellation, 3 means paused, and
4 means a scroll audit exceeded tolerance. Rejections and engine failures
use stderr and code 1. A caught termination signal takes precedence over
the normal process return code. A supervisor must check that return code.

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
The root and queue directories must be owned by the worker account with
mode 0700. The worker creates the queue and its managed directories.
Keep workspaces outside the queue.

For the first example above, use the following commands **before** running
the one-shot command. The initial empty poll creates the directories.
The second poll claims the staged assignment.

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

The producer stages a regular 0600 file with no links under a hidden name,
syncs it and publishes it under a unique `ID.json` without replacement.
The ID must equal `attempt_id`. Use 1 to 128 ASCII letters, digits, dots,
underscores or hyphens. Leading dots are reserved for unpublished files.
Each ID is permanent within this queue. Never alter claims, results or
events. Unsafe entries and duplicate IDs stop the consumer with a diagnostic.
Inspect the relevant inbox entry before restarting.

Omit `--once` to poll continuously. A single process holds the queue lock
throughout startup recovery and execution. It processes each visible batch
in filename order, one job at a time. The same assignment checks, digests,
CPU restrictions and stop checkpoints apply to queued jobs.

| Path under the queue | Meaning |
| --- | --- |
| `inbox/ID.json` | Published, unclaimed assignment |
| `claimed/ID.json` | Original assignment, moved and synced before dispatch |
| `events/ID/event.json` | Atomic claim receipt binding the assignment digest |
| `results/ID/event.json` | Terminal status, exit code and SHA-256 of the result file |
| `results/ID/result.json` | One-shot completion record or bounded failure diagnostic |

Both terminal files become visible together by exclusive directory rename.
A single poll prints its terminal event and returns 0 for `SUCCEEDED`,
1 for `FAILED`, 3 for `PAUSED`, 4 for `AUDIT_FAILED` or 5 for
`RECONCILIATION_REQUIRED`. An empty poll reports `IDLE` and returns 0.
Continuous mode saves each individual result and keeps polling through job
failures. Queue integrity and publication errors stop the process.

At startup the worker checks retained claim and result digests. A claim
without a terminal directory may have changed scientific output before an
interruption. Recovery publishes `RECONCILIATION_REQUIRED` for that ID and
never replays the assignment. A missing initial claim event is recorded as
`RECOVERED`. Inspect the workspace and verify its manifest before submitting
a separate, freshly pinned resume attempt with a new ID. Retain the entire
queue history together. Hidden staging directories left by an abrupt stop
are ignored.

Create `queue/pending/STOP` to request a checkpoint stop and end polling.
The marker persists until the operator removes it. Use the direct
`--assignment` cancellation above to stop only the active workflow. A
queued cancellation waits its turn behind the active job.

## Web UI compatibility

The local queue has no network transport. The current Web UI contracts
require additional coordination before direct registration can be enabled.

- [Registration and claim](../studio/services/api/studio_api/services/worker_service.py)
  check the locked runtime identity and CLI image. Claiming selects the
  oldest queued run without filtering by supported operation. A local
  consumer could take a run it cannot execute.
- [The launcher](../studio/services/worker/studio_worker/launcher.py)
  requires a pinned container image, isolated networking, restricted
  privileges and read-only prepared mounts. The prepared entry point uses
  a pinned Python verifier inside the container.
- [The observer](../studio/packages/adapters/studio_adapters/native.py)
  checks the UI-specific `native-source.json`, runtime implementation
  identity, checkpoint generation and publication descriptors. The C++
  queue publishes independent scientific workflow manifests.

The existing service remains responsible for authenticated registration,
heartbeats, remote cancellation, fencing and UI publication. Local queue
events carry no authority to update remote runs.
