# Native scientific worker

Use `sprezzatura worker --root DIRECTORY --assignment FILE` to execute one
staged scientific job. The worker calls the same C++ functions as the
[CLI](../tutorials/native-workflow.md). Direct assignments accept CPU
workflows and frozen model products. They cannot run inference or fetch data.
The [private queue](#private-local-queue) supports separate administrative
controls for these operations. Neither mode accepts shell commands or
assignment environment overrides.

## Optional CUDA field solver

CPU is the default. On a private host the supervisor can authorize one
field library. Select a regular file outside the queue. Do not use symbolic links or additional hard links.

Set `WF_CUDA_LIBRARY` to the canonical absolute path of that file. Keep the library and its ancestors immutable to users and jobs.
Set `STUDIO_ENGINE_CUDA_SHA256` to its reviewed lowercase SHA-256 in both
the API and worker environments. Restrict device visibility to the reserved
GPU before launching the worker.

If the supervisor sets this pin, the queue consumer checks the path and file identity at startup.
It also tests the FP64 solver with a two-node equation on device 0. It records `cuda_probe_sha256` on success and `null` otherwise.
The SDK requires a matching probe before a CUDA field submission or
continuation. An attempt that stops after preparation can stage inputs
without running the field solver. The consumer rechecks the assigned
digest on each attempt.

Only isolated `run`, `verify`, `resume`, `reconstruct` and `benchmark`
assignments with `workspace_only: true` can carry `cuda_sha256`. The
assignment, environment, file digest and successful completion identify the
same library. The worker checks that digest before and after processing. Use
a resident FP64 PCG solver (`mode: "resident"`, `device: "cuda:0"`,
`method: "pcg"`, `dtype: "float64"`) with either `jacobi` or `geometric` as
the `preconditioner`.

The first visible device is the only selectable field device. CPU fallback is
disabled. Run the [hardware check](../tutorials/native-gpu.md) before using
it with real data.

### Optional GPU surface and cuDSS plugins

On the same host, the supervisor can authorize two optional GPU surface and
flattening libraries outside the queue root. Use a regular file with one hard
link and no symbolic links for each library, and keep its ancestors immutable
to users and jobs.

- For GPU surface extraction and flattening (`surface_cuda_sha256`), set
  `WF_SURFACE_CUDA_LIBRARY` to the canonical absolute path and
  `STUDIO_ENGINE_SURFACE_CUDA_SHA256` to its lowercase SHA-256 digest. At
  startup the queue consumer probes device 0 and records
  `surface_cuda_probe_sha256` in `runtime.json` alongside
  `policy.surface_cuda_sha256`.
- For cuDSS SLIM flattening (`cudss_sha256`), set `WF_SLIM_LIBRARY` to the
  canonical absolute path and `STUDIO_ENGINE_CUDSS_SHA256` to its lowercase
  SHA-256 digest. The queue consumer records `policy.cudss_sha256` in
  `runtime.json`.

Only isolated `run`, `verify`, `resume`, `sheets`, `extract-sheet`,
`reconstruct` and `benchmark` assignments with `workspace_only: true` can
carry `surface_cuda_sha256` or `cudss_sha256`. The worker verifies each
authorized library digest before and after processing and echoes the digest
in the completion record. Recipes that reference `surface_cuda` or `cudss`
must match the authorized digest, and `cuda-slim` flattening requires either
`cudss_sha256` or `surface_cuda_sha256`.

## First attempt

Use a dedicated local root. Keep the root, ancestors, mounts, inputs
and workspaces under the supervisor's exclusive control. Keep inputs
unchanged throughout execution. Allow only the documented stop requests
and queue operations during a run. The example uses a new `queue`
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
| `schema` | Required string. Must be `sprezzatura-attempt-v1`. |
| `attempt_id` | Use 1 to 128 ASCII letters, digits, dots, underscores or hyphens. Queue names have an additional restriction below. |
| `workspace` | Existing directory. The worker resolves this path and the assignment path from the root. |
| `output_path` | Direct child of the workspace. It must resolve to the same path as `--output`. |
| `argv` | Array of 4 to 64 nonempty strings. Each string holds at most 8,192 bytes without CR, LF or NUL. Use one string for each command, subcommand, flag and value. `argv[0]` must always be `sprezzatura`. |
| `binary_sha256` | Lowercase hexadecimal SHA-256 of the executing file. |
| `config_sha256` | Digest of the config bytes. Supply this digest exactly when `--config` is present. |
| `source_sha256` | Digest of the inner source recipe. Supply this digest exactly for `scroll run`. |
| `manifest_sha256` | Digest of the workspace manifest bytes. Supply this digest exactly when the output exists. |
| `env` | Optional empty JSON object (`{}`). Non-empty environment overrides are rejected. |
| `workspace_only` | Optional boolean. When `true`, confines all input and output paths to the workspace directory. Required for GPU plugins, project operations, inference and `fetch-zarr`. |
| `cuda_sha256` | Optional digest of the pinned `WF_CUDA_LIBRARY` plugin. Allowed only with `workspace_only: true` on `run`, `verify`, `resume`, `reconstruct` and `benchmark`. |
| `surface_cuda_sha256` | Optional digest of the pinned `WF_SURFACE_CUDA_LIBRARY` plugin. Allowed only with `workspace_only: true` on `run`, `verify`, `resume`, `sheets`, `extract-sheet`, `reconstruct` and `benchmark`. |
| `cudss_sha256` | Optional digest of the pinned `WF_SLIM_LIBRARY` cuDSS plugin. Allowed only with `workspace_only: true` on `run`, `verify`, `resume`, `sheets`, `extract-sheet`, `reconstruct` and `benchmark`. |
| `provider_sha256` | Digest of the pinned `SPREZZATURA_PROVIDER` executable. Required for private-queue inference (`infer`, `infer-tiles`, `fibres`, `winding`) with `workspace_only: true`; rejected on other operations. |
| `checkpoint_sha256` | Digest of the approved model checkpoint. Allowed only for private-queue inference operations; rejected on other operations. |
| `precision_profile_sha256` | Optional digest of the precision profile document. Allowed only for private-queue inference operations; rejected on other operations. |

The worker resolves argument paths from the workspace. Recipes resolve
their own inputs. Absolute paths inside the root are valid. Do not use
parent traversal, symbolic links, hard-linked inputs or special files.

The supervisor controls authenticity, quotas, isolation and concurrent
access. The worker checks digests and paths. These checks cannot isolate
a job from another writer with access to the same files.

## Reopening and cancellation

For `run`, `prepared build` and `scroll merge`, select an unused output.
For `resume`, `verify`, their prepared variants, `scroll verify` and
`cancel`, use an existing output. Other batch operations can make or
reopen their own outputs.

For an existing output, use the manifest digest from the last trusted
completion or pause record. The worker checks the manifest and executable.
The SDK keeps the latest attempt separate from the previous completion for
read-only verification. On a preflight refusal the worker records
`verification_refused: true` and `status` stays `FAILED`.

For a retry, the client checks the two assignments, the receipts and the current manifest.
If these checks pass, the client returns the earlier manifest digest. `publication_attempt_id`
identifies the earlier successful attempt that published the listed products.
The client verifies each product digest during download. No fallback applies after a failed
write, an unclassified failure, an inconclusive reconciliation or a failed numerical audit.

For resume, it checks the stored recipe and sources. A supplied prepared
config must match the saved base and recipe. Repeating a completed batch
checks its recorded results. For `--chunk`, use an integer from 1 to
65,536. Use absolute session budgets as in the [workflow guide](../tutorials/native-workflow.md).

| Accepted argv after `sprezzatura` | Arguments beyond the required `--output` | Manifest |
| --- | --- | --- |
| `run` | `--config FILE`, optional `--iterations N` and `--until STAGE` | `RUN.json` |
| `resume` | Optional `--iterations N` and `--until STAGE` | `RUN.json` |
| `verify` | Optional `--chunk N` | `RUN.json` |
| `prepared build`, `prepared resume`, `prepared verify` | `--engine native`, config required on build and checked if given on reopen. Use `--native-iterations N` on build or resume, `--until STAGE` on resume and `--chunk N` on verify | `RUN.json` |
| `sheets` | `--config FILE`, optional `--iterations N` | `SHEETS.json` |
| `scroll tiles` | `--config FILE`, optional `--iterations N` | `SCROLL.json` |
| `scroll verify` | Optional `--chunk N` | `SCROLL.json` |
| `scroll verify` | `--config FILE` with the [original sweep recipe](../guides/field/native-sweeps.md#verify-a-sweep-workspace) | `receipt.json` |
| `scroll merge` | `--config FILE` | `RUN.json` |
| `scroll prepare` | `--config FILE` | `PREPARE.json` |
| `scroll solve` | `--config FILE`, optional `--sweeps N` and `--keep-sweeps K` | `receipt.json` |
| `scroll run` | `--config FILE`, optional `--sweeps N` and `--keep-sweeps K` | `VOLUME.json` |
| `consensus` | `--config FILE` | `EVALUATION.json` |
| `hash`, `inspect`, `verify-tifxyz`, `plan`, `scroll plan` | `--config FILE` (source queries bind a single `source` key) | `EVALUATION.json` |
| Geometry operations (`classify-predicates`, `orient-grid`, `assemble-patches`, `scroll site`, plus geometry-tagged `project_files` operations) | `--config FILE` | `EVALUATION.json` |
| `resources` subcommands (such as `resources inspect`) and other `project_files` operations in `apps/native/catalogue.json` | `--config recipe.json` with `--output product` and `workspace_only: true` | `EVALUATION.json` |
| `cancel` | No other arguments | Any workspace manifest (`RUN.json`, `SCROLL.json`, `SHEETS.json`, `PREPARE.json`, `VOLUME.json`, `receipt.json`) |

In Studio, post `{"action":"stop","expected_attempt_id":"<attempt ID>"}`
to the run endpoint or use `continue_engine_run`. A repeated request targets
only that attempt. Wait for `PAUSED` and its checkpoint before resuming.
`stop_requested` alone does not confirm a pause.

Use `list_engine_attempts` and `engine_attempt_events` to read progress.
Pass `next_cursor` back as `cursor` for the same attempt until it is null.
An isolated verification records its start and exit in the attempt log.
Rejection before dispatch can leave the log empty. Even if the log is empty,
examine the terminal status and diagnostic. For `manifest_mismatch`,
restore the verified manifest before retrying.

If streamed verification refuses the input format, omit `chunk`.
For a rejected request, read `field_path` when present. For a failed
attempt, read `diagnostic.field` and `diagnostic.hint`. Missing JSON
members identify the absent key. Type errors that lack a native key
identify the recipe and report the expected type. The service keeps
unrecognized native messages private because they can contain host paths.

To request a stop directly, issue a separate assignment with
`["sprezzatura","cancel","--output","product"]` and the manifest digest.
If the first attempt is still active, the supervisor can hash its
published manifest or send SIGTERM directly to its process. Cancellation
makes a private `STOP` file without replacing an existing file. Repeated
requests are safe. `STOP_REQUESTED` acknowledges the request.

A running
workflow checks the request at its next supported checkpoint. Remove the marker after
the active process exits before resuming. The supervisor can also request
a stop for all jobs in a workspace via `workspace/STOP`.

## Completion and service boundaries

For a normal return, the worker writes one `sprezzatura-completion-v1`
JSON record to stdout. It includes `attempt_id`, `assignment_sha256`,
`manifest_sha256`, `process_identity`, `killed`, `stop_requested`,
`exit_code` and the native `result`. Hash the initial assignment bytes.
For `process_identity.argv_sha256`, join the original tokens with NUL
bytes and omit a trailing separator. `process_identity.binary_sha256`
identifies the executable.

| Code | Direct assignment outcome |
| --- | --- |
| 0 | Completion or acknowledged cancellation |
| 1 | Rejection or execution failure. Read stderr. A completion record can be absent. |
| 3 | Paused with a completion record |
| 4 | Scroll audit outside tolerance |

Examine the process return code even after receiving a record. For a caught
SIGINT or SIGTERM, result emission returns 128 plus the signal number.
The record still describes the workflow outcome. A stop flag alone gives
no final status. If execution fails after dispatch, examine the workspace
for committed stages before retrying. The worker rechecks the assignment
and any config and inner source recipe digests after execution.

The attempt uses the Web UI worker's `attempt_id`, `workspace`,
`output_path` and tokenized `argv` conventions. `argv[0]` must always be
`sprezzatura`.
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

Set their mode to 0700. The worker makes the queue and managed
directories if absent. Put workspaces below the root, outside the queue.

The worker writes `runtime.json` under the queue lease. The
`sprezzatura-queue-runtime-v1` record contains `binary_sha256` and
`catalogue_sha256`. The SDK checks the two digests before submission.

A stopped
consumer leaves its last identity on disk. Readiness also checks the lease.
Submission between `--once` polls uses the last recorded identity and
probe.

An idle queue can accept work for the next poll. While `pending/STOP`
exists, the SDK rejects new attempts and keeps interrupted submissions
staged for recovery after the operator removes the marker.
`online_fetch_compiled` reports the build option. In native mode
`/v1/capabilities` reports the last
probe match, authorization, worker status and build option independently.
Creating a runtime profile records `UNQUALIFIED` until a separate review.

The SDK rejects duplicate JSON members and nonfinite numbers in receipts.
The SDK serializes submissions with an exclusive advisory lock on the
run directory. It rechecks the current receipt before a continuation and
publishes with exclusive rename. After a host crash, reconcile the
current attempt with the queue before issuing another request.
Reserve `STOP` for cancellation.

Each binding must keep its recorded type
(file or directory). When you stage a directory revision, allow space for each file in whole filesystem blocks.
Include space for directory growth (including the workspace and its parent) and the member inventory. The SDK checks the
assignment digest and workspace before returning a completion or its
products.

The SDK checks the digests of the prepared recipe, `scroll run` source, weights and precision profile.
It checks current inference or network authorization before publication.
These checks also apply when the SDK recovers a staged assignment.

### Optional project operations

The queue rejects top-level recipe keys `args`, `argv`, `output` and
`provider` before staging. It builds the argument list, assigns the output
directory and selects the authorized provider.

The queue disables model execution and network access by default.
Use a dedicated worker account with a clean environment. Keep the worker,
provider, libraries and their ancestors immutable to jobs. The provider
runs with the worker's privileges. Use only a reviewed executable.

For `infer`, `infer-tiles`, `fibres` and `winding`, set
`STUDIO_ENGINE_PROVIDER_SHA256` to the same lowercase SHA-256 in the API
and consumer. In the consumer, set `SPREZZATURA_PROVIDER` to its absolute
path outside the worker root. Use a regular executable with no symbolic
links or extra hard links. Set `STUDIO_ENGINE_CHECKPOINTS` to a JSON array
of approved checkpoint digests.

Use an external provider that implements the selected protocol for `infer`
or `infer-tiles`. The native `sprezzatura-nn` worker implements the
`fibres` and `winding` streams. For that worker, also set
`SPREZZATURA_NN_CHECKPOINT_SHA256` in the consumer environment to the
single trusted checkpoint digest for that worker. The provider checks
the file against this value on load. Leave `SPREZZATURA_NN_PRECISION_PROFILE`
unset.

The [request](workflow-sdk.md#project-operations) binds each model
input to a project revision. To authorize CUDA inference, restrict the
visible devices and set `STUDIO_ENGINE_INFERENCE_CUDA=1` on the two services.
The worker reports `inference_cuda_count` for an authorized provider.
The SDK rejects ordinals outside that count before publication and on
recovery. Automatic selection requires 1 to 16 visible devices.
Authorization alone gives no evidence of model precision or GPU execution.

For `fetch-zarr`, a complete local cache requires no network permission.
Online access requires a curl build, `STUDIO_ENGINE_ONLINE_FETCH=1`
on the two services and `online: true` in the request. The native fetcher
restricts the source to the public Vesuvius bucket. It verifies the crop,
byte budget, chunk inventory and digests before publication.

### Publish one assignment

Use these commands instead of the direct assignment in the first example.
Start with an unused `product` path. The initial empty poll makes the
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
3. Sync the inbox. Do not reuse a published ID in this queue.

Do not alter claims, results or events. Unsafe entries and duplicate IDs
stop the consumer with a diagnostic. Examine the inbox entry before restarting.

Omit `--once` to poll continuously. A single process holds the queue lock
throughout startup recovery and execution. It sorts each visible batch by ID
without the `.json` suffix. It processes one job at a time. Queued jobs
use the same assignment checks, digests, device restrictions and stop
checkpoints.

| Path under the queue | Meaning |
| --- | --- |
| `inbox/ID.json` | Published, unclaimed assignment |
| `claimed/ID.json` | Initial assignment, moved and synced before dispatch |
| `events/ID/event.json` | Atomic claim receipt binding the assignment digest |
| `results/ID/event.json` | Terminal status, exit code and SHA-256 of the result file |
| `results/ID/result.json` | One-shot completion record or bounded failure diagnostic |
| `rejected/NAME/` | An unclaimed inbox entry, with `event.json` giving the reason and the moved `entry` |

The two terminal files become visible together by exclusive directory rename.
A single poll prints the terminal `sprezzatura-queue-event-v1` event for
one attempt or one reconciliation. Continuous mode saves individual
results and continues after job failures.

The consumer rejects links, invalid names, reused IDs, modes other than 0600 and files larger than one MiB.
It moves the entry to `rejected/` with the reason.
Continuous mode keeps polling. A single poll returns exit code 6. Queue
integrity and publication errors stop the process.

An exit code of 1 alone cannot distinguish a
job failure from a queue error. Check stderr and the terminal directory.

| Single poll outcome | Code | Supervisor action |
| --- | --- | --- |
| `IDLE` or `STOPPED` | 0 | Examine the inbox or the stop marker. Neither result closes an attempt. |
| `SUCCEEDED` | 0 | Read the completion. A cancellation acknowledgment only confirms the request. |
| `FAILED` | 1 | Read the diagnostic in `result.json`. Examine the workspace for changes. |
| `PAUSED` | 3 | Examine the manifest and stop markers before resuming. |
| `AUDIT_FAILED` | 4 | Examine the scroll residual and tolerance. |
| `RECONCILIATION_REQUIRED` | 5 | Follow interruption recovery below. |
| `REJECTED` | 6 | Read `rejected/NAME/event.json`. Fix the entry and publish it again. |

### Recover an interrupted queue

Studio stores the assignment digest and workspace in a `native-publication-v1`
record before the SDK publishes the assignment. Startup, scheduler ticks
and request retries reconcile committed records. After a submission error,
retry the same request with its initial idempotency key. Without a key,
examine the project audit first. A lost commit acknowledgement can leave
hidden staging even when the transaction did not commit.

The SDK locks the run directory and checks the previous attempt before
publishing. It verifies an existing assignment or claim without recreating
it. Studio keeps conflicting records for inspection and logs their IDs.
An operator can investigate one conflict while other projects continue.

The SDK also reports `RECONCILIATION_REQUIRED` when the producer saved
`current.json` but the attempt has no visible assignment, claim, rejection
or result. This status has no worker exit code. Stop producers and examine
the project audit and idempotency records before issuing another attempt.
Keep hidden files for diagnosis. Do not move them into the live queue.

At startup the worker checks retained claim and result digests. A claim
without a terminal directory may have changed scientific output before an
interruption. Recovery publishes `RECONCILIATION_REQUIRED` for that ID and
does not replay the assignment. A missing initial claim event is recorded as
`RECOVERED` if no terminal directory exists. A terminal directory without
its claim event indicates inconsistent history. The worker stops.

1. Examine the workspace. Verify its manifest and review durable progress.
2. If the workspace supports recovery, submit a new attempt with a new
   ID and the verified manifest digest. Use the appropriate resume or
   batch command.
3. Keep the full queue history together. The worker ignores hidden
   staging directories left by an abrupt stop.

Make `queue/pending/STOP` to request a checkpoint stop and end polling.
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
