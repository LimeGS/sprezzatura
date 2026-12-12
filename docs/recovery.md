# Managed Schwarz sweep recovery

Use `Session.run_policy` on a **fresh**, private local POSIX workspace.
The native program still owns all solver writes. The SDK coordinates
one full sweep at a time using absolute budgets. This costs a subprocess,
a verified snapshot and journal commits per sweep. The default solver
path and PCG iteration loop are unchanged. Python needs its standard
`sqlite3` and `fcntl` modules for this option.

```python
from hashlib import sha256
from sprezzatura import Session

session = Session("fixtures/oracle/coupled.rows", "trial", backend="cpu", block_size=4)
policy = sha256(b"relative_residual <= 1e-8, revision 1").hexdigest()

def stop(event):
    return event.snapshot.relative_residual <= 1e-8

first = session.run_policy(2, policy_sha256=policy, decide=stop)
result = session.run_policy(128, policy_sha256=policy, decide=stop)
print(result.reason, result.snapshot.generation_sha256)
```

Supply the SHA-256 of the exact policy definition and configuration.
The caller owns this identity. The SDK cannot inspect callable semantics.
The policy must be a pure deterministic function of each `SweepCommitted`
event. It receives the initial, intermediate and last committed snapshots,
including a converged state or a state at the budget. It returns a Boolean.
A true decision stops the policy permanently. Only `snapshot.converged`
indicates solver convergence. An optional `cancelled` predicate pauses
before a subsequent sweep. Reuse the same or a larger absolute budget on
restart. Changing workers or row storage is permitted.

A sibling directory named `.trial.sweeps` stores a `managed` marker and `history.sqlite`.
Reserve both names there. A foreign directory cannot be adopted. It binds
the plan, executable and policy and records budget extensions, intents
and decisions with a hash chain. The policy and generation digests together
identify a decision within the session. The consumer holds an exclusive
directory lock across reconciliation and a shared native lock while
deciding. Each native writer for a published journal inherits the exclusive
lock. If Python exits first, another consumer must retry after that writer
exits, even if the writer has yet to lock the workspace.
Only one new generation may be outstanding. If interrupted after
publication, the next call reconciles the verified snapshot before allowing
another advance. If an interrupted advance never published and the caller
requests cancellation, the journal revokes that intent before reporting
`cancelled`. The next managed sweep needs a fresh intent. A generation
published by a standalone writer during this pause fails reconciliation.
A durable decision is reused. A callback that failed or
was interrupted **before** its decision committed may execute again.
Do not perform external side effects in callbacks.

Use the managed API exclusively for writes. Standalone native commands
do not consult this journal. Back up or restore both directories together
while quiescent. Missing history, pointer rewind, unexpected advancement
and corrupt generations require investigation. Checksums detect damage in
trusted storage. They do not authenticate a writer.

## Interrupted initialization

New managed sessions use a version 2 marker and binding. The SDK stages
the journal and the native generation zero under a private sibling
`.sweep-init-*` directory. It publishes the journal first, then moves
the complete initial workspace from the journal to the requested path.
Both moves require a short exclusive parent directory lock. Before publishing
the journal, the SDK checks both reserved paths under this lock. A plain SDK
writer targeting an absent workspace holds a shared lock on the same parent
through native execution. The child inherits that lock in case the SDK
process dies. Plain builds can run concurrently, but a managed start in
the same parent may report contention until the plain solve exits. The parent
must support POSIX directory locking, durable rename and fsync. Keep the
parent private and leave both reserved names to the SDK.

Rerun the same policy after an interruption. Before journal publication,
a fresh attempt starts independently. A hard kill can leave a staging
directory for later cleanup while all writers are stopped. Between the
two publications, the SDK checks the binding and history before completing
the move. It refuses an occupied target. After the move, a missing
workspace is an error even if the initial decision is still outstanding.

Existing version 1 journals keep their original binding and format. If a
version 1 workspace was interrupted before a valid CURRENT existed, preserve
both directories for diagnostics and start fresh elsewhere. Older SDKs
cannot resume version 2 journals.
