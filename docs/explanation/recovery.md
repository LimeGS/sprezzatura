# Managed Schwarz sweep recovery

Use `Session.run_policy` in the integration Python SDK for
[prepared Schwarz sessions](../ref/native.md#multiplicative-schwarz-for-prepared-rows).
The standalone C++ workflow uses [its own recovery procedure](../tutorials/native-workflow.md#recover-a-workflow).
The native program owns solver writes. For each sweep, the SDK launches
a subprocess, verifies a snapshot and commits journal records. This option
leaves the default solver path and PCG loop unchanged.

## Prepare the session

Use a **fresh**, private local POSIX workspace. Install the Python SDK
and native executable. Python needs the standard `sqlite3` and `fcntl`
modules. The parent directory must support directory locks, durable
rename and fsync. Run this example from the integration checkout root.

```python
from hashlib import sha256
from sprezzatura import Session

session = Session("tests/fixtures/oracle/coupled.rows", "trial", backend="cpu", block_size=4)
policy = sha256(b"relative_residual <= 1e-8, revision 1").hexdigest()

def stop(event):
    return event.snapshot.relative_residual <= 1e-8

first = session.run_policy(2, policy_sha256=policy, decide=stop)
result = session.run_policy(128, policy_sha256=policy, decide=stop)
print(result.reason, result.snapshot.generation_sha256)
```

## Define the policy

1. Supply an absolute sweep target from 0 to 1,000,000. Use an integer.
2. Supply the SHA-256 of the exact policy definition and configuration
   as 64 lowercase hexadecimal digits. The caller owns the policy identity.
   The SDK cannot inspect callable semantics.
3. Provide a pure, deterministic `decide` function. Return a Boolean for
   each `SweepCommitted` event. The function receives the initial,
   intermediate and last committed snapshots. This includes snapshots
   at convergence or at the budget.
4. To pause before another sweep, provide a `cancelled` predicate that
   returns a Boolean.
5. On restart, reuse the policy digest and the same or a larger absolute
   budget. You can change workers or row storage.

Check `result.snapshot.converged` for solver convergence. The SDK checks
the following return reasons in order.

| `result.reason` | Meaning |
| --- | --- |
| `converged` | The verified snapshot meets the solver tolerance. |
| `policy_stop` | A durable true policy decision permanently stops this managed session. |
| `budget` | The cursor reached the absolute target. |
| `cancelled` | The predicate requested a pause before another sweep. |

## Recover a managed sweep

For the `trial` workspace, the sibling directory `.trial.sweeps` stores a
`managed` marker and `history.sqlite`. Reserve both names. The SDK rejects
foreign directories. The journal binds the plan, executable and policy.
A hash chain covers budget extensions, intents and decisions. The policy
and generation digests together identify a decision within the session.
The consumer holds an exclusive directory lock across reconciliation
and a shared native lock while deciding. Each native writer for a published journal inherits the exclusive
lock. If Python exits first, wait for that writer to exit before retrying.
The writer can still hold the journal lock before it locks the workspace.

At most one new generation can await a decision. After an interruption
following publication, the next call reconciles the verified snapshot
before another advance. If an interrupted advance never published and the caller
requests cancellation, the journal revokes that intent before reporting
`cancelled`. The next managed sweep needs a fresh intent. A generation
published by a standalone writer during this pause fails reconciliation.
The SDK reuses durable decisions. If a callback fails or stops
**before** its decision commits, the SDK can call it again.
Do not perform external side effects in callbacks.

Use the managed API exclusively for writes. Standalone native commands
do not consult this journal. Back up or restore both directories together
while quiescent. If history is missing, the cursor moves unexpectedly
or a generation fails validation, preserve both directories for
investigation. Checksums detect damage in trusted storage. They do not
authenticate a writer.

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
