# Managed Schwarz sweep recovery

Use `Session.run_policy` in the integration Python SDK for
[prepared Schwarz sessions](../ref/native.md#multiplicative-schwarz-for-prepared-rows).
The standalone C++ workflow uses [its own recovery procedure](../tutorials/native-workflow.md#recover-a-workflow).
The native program owns solver writes. For each sweep, the SDK launches
a subprocess, verifies a snapshot and commits journal records. This option
leaves the default solver path and PCG loop unchanged.

## Prepare the session

Use a **new**, private local POSIX workspace. Install the Python SDK
and native executable. Make sure that Python includes the standard modules `sqlite3` and `fcntl`. The parent directory must support directory locks, durable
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

1. Set the absolute sweep target to an integer from 0 to 1,000,000.
2. Supply the SHA-256 of the exact policy definition and configuration
   as 64 lowercase hexadecimal digits. The caller owns the policy identity.
   The SDK cannot determine the meaning of a callable.
3. Supply a pure, deterministic `decide` function. The function must return a Boolean for each `SweepCommitted` event. The function receives the initial,
   intermediate and last committed snapshots. This includes snapshots
   at convergence or at the budget.
4. To pause before the next sweep, supply a `cancelled` predicate that
   returns a Boolean.
5. On restart, reuse the policy digest and the same or a larger absolute
   budget. The restart permits a change of workers or row storage.

Read `result.snapshot.converged` to find the convergence status of the solver.
The SDK evaluates these return reasons in sequence.

| `result.reason` | Meaning |
| --- | --- |
| `converged` | The verified snapshot meets the solver tolerance. |
| `policy_stop` | A durable true policy decision permanently stops this managed session. |
| `budget` | The cursor reached the absolute target. |
| `cancelled` | The predicate requested a pause before the next sweep. |

## Recover a managed sweep

For the `trial` workspace, the sibling directory `.trial.sweeps` stores a
`managed` marker and `history.sqlite`. Reserve `trial` and `.trial.sweeps` for the SDK. The SDK rejects
foreign directories. The journal binds the plan, executable and policy.
A hash chain covers budget extensions, intents and decisions. The policy
and generation digests together identify a decision within the session.

The consumer holds an exclusive directory lock during reconciliation.
It holds a shared native lock during the decision.
Each native writer for a published journal inherits the exclusive lock.
If Python exits first, wait for the writer to exit before you try again.
The writer can hold the journal lock before it locks the workspace.

Only one new generation can wait for a decision at a time.
If execution stops after publication, the next call reconciles the verified snapshot before the next advance.
If an advance stops before publication and the caller requests cancellation, the journal revokes that intent.
Then the SDK returns `cancelled`.
The next managed sweep must have a new intent.
If a standalone writer publishes a generation during this pause, reconciliation fails.

The SDK uses durable decisions again.
If a callback fails or stops **before** its decision commits, the SDK can call it again.
Do not cause external side effects in callbacks.

Use only the managed API for writes.
Standalone native commands do not read this journal.

Before backup or recovery, make sure that no process uses the two directories.
For backup, copy the two directories together. For recovery, restore them together.
Checksums detect damage in trusted storage. They do not authenticate a writer.

If one of these conditions applies, keep the two directories for investigation.

- There is no history.
- The cursor moves unexpectedly.
- A generation fails validation.

## Interrupted initialization

New managed sessions use a version 2 marker and binding. The SDK stages the journal and native generation zero in a private sibling directory named `.sweep-init-*`.
It publishes the journal first.
Then it moves the full initial workspace from the journal to the requested path.
For each move, the SDK briefly holds an exclusive lock on the parent directory.
Before journal publication, the SDK examines the two reserved paths with this lock.

If the workspace does not exist, a plain SDK writer holds a shared lock on the same parent during native execution.
The child inherits that lock in case the SDK process stops.
Plain builds can run concurrently.
During a plain solve, a managed start in the same parent can show contention.

The parent must support POSIX directory locking, durable rename and fsync.
Keep the parent private. Reserve the two names for the SDK.

After an interruption, run the same policy again.
The result depends on when execution stopped.

- Before journal publication, a new attempt starts independently.
  A hard kill can leave a staging directory. Before cleanup, make sure that no writer is active.
- Between the two publications, the SDK examines the binding and history before it completes the move.
  It rejects an occupied target.
- After the move, a missing workspace is an error. This also applies before the initial decision.

Existing version 1 journals keep their initial binding and format.
If a version 1 session stopped before it had a valid CURRENT, keep the two directories for diagnostics.
In this case, start a new session at a different location.
Older SDKs cannot resume version 2 journals.
