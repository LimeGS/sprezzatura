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
deciding. Only one new generation may be outstanding. If interrupted after
publication, the next call reconciles the verified snapshot before allowing
another advance. A durable decision is reused. A callback that failed or
was interrupted **before** its decision committed may execute again.
Do not perform external side effects in callbacks.

Use the managed API exclusively for writes. Standalone native commands
do not consult this journal. Back up or restore both directories together
while quiescent. Missing history, pointer rewind, unexpected advancement
and corrupt generations require investigation. If the initial native
publication was interrupted before a valid CURRENT exists, preserve both
directories for diagnostics and start fresh elsewhere. Checksums detect
damage in trusted storage. They do not authenticate a writer.
