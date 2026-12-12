# Per-run field nonconvergence policy

## Approved behavior

At run creation, choose `nonconvergence_policy`: `fail` (existing default) or
`continue`. `fail` stops at the first local block that does not converge, before
committing that block. `continue` commits finite iteration-budget results and
executes all scheduled blocks and sweeps. Numerical breakdowns remain errors.

Each run records a fixed `rtol`, `maxiter` and `sweeps`. Numerical residual is
not geometric error. Completion, local convergence, global convergence and
physical acceptance remain separate facts; no reference field is required.

## Diagnostics and restart

Record solver reason, iterations, relative residual, sweep and block on failure
as well as successful commits. Preserve cumulative nonconverged-block counts
across resume; label those counts as solve attempts, not unique spatial blocks.
An interrupted/uncommitted solve does not increment committed counters.
Policy is part of restart identity. Historical checkpoints lacking a policy mean
`fail`; never silently reinterpret them as `continue`.

## Publication and UI

Continue mode publishes a completed field even if finite local or global residuals
exceed tolerance. Retain global verification results for bounded workflows and
report nonconvergence without turning execution completion into failure. Invalid
fields, nonfinite diagnostics and gauge/integrity failures still prevent publication.
Fail mode preserves existing bounded global-verification behavior.

Studio Simple creation exposes the policy plus tolerance and iteration/sweep
budgets; Expert uses the frozen CLI parameter schema. Parameter changes invalidate
the plan. Studio reports recorded local nonconvergence distinctly from runtime
failure and does not infer global convergence from converged local solves.

## Constraints

Preserve unrelated changes and historical artifacts; leave changes uncommitted
and unpushed. Use existing linked worktrees and dependencies. Prepared-stage reuse
permits changing this field-only policy without accepting chained donors or relaxing
upstream validation. Deployment and remote runs are separate steps; all scientific
remote execution/control/results use Studio MCP/API. Payload reverification stays
explicit-only; CPU runtime and resource baselines remain untouched.
