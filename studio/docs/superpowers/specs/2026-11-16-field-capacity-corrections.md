# Post-import field capacity corrections

## Approved objective

Correct the three demonstrated capacity blockers in the existing Studio run
`0f81c207-4579-405e-8635-da3b3fab58b7`, project
`250e2cae-cbab-4ccb-9110-99c0fca87951`, so it can continue through its frozen
`until=field` goal. The user approved a Studio-controlled cooperative pause
and same-output resume after AFV import completes, without restarting API or worker.

## Preserve

- ROI `[4249,8498,0,9363,0,9363]`, original AFV, all 64 Lasagna crops, sealed
  snapshot, selected CT binding, exact supported fibres and every constraint pair.
- Float64, `rtol=1e-6`, `maxiter=2000`, `sweeps=4`, `field_chunk=64`, halo2,
  `nonconvergence_policy=fail`, exact GPU UUID
  `GPU-838d3361-1ab1-68b0-7043-6fb0ef3afb7b`, and `until=field`.
- Existing `bounded_bytes=12884901888` and `reserve_bytes=1073741824`;
  redistribute unused capacity, do not silently enlarge these limits.
- Completed preparation/import, original producer identities, current checkpoints,
  implementation history and original transition/evidence documents.
- Unrelated dirty work, inactive monitoring runtime, auth, API and worker processes.
  No commits, cleanup, source-data writes, silent CPU fallback or geometry replay.

## Proven failures in deployed implementation a0103877…

1. AFV export: at least 792,715,314 payload bytes versus a 757,903,360-byte
   effective SQLite cap, before indexes and future retained curves.
2. Global pair catalog: at least 16,777,289 necessary pairs; their endpoints alone
   require 805,309,872 bytes versus an 805,306,368-byte database upper bound.
3. Local restriction: block ZYX `[0,2,1]` already requires at least 65,555 rows
   versus the current 65,536-row guard. This is not the independent Numba fallback limit.

## Acceptance

Retain SQLite/journal and aggregate workspace safeguards. Construct local
restrictions with bounded temporary memory, preserving row order, coefficients,
weights, targets, current exterior contributions and the full quadratic objective.
Do not replace the solver or change its mathematical policies.

Before activation, qualify the sealed candidate with failing-then-passing
regressions, actual dense-block host/GPU memory evidence, interruption/resume,
export integrity, and independent review. Post-import admission must be explicit,
hash-bound and reject running processes, changed products, incomplete import,
live journals, or incompatible field work. No source-only hot reload.

Resource qualification is separate from numerical acceptance. A resource-admitted
run may still fail a local solve or pause at global verification. Do not promise
convergence, publish an unconverged field, extend sweep budgets, or start downstream
mesh/SLIM/render stages under this authorization.
