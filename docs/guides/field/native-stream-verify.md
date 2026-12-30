# Streamed verification of a saved solve

Run `sprezzatura verify --output scan/run --chunk 32` on a completed
quadratic field solve. The C++20 entry point is
`wf::flow::verify_streamed(recipe, workspace, chunk)` in
[`wf/stream_verify.hpp`](../../../engine/include/wf/stream_verify.hpp).

For direct calls, hold the workflow lock. Validate input integrity,
receipts and checkpoint identity before you call `verify_streamed`. The
function returns JSON on success. It throws on integrity errors,
unsupported objectives or a residual above tolerance. In the CLI, a
persistent session also undergoes a separate checkpoint comparison.

With `--chunk`, the CLI pages non-AMG rows and checkpoint vectors even
when the original solve was resident. It preserves the original admission
limits. The comparison needs writable temporary storage. AMG still
loads the hierarchy and its problem in memory.

For quadratic PCG sessions with `spill_rows`, the CLI supports an
implicit zero gauge, full-grid NPY hard anchors and full-grid NPY
nodal references. The reference weight can be a scalar NPY or a full
grid. Explicit anchors and references require non-legacy inputs without
other constraints for this path. It checks the pending field before
publication in strips of up to 8,192 core nodes plus a one-node halo.

It writes the NPY field directly from the paged vector. Ordinary replay
of this profile uses the same strips. Any hard anchor or positive reference
weight disables the implicit gauge for the entire grid. Each strip includes
its fixed neighbours when evaluating the right-hand side.

At a free node
the reference adds the weight times the difference between the reference
and field to the residual. The right-hand side uses zero for the free value.
After the verifier finds the first anchor, it continues to check each weight.

Preparation also uses strips for non-legacy quadratic spill sessions without resampling or other constraints.
These sessions require full NPY inputs for the target, weights and mask.
They also accept optional full NPY arrays for hard anchors and references.

It stages gradient channels, weights, mask, anchors and references in
scratch vectors. A scalar penalty occupies one value. A grid penalty
uses a separate paged vector. The writer counts positive weights before
writing the header and emits their rows in node order after all edges,
including contributions at fixed nodes.

The input checks
reject subnormal values before averaging. NaN in the anchor grid marks
a free node. Only an entirely free grid receives an implicit gauge.

The native tests compare prepared files byte for byte with resident
preparation across each axis. Other constraints, per-node flags and
other session profiles can still require memory proportional to grid size.

Run the [session capacity regression](../../../engine/tests/stream_verify.cpp)
on a Linux Release build with `WF_WORKFLOW=ON` and `BUILD_TESTING=ON`:

```sh
cmake --build build --target workflow_stream_verify_test sprezzatura
build/engine/tests/workflow_stream_verify_test --session-capacity build/sprezzatura
```

The test uses a 2 × 2 × 57,001 grid and a
44 MiB address-space limit for preparation, resume and verification in
each case.
The test checks an exact nonzero solution after one Jacobi PCG step,
both verification modes and all 891 paged windows in four cases.
One case uses a positive reference weight at the last node. Another uses a scalar penalty.

The third fixes a single node near the end of the grid. The fourth uses an implicit gauge.
The test compares input and output NPY files against SHA-256 digests
from the NumPy fixture at `0f96c2c`. These cover the NPY 1.0 header,
C-order payload, little-endian Float64 values and boolean masks.

The scalar case checks that reversing the payload byte order changes the digest.
The first case also replays the result with the inherited memory limit.
Both limits must reject a changed byte in the published mask.
The native tests compare mixed anchors and references, including zero
scalar and nodal weights, against resident preparation and verification
across each strip axis. They also reject negative scalar weights, negative
weights in the final strip and nonfinite references at zero weight. This limit excludes
scratch storage and the operating system page cache.

## Numerical contract

Each window reads the prepared gradient, weights, observed mask, saved
field and saved mask, with a one-node halo for incident grid edges.
Only core nodes contribute to counts and norms. Every free node contributes
to the residual, including unobserved nodes. The checker requires identical
binary masks and exact fixed values. Hard values, positive reference
penalties and absolute stencil observations anchor the field.

Otherwise a single zero gauge applies at flat node zero across the
entire domain. For explicit stencils, the gauge test uses the precision
of the original solve and the same column order as the resident solver.
The residual calculation uses FP64.

The checker uses the global residual accumulator of `wf_global_add_v1` twice.
It first evaluates the decoded field. It also evaluates a field with the same fixed anchors and zero free values. The second evaluation gives the right-hand side (RHS)
norm. A pair crossing a window boundary uses the exterior field value
for the first evaluation and the exterior anchor or zero for the second.
Both endpoint equations contribute once, each in the window owning
that endpoint.

The nominal FP64 acceptance rule is
`residual <= rtol * rhs_norm`. For a zero RHS, only zero
residual passes. The resident verifier uses a unit scale fallback.
This check supplies no outward-rounded certificate. The JSON report
contains `global_converged`, `residual`, `rhs_norm`, `relative`,
`max_anchor_error`, `implicit_gauge`, `free_nodes`, `observed_nodes`,
`chunk`, `windows`, `paged_windows` and `max_window_nodes`.
`paged_windows` counts windows evaluated through row replay.

## Scope and limits

- Use a positive chunk edge length and at least two nodes on each axis.
  Grid buffers contain at most `(chunk + 2)^3` nodes each. Account for
  three target components, the solver temporaries and each source's
  decoded chunk when you estimate the memory for the run. The [array limits](../../ref/native-arrays.md)
  apply to each crop. A chunk covering the domain loads the entire
  grid in that window.
- NPY and Zarr hard values and nodal references accept full grids and
  rectangular crops. A reference penalty can also be scalar. Explicit
  pairs use a whole integer array of shape `[N,2]`. Verification scans
  this array in batches of up to 4096 pairs for each window.
- Streamed verification switches a window to disk replay when the local
  sparse matrix reaches 4096 rows or 65,536 entries. Each page ends at
  a complete row. An original solve with `spill_rows: true` activates
  replay in each window. Allow temporary disk for the largest local
  sparse matrix and expect repeated reads. A scratch error fails the
  check. Memory still scales with the crop, the widest row, the archive
  page index and the number of consensus labels touching the crop.
- Explicit six-member NPZ constraints use the [paged stencil reader](native-sweeps.md).
  Set `TMPDIR` to a directory with space for all six uncompressed members.
  Each window includes each member of a touching consensus group, even
  if a row has only exterior nodes.
- This path supports quadratic PCG and Schwarz solves. The verifier rebuilds
  [AFV](native-afv.md) short and long pairs or [SPZPAIR1](native-fibre-pairs.md)
  stencils in pages from the saved mask.
  It retraces single-grid Qual fibres from whole NPY or Zarr channels
  in `2ZYX` or `ZYX2` layout and optional whole boolean support. The
  observed mask still filters stencil corners. Allow space in `TMPDIR`
  for the [paged trace](native-sweeps.md) and generated stencils.

    Use the resident check for AFV winding cuts or mixed-grid or cropped Qual inputs.
    Also use it for nonlinear relations, lower bounds or a requested field-error certificate.
    Imported fields and merged tiles lack a solve to check.

The [CPU regression test](../../../engine/tests/stream_verify.cpp) compares
four chunk sizes against the independent resident calculation on an
anisotropic grid with partial support. It covers remote hard values,
cross-window pairs, references and the implicit gauge. It also checks
rejection of changed masks, invalid anchors, boundary perturbations and
nonzero residuals with a zero RHS. The [sweep tests](../../../engine/tests/sweeps.cpp)
compare the streamed and resident results for relative and absolute
observations in a group that spans three pages. They compare Qual
residuals for both layouts and for empty support. The optional
`--row-capacity` case solves and audits 524,288 pairs in one window.

## Auditing a scroll against the global observations

For a workspace from `scroll solve`, run
`sprezzatura scroll verify --config solve.json --output global-run`.
Pass the original prepared recipe. See [sweep verification](native-sweeps.md#verify-a-sweep-workspace)
for the checkpoint, convergence and exit rules.

For a sealed scroll with explicit global observations, run
`sprezzatura scroll verify --output scan/scroll --chunk 32`. This audit
reports a completed numerical check even when the residual exceeds
tolerance.

| Audit result | CLI exit code | `global_converged` |
| --- | --- | --- |
| Residual passes | 0 | `true` |
| Intact result above tolerance | 4 | `false` |

`wf::flow::verify_scroll(root, chunk, binary_sha256)` checks a completed
scroll that uses explicit target, weights and observed arrays and has a
merged field. Use a chunk edge between 1 and 65536, subject to the array
limits above. The audit requires the original configuration and inputs.
It acquires a shared scroll lock and verifies the sealed plan, executable,
sources, child recipes, stage chains and receipts. The child verification
can load a resident tile or session. Only the additional full-domain
residual calculation uses bounded windows.

For an unrefined merge the audit uses the original global observation
arrays and the tile solver tolerance. It subtracts the merged value at
node zero from each window, leaving the stored field unchanged. This
constant shift is valid because the tile objective has a free additive
offset. For a completed refinement the audit selects the refined field,
its prepared global observations, solver tolerance and constraints. It
preserves the exact stored anchors and gauge.

The `sprezzatura-scroll-audit-v1` report includes `field_source`,
`rtol`, `gauge_offset`, receipt hashes and the numerical results above.
For an undefined ratio, the audit returns `relative: null`. Incomplete runs, damaged
artifacts and unsupported inputs raise errors. The audit leaves the
original completion receipt and physical review status unchanged.

The CPU test compares both outcomes against an independent full-domain
recipe. With two overlapping tiles and `rtol` of `1e-6`, a constant X
gradient passes after aligning the gauge. An X gradient that varies
across Y fails the global residual test despite both tile solves passing.
A tighter tolerance can reject even a nearly linear merged field.
The test also refines the varying-gradient case with two hard anchors
and two cross-window pairs. Its streamed result agrees with independent
resident verification at the session tolerance of `1e-12`.
