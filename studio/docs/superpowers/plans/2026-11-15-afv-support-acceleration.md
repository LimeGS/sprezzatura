# Exact AFV support acceleration implementation plan

> **For agentic workers:** use executing-plans; native end-to-end execution already requested. Preserve unrelated work and do not commit automatically.

**Goal:** Accelerate the same central-third175A Studio run without changing retained fibre geometry, support or solver settings.
**Architecture:** Exact support-only decoding, bounded shared/persistent native support cache, safe geometric rejection, batched bookkeeping. A hash-bound migration receipt authorizes one stopped-run implementation transition and retains original provenance; normal product/input validation still runs.
**Tech Stack:** Existing Python/NumPy/SQLite CLI and Studio API; no dependencies.
**Spec:** Approved approach in conversation: exact mask/fragments, same run/output, preserve preparation/checkpoints, qualify before controlled Studio pause/deploy/resume.

## Global constraints
- ROI[4249,8498,0,9363,0,9363], original AFV and sealed Lasagna binding unchanged.
- Float64 field, rtol1e-6,maxiter2000,sweeps4,field_chunk64,goal field unchanged.
- Do not restart production API/worker. Source changes only after Studio confirms stopped process.
- No geometry approximation, fake implementation hash, or skipped source/payload integrity checks.

## Review focus
- Missing channels/crop seams/CT sentinel must yield identical support.
- Disk/RAM cache bounds, corruption and changed identity fail safely or skip optional caching.
- ROI grazing segments and mixed support retain exact original fragments.
- Interrupted transactions leave only complete checkpoint blocks.
- Migration rejected for changed input/products/source hash; original implementation remains recorded.

## Tasks
- [ ] T1 RED/GREEN exact support-only decoding and cache persistence/corruption tests. Files cli/src/winding_field/{lasagna.py,lasagna_input.py,bounded_coarse.py,bounded_pipeline.py,support_cache.py}; tests/test_support_acceleration.py. Cache.load(key,names) shares support between AFV blocks; names other than support use original reader.
- [ ] T2 RED/GREEN batch AFV commits and whole-block outside-ROI rejection. Files afv.py, tests/test_support_acceleration.py. Preserve per-block done checksums and exact _pieces results; commit every32 blocks and rollback uncommitted work on error/pause.
- [ ] T3 RED/GREEN explicit implementation transition validation in workflow.py/new implementation_transition.py. Receipt pins old/new implementation, original RUN hash and retained product hashes; append provenance then use normal resume validation.
- [ ] T4 Focused local/Linux suite, bounded real comparison using baseline and candidate on identical blocks. Require exact support and identical fragment arrays; record timing and I/O counts. One independent critical review, fix important findings.
- [ ] T5 Studio stop, verify process exited, backup active files and RUN; construct transition receipt with evidence; guarded deploy only changed tested CLI files; Studio resume same run/output and verify advancing retained/new blocks.
- [ ] T6 Update ledger with actual timing, retained identities, execution state and remaining bottleneck. No whole-volume initial-stage mask rebuild.

Parallel workers and input reordering are measured follow-ups only if still dominant; they risk nondeterministic row IDs and should not precede eliminating redundant reads.
