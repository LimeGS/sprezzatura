# Compatible prepared-stage reuse for field retries

## Approved goal

Permit a new Studio MCP field attempt to consume complete compatible preparation
and imported-fibre stages, avoiding another full AFV conversion/import. The user
approved stopping trial03 and applying reuse to the next attempt. Trial03 is
STOPPED; trial02 is the intended donor, with complete prepare/fibres and a failed
field. Original results and receipts must remain untouched.

## Interface and scope

- Studio `create_plan` / `create_run` accept `parameters.reuse_run_id` for `wf.run`.
  Resolve an existing terminal donor in the same project; use its latest attempt's
  server-owned compiled output, including retry namespaces. Freeze donor attempt ID,
  output and SHA256 of its bounded `RUN.json` in the plan. No client-supplied reuse
  filesystem path or resource-revision override is accepted.
- CLI `run` / `plan` expose `--reuse-from PATH` and `--reuse-from-sha256 SHA`.
  Require both together; Studio supplies both. Reuse is a fresh-output operation,
  not a relaxation of existing resume checks.
- First supported producer pair: unbounded preparation using external Lasagna
  plus external AFV, as used by this test. Require both stages complete. Reject
  unsupported producer variants explicitly rather than guessing compatibility.
- Select the original producer directly; chained reuse is rejected explicitly so
  inherited stages cannot be attributed to a consumer's implementation or timing.
- Dispatch rechecks the pinned donor attempt/revision. Once dispatched, donor
  retry/resume waits until the consuming attempt exits; queued consumers become
  stale if the donor is retried before dispatch.
- Preserve configuration except output/reuse controls and field-only controls
  `field_chunk`, `sweeps`, `maxiter`, `rtol`, `fibre_weight`. All input selectors,
  ROI, geometry and preparation settings must match. Compare current CT identity,
  observation grid and field grid with the donor's recorded values.
- Different global implementation hashes are allowed for this explicit artifact
  consumption. Preserve the original producer hash; never relabel old stages as
  produced by the current implementation. Compatibility means verified retained
  artifact/schema and matching inputs, not numerical equivalence of producers.

## Admission and transfer

1. Open the existing donor `.run.lock` read-only and take a nonblocking shared
   lock. Reject an active/unknown donor state, missing stages, bad receipt digest,
   overlapping source/destination, unsafe paths, symlinks, nonregular files and
   live SQLite journals. Hold the lock throughout copying and source checks.
2. Copy only the retained preparation/fibre products and ledgers into the fresh
   destination: `maps/`, `lasagna/`, `lasagna-import/`, `fibres/`, `PREPARED.json`,
   `LASAGNA.json`, `FIBRES.json`, `source.sqlite`, and the prepare/fibres rows of
   `products.sqlite`. Never copy field state, STOP, locks, failure receipts or old
   run status. Do not hardlink scientific files. Check free space plus reserve
   before copying and obey the cooperative stop request.
3. Check exact stage receipt hashes/status, sealed input ledgers, tile completeness
   and hashes, fibre SQLite checksum and completed import inventory, export hashes,
   AFV input identity and Lasagna binding. Reuse existing validators on the copy,
   where their writable SQLite handles cannot alter the donor. Validate the copied
   CT usage ledger against the selected volume. Validate export paths before
   handing them to existing validators. Recheck the donor RUN digest before release.
4. Publish reused stage records only after all checks pass. Preserve original
   receipt bytes and producer provenance; record source run receipt SHA, source
   implementation SHA and original stage durations separately from reuse duration.
   Record `mode=reused`, `seconds=0` for inherited calculation. A failed/interrupted
   admission must not run preparation, import or field as a silent fallback, and
   must not become resumable as a partially admitted reused run.
5. Run the normal field stage from an empty field directory, honoring `until=field`.
   Monitoring reports reused stages explicitly, rather than claiming a new import
   or counting the donor's ~115 minutes as current execution time.

## Deployment and acceptance

- All scientific plans, launches, controls, status and results use Studio MCP/API.
- Preserve exact GPU `GPU-838d3361-1ab1-68b0-7043-6fb0ef3afb7b`; no CPU fallback.
- Keep ROI `[1712,1776,3856,3984,2612,2740]`, pitch 17.28 µm, one sweep,
  maxiter 50, chunks 32, stream CT, cache 0.5 GiB, reserve 1 GiB and threads 2.
- Preserve the deployed physical-grid boundary fix and authoritative fast4 binds.
  Use baseline-hash guarded deployment with rollback copies; restart only affected
  idle services and preserve runtime settings/credentials and historical records.
- Studio performs metadata-only donor admission. This feature must not refresh
  resource payload baselines or add automatic payload hashing to API plan/monitor
  requests. CLI reuse validation retains scientific input/product integrity checks.
- Record actual reused-stage admission, field receipt/outcome and target-GPU process
  evidence separately. This remains a plumbing test, not convergence or physical
  qualification. Leave changes uncommitted/unpushed; any-resolution work is deferred.
