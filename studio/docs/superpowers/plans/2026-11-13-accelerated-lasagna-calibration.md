# Accelerated Lasagna Calibration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace multi-day imported-Lasagna preparation with measured, bounded work while comparing calibration and downstream field accuracy against the exhaustive implementation before relaunch.

**Architecture:** Keep exhaustive calibration as the reference. First avoid proven-empty prediction work and dense expansion during sparse interpolation without changing semantics. Then evaluate deterministic spatially distributed calibration samples with independent stability checks; approximate calibration must be explicitly identified in receipts and never silently substituted on an unstable case.

**Tech Stack:** Existing Python/NumPy CLI, SQLite source ledgers, Studio MCP for remote execution; no new dependencies.

**Spec:** User-approved proposal in this conversation: stop run, optimize empty/repeated work and calibration sampling, compare precision before relaunch. User approved the numerical comparison criteria; they are experimental acceptance gates, not established scientific guarantees.

## Global Constraints

- Preserve original AFV, Lasagna, CT identity, geometry, coverage and failed/stopped receipts. No absent local chunk is automatically air.
- Requested full ROI [4249,8498,0,9363,0,9363], field spacing 172.8 um, native CT spacing 8.64 um; preserve solver settings.
- Keep orientation-before-interpolation and all-contributing-corners support semantics. Preserve finer cos-channel validity and per-channel coverage.
- Identity must include sampling algorithm/seed/settings. Reject incompatible resume/reuse, including old exhaustive partial accumulators.
- Finite bounded sample budget; fail clearly on unstable calibration rather than silently starting another multi-day exhaustive scan.
- Sampled calibration is explicit experimental opt-in (`calibration_mode=sampled`); exhaustive remains default. Stability is recorded separately from reference validation. A reviewer demonstrated that matching samples can miss a slab and yield a 22.9% density error.
- Do not relaunch full-region scientific work until reference comparisons pass. All remote scientific runs use Studio MCP/API.

## Review Focus

- Thin/disconnected support and unequal crop volumes: spatial sampling must not bias the retained population toward dense areas or small crops.
- Near the 0.65 planar/radial threshold, or degenerate normal eigenspectra: apparent moment stability does not justify a stable orientation claim.
- Crop seams, scale boundaries, nonzero origins and partial edge cells: exact fast paths preserve validity and weighting.
- Source mutation and interruption: source-ledger verification, metadata identity and compatible checkpoints remain authoritative.
- Faster calibration alone: sparse coarse-grid extraction must not expand most of the native domain again.

## Task 1: Reference comparisons and work accounting

**Files:** CLI `tests/test_bounded_coarse.py` (inspect existing test names before editing), `src/winding_field/bounded_coarse.py`, `src/winding_field/field.py`; new focused comparison test module if appropriate.

- [ ] Record exhaustive calibration and oriented coarse products for planar, radial, sparse, disconnected and near-threshold synthetic domains.
- [ ] Count source samples, decoded chunks, reader calls and checkpoints, independently of wall time. Test comparisons cover normals up to sign, centres, density, concentration, support masks, targets and weights.
- [ ] Establish small real-region reference preparation and field runs through MCP. Retain exact receipts, inputs and solver settings for paired comparisons.

## Task 2: Exact removal of wasted input work

**Files:** CLI `src/winding_field/lasagna_input.py`, `src/winding_field/bounded_pipeline.py`, `src/winding_field/bounded_coarse.py`; inspect all callers and `artifacts.Tiles.sample` before changing interfaces.

- [ ] RED: a proven-empty Lasagna sample must not trigger unnecessary CT reads; unknown absence and transport failures remain errors.
- [ ] RED: imported coarse sampling computes the same trilinear interpolation, orienting each required native corner before combining, without expanding full 32-cube tiles solely for a few queried positions.
- [ ] Implement the minimum shared sampling path for Cartesian native coordinates. Preserve existing dense `read` callers, channel-specific scales, source ledgers and mask semantics.
- [x] GREEN: exact/reference results agree within existing float tolerances; support masks match exactly on seams, edges and holes. Run affected Lasagna/bounded tests.

## Task 3: Bounded sampled calibration experiment

**Files:** CLI `src/winding_field/bounded_coarse.py` (a focused calibration module if needed), configuration/contract surfaces only if the validated algorithm needs an exposed option; tests from Task 1.

- [ ] Specify and test reproducible spatial strata, unbiased population weights, independent held-out sample batches, increasing finite budgets and stop handling. Sparse support must be reported, never fabricated.
- [ ] Compare moments as well as finalized calibration; require unchanged planar/radial mode and reject near-threshold/degenerate cases rather than trusting a direction from unstable eigenvectors.
- [ ] Proposed acceptance gates: principal-axis difference <=1 degree; centre displacement <=0.5 requested field cell; mean-density relative difference <=1%; exact support-mask agreement on evaluated coarse nodes; gauge-aligned field relative L2 error <=1% on supported nodes, with maximum-error reporting. These are experiment gates, not physical validation.
- [x] Record algorithm, budgets, sample counts, convergence history and approximation status in identity/receipts. Test interruption/resume and mismatched algorithm rejection.
- [x] Emit throttled progress to stderr for calibration and coarse extraction so Activity shows measured work without per-block log flooding.

## Task 4: Compare, review, deploy and relaunch

- [ ] Run exhaustive-versus-optimized synthetic and real comparisons; report measured speedup, source bytes/chunks, peak memory, retained storage and accuracy metrics. A failed gate blocks automatic selection of the approximation.
- [ ] Review connected callers, trust boundaries and reuse/resume identity. Run affected CLI tests and Studio contract/admission tests if configuration changes.
- [ ] Deploy verified minimal files with hash checks and rollback copies; preserve runtime configuration and active-service identities.
- [ ] Create a fresh full-region plan/run through MCP only after gates pass. Do not resume the old incompatible calibration accumulator.
- [ ] Monitor actual progress and terminal numerical receipts. Keep remaining-stage estimates separate from measured calibration duration.

## Stop and baseline evidence

- Run `2c6ab161-9f01-4501-a6ff-73896e005f16` stopped cooperatively through MCP action `ef261571-ea16-4f46-b7c6-7a597b9d80d6`; STOPPED, exit 0 at 2026-11-13 03:38:11 UTC.
- Final checkpoint: 28,225 / 11,417,917 native tiles in 1441.695 seconds, 19.578 tiles/s; 30,310,400 supported voxels observed.
- Constant-throughput extrapolation: 6.733 days remaining for calibration alone. Coarse products, fibres and field are additional work; this is not a total-run ETA.
- Hindsight search and initiative capture unavailable during planning (connection failure/timeout). No runtime or algorithm change applied yet.

## Implementation progress

- Candidate implementation isolated in `.superpowers/sdd/2026-11-13-accelerated-lasagna-calibration/cli`; native CLI checkout preserved.
- Exact Cartesian import sampling and sparse oriented interpolation, experimental bounded stratified calibration, partial checkpoints and throttled progress implemented. Source-ledger checks and unknown missing-chunk failures retained.
- Independent review found and prompted fixes for signed-axis reversals, field chunks exceeding read budget, interrupted sampling replay and thin shapes. Sampling aliasing remains an explicit limitation; sampled mode is off by default and receipts record `reference_validated=false`.
- 66 focused CLI tests passed after review fixes. All 390 Studio tests passed with the extended frozen parser contract. Full CLI suite exposed missing snapshot tools and test environment dependencies; repaired isolation and rerunning, no full CLI green claim yet.
- Real exhaustive field reference `794da1f1-10b8-4406-bdd4-69f26e61415f` launched via MCP on the supported small ROI; preparation completed in 41.85s. Field comparison awaits completion of AFV import/solver and a paired candidate run.
- No candidate deployment and no full-region relaunch yet. Retained logs and detailed rulings are in the plan workspace ledger.

## self-hosted Linux runner precision and timing evidence

2026-11-13: isolated reference/candidate field benchmarks completed on self-hosted Linux runner for ROI [4249,4309,5632,5888,4096,4352], 172.8 um requested spacing, same CUDA solver and original Lasagna/CT. A whole-fibre AFV superset for the ROI (399 complete fibres, geometry/IDs unchanged) avoids rescanning 934424 unrelated fibres in each comparison. All original block coordinates were scanned to select this conservative superset; original AFV SHA verified before and after. Original files and interrupted baselines remain intact.

- Both FIELD_READY, global_converged=true, same 74 imported curve pieces from 72 source fibres and 588 identical bounded constraint pairs. FIELD.json's legacy fibre_constraint_rows=0 is not populated by the bounded PairCatalog path; checked actual pairs.sqlite and matching PAIRS.json hashes rather than interpreting that counter as absence of constraints. A larger real region is also being compared before promotion.
- Gauge-aligned field relative L2 error 0; maximum absolute error 0. Support masks equal, orientation mode equal, signed axis difference 0 degrees, mean density difference 0, centre displacement 1.24097 um (within half-cell bound).
- Preparation 35.05194 → 21.50843 seconds (1.63x); whole benchmark 78.89912 → 65.57823 seconds (1.20x). The candidate used 565248 calibration samples instead of 3932160 native voxels, and avoided 497 CT cache accesses. This is not a full-region speed estimate.
- Linux focused suite: 66 passed in 102.08s, using isolated validation/testdeps; deployed environments unchanged.
- Remote evidence: `validation/accelerated-calibration-20261113/{reference-field,candidate-field,comparison.json,*-timing.json,focused-linux-final.log}` under Studio base. Larger comparison job `sh_1d3802bfa001B34IylsRJZa4Ym` uses ROI [4249,4377,5632,6016,4096,4480].
