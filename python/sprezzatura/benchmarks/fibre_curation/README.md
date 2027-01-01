# fibre-curation

This experimental Python 3.12 benchmark audits Dataset004 skeletons. It has no
runtime role in the SDK or the standalone engine. It keeps the original graphs.

## Acceptance contract

* FC1. The reader MUST reject any change to a pinned input or a mismatch of the
  CT frame, the CT digest or the WSM-only tile metadata. A tile has local phase.
  A comparison MUST use one tile for the entire window.
* FC2. The audit MUST measure arc length within the CT voxel-centre box. It MUST
  split at branches, exits and re-entries. A zero-length link adds no length.
* FC3. A supported one-turn step with stable flanks and a CT trough MUST create
  one priority review event. A constant path, an unsupported step or an arbitrary
  phase offset between tiles MUST NOT create a jump. Reversal MUST preserve
  event counts. An alert MUST NOT convert fibre voxels to background.
* FC4. The disjoint keep, review and unknown lengths MUST sum to the in-box
  length. Unknown length MUST NOT contribute to trusted coverage.
* FC5. The report MUST separate observed alerts from physical confirmation.
  A known synthetic step tests detector logic only. A switch between two
  annotation identities does not establish a physical layer change.

The regression checks in test_curation.py cover these cases. The field run and
its evidence have separate limits below.

## Reproduce the measurement

Use a separate Python 3.12 environment. NumPy and SciPy provide interpolation
and neighbour search. tifffile memory-maps the uncompressed source CT. No
dependency is added to the SDK. Use the [native worker](https://limegs.github.io/sprezzatura/guides/field/native-networks/#winding-surface-v3)
and its pinned WSM v3 checkpoint. The 31 pairs of SHA-256 digests in
dataset004.csv identify the [source files](https://dl.ash2txt.org/datasets/fiber-skeletons/Dataset004_sk-fibers-binary-20250728/).
Keep data, weights and results outside Git. Run from the repository root.

```sh
python3.12 -m pip install numpy==2.3.5 scipy==1.16.3 tifffile==2025.10.16
src=python/sprezzatura/benchmarks/fibre_curation
run=build/fibre-curation
worker=build/cpp/sprezzatura-nn
weights=$run/model/v3.pt
python3.12 "$src/test_curation.py"
python3.12 "$src/audit.py" --download --data "$run" --fields "$run/fields" \
  --worker "$worker" --checkpoint "$weights" --out "$run/results"
python3.12 "$src/recheck.py" --data "$run" --audit "$run/results" \
  --worker "$worker" --checkpoint "$weights" --out "$run/rechecks.csv"
```

Use new output paths. Omit --download for local CT and NML. To replay a
trusted cache, omit both --worker and --checkpoint on audit.py. Tile metadata
detects a frame mismatch. It cannot authenticate an arbitrary producer.
Compare the file digests in fields.csv between replays.

On Apple silicon the optional MLX adapter accelerates the first pass. Install
mlx==0.30.6 and mlx-metal==0.30.6 in the benchmark environment. Compile the
reader below and replace --worker "$worker" with --mlx-exporter "$run/export-ema"
on audit.py. The C++ reader checks the checkpoint before exporting the EMA
weights to a pipe. The adapter mirrors the native worker, including its
subtraction of the spatial mean in the coarse refinement block. It does not
produce the orientation head. The rotary mixing and reductions use different
floating-point orders from the CPU. This is an approximation. Recheck uses
the native CPU worker in both cases.

```sh
mkdir -p "$run"
c++ -std=c++20 -O2 -Iengine/src/nn -I/opt/homebrew/opt/openssl/include \
  "$src/export_ema.cpp" engine/src/nn/pth.cpp -L/opt/homebrew/opt/openssl/lib \
  -lcrypto -o "$run/export-ema"
```

## Measurement

The fields use the CT alone at inference. They contain the local WSM phase in
turns and the band probability. No M7, fitted fibre constraints, global winding
solve or PHerc1447 field enters the measurement. The WSM checkpoint has
horizontal-fibre training settings. Training independence is unknown. Treat CT
contrast and WSM as correlated evidence from the same scan.

* dataset.py reads XYZ annotations as ZYX. The full bounding box must match
  the TIFF name and dimensions. The voxel spacing is 7.91 µm. Linked coincident
  nodes contract before branch detection. Each in-box open chain uses equal arc
  bins of at most one voxel. A cycle has one arbitrary break. The mean CT signal
  at bin midpoints must exceed the sampled volume mean by 0.25 standard deviations.
* wsm.py uses one 256³ tile or eight overlapping 288³ tiles per cube. It applies
  a Gaussian filter with sigma 0.65 CT voxels and resamples each tile to 160³
  at voxel centres. The effective spacings are 12.656 and 14.238 µm. The tile
  nearest the test centre owns the complete comparison. Unsupported interpolation
  at its edges prevents a test. There is no phase subtraction across tiles.
* detector.py compares median phase on bins 8 to 16 on either side. Both flanks
  need median band probability at least 0.30 and median CT above the volume mean.
  CT statistics use every eighth sample on each axis. All 33 samples must lie
  within the predicted grid. An absolute difference of at least 0.50 turns gives
  a hit. Hits separated by up to eight bins form one event on that chain.
  Counts at 0.40 and 0.60 measure threshold sensitivity.
* Priority requires a difference from 0.70 to 1.30 turns, a range up to 0.25
  turns on each flank and a three-bin CT trough within seven bins of the hit.
  The trough must lie at least 0.4 standard deviations below the volume mean
  and one standard deviation below the weaker flank. These exploratory cutoffs
  are not calibrated likelihoods. A slow drift, short excursion or same-sheet
  change of fibre can escape this test.
* recheck.py rotates a 96³ native CT patch by 90 degrees in XY. The detector
  repeats the test within eight bins of each priority representative after the
  inverse rotation. An unsupported repeat is an abstention. Repetition measures
  stability to scale, window, backend and orientation together.
* controls.py joins distinct annotation trees with a straight bridge. Sample
  one pair per eligible source chain at most. The endpoints are 8 to 18 voxels
  apart with nearly parallel tangents and a transverse bridge. Pair selection
  never sees WSM. Test 49 bins around the bridge and the unchanged source.
  A switch can remain on the same sheet. Original traces can contain errors.
  The paired comparison includes only trials with assessment on both paths
  in the same tile. Directed trials can reuse the same fibres. unique_pairs
  counts unordered pairs of sampled indices. Neither rate estimates physical
  precision or recall.

## Interpretation

Each NPZ contains local ZYX midpoints, the global origin, source node pairs,
chain offsets, tree IDs and arc step in µm. Use the bin index in events.csv
to find the original annotation. Status 2 holds all hits and an eight-bin
margin for review, including any unsupported bins in that margin. Status 1
retains tested centres outside that mask with local band probability at least
0.30 and CT above the mean. Status 0 suppresses supervision elsewhere. Never
assign background to these abstentions. Assessment is a separate Boolean mask.
The denominator is the sum of clipped annotation lengths, with multiplicity.
This is trace coverage, not volume coverage or recall of unlabelled fibres.
Check summary.json only after all 31 cubes complete. Physical identity and
precision require a separate adjudication on registered CT.

## Local backend check

On s1_00497_01497_03997_256_0000 the native and MLX workers used the same
160³ input bytes. The maximum absolute difference was 0.00004831 for band
probability and 0.004559 turns for phase (rounded up). Both gave 48 alerts,
one with priority. Two of 21,137 status bins changed from keep on MLX to
review on CPU. The check covers one tile only. It does not establish numerical
equivalence on other tiles. The original measurement used a local MLX batch
driver with the same pinned EMA tensors. The optional adapter reproduced the
two cached maps exactly on this tile.

## Recovery contract

Run recovery as a separate, non-destructive experiment on the same CT-only
windows. These decisions apply to the benchmark only.

* FR1. Each local comparison MUST stay on one continuous chain and one WSM
  tile. If either flank or the phase stencil is missing, abstain.
* FR2. The neighbour test MUST require two distinct other trees that follow
  the path on both sides. Exclude both participants of each control trial.
* FR3. The 3D continuity test MUST require CT material along the path, two
  compatible tangents and small motion normal to the sheet.
* FR4. The paired surface test MUST follow two ordered, separated CT ridges.
  An exchange of their roles with a matching phase step MUST trigger review.
* FR5. A recovery MUST start in the original unknown mask and receive at
  least two votes. A review veto takes precedence. Do not use recovered
  samples as anchors. Report the individual tests with the same veto.
* FR6. The comparison MUST preserve the original matched control denominator
  and report original flags and injected switches separately. Report false
  acceptance at the bridge centre. A real false positive rate requires
  independently adjudicated labels.

Success requires a net coverage increase on the 31 cubes and no newly
accepted bridge centres on the original matched controls. Report any
regression in alerts on unmodified controls. Original traces can be wrong.

## Reproduce recovery

Use the same environment and the same verified fields as the audit. The
optional sensitivity check uses the Apple adapter and the native CT spacing.
It uses the same checkpoint and backend for both groups.

```sh
python3.12 -m unittest discover -s "$src" -p 'test_*.py'
out=build/fibre-recovery/results
python3.12 "$src/recover.py" --data "$run" --fields "$run/fields" \
  --workers 3 --out "$out"
python3.12 "$src/check_recovery.py" --data "$run" --run "$out" \
  --mlx-exporter "$run/export-ema" --checkpoint "$weights" --out "$out/rechecks.csv"
```

`recover.py` replays the audit from source. Its baseline directory preserves
double precision for the sampled positions so the pair search can replay the
original trials. Compare fields.csv, alerts.csv and the baseline object in
summary.json to fields.csv, events.csv and summary.json from the audit.

`recovery.py` uses 12 bins on either side of a centre. Each bin spans at most
one CT voxel. The phase, local normal and band anchors come from one WSM
prediction. An unstable normal, a large phase range, a sharp turn, a CT gap
or missing band support on both sides blocks promotion. These are local
heuristics. None certifies the identity of a physical sheet.

* FR1 and FR2. Bit 1 records two other tree IDs with positive CT contrast at
  three stations, consistent tangents and little relative normal motion.
  Search at most 48 nearby samples within 250 µm. Test the original
  annotations once. The two trees can share a physical layer or a label error.
* FR3. Bit 2 requires band anchors on both sides, mean CT above 0.4 standard
  deviations, a smoothed minimum above −0.18, tangent cosine above 0.90 and
  normal motion below 1.6 voxels per six-bin arm. The guard also inspects
  four-bin directions over the full window. A transverse detour between
  aligned outer arms returns a kept centre to unknown. This does not count
  as a phase alert.
* FR4. Bit 4 tests three CT profiles along a shared normal at −6, 0 and +6
  bins. Require a local central peak, a second peak at least six voxels
  away, a trough and stable order, positions and spacing. An exchange veto
  requires consistent normals and band probability of at least 0.30 on each
  flank. With that support, an exchange across the flanks and a phase change
  of 0.5 to 1.5 turns send the interval within eight bins to review.
  Count a new exchange cluster only if none
  of its hits was already in review. This local test can miss gradual
  transfers and contacts with unresolved peaks.
* FR5. The guards row applies both vetoes without promotions. Each single
  test shares these vetoes. The combined mask requires at least two bits.
  The evidence sources overlap. Do not interpret the vote as a probability.
  Each NPZ includes the original mask, votes, detour, exchange, recovered
  and final status. Use recovered as a separate candidate set. Keep the
  original supervision available for review.
* FR6. Compare alerts in the same central 17 bins and retention at the
  centre only. The matched cohort requires both paths to pass the original
  assessment somewhere in that interval and share a tile. The all_same_tile
  cohort includes unsupported pairs. Report both new and lost acceptances.
  The straight bridge exposed a blind spot at its shoulders and informed the
  guard design. The second stress test uses the same pairs and blends
  the two traces with a cubic smoothstep over 24 bins. Resample by arc about
  the common midpoint. Compute its own matched cohort. Neither test supplies
  independent ground truth. Reused traces and directed pairs are correlated.

`test_recovery.py` exercises the guards, incomplete support, distinct tree IDs,
ridge order, reversals, masking and matched denominators. `check_recovery.py`
draws up to two retained and two recovered bins per cube without replacement,
weighted by arc length within each group. Seed 40031 fixes the draw. Centres
need 16 bins per side. Also check every new exchange and mark short cases.
A rotated 96³ prediction at CT spacing tests for a phase alert near the
selected centre. It does not repeat the entire recovery decision. The
original audit used a native CPU recheck for priority events only.

## Bidirectional tracking contract

This experiment starts from the combined recovery mask. It tests whether two
independent CT tracks can meet along one continuous fibre. No M7 input is
allowed. Leave all original annotations and the previous decisions intact.

* FT1. Both tracks MUST start on opposite arms of one open chain. The tracker
  MUST use CT evidence at every step. Neither track may use the other track's
  positions or the intervening annotations to steer. Swapping the arms MUST
  preserve the decision.
* FT2. The orientation check MUST compare undirected local 3D fibre axes.
  A weak or isotropic CT tensor MUST NOT certify a fibre direction.
* FT3. Each test MUST use a complete window on one chain and one WSM tile.
  Missing context MUST leave the previous decision unchanged.
* FT4. A corroborated tracking conflict MUST suppress supervision without
  assigning background. An uncertain sample MUST require both positive tests
  and the previous CT continuity vote for promotion. Preserve all reviews.
* FT5. The report MUST keep the original matched pairs and the same-tile
  cohort. Count both additions and withdrawals. Report unmodified traces
  separately. Distinguish a conflict from a phase alert.

Check a straight tube, a gradual transfer, a reversed chain, a missing arm,
weak CT evidence, review precedence and the original directed trials. Compare
the two tests separately and jointly. Target fewer accepted gradual transfers
with less than one percentage point of net coverage loss. Report any loss of
unmodified controls. These controls cannot establish physical precision.

## Reproduce bidirectional tracking

Use the same Python environment, data and verified field cache as recovery.
Start with new output paths. The optional rotated check needs the MLX adapter.

```sh
src=python/sprezzatura/benchmarks/fibre_curation
run=build/fibre-curation
out=build/fibre-tracking/results
python3.12 -m unittest discover -s "$src" -p 'test_*.py'
python3.12 "$src/track.py" --data "$run" --fields "$run/fields" \
  --workers 3 --out "$out"
python3.12 "$src/check_recovery.py" --tracking --data "$run" --run "$out" \
  --mlx-exporter "$run/export-ema" --checkpoint "$run/model/v3.pt" \
  --out "$out/rechecks.csv"
```

The recovery subdirectory contains the previous measurement. Compare its
six CSV and JSON reports, excluding the optional recheck, with the previous
run. The tracking stage reads the same CT and WSM windows. It adds no
supervised model or fibre prediction. CT spacing is isotropic at 7.91 µm.

* FT1 and FT3. At each eligible centre, require 24 bins per side and complete
  phase in one tile. Each outer arm spans bins 16 to 24 from the centre.
  Require positive mean CT contrast and at least one WSM band anchor on
  each arm. The two WSM normals at the seeds must have dot product above
  0.70. Each arm supplies its own initial direction and step. The predictor
  advances four times by four local steps. Each step recentres on CT
  material within a transverse cross of radius 1.5 voxels. Update the
  heading from the previous and corrected directions. Stop using a track
  if a stencil leaves the CT or the material check fails.
* FT2. Estimate the fibre axis at the centre and four bins on either side.
  Form the structure tensor from central CT differences at a 3 × 3 × 3
  grid with two-voxel spacing. Use the eigenvector of least variation.
  Require a relative gap of 0.30 between the two lowest eigenvalues and
  mean squared gradient of at least 4 on the second axis. Compare axes
  with absolute dot products. Directed path tangents retain their sign.
  Strong CT alignment at two stations protects a bend that follows a
  visible fibre. A geometric turn can still count with inconclusive CT
  axes when it disagrees with both outer arms.
* FT4. The two predictions must pass on opposite sides of the proposed
  transfer, at least six voxels apart transversely, to flag separation.
  The orientation test looks for parallel outer arms and a displaced,
  rotated middle. When both tests flag a retained centre, return it to
  unknown. Count clusters of such centres on each chain with the original
  eight-bin grouping rule. These are identity conflicts. They add no
  phase alerts. For an upgrade, require the previous continuity vote,
  phase range below 0.40 turns, both forecasts within 2.5 voxels of the
  centre and each other, and compatible orientations at two or more
  stations. Single tests measure exclusions only.
* FT5. The previous and joint decisions use the same 49-bin trial. Report
  retention at the midpoint. The matched comparison always uses the prior
  WSM assessment on both paths. Missing tracking support never removes a
  pair from that denominator. The extended test blends over 36 bins
  instead of 24. It reuses the same traces and has its own matched cohort.
  Its results did not inform the thresholds. A withdrawal on an original
  path measures potential false rejection. A retained transfer measures
  potential missed changes. Neither is a physical label.

The tracked NPZ stores previous and final status, added and removed samples,
and the evidence masks. The assessed mask marks windows with eligible
geometry and field support. The supported mask further requires material
along both forecasts. The rotated check draws up to two bins per cube from
each of added, removed and assessed retained traces. It measures phase
sensitivity only. The regression tests in `test_tracking.py` include two
synthetic tubes, polarity and path reversal, missing context, isotropic
texture, veto precedence and fixed comparison cohorts.

## Multiscale tracking contract

The comparison starts from the bidirectional mask at `66c71bd`. Use only
the registered CT, annotations and CT-only WSM inference. Exclude M7.

* FM1. Every forecast MUST use one continuous chain and one WSM phase gauge.
  No missing arm may be filled by extrapolation, reflection or padding.
* FM2. Extending a directed control MUST preserve its original 49 samples.
  Reuse its original assessment and the original tile. Missing outer context
  MUST NOT change the comparison denominator.
* FM3. Withdrawal MUST require corroboration from at least two starting
  distances. Reversing a path MUST preserve the joint decision. Report
  single-scale disagreements separately from the joint decision.
* FM4. Prior review and identity vetoes MUST remain in force. A promotion
  MUST have the prior CT continuity vote and consistent positive evidence
  across scales. Never use a new decision to seed another decision.
* FM5. Report both gradual cohorts, the straight controls, added and withheld
  original centres, and arc length in each class. Select the 11 prior cases
  by the recorded decisions before scoring. Report every directed case.

Check incomplete arms, reversed paths, straight and switching tubes,
control extension, phase support and veto precedence. Target fewer accepted
transfers at both gradual durations, less than one percentage point of net
coverage loss and no newly accepted straight switches. Report any original
withdrawals. Synthetic identity changes do not certify physical jumps.

## Reproduce multiscale tracking

Use the recovery environment. Start with a new output directory. The two
optional rechecks need the same MLX adapter and pinned EMA weights.

```sh
src=python/sprezzatura/benchmarks/fibre_curation
run=build/fibre-curation
out=build/fibre-multiscale/results
python3.12 -m unittest discover -s "$src" -p 'test_*.py'
python3.12 "$src/scale_audit.py" --data "$run" --fields "$run/fields" \
  --workers 3 --out "$out"
python3.12 "$src/check_scales.py" --data "$run" --run "$out" \
  --mlx-exporter "$run/export-ema" --checkpoint "$run/model/v3.pt" \
  --out "$out/rechecks.csv"
python3.12 "$src/check_recovery.py" --tracking --data "$run" --run "$out" \
  --mlx-exporter "$run/export-ema" --checkpoint "$run/model/v3.pt" \
  --out "$out/sensitivity.csv"
```

The reference directory preserves the single-distance replay. Compare its
reports and NPZ files with the previous run. The output NPZ stores previous
and final status, eligibility, withdrawals, additions and scale masks.
Each scale mask stores one bit per row in this table.

| Bit value | Seed distance in bins | Outermost sample on each side |
| --- | ---: | ---: |
| 1 | 12 | 20 |
| 2 | 16 | 24 |
| 4 | 20 | 28 |
| 8 | 24 | 36 |
| 16 | 32 | 48 |

* FM1 and FM2. The seeds use the previous CT propagation at four bins per
  step. Inspect up to 48 bins per side, about 380 µm at the nominal pitch.
  Each control keeps its original tile and centre. Extend only on the
  original source and destination arms. For gradual switches, preserve the
  blend and its arc spacing. Stop at the shorter available margin. No
  synthetic crossing enters any other path or the neighbour index.
* FM3. For each scale require complete phase, compatible normals, material
  on both arms and at least one band anchor. Both predictions must reach
  CT material. Require at least six voxels of transverse separation, with
  the predictions on opposite sides of the centre. Check that the central
  tangent points across the gap. Test the three CT axes for evidence that
  supports a real bend. Two scales must reproduce both ordered positions
  within four voxels. Their seed intervals may share one endpoint but no
  segment. The subsequent forecasts can share CT evidence.
  Require bilateral band support at one of those scales or consistent
  normal displacement and phase drift at both. The latter requires at
  least four voxels and 0.35 to 1.5 turns in the same direction.
  The candidate mask allows overlapping intervals. The conflict mask
  requires separate intervals. The one_veto count uses any single scale
  with separation, directional drift and bilateral anchors. Both comparison
  counts measure withdrawals alone.
* FM4. Restore only unknown centres with the original CT continuity vote,
  two compatible meetings on separate intervals, bilateral anchors on both,
  stable phase and CT orientation, and no separation. The assessed mask
  records two material-supported forecasts on separate intervals. Preserve
  prior decisions elsewhere. The mask never overrides review.
* FM5. The prior cases are the matched 24-bin injections accepted by
  combined recovery and previously absent from the initial keep mask.
  Keep both directions when present. The rotated case check recomputes
  the multi-distance evidence for each injection and its unchanged source
  in one 96³ field. It tests sensitivity to scale, orientation and crop.
  The separate sensitivity sample checks nearby phase alerts only. Neither
  recheck changes the primary decisions.

The 24-bin and 36-bin cohorts and the prior cases informed development.
They are regression checks. An independent physical evaluation is pending.
Tests in `test_multiscale.py` exercise both traversal directions, the
original trial core, incomplete windows, overlapping seed intervals,
incompatible forecasts and status precedence.

## Fibre identity hypotheses contract

Use the multiscale mask at `c6f4c7c` as the reference. Keep the same CT,
CT-only WSM windows, annotations and directed controls. Exclude M7.

* FH1. At a contact the tracker MUST keep alternatives for one through
  fibre and two distinct continuations until the end of the window.
  A path MUST have CT support and stay inside one tile and one chain
  window. Do not use a trial label, partner ID or expected result in scoring.
* FH2. A competing pair MUST remain ordered and separated. Both tracks
  MUST beat the through path to claim a change of identity. Missing evidence
  and ties MUST abstain. Reversal MUST preserve the decision.
* FH3. Only a previously kept centre may be withdrawn. Preserve the
  previous review and unknown masks. Withhold supervision without assigning
  background. Keep original annotations and previous decisions available.
* FH4. Use the frozen matched cohorts and report the same-tile cohorts
  separately. Select the six prior missed trials by previous decisions
  before scoring. Report each directed result and its original control.
* FH5. Record the per-window evidence, retained length, withheld length and
  changes on artificial and unchanged paths. Keep the physical false
  positive rate unknown without independent adjudication.

Test straight and switching tubes, missing support, reversal, competing
paths, veto precedence and control selection. Target fewer accepted
transfers at both durations with less than one percentage point of net
coverage loss. Report all original withdrawals and unresolved prior cases.

## Reproduce the identity audit

Use the same dependencies, pins and verified field cache as the multiscale
audit. Use new output directories. The optional recheck uses MLX.

```sh
src=python/sprezzatura/benchmarks/fibre_curation
run=build/fibre-curation
out=build/fibre-hypotheses/results
python3.12 -m unittest discover -s "$src" -p 'test_*.py'
python3.12 "$src/identity_audit.py" --data "$run" --fields "$run/fields" \
  --workers 3 --out "$out"
python3.12 "$src/check_identity.py" --data "$run" --run "$out" \
  --mlx-exporter "$run/export-ema" --checkpoint "$run/model/v3.pt" \
  --out "$out/rotated"
python3.12 "$src/check_identity.py" --originals-only --data "$run" --run "$out" \
  --mlx-exporter "$run/export-ema" --checkpoint "$run/model/v3.pt" \
  --out "$out/originals"
```

The multiscale subdirectory contains the previous measurement. Compare its
masks, reports and control cores with the frozen run. Compare the tile hashes
in multiscale/reference/recovery/fields.csv. The identity stage only tests a
kept centre where at least one multiscale forecast separated. It preserves
the old decision if it cannot assess the alternatives. Coverage measures
retained supervision, including those unchanged decisions.

* At each radius of 12, 16 and 20 bins, take eight more bins on each side
  to estimate two unit tangents. Orient the chord by its largest absolute
  component before summation. Break ties in ZYX order. This prevents a
  rounding error at a decision threshold when the input order is reversed.
  The tangents must have dot product above
  0.5. The distance between the anchors along the mean axis must exceed
  1.5 times the radius. Require a transverse gap of 6 voxels to one radius.
* Compare the annotated route with two continuations, one from each
  anchor. They share a quadratic bend from the difference in tangents.
  Every four bins, retain the centre and four transverse offsets of
  1.5 voxels. Fix the annotated endpoints and the start of each competing
  continuation. Even extreme offsets leave at least three voxels between
  the continuations along the separation axis. The two searches separate
  exactly under this ordering constraint.
* Each sampled station needs an in-bounds CT value above -0.6 standard
  deviations and a valid WSM location in the same tile. At least one
  anchor needs band probability of 0.30. Score CT brightness, band support,
  contrast and phase changes. Add squared deviation from the common motion
  per squared step. Minimize total cost by dynamic programming over all
  five states, then divide by station count. Repeat without the motion
  penalty. Neither score is a calibrated probability.
* Subtract the larger competing cost from the through cost in each pass.
  Require a difference of at least 0.10 with motion and 0.02 without it
  at the same radius. Two passing radii withhold the centre. These nested
  comparisons can share evidence. They do not supply independent votes
  or change the disjoint seed rule of the previous multiscale stage.
  The single_veto columns measure sensitivity to allowing just one radius.
  This experiment only suppresses supervision. It cannot add a keep.
* The NPZ stores previous and new status, contact eligibility, assessment
  at two or more radii, removed centres, margin and image_margin in radius
  order. Missing comparisons use NaN. The report compares ms_keep with
  identity_keep. Original withdrawals are a proxy for false rejections.
  The directed transfers and the six prior cases are development controls.
* The rotated check repeats the identity comparison for each prior case,
  each changed control and their unchanged sources in shared 96³ crops.
  It also samples one withheld centre and one assessed retained centre
  per cube where available. Draw uniformly by bin in that order with the
  zero-based manifest position as seed. Use the same CT at native spacing
  and rotate the WSM input by 90 degrees in XY. In originals-only mode,
  centre a separate crop on every original that was previously kept and
  had at least two evaluable radii in the primary run. This sensitivity check
  leaves the primary masks unchanged. It cannot establish physical truth.

The synthetic tests in test_identity.py exercise full-path selection,
two distinct tracks, a tie without motion, clipping, short arms, reversal,
the previous vetoes, cohort membership and recheck boundaries.

## Segment texture contract

Use the Dataset004 measurement at `f721e91` as the reference. Keep its
31 CT and annotation pairs, CT-only WSM tiles and directed trials. Exclude M7.

* FS1. The tracker MUST follow each unbranched segment from both ends.
  Stop at branch, crop and chain boundaries. Use all available source arms
  of a trial separately. Preserve its 49-bin core and the unchanged source.
* FS2. Texture evidence MUST come from 3D CT neighbourhoods on the trace.
  Track the appearance of each arm beyond the contact. Validate predictions
  on separate samples nearer the contact. A label, a partner identifier
  or a difference between WSM tiles MUST NOT enter the texture scores.
* FS3. A withdrawal MUST require spatial deviation and positive texture
  evidence. Flat CT, missing context and unsupported comparisons MUST
  abstain. Reversing a chain MUST preserve the decision.
* FS4. Only a previous keep may become unknown. Preserve all reviews,
  prior exclusions and source annotations. Do not assign background.
* FS5. Freeze the two comparison cohorts and the four previously accepted
  directed transfers before scoring. Report the per-cube length partition,
  original withdrawals, retained transfers and support. Separate changes
  on synthetic transfers from physical confirmation.

Check asymmetric and reversed arms, distal evidence, uniform and broken
CT, status precedence, the original controls and all four prior trials.
Target fewer accepted 24-bin and 36-bin transfers and less than one
percentage point of coverage loss. Report the cost on unchanged controls.

## Reproduce the segment audit

Use the same Python 3.12 environment and pinned inputs as the identity
audit. The command requires a new directory. The sensitivity flag repeats
the CT comparison with two other neighbourhood sizes.

```sh
src=python/sprezzatura/benchmarks/fibre_curation
run=build/fibre-curation
out=build/fibre-segments/results
python3.12 -m unittest discover -s "$src" -p 'test_*.py'
python3.12 "$src/segment_audit.py" --data "$run" --fields "$run/fields" \
  --out "$out" --workers 3 --sensitivity
```

* The identity subdirectory replays the full reference. WSM supports the
  previous decisions. The new stage only reads CT and trace coordinates
  when computing texture. It never combines phase from different tiles.
  Only previously kept bins can lose supervision. Missing evidence leaves
  the previous status intact. A keep need not have passed a texture test.
* Each trial uses the original 49-bin core. Continue along the first source
  towards its beginning and the second towards its selected end. Use the
  original sampling step. Stop each side separately at the last complete
  step. An unmodified control uses its entire original chain. A clipped
  CT neighbourhood interrupts both directions of tracking.
* At each station sample a 3 by 3 by 3 lattice at spacing 2.5 CT voxels.
  Standardize by the same cube statistics as the previous stage. Clip at
  three standard deviations. Average gradient outer products over the
  eight cells and normalize the tensor to unit trace. Project onto the
  local tangent measured over six bins. Low energy or an undefined
  tangent contributes the isotropic value of one third outside the core.
* In each direction accumulate the entire arm through distance 36 from
  the contact. Require at least 12 distal bins on each side. Give equal
  weight to the history mean and an exponential mean with decay length
  64 bins. Check the local arm separately at distances 16 through 28.
  All four estimates need a mean gradient magnitude of at least 0.12.
  All 13 central samples need magnitude above 0.04 and a defined tangent.
  Magnitude is the square root of tensor trace before normalization.
* Estimate the two headings between distances 16 and 32. Require at least
  20 voxels of progress between anchors along the mean heading to assess
  the sample. Spatial conflict requires heading dot product at least 0.70
  and a transverse offset of at least six voxels. Directional conflict
  requires all four axial energy estimates at most one third minus 0.10.
  Over the 13 central bins, the annotated direction must have at least
  0.06 more mean normalized gradient energy than the mean heading.
  Only joint conflicts withhold a bin. No other bin changes status.
* The appearance diagnostic compares each near arm with both histories
  by Euclidean distance. Features are half the mean CT, central contrast,
  CT spread, gradient magnitude, normalized tensor norm and axial energy.
  The smaller advantage of the correct side is recorded. This diagnostic
  cannot trigger a withdrawal because texture can change on one fibre.
* For each CT radius, the NPZ stores the previous and current status,
  the assessment and removal masks, and five scores. These are gap,
  parallel, appearance, alignment and direction. Missing scores use NaN.
  The controls CSV uses the seg_ prefix. Compare identity_keep with
  seg_keep on the original matched and same-tile cohorts. The optional
  radius-1.5 and radius-3.5 directories hold independent runs of the same
  rule on the same CT. Changing the radius cannot change the primary mask.
  These are sensitivity checks. The controls informed development and
  cannot establish the physical false positive rate.

The tests in test_segments.py cover complete and asymmetric source paths,
the retained core, distant context, reversal, parallel tubes, missing
support, prior vetoes and fixed cohort membership.

## Collective fibre tracking contract

Replay the Dataset004 segment masks at `ab6074f`. Keep the CT inputs,
WSM-only tiles, annotation graphs and directed controls. Exclude M7.

* FB1. A neighbour MUST follow one unbranched trace through the complete
  contact. Count a tree at most once. Exclude the target tree on real
  paths and both source trees on every variant of a directed control.
  Never insert a synthetic path into the reference index.
* FB2. The cohort of neighbours MUST be selected without the trial
  label, the expected outcome or a target-dependent status mask.
  Require CT support and use a single WSM tile for the comparison.
  Nearby measurements on the same tree cannot corroborate each other.
* FB3. A withdrawal MUST require agreement of at least two external trees
  on relative movement across the contact. A shared bend and steady
  differential drift MUST NOT trigger a conflict. Missing context,
  disagreement and weak support MUST abstain. Reversal MUST preserve
  the decision.
* FB4. Only a previous keep can become unknown. Preserve review centres,
  exclusions and source annotations. Never assign background.
* FB5. Compare on the frozen matched and same-tile cohorts. Keep the
  four previous directed misses even if the tracker abstains. Report
  coverage, changes on original traces, and sensitivity to the required
  number of distinct trees. Leave physical false positives unestimated
  until independent labels are available.

Test shared motion, a single transfer, drift, duplicate trees, exclusion,
weak evidence, reversal, cohort membership and mask conservation. Target
fewer retained gradual transfers at both durations and less than one
percentage point of net coverage loss. Report the cost on originals.

## Reproduce the collective audit

Use Python 3.12, the pinned CT and annotation pairs and the verified
CT-only WSM cache from the previous measurement. Use new output paths.
Only the optional rotated check needs the MLX adapter.

```sh
src=python/sprezzatura/benchmarks/fibre_curation
run=build/fibre-curation
out=build/fibre-bundles/results
python3.12 -m unittest discover -s "$src" -p 'test_*.py'
python3.12 "$src/bundle_audit.py" --data "$run" --fields "$run/fields" \
  --workers 3 --out "$out"
python3.12 "$src/check_bundles.py" --data "$run" --run "$out" \
  --mlx-exporter "$run/export-ema" --checkpoint "$run/model/v3.pt" \
  --out "$out/rechecks.csv"
```

The segments subdirectory replays the primary segment measurement.
Compare its masks, reports, control rows and 136 tile hashes with the
reference. Run the same bundle rule on real and artificial paths.
The paired original excludes the partner tree as well as its own tree.
The real path excludes only its own tree. The two contexts can differ.

* Take five target stations at bins -32, -16, 0, 16 and 32. Define a
  common axis from the two outer arm headings. Require an acute angle
  between the headings and more than eight voxels of axial progress
  between stations. Require a valid local phase at the centre.
* The index contains the original unbranched chains. Sample anchors
  every eight bins in a canonical order with 24 bins of margin. Locate
  external traces crossing the central plane with at least 5.6 voxels
  of axial travel in eight bins. Intersect each with the same five planes
  by projecting knots up to 56 bins away. Reject backtracking and weak
  progress. Round the local increment to sample the original trace.
  Require axial error at most 1.5 voxels and transverse distance at most
  48 voxels. Keep the closest central match per distinct tree in each group.
  Omit the tree if the two smallest squared central distances differ
  by at most 1e-8 square voxels.
* For each neighbour, require mean CT above the cube mean at each outer
  pair and central CT above -0.6 standard deviations. All five stations
  must be in the target WSM tile with phase spread below half a turn.
  Require peak band probability at least 0.30 and a central phase
  difference below one turn. A local neighbour must also stay within
  0.45 turns of the target centre at all five stations.
* Use the local group if it contains at least two trees. Otherwise
  require three in the wider group. Wider neighbours can be on adjacent
  layers. They estimate shared motion and cannot certify sheet identity.
  A disagreement in a populated local group prevents substitution.
  The median of transverse offset changes from the central station
  estimates relative motion. A strict majority must agree within three
  voxels at the inner stations and five at the outer stations.
* Require a median shift of at least six voxels across the inner pair.
  Each half must contribute at least 20% in the shift direction. Neither
  outer arm may drift by more than 30% of the shift. A strict majority
  of agreeing neighbours must also support the change individually.
  Require at least five voxels of projected shift, at least 10% from
  each half and at most 40% drift per outer arm. Apply the two or three
  tree minimum to both agreement and individual votes.
* The NPZ stores the previous and final status, removals, assessment and
  selected group scores. Missing shifts use NaN. The controls CSV uses
  the bundle_ prefix. Compare seg_keep with bundle_keep. The local,
  wide and strict conflict columns show the local group alone and the
  wider group with two or three required trees. These are separate
  sensitivity rules. They do not change the primary decision.
* The optional check repeats each changed directed control and each
  prior case on a 160³ CT crop. Apply the same Gaussian blur and resample
  to 96³. Rotate 90 degrees in XY before WSM inference and undo the
  rotation on the maps. This tests sensitivity to the local field frame
  with the same CT and model. It does not replay earlier decisions.

The tests in test_bundles.py exercise the tracking contract, including
half-bin ties, both directed exclusions and local disagreement. These
cohorts informed development. The controls are regression measurements.
