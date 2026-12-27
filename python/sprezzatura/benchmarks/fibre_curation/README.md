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
dependency is added to the SDK. Use the [native worker](../../../../docs/guides/field/native-networks.md#winding-surface-v3)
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
