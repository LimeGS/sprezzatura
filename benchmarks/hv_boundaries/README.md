# Signed fibre transitions in PHerc1447

See [E4 through E8](RECTO_RESULTS.md) for native recto locking, paired mesh
errors against visible CT edges and simulated contacts.

See the [dense follow-up](DENSE_RESULTS.md) for the raw CT audit of all 1,104
transitions and the local surface comparison. The results below describe the
original sparse trace experiment.

**Experimental. Physical acceptance is false.** This CPU study tests whether the
order of the two families helps identify candidate boundaries. It does not
move vertices, split sheets, change the winding field or approve a surface.

## What we found

We measured 46,308 profiles in 18 distinct 128³ CT crops of PHerc1447 at
8.64 µm per voxel. Ten pilot crops supplied 26,837 profiles. We kept the same
settings for eight follow-up crops with 19,471 profiles. All crops come from
one scroll. Rays overlap, and adjacent detections can reuse the same traces.

The primary proxy was at least two of three central interpolated CT samples
below 80 on the uint8 scale. The samples need not be consecutive. A low value
can reflect a void or damage. It cannot establish which sheet owns the point.

| Group | Method | V to H dark / total | H to V dark / total | V to H near E0 | H to V near E0 |
| --- | --- | --- | --- | --- | --- |
| Pilot | E2 | 225 / 1746 | 118 / 1900 | 97 | 60 |
| Pilot | E3 | 207 / 1606 | 107 / 1763 | 91 | 57 |
| Follow-up | E2 | 322 / 1518 | 164 / 1818 | 148 | 80 |
| Follow-up | E3 | 284 / 1263 | 137 / 1526 | 137 | 65 |

At threshold 80 the follow-up rates were 21.21% versus 9.02% for E2, and
22.49% versus 8.98% for E3. The effect was positive in six of eight crops.
The equal-crop mean E2 difference was 12.01 percentage points. An exploratory
two-sided sign-flip test across the eight crop differences gave p = 0.08594
(E3 p = 0.05469). These descriptive tests assume exchangeable signs under
the null. They do not establish generalization across scrolls. E2 rates at
thresholds 70 and 90 were 15.22% versus 5.72% and 28.59% versus 13.42%.

Coverage was low. In the follow-up set, 148 of 11,503 E0 candidates had a
V to H match within two samples on the same ray (1.29%). E3 retained 137.
The pilot had 97 matches for 12,836 E0 candidates. E1 retained both signs
(3,336 follow-up transitions, 228 near E0). The per-candidate and distinct
matched E0 counts agree here. E2 had 1,104 follow-up V to H transitions with
zero dark samples. Their physical identities are unknown.

**Decision.** Keep the signed cue for investigation. Do not use it to authorize
a split. The E3 support criterion slightly increased the pooled dark fraction
and lost 11 positive-order matches. It does not prove that a fibre crosses a
contact. Evaluate dense maps and complete traces on independently marked
contacts before changing the solver. Include damaged regions and joins.
Report false splits, missed boundaries, localization error in µm, sheet switches
and recovered area on different scrolls. Keep the reference separate from W.

## Reproduce

Use the repository root and a CPU workflow build with WF_WORKFLOW enabled.
The Makefile uses BUILD=build/cpp unless you specify a different build.
The unit test only needs a C++20 compiler. The file test also needs NumPy.

```sh
make -f benchmarks/Makefile check-hv
make -f benchmarks/Makefile build/benchmarks/hv_boundaries
python3 benchmarks/hv_boundaries/test_cli.py build/benchmarks/hv_boundaries
python3 benchmarks/hv_boundaries/replay.py build/benchmarks/hv_boundaries \
  /tmp/hv-cache /tmp/hv-run-01 --fetch
```

The optional replay uses curl, Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and
numcodecs 0.18.0. Use a new output directory. Omit --fetch for offline replay
with an existing cache. It verifies the SHA-256 of each input range, generates
crops, writes six CSVs per crop and compares three orientation controls with
the original run. Keep the cache and all output outside the repository.

- [LimeGS PHerc1447](https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/tree/c58fda022e2522da49bc8affa3eebdbbef437ad5)
  supplies Ridge SPZFIBR1 traces and the WSM-only field. The CT comes from
  the Vesuvius Challenge open data volume 20250521151220 cited by the dataset.
  No CT, weights or traces are committed.
- [crops.json](crops.json) keys are decimal MB offsets into fibres.bin.
  Each entry pins a 4 or 8 MiB range and the half-open subrange of complete
  records. The field range uses inclusive byte endpoints. xyz_chunk identifies
  the CT chunk in XYZ order. Field chunks were located via CRC32C-checked
  Zarr v3 shard indexes. The replay uses the pinned ranges directly.
- For each byte range, select the CT chunk that maximizes the smaller of
  the two family point counts. Ties use ascending XYZ order. Pilot windows
  1700 and 8100 had no common chunk and were excluded before scoring.
  This selection favors traces and is not a random sample of the scroll.
- Use the original source voxel coordinates. The field has spacing 17.28 µm
  and origin (0, 4147.2, 0) µm. Smooth the WSM-only chunk with Gaussian sigma
  1.25 cells. Compute the full XYZ gradient. Use increasing W as the assumed
  outward direction. This assumption is uncertain in folds. Use a six-voxel
  lattice inside the CT crop and discard unsupported or extreme gradients.
- The dataset contains sparse polylines. The replay computes family scores
  from these traces, without access to the original dense probabilities.
  It uses the same traces for E3, so E3 is not independent corroboration.

## Candidate contract

The command takes a crop directory, finite CT floor and one control mode
(normal, swap, reverse or both). Supply isotropic voxels and aligned arrays.

| Input | Layout |
| --- | --- |
| ct.npy | ZYX scalar crop, 2 to 256 samples per axis |
| rays.npy | N by 6, local XYZ voxel center followed by outward unit XYZ normal |
| fibres.bin | Local SPZFIBR1 crop, 0 V and 1 H, up to 64 MiB |
| qual.npy and validity.npy | Optional dense ZYX2 V,H probabilities and binary ZYX mask |

Use dense evidence or traces or both. Dense scores take precedence.
Traces provide E3 support. Sample offsets from -22 through +22 in voxel steps
with trilinear interpolation. Invalid support breaks the profile. All emitted
centers require valid CT context through four samples on each side.

| Stage | Observable criterion |
| --- | --- |
| E0 | The scalar [paired gate](../../engine/include/wf/multi_turn/paired_bands.hpp) applied to the same 3D ray. Require complete runs with at least 3 bright samples, at least 2 intervening dark samples and center spacing at least 6. Excludes graph propagation and other production guards. |
| E1 | Both orders. Use the midpoint of consecutive opposite dominant flanks up to 7 samples apart. Require two stable samples on each side. The stronger score must reach 0.25 and the absolute difference must reach 0.25 times the sum. |
| E2 | Keep V to H. Use H to V as the opposite-order control. |
| E3 | Require local segments of the expected families on opposite sides within 6 samples. Each segment spans at least 4 voxels, with limited normal drift, bounded point gaps and non-collinear directions. |

Trace scores use the maximum Gaussian response of nearby points, with sigma
3 voxels laterally and 1 in depth. The CT intensity does not select E1–E3
events. The rays and traces still derive from CT. CSV order 0 marks E0,
+1 marks V to H and -1 marks H to V. The continuous column flags local E3
support. Depth is relative to the ray center. ct_drop is the mean of the four
flank samples at distances 3 and 4 minus the central three-sample minimum.

[Unit checks](../../tests/unit/hv_boundaries_test.cpp) cover fused material,
gaps of 0–3 samples, inversion, missing evidence, weak signals and false
support. [File checks](test_cli.py) cover dense ZYX2 input, all four modes,
invalid masks, shapes and truncation. The [replay](replay.py) checks every
crop for the expected sign and depth symmetry at threshold 80. These controls
check implementation consistency. They cannot validate the anatomical labels.
