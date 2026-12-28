# Dense H/V follow-up on PHerc1447

**Keep the cue for review. Do not split sheets from this result.** Adding
signed anchors increased mean absolute error on visible gaps by 0.0715 µm.
The 41 most promising detections still need independent physical labels.

We used [the fixed protocol](PROTOCOL.md) and the [original crops](README.md)
from 48e59ef. All 46,308 profiles and all 18 cubes come from one scroll.
The eight evaluation cubes were already used in the trace study. Rays overlap.
This is a paired exploratory analysis. The CT supplies the networks and the
evaluation proxies. Agreement cannot establish sheet identity.

## 1. Dense probabilities

We ran the pinned AFV V2 network on the original CT at 8.64 µm per voxel.
We normalized each 128³ cube independently and used CPU float32 with eight
threads. We kept unpooled V and H channels 1 and 2 after four-class softmax
at 37,748,736 sites. We did not assign the intersection score to either family.
There was no exterior context. The core analysis drops candidate centers
within 16 voxels of an edge. The normal follows increasing W from the WSM-only
field. Its sign is a convention and can be wrong locally.

Dark means at least two of three central samples below 80. Coverage counts
distinct E0 CT candidates with a same-ray V to H change within two samples.

| Data | V to H dark / total | H to V dark / total | E0 coverage |
| --- | ---: | ---: | ---: |
| Dense pilot | 512 / 2836 | 333 / 3252 | 168 / 12836 |
| Sparse evaluation | 322 / 1518 | 164 / 1818 | 148 / 11503 |
| Dense evaluation | 516 / 1831 | 249 / 2107 | 189 / 11503 |
| Dense evaluation core | 495 / 1755 | 217 / 1971 | 186 / 11315 |

The two dense evaluation dark fractions were 28.18% and 11.82%.
Coverage rose from 1.29% to 1.64%. Differences also reflect the network
and sparse trace selection. The experiment cannot isolate pooling alone.

## 2. Raw CT audit

We replayed every sparse evaluation V to H change with zero dark samples.
We verified the central minimum and threshold at all 1,104 positions against
the original uint8 volume on the C++ sampling lattice. The three central
samples were all at least 80 in every case. We also tested 1,570 H to V
controls with the same central condition.

The lateral test uses only CT values and the estimated local frame. It looks
for bounded valleys along eight spokes. See the protocol for all thresholds.
A partial result has at least one supported spoke but fewer than two opposed
pairs. After review we required the full ±14 sample window on all spokes.
Missing context is a separate outcome. It is never counted as absent support.

| Test | V to H | H to V control |
| --- | ---: | ---: |
| Original events | 1104 | 1570 |
| Bilateral CT | 70 | 29 |
| Partial CT | 656 | 559 |
| No lateral support | 343 | 927 |
| Incomplete window | 35 | 55 |
| Same order in dense scores within two samples | 641 | 901 |
| Opposite order within two samples | 3 | 0 |
| Both bilateral CT and same order | 41 | 13 |

The last three rows overlap the CT categories. Joint evidence occurred in
3.71% of original V to H records and 0.83% of controls. These controls have
no physical labels. The comparison cannot estimate precision or false splits.
Within each crop we linked original event centers up to two voxels apart.
The 1,104 events form 703 connected groups. The 41 joint events occupy 36
of those groups and 40 events are in the core. A group can span multiple
voxels through a sequence of links. It is not a physical sheet count.

## 3. Local reconstruction

Each fit uses the same 9 by 9 tangent grid with the central 3 by 3 anchors
withheld. We compared CT alone with adding V to H or reversed H to V anchors.
All arms require an opposed pair of CT anchors outside the withheld area.
We used the closest visible E0 gap within six samples of the fixed ray origin,
excluding ties. The estimator receives the origin without the reference depth.
This withholds anchors only. The networks still see the CT. This test evaluates
local interpolation, with no global winding-field solve or mesh update.

Of 5,417 visible targets, 5,265 had eligible fits across all three arms.

| Fit | MAE (µm) | P95 absolute error (µm) | Within 2 voxels |
| --- | ---: | ---: | ---: |
| CT | 11.421 | 44.613 | 4112 |
| CT + V to H | 11.492 | 44.662 | 4092 |
| CT + H to V | 11.723 | 44.397 | 4069 |

V to H improved 648 fits, worsened 673 and left 3,944 unchanged within
0.000001 µm. Among the 1,321 fits with V to H anchors, MAE rose from
11.933 to 12.218 µm. Seven of eight crop means increased.

| Crop | Eligible | CT MAE (µm) | CT + V to H MAE (µm) | Joint events |
| --- | ---: | ---: | ---: | ---: |
| 900 | 474 | 10.946 | 10.969 | 0 |
| 2600 | 607 | 10.828 | 10.825 | 3 |
| 3650 | 29 | 12.334 | 12.652 | 3 |
| 4400 | 1715 | 9.935 | 9.989 | 9 |
| 5550 | 520 | 16.500 | 16.657 | 1 |
| 6500 | 832 | 8.073 | 8.166 | 12 |
| 7600 | 40 | 19.847 | 19.957 | 2 |
| 9600 | 1048 | 14.200 | 14.297 | 11 |

We separately attempted all 1,104 unlabelled contacts. The fit abstained
on 642 and returned three estimates on 462. Adding V to H moved the center
by a median absolute 2.421 µm relative to CT alone. This displacement
cannot measure accuracy. Independent annotations across compressed regions,
damage and joins are needed to measure switches and false splits.

## Reproduce

Use the CPU benchmark and offline replay instructions in the README. Start
with an empty output directory for each stage. Install the replay dependencies
plus PyTorch 2.8.0+cpu and dynamic-network-architectures 0.4.5. The model
loader executes third-party Python and reads a checkpoint. Review the pinned
[upstream source](https://huggingface.co/Qualzz20/afv_fiber_9um_v2/tree/2a8a26a70754a5d90aeca91f9ef8e7130e6e4f81)
first. The loader checks SHA-256 for all three files before import.

```sh
set -eu
bench=benchmarks/hv_boundaries
exe=build/benchmarks/hv_boundaries
model=/tmp/afv-v2
revision=2a8a26a70754a5d90aeca91f9ef8e7130e6e4f81
mkdir "$model"
for f in model.py plans.json checkpoint_final.pth
do
  curl -fsSL "https://huggingface.co/Qualzz20/afv_fiber_9um_v2/resolve/$revision/$f" -o "$model/$f"
done
python3 "$bench/test_local_surface.py"
python3 "$bench/dense.py" "$model" "$exe" /tmp/hv-run-01 /tmp/hv-dense
export OPENBLAS_NUM_THREADS=1
python3 "$bench/validate_dense.py" /tmp/hv-dense /tmp/hv-val-01
python3 "$bench/validate_dense.py" /tmp/hv-dense /tmp/hv-val-02
diff -qr /tmp/hv-val-01 /tmp/hv-val-02
```

The sparse rows matched byte for byte. The CT baseline and swap, reverse
and combined controls passed in every cube. Two runs of the analysis on
the same dense arrays produced identical files. The C++ checks, CLI file
tests and six Python tests passed. The full project checks remain pending
because this partial checkout lacks native dependencies and Git history.

The result directory contains summary.json, controls.csv, surfaces.csv
and PHerc1447-HV-1104.csv. Surface depths use voxels. The event ledger
uses original XYZ voxel coordinates and signed shifts in µm. Empty shifts
mean abstention. The event ledger SHA-256 for this run was
`b48c6e113c5d437747742adcba1690348bcf37a6b093c154997532bfea28c847`.
