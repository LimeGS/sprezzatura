# E6 mesh and field corrections on PHerc1447

Keep mesh correction optional and prefer it for this local workflow.
The field adjustment alone increased mean absolute error. The combined
method had the lowest mean on unique correspondences. Its incremental
gain depended on two crops and on the treatment of ambiguous intersections.

## Measurement

Use the [protocol](FACTORIAL.md) and the [previous CT reference](RECTO_RESULTS.md).
The baseline is the native CPU recto lock at f6696b047976bf7768b864e5b44ff074d24f87ca,
re-extracted with the original level, WSM-only field, CT and fibre traces.
The 10 pilot crops supplied 4,382 real training profiles for the open-only
E6 forest. The eight evaluation patches have 64,552 seed vertices, 37,861
interior vertices and 6,261 visible half-height edges. The original paired
CSV SHA-256 is 3e948ad7762ffd45bc8cd31a828858a4b5a54e3b22989a7640382da1c54e046a.
C++ mesh-only depths agreed with open_only within 1.3e-14 voxel on these
6,261 rows. The original extraction reproduced faces exactly and nodes
within 1e-9 voxel. CT and the edge reference share a signal. The sample
favors open bands, covers 9.70% of vertices and has been inspected before.
This is a local proxy for alignment. It cannot validate the anatomical
recto, fused interfaces, global winding topology or ink legibility.

Compare signed depths in the original pre-lock frame. The two arms with
the original connectivity retain vertex identity. For the two new
triangulations, use unique intersections within 12 voxels of the seed.
No target depth enters the correspondence rule. The combined arm starts
with a new extraction and native lock on the adjusted field.

## Protected field and common comparisons

The table uses all 4,976 common rows. Distances are absolute errors in µm.
The last column shows the reduction in mean absolute error from native.

| Arm | Mean | Median | P95 | Within 8.64 µm | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 27.142 | 23.989 | 57.602 | 6.27% | — |
| Mesh | 9.687 | 3.879 | 37.104 | 65.72% | 64.31% |
| Field | 27.229 | 24.065 | 54.303 | 4.84% | −0.32% |
| Both | 8.950 | 3.901 | 33.933 | 66.38% | 67.03% |

The combination reduced the mesh-only mean by 0.737 µm (7.61%) and
increased the median by 0.023 µm. It won on four of eight crops.
Excluding 2600 and 9600 together in a post hoc check changed the difference
to a 0.199 µm loss. Vertices in one patch are spatially dependent.

| Crop | Common / visible | Native | Mesh | Field | Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| 900 | 315 / 315 | 21.07 | 6.83 | 23.25 | 6.88 |
| 2600 | 406 / 407 | 45.85 | 31.50 | 39.59 | 24.43 |
| 3650 | 6 / 6 | 18.82 | 4.60 | 19.65 | 6.25 |
| 4400 | 1337 / 1348 | 24.58 | 10.83 | 26.20 | 10.80 |
| 5550 | 358 / 361 | 26.46 | 8.41 | 26.93 | 8.28 |
| 6500 | 1253 / 1253 | 27.91 | 4.57 | 28.31 | 5.11 |
| 7600 | 27 / 27 | 31.37 | 6.94 | 32.98 | 8.39 |
| 9600 | 1274 / 2544 | 24.75 | 7.71 | 24.29 | 6.58 |

## Coverage and sensitivity

Field alone yielded 5,007 unique hits and the combination yielded 5,014.
Crop 9600 accounted for 1,270 of 1,285 common exclusions. The original
native mesh already had 1,202 multiple hits. Ambiguity cannot establish
a new sheet error. The fallback calculation uses each arm's available
values and the native depth for its own missing or multiple hits.
It is a scoring convention, not a new mesh. The symmetric check requires
unique ray hits on all four meshes, including the original pair.

| Sensitivity, MAE in µm | Rows | Native | Mesh | Field | Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Symmetric intersections | 4960 | 27.127 | 9.664 | 27.226 | 8.939 |
| Threshold 80 | 4976 | 29.970 | 11.037 | 30.104 | 10.168 |
| Native fallback | 6261 | 26.932 | 10.083 | 27.009 | 12.371 |
| First proposal without gradient check | 4975 | 27.140 | 9.687 | 27.228 | 8.951 |

Of 1,835,008 grid nodes, 199 had conflicting gradients before protection,
107 within 0.35 turns of the level. The counts were 14 in 4400, 36 in
7600 and 149 in 9600. Independent NumPy differences found zero remaining
conflicts after protection. This test cannot certify behavior between nodes.
The unguarded replay reproduced the original proposal. The protected run
repeated with identical metrics, paired depths, forest, fields and vertices.

## Reproduce

Prepare /tmp/rmesh, /tmp/hv-dense and /tmp/rout with the previous replay.
Use the same toolchain for extraction and correction and fresh output
directories. The standalone CLI uses the exported NPY forest without Python.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1
bench=benchmarks/hv_boundaries
cmake -S . -B build/e6cli -DWF_WORKFLOW=ON -DWF_NN=OFF -DWF_CUDA=OFF -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O1 -g0"
cmake --build build/e6cli --target sprezzatura -j6
g++ -std=c++20 -O2 -Iengine/include "$bench/recto_native.cpp" build/e6cli/engine/src/workflow/libwf_workflow.a build/e6cli/libwf_cpu.a -lz -lcrypto -ldl -pthread -o build/e6extract
python3 "$bench/test_factorial.py"
set -- build/e6cli/sprezzatura build/e6extract /tmp/rmesh /tmp/hv-dense /tmp/rout/paired.csv
python3 "$bench/factorial.py" "$@" /tmp/paired-safe
python3 "$bench/factorial.py" "$@" /tmp/paired-raw --diagnostic-unguarded
```

The native correction regression, 29 SDK command tests, four new checks,
eight recto tests, six local surface tests, H/V unit and CLI checks,
generation checks and Python lint and formatting passed. Independent
read-only review covered both field proposals. Repository-wide checks
remain pending due to missing development headers and partial Git history.
