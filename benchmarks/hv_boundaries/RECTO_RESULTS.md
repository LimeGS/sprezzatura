# Local recto alignment on PHerc1447

**Decision. Keep these methods experimental.** The smallest mean error on
visible edges came from the four-depth model trained on open profiles alone.
Adding simulated contacts helped on matching simulations but hurt on open CT.
The final E8 mesh reduced mean absolute error by 60.74% relative to the native
recto lock on the visible subset. No independent labels establish accuracy on
the physical written face or at fused contacts.

## Comparator and reference

The [protocol](RECTO_PROTOCOL.md) uses the [same pinned inputs](DENSE_RESULTS.md).
The baseline is c31b206e93c08a9c7b33fe2ada9efd1ba8e4d48b. We called
extract_surface_nets and lock_mesh_to_sheet on CPU. Each patch uses the
half-integer level nearest the median local WSM-only field, 17.28 µm grid,
unit step in W, local uint8 CT at 8.64 µm and the available cropped traces.
The lock uses recto mode with the other defaults. It prefers the H depth
when available and otherwise uses CT. No surface probability input was
supplied. These local patches omit turn unwrapping, the global solve, Stage 2
pixel refinement, flattening and ink inference. The production defaults stay
unchanged. This measures a different target from the earlier gap experiment.

The axis is the original Surface Nets normal along increasing W. For the
reference only, find the closest material run by center within three voxels
of the seed. Reject ties. Require 3 to 14 samples at or above 80 with two
dark samples on each side, local contrast at least 35 and half-height width
2 to 14 voxels. Interpolate the inward rising edge at half local contrast.
Select on the original seed before scoring any arm. This favors open, locally
centered bands. The reference and predictors use the same CT. The label can
pick a delamination or a different turn. H depth and CT edge are distinct
targets. The sign convention and physical side require independent checks.

Of 64,552 evaluation vertices, 37,861 had the 15-voxel margin and 6,261 had
a reference (16.54% of interior vertices, 9.70% of all). All methods use
exactly these rows. The 41 prior visual cases were not used as labelled targets.
The eight crops were already inspected. Adjacent vertices share evidence.
Treat this as an exploratory single-scroll result. The ten pilot crops supply
4,382 open training profiles. No evaluation rows train the regressors.

## Paired real CT results

Distances are absolute micrometres unless specified. A hit is within 8.64 µm.

| Method | Mean | Median | P95 | Hits |
| --- | ---: | ---: | ---: | ---: |
| Native recto | 26.932 | 23.842 | 58.059 | 7.14% |
| Constant from Surface Nets | 16.955 | 14.690 | 41.415 | 30.78% |
| Constant from native lock | 14.709 | 10.883 | 42.954 | 40.19% |
| E4 local edge | 11.468 | 3.600 | 46.238 | 61.59% |
| E6 open training only | 10.083 | 3.840 | 39.825 | 65.26% |
| E6 with E5 | 10.962 | 4.696 | 40.414 | 62.93% |
| E6 with E5 and smoothing only | 10.946 | 5.093 | 40.041 | 62.63% |
| E7 with traces and smoothing | 10.920 | 5.086 | 40.041 | 62.56% |
| E8 intensity fit after E7 | 10.573 | 4.049 | 40.269 | 64.03% |

E8 improved 5,945 vertices, worsened 251 and tied 65 within 0.000001 voxels.
It met the median goal of 4.32 µm but missed the P95 goal of 12.96 µm.
Its signed bias was +7.97 µm. With the fixed 80 crossing as an alternative
reference, mean error went from 29.746 to 12.071 µm. Only 122 test bands
had distinct H then V peaks above the probability floor. On these, native
error was 37.985 µm, open-only 18.242 and E8 18.410. Only five bands had
the opposite peak order. Scores cannot validate H and V depth recovery.

| Crop | References | Native | Open only | E6 with E5 | E8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 900 | 315 | 21.07 | 6.83 | 6.71 | 7.01 |
| 2600 | 407 | 45.79 | 31.47 | 33.09 | 32.52 |
| 3650 | 6 | 18.82 | 4.60 | 3.70 | 3.42 |
| 4400 | 1348 | 24.53 | 10.79 | 11.53 | 10.65 |
| 5550 | 361 | 26.53 | 8.41 | 9.88 | 9.82 |
| 6500 | 1253 | 27.91 | 4.57 | 6.08 | 5.37 |
| 7600 | 27 | 31.37 | 6.94 | 7.01 | 6.90 |
| 9600 | 2544 | 25.46 | 9.69 | 10.27 | 10.19 |

The mean of the eight crop means was 27.69 µm native and 10.73 µm for E8.
The worst E8 crop was 2600. Two crops have fewer than 30 references.

## Simulation and mechanisms

- E5 translates the previous material run up to the assigned band in one
  dimension. Keep the original target coordinate fixed. Require three previous
  bright samples and a gap of 2 to 7 voxels. Apply Gaussian blur (sigma 0.35,
  0.6 or 0.9 voxel) and noise (sigma 3 intensity units). Blur only the measured
  17-sample input window. Training adds 3,483 cases. Test uses 5,407 separate
  source vertices. These are profile simulations with no deformed 3D volume.
- E6 fits a multi-output Extra Trees regressor with 48 trees, five samples
  minimum per leaf and seed 1447. Features are CT values at offsets −8 through
  +8 and differences. Ordered targets are the two half-height edges and two
  interior peaks. Only 55 pilot profiles had the expected order at 0.25 or
  higher in both channels. Use quarter and three-quarter thickness when
  peaks are missing, outside the edges or inconsistent. Interior positions
  therefore rely mainly on a prior. Convex leaf averages preserve order.
- E4 is a separate comparator. Fit a quadratic around a rising gradient near
  a pilot-calibrated offset. E7 uses five consecutive samples from each
  supported trace, tangent consistency and three adjacency smoothing passes.
  Only 896 scored vertices received direct trace adjustments. E8 uses two
  material intensities and two backgrounds from the profile. It searches
  three Gaussian widths and quarter-voxel recto shifts within ±1.5 voxels.
  Normals stay fixed. There is no joint tilt or scanner calibration.

| Synthetic profile MAE in µm | Constant from seed | Open only | E6 with E5 |
| --- | ---: | ---: | ---: |
| Translated contact | 17.559 | 26.483 | 14.036 |
| Smoothed contact with seam erased | 17.559 | 30.954 | 22.624 |

The second test is an additional sensitivity check. It replaces the four
samples around the seam by linear interpolation before identical blur and
noise. E6 loses to the constant under this condition. The synthetic comparison
uses raw depth predictions. There is no native mesh re-lock on synthetic CT.
The synthetic improvement cannot be attributed to real fused contacts.

## Geometry and verification

We discarded an early trial that allowed 0.5 turns and padded some simulated
features. The reported run matches the 0.35-turn contiguous half-voxel search
with local pitch limits and 120 µm cap. All alternatives backtrack toward
the native mesh under a 0.35 normal cosine and 1.45 symmetric triangle stretch
test relative to Surface Nets. Outside-field steps fail. We froze the vertices
of 707 native faces already flagged by the symmetric check. No new flagged
faces in the three exported alternatives. E8 clamped 16,289 of 37,861 proposals
and backtracked 10,039 including 730 reversions. These checks cover local
geometry only. Global intersections and sheet identity remain untested.

Two final evaluations produced identical outputs. The focused C++ checks,
CLI tests, six local surface tests, eight recto tests, formatting, lint and
mesh verification passed. The local build used the matching native CPU
translation units with unused sections removed. Full repository checks remain
pending due to missing ICU and nlohmann_json development files and incomplete
Git history in this checkout.

## Reproduce

Start at the repository root. Use the CPU workflow build and replay from
the [dense study](DENSE_RESULTS.md), including the original /tmp/hv-cache
and /tmp/hv-dense directories. Add scikit-learn 1.8.0 for the optional
multi-output baseline. It is not a dependency of the standalone engine.
Use fresh result directories.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1
bench=benchmarks/hv_boundaries
make -f benchmarks/Makefile build/benchmarks/recto_native
python3 "$bench/test_recto.py"
python3 "$bench/recto_mesh.py" /tmp/hv-dense /tmp/hv-cache build/benchmarks/recto_native /tmp/rmesh
python3 "$bench/recto_run.py" /tmp/rmesh /tmp/hv-dense /tmp/rout
python3 "$bench/recto_verify.py" /tmp/rmesh /tmp/rout
```

Depth columns in paired.csv and synthetic.csv use CT voxels. Vertex indices
are zero-based. Each NPZ uses local XYZ voxel coordinates. Add 128 times
xyz_chunk from crops.json for global coordinates. The arrays seed, native,
open_only, E6 and vertices (E8) share faces. Depths for valid rows are signed
R,H,V,B offsets from seed along normals. Only R has mesh geometry checks.
The paired CSV SHA-256 was
`3e948ad7762ffd45bc8cd31a828858a4b5a54e3b22989a7640382da1c54e046a`.
