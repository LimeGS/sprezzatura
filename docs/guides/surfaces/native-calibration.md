# Calibrate a spiral from a winding field

Use `calibrate-spiral` before [turn extraction](native-turn.md). This CPU command
estimates the axis of a scroll. Supply fibres or CT data to estimate more
parameters. The command uses the C++ engine.

## Make a calibration

Save this example as `calibration.json`. Replace the paths, spacing and
field units per sheet with the values for your scan.

```json
{
  "field": "field.npy",
  "mask": "support.npy",
  "origin_xyz_um": [0, 0, 0],
  "spacing_xyz_um": [32, 32, 32],
  "geometry_sheet_step": 2,
  "ct": "ct.zarr/0",
  "ct_spacing_xyz_um": [8, 8, 8],
  "fibres_afv": "fibres.afv",
  "fibres_geometry": "fibres.json",
  "family": "HV",
  "apply_estimates": false
}
```

Only `field` is required. Remove optional inputs that you do not have.
Use a new output directory for each run.

```sh
sprezzatura calibrate-spiral --config calibration.json --output calibration
```

1. Read `SPIRAL-CALIBRATION.json`. Examine the detected core and measured
   Z range on CT. Examine the estimates and the number of samples.
2. If you have measurements, set explicit values for `h`, `sheet_step`,
   `phase` or `hv_offset_sheets`. To accept usable estimates, set
   `apply_estimates` to `true`. Run the command again with a new output path.
3. Copy `sheet_step` from the output `recipe.json` to the top level of the
   extraction recipe. This file contains the calibration values only.
4. When the command selects `h`, it also writes `turn.json`.
   Use this object as `surface.turn`. If `phase` is absent, the turn
   extractor uses 0.5. Examine adjacent turns on CT before a batch run.

## Inputs

Paths are relative to the configuration file. Keep all inputs unchanged
until the command completes. Use NPY or a Zarr v2 array for each volume.
Arrays use ZYX order. Positions and spacings use XYZ order in micrometres.

| Key | Meaning |
| --- | --- |
| `field` | Scalar W. Use at least two samples on each axis. |
| `mask` | Binary support on the field grid. A trilinear sample needs eight valid corners. |
| `origin_xyz_um`, `spacing_xyz_um` | Position of the first node and distance between nodes. Defaults are zero and one per axis. |
| `geometry_sheet_step` | Positive W change per sheet. Default 1. |
| `corrected_field` | Corrected W on the same grid. The axis detector always uses the field before correction. |
| `umbilicus` | Optional array of two or more measured XYZ points. Z must increase. This skips axis detection. |
| `ct` | CT volume with at least three samples on each axis. |
| `ct_origin_xyz_um`, `ct_spacing_xyz_um` | CT geometry. The default is the field geometry. |
| `orientation` | Object with Boolean `z_direction_is_top_to_bottom` and `left_handed_coordinates`, or `spiral_outward_sense` set to `CW` or `ACW`. |
| `chains` | Numeric array with rows `[id,x_um,y_um,z_um]`. Optional fifth column gives the family. Use 0 for unknown, 1 for H and 2 for V. Keep points in chain order. |
| `fibres_afv` | AFV v1 database. Use either this key or `chains`. |
| `fibres_geometry` | AFV geometry JSON. Supply it when the database lacks a complete source frame. |
| `family` | Default `H`. `H` and `V` include unlabelled chains. `HV` includes both labelled families. `all` includes all chains. |

An AFV file with only an origin and spacing needs an explicit geometry
document. Use exactly these three keys and match the selected source level.

```json
{
  "source": "s3://example/scan",
  "origin_xyz_um": [0, 0, 0],
  "spacing_xyz_um": [8, 8, 8]
}
```

## Estimates and controls

The detector finds enclosed low and high W regions in each sampled plane.
It excludes regions connected to the exterior through invalid nodes.
It selects the more compact side by a vote across planes. It rejects
outlying centers and smooths the remaining centers along Z. At least
two planes must have a usable core.

Explicit values take precedence. Handedness `h` is +1 or −1. An explicit
outward sense determines `h` from the radial sign of W. A conflicting
explicit `h` stops the run.

With `apply_estimates`, the two orientation
flags take precedence over the fibre estimate. The CT pitch estimate
takes precedence over the fibre estimate of `sheet_step`. Without a
selected estimate, the command keeps `geometry_sheet_step`.

The fibre estimate uses the weighted median of W change per turn.
Its bootstrap interval must exclude zero. At least 60% of the measured
turn span must agree on the sign to select `h`. The CT estimate uses
the product of the autocorrelation pitch and the radial W slope.

CT phase requires a selected `h`, four usable windows, coherence of at
least 0.35 and a 95% interval width of at most 0.25 turns. Phase is
in [0, 1). The signed H/V offset needs four V chains and sufficient
nearby H samples. Its magnitude must be less than one sheet.

Override these defaults in the optional `settings` object.

| Setting | Default |
| --- | --- |
| `slab_um`, `smooth_um`, `max_jump_um` | 2000, 10000, 3000 |
| `inner_w` | Three times `geometry_sheet_step` |
| `plane_stride`, `min_core_nodes` | 2, 50 |
| `fibre_step_um`, `fibre_r_min_um`, `min_turn` | 100, 1000, 0.25 |
| `max_fibres`, `bootstrap`, `seed` | 60000, 200, 0 |
| `ct_planes`, `ct_window_um` | 8, 2000 |
| `min_pitch_um`, `max_pitch_um` | 60, 400 |
| `hv_pair_radius_um`, `min_hv_pairs` | 200, 12 |

The command reads planes and blocks. Memory must hold a plane and its
component labels, the selected chains and the sampled windows. Limits
include 8,388,608 array chain rows, resampled fibre points and CT window
samples each. A CT ray must have fewer than 8,388,608 sample intervals.

The pairwise axis slope diagnostic is omitted above 4096 measured planes.
The command checks source hashes before publication. It does not replace
an existing output directory.

The [native test](../../../engine/tests/calibration.cpp) checks a tilted field,
reversed W, both fibre signs, CT pitch and phase, the H/V offset, explicit
overrides and rejected inputs. These analytic checks do not qualify
a physical scan.
