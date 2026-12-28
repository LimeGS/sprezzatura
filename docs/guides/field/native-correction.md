# Correct a winding field

Use `correct-field` to estimate slow drift in a scalar winding field.
The command fits an additive correction on fibre chains or verified surface
patches. It measures the change on separate chains. A gain in this test
does not establish the physical accuracy of a scroll reconstruction.

For the experimental PHerc1447 material midpoint correction, see
[local E6 correction](../surfaces/native-recto.md). It uses a separate
configuration and writes a corrected patch directly. The instructions
below apply to the original drift fit.

## Run the fit

Save the following JSON as `fit.json`. Replace the files, grid, handedness,
sheet step and axis with values for the scan. All coordinates and lengths
use micrometres. Array axes are Z, Y, X. Point coordinates are X, Y, Z.

```json
{
  "field": "field.npy",
  "mask": "support.npy",
  "origin_xyz_um": [0, 0, 0],
  "spacing_xyz_um": [20, 20, 20],
  "umbilicus": [[5000, 5000, 0], [5010, 5010, 10000]],
  "h": 1,
  "sheet_step": 1,
  "chains": "chains.npy",
  "settings": {
    "model": "affine",
    "fibre_step_um": 100,
    "fibre_r_min_um": 1000,
    "decision_lag_um": 2000,
    "seed": 0
  },
  "apply": true
}
```

```sh
sprezzatura correct-field --config fit.json --output fit
```

Use a fresh output directory outside all inputs. Keep the inputs immutable.
Relative paths start at the configuration directory. A path can also be
an object with `path` and `sha256`. The command checks the supplied digest
before use. It rechecks the input digests before it publishes the directory.

- Supply a local scalar NPY or Zarr v2 `field`. Each axis needs at least two
  samples. The optional binary `mask` must have the same shape.
- Set `h` to 1 or -1. Set `sheet_step` to the positive field increment per
  sheet. Give at least two `umbilicus` points in strictly increasing Z order.
  The command interpolates the axis between those points.
- Supply an array of `chains` with one row per point. Columns are chain ID,
  X, Y, Z and an optional family code. Use integer IDs that are exact in
  binary64. Keep the points of each chain in traversal order. Family codes
  are 0 for unknown, 1 for H and 2 for V.
- To read AFV v1, replace `chains` with `fibres_afv`. Add `fibres_geometry`
  if the database lacks its grid. The optional `family` filter accepts
  `all` (default), `H`, `V` or `HV`.
- You can also supply `verified_patches`, a list of native verified TIFXYZ
  directories. Patches can be the only training source. The score always
  needs held-out chains to establish a gain.

## Interpret the result

With `apply` omitted or false, the command publishes a diagnostic fit and
score for either status. With `apply: true`, it also writes `corrected.npy`
on the original field grid. This file contains the original field plus
`sheet_step` times the fitted correction at each finite node. Keep the
original support mask for all subsequent work. A fit with status `NO_GAIN`
and `apply: true` fails before publication unless `allow_no_gain: true`
explicitly permits a diagnostic field.

| Output | Contents |
| --- | --- |
| `CORRECTION.json` | Model, input identities, fit diagnostics, score, payload hashes and manifest digest |
| `SATISFACTION.json` | Held-out spans and lag statistics, patch statistics when supplied, decision and physical acceptance flag |
| `c.npy`, `support.npy` | Lattice coefficients and support in **XYZ** order, for the lattice model only |
| `corrected.npy` | Optional float64 field in **ZYX** order for calibration or extraction |

The command splits chains by ID. Even IDs train the model. Odd IDs
measure the effect. Each sample needs eight valid field corners and a
valid axis centre. A gap or a turn greater than a quarter revolution
breaks a chain. Each remaining piece needs at least two samples.

The fit reduces variation of `W / sheet_step - h * theta / (2 * pi)`
along a piece. It unwraps the angle `theta` before fitting. A separate
constant for each piece removes the need for absolute sheet labels.
Verified patches use four-connected components. The command rejects a
component if two paths to a point give inconsistent unwrapped angles.

At each lag, the score compares median absolute changes before and after
correction. Each bootstrap draw resamples entire held-out chains.
`GAIN` requires at least 30 held-out chains with a pair at the decision lag,
a lower median and a 95% interval for the difference strictly below zero.
Every result records `physical_acceptance` as false.

## Adjust the fit

Put optional parameters in `settings`. A parameter can also appear at the
top level. Duplicate and unknown parameters cause an error.

| Parameter | Default | Effect |
| --- | --- | --- |
| `model` | `lattice` | Fit a trilinear lattice or a single `affine` gradient |
| `lattice_spacing_um`, `smoothness`, `support_weight` | 2000, 1, 18 | Set node spacing, neighbour penalty and minimum node support |
| `max_lattice_nodes` | 20000 | Limit the lattice size. Increase spacing if the grid is too large |
| `delta`, `gradient_cap` | 0.3, 0.2 | Set the Huber threshold in sheets and the slope limit as a fraction of median field sheet density |
| `fibre_step_um`, `fibre_r_min_um` | 100, 1000 | Set arclength spacing and minimum distance from the axis |
| `max_fibres`, `seed` | 60000, 0 | Limit selected chains and seed sampling |
| `lags_um`, `decision_lag_um` | [1000, 2000, 4000], 2000 | Select scoring distances. The score always includes the decision lag |
| `bootstrap` | 1000 | Set the number of chain bootstrap draws |
| `patch_step_um`, `patch_erosion_cells`, `patch_weight` | 200, 2, 4 | Set patch sample spacing, erosion passes and weight per sample |
| `hv_offset_um` | null | Set a signed V offset or use `"auto"` for an estimate on even H and V chains |
| `hv_pair_radius_um`, `min_hv_pairs` | 200, 12 | Set the radius and minimum pair count for the automatic estimate |
| `dislocation_span_sheets` | unset | List held-out pieces whose corrected statistic spans at least this many sheets in `SATISFACTION.json` under `dislocations` |

The lattice needs a cell with eight supported corners. The model extends
unsupported nodes from the nearest supported node. The slope bound covers
fully supported cells. The affine model clips coordinates to the training
box. Extrapolated values need separate physical validation.

The `dislocations` object records `threshold_sheets`, `count`,
`max_span_sheets` and at most 64 `pieces` in decreasing span order. Each
piece gives `chain_id`, `piece`, `span_sheets` and its XYZ bounding box.
A held-out fibre stays on one sheet, so a large span marks a probable sheet
dislocation of the field near that box. Without the parameter, the report
does not change.

## Scope and regression checks

The CPU fit uses Huber iteration for both models. The lattice uses
matrix-free conjugate gradients. The affine fit uses Givens rotations
to factor three gradient columns and the right hand side. It eliminates
each piece offset through weighted centering. The ridge uses the mean
diagonal of the original three gradient columns before centering.

For an affine fit, `fit.affine_rank` in `SATISFACTION.json` estimates how
many independent gradient directions the final weighted samples constrain.
The estimate uses complete pivoting on the three-column triangular
factor before the ridge. It counts pivots larger than 64 times binary64
epsilon times the largest original entry in that factor. This diagnostic
does not select coefficients or change the gain decision. Parallel lines
can leave two directions unconstrained even when all three coefficients
are present in the result.

The fit retains the training samples and fit rows in memory. The hard limits
are 8,388,608 resampled fibre points, 8,388,608 combined retained samples,
20,000 lattice nodes, 256 distinct lags and 100,000 bootstrap draws.
Field sampling reads blocks of at most 65 nodes per axis. Application
writes bounded row blocks. Use a little-endian host for field output.

Run `ctest --test-dir build -R '^workflow-correction$' --output-on-failure`
after the [native build](../../tutorials/native-workflow.md). The test checks known affine
drift, an oblique family of parallel fibres with an analytic ridge
solution, a lattice with an outlier, chain bootstrap intervals, patch-only
training, replay, invalid inputs, diagnostic handling and publication.
An independent scalar Huber fit checks the affine correction at every grid
node for 58, 60 and 80 parallel chains. It allows `1e-12` sheets of absolute
error and checks the rank and held-out gain decision.
The pinned scientific reference supplied the expected robust fit and
interval values in `engine/tests/correction.cpp`. Floating-point results
can differ between the iterative and direct solvers.

## Historical installed comparison

The historical comparison used the pinned Python wheels with NumPy and SciPy
and invoked the native executable with an empty search path. It is no longer
part of this checkout. It tested affine and lattice correction on both helical
and parallel fibres, including an isolated parallel-only comparison. Each
model had three held-out splits. It compared the gain decision, training and
holdout counts, lag diagnostics, bootstrap intervals, support, model values
and publication behaviour. It checked the field correction within `1e-8`
sheets with zero relative tolerance. On Linux x86-64, all six helical cases
passed. The maximum absolute difference was `5.90e-13` sheets.

### Drift on synthetic fibres

The archived [comparison fixture](https://github.com/LimeGS/sprezzatura/blob/84326c988fd036377ed957be0eeb34dad5f78ca8/tests/integration/correction_reference.py) ran two models
on helical and parallel chains. Even-numbered chains fit the correction. Odd-numbered
chains measure the change. The table reports the median absolute change in the
angle-adjusted field over a 1 µm distance, in sheets, before and after correction.
These are synthetic CPU results for the code at `84326c98`.

| Fibres | Model | Total chains | Held out | Before | After | Decision |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Helical | affine | 58 | 29 | 0.012527 | 0.000927 | `NO_GAIN` |
| Helical | affine | 60 | 30 | 0.012442 | 0.000943 | `GAIN` |
| Helical | affine | 80 | 40 | 0.012403 | 0.001036 | `GAIN` |
| Helical | lattice | 58 | 29 | 0.012527 | 0.004283 | `NO_GAIN` |
| Helical | lattice | 60 | 30 | 0.012442 | 0.004108 | `GAIN` |
| Helical | lattice | 80 | 40 | 0.012403 | 0.003216 | `GAIN` |
| Parallel | affine | 58 | 29 | 0.060000 | 0.008168 | `NO_GAIN` |
| Parallel | affine | 60 | 30 | 0.060000 | 0.008070 | `GAIN` |
| Parallel | affine | 80 | 40 | 0.064000 | 0.008221 | `GAIN` |
| Parallel | lattice | 58 | 29 | 0.060000 | 0.006742 | `NO_GAIN` |
| Parallel | lattice | 60 | 30 | 0.060000 | 0.006026 | `GAIN` |
| Parallel | lattice | 80 | 40 | 0.064000 | 0.006418 | `GAIN` |

The eight qualifying cases reduced median drift by 67% to 92%, rounded to the nearest
percent. The four 58-chain cases provided only 29 held-out chains. They failed the
30-chain minimum even though the median fell. Both models use the same three chain sets per geometry.
The comparison measures drift on synthetic data. It cannot establish physical accuracy on a real scan.

### Historical CLI comparison

The original pinned CLI has a known disagreement on parallel fibres. After
the per-piece offsets are removed, these data cannot determine the
transverse affine gradient. The QR and reference sparse
factorizations both use a ridge term. At 58 chains with seed zero, their
affine predictions differed by up to `1.716e-8` sheets. The comparison
failed on 714 of 2,040 grid nodes. The other two affine cases and all
three lattice cases passed. Retain this historical failure when comparing with the original CLI.

The axial test also computes the one-dimensional Huber solution directly
from the fixture in physical units. In the 58-chain case, QR returned zero
for the two transverse slopes. The installed SciPy 1.18.1 reference
returned `1.841e-9` and `2.351e-9` sheets per micrometre. The axial slopes
agreed within `1e-15` sheets per micrometre. Across the three axial cases,
the maximum difference between QR and the scalar field prediction was below
`1.12e-16` sheets on Linux x86-64. The scalar check uses a `1e-12` absolute
limit. The full-grid comparison against the pinned historical CLI still fails at
the original `1e-8` limit.

### Parallel fibres and the pinned reference

For each grid node, let D be the absolute difference between the
pinned historical CLI and the independent scalar solution. If a field meets
both checks, the triangle inequality requires D ≤ 1e-8 + 1e-12 sheets.
The axial diagnostic now reports the count above that sum and the
lower bound on CLI error for any field that passes the scalar check.
On the 58-chain input, D reached 1.715856529e-8 at ZYX (0, 9, 6).
The two acceptance intervals are disjoint at 714 nodes. Changing the
native solver alone cannot satisfy both checks on this installation.

The [archived proposal](../../../records/inventory/parallel-affine.patch) applies to
the CLI source at `65511cfe5cbc10778f3ac7ca2677ec18270c90cf`.
The integrated CLI implements the correction separately from this frozen reference.
For a column constant within each piece, the piece offsets can absorb
its full contribution at any weight. The positive ridge therefore selects
a zero slope for that column. The integrated fit removes just these coordinates
from the sparse solve after computing the original ridge on all columns.
It uses exact equality. It does not discard small nonzero variations.

The launcher above checks the integrated wheel against `7f49022`.
Use a separate environment and keep the original pinned environment unchanged.
An isolated copy passed all six axial and six helical comparisons. The
58-chain affine discrepancy fell to 1.67e-16 sheets. This experiment
does not close the comparison with the pinned CLI.

Changing the correction implementation changes the provenance of new
sidecars and corrected spiral recipes. Keep the original runtime with
previous runs. If a corrected recipe no longer matches its recorded
identity, start a separate run instead of rewriting the old receipt.
