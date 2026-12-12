# Flatten fields or meshes and sample CT

Start with [README section 6](../README.md). Choose the route before creating an
output directory:

| Goal | Use |
| --- | --- |
| Flatten a mesh, field or saved run (default route) | `export-sheets --mesh-bundle ...` or `--run RUN --levels ...` below |
| Flatten the turns of `extract-spiral` | `export-sheets --mesh-bundle SPIRAL_DIR` ([SPIRAL.md](SPIRAL.md#flattening-the-turns)) |
| CPU LSCM on patches or whole sheets | `export-sheets --flattening-solver lscm --scope patches\|sheet` below |
| Experimental: the original global LSCM recipe | [Original mapping](#new-ct-run-with-original-mapping) |
| Continue a normal CT run | [Native output](#native-output); use the saved run configuration |
| Align neighbouring W levels on one UV grid | [UVW](UVW.md) |
| Export directly from the field, without a mesh | [Experimental direct-field TIFXYZ](#experimental-direct-field-tifxyz) |

CT images and optional XYZ TIFFs are different products. Missing CT does not
necessarily mean missing geometry; always inspect masks and coverage.

## Default route: the `render-ct` sheet route

On Linux x86_64 the default native route covers `run`/`plan`, `scroll render-ct`,
`export-sheets` (mesh bundle, field or saved run) and `prepared mesh --then-flatten`.
Each connected
piece of a level is flattened as one map
(`flattening/native_global.py::flatten_sheet`): handles set aside, holes kept,
the ends of a wrap seamed, an LSCM seed (the unrolled map when LSCM folds or the
solve ends too stretched), one resident CUDA SLIM solve, a stretch gate, and the
chart route for a piece that still fails. On Linux x86_64 this route requires
CUDA 12 and the `cuda-slim` extra. Other platforms default to the LSCM matrix lane.

`export-sheets` runs every level of its source through `scroll render-ct` itself,
not a copy of it, so a level gives the same map from either command:

```bash
winding-field export-sheets --mesh-bundle runs/paris4-flags-W-60 \
  --source /data/paris4-original-ct.zarr --voxel-um 9.6 --level 0 \
  --pitch-um 19.2 --output exports/paris4-W-60
```

The output holds `EXPORT.json` (identity, checked on `--resume`), `SHEETS.json`
(receipt) and one `render-ct` output per level, `level-NNNN/`. A multi-level
bundle is split into single-level bundles under `level-meshes/`. Settings it
reads: `--pitch-um` (default: the finest mesh spacing), `--cache-dir`,
`--cache-gib`, `--workers` (cut and seed pieces in N processes; same result) and
output-frame flags equal to the mesh frame (TIFXYZ is written in the CT voxel
frame). Other settings and `--stages uv|ct` belong to the experimental lanes and
are refused with the flag to use. Exit code 4 with a WARNING on stderr, as for
`render-ct`, when a level paused or fell short of its coverage target.
`--surface-time-limit` (render-ct's per-level limit, 12 h by default; part of the
identity) and, with `--resume`, `--extra-surface-seconds N` continue a level that
paused at `TIME_LIMIT`; levels that finished or never started are not extended.

## Resident CUDA SLIM for the native route

Install `.[cuda-slim]` on a compatible NVIDIA host. Native sheet and chart
SLIM select resident FP64 CUDA by default. `WINDING_SLIM_BACKEND=cuda` makes
that choice explicit. The run records recipe `cuda-resident-fp64-v1`, source,
device and library versions. A run ending at the field or mesh stage needs no
CUDA device for SLIM. The first flattening step binds its runtime in
`surfaces/CUDA-SLIM.json`; later steps verify it before reusing UVs.
Missing CUDA at flattening raises an error. Use a fresh output
when switching backends. See [implementation, benchmarks and limitations](../tools/flatboi-recovery/slim-cuda.md).

## Experimental lanes

Choose a mapping explicitly for the input type. Outputs remain diagnostic.

| Lane | Select with | Notes |
|---|---|---|
| CPU matrix | `--flattening-solver lscm` and `--scope patches\|sheet` | Independent patches or a whole connected component |
| Original global LSCM | `--flattening-method original` (also with `--run`) | physical-micrometre XYZ by default |
| Native charts | `--flattening-scope charts` with `run` or `scroll render-ct` | CUDA SLIM with welded charts of roughly 1,000 faces each |

An output made by one lane resumes only with the same lane's flags; another lane on
it is refused with an identity error, never mixed.

## Flag-first external mesh export (experimental matrix)

```bash
winding-field export-sheets --mesh-bundle runs/paris4-flags-W-60 \
  --source /data/paris4-original-ct.zarr --voxel-um 9.6 --level 0 \
  --flattening-solver lscm --scope sheet \
  --output-frame-id 'PHercParis4/20260411134726:L2' \
  --output-origin-xyz-um 0 0 0 --output-voxel-um 9.6 \
  --pitch-um 19.2 --memory-gib 6 --output exports/paris4-W-60
```

Replace CT path/level with the **actual calibrated dataset**, not the field's
coarse Zarr. The pitch/memory above are an explicit example, not measured
full-scroll settings or the user's production flattening recipe. Reuse your
approved values. Specify the solver as well as the scope to ensure CPU LSCM.
Complete mappings, automatic values and file/flag
precedence are in [CLI-FLAGS](CLI-FLAGS.md).

## Export from a saved run

After the README's `run --until field`, export without creating configuration files:

```sh
winding-field export-sheets --run runs/175a-roi --levels -31 \
  --output exports/W-31
```

`--run` flattens with the default route above; add `--flattening-method original`
for the experimental original global LSCM recipe, which the rest of this section
describes. It loads the completed field
receipt/checkpoint, CT source, CT pyramid level and scale from the saved run.
It verifies field hashes and geometry, current CT metadata and previously
consumed encoded CT chunks before creating the export. Keep `RUN.json`,
`FIELD.json`, `field/` and `source.sqlite` intact. This is a new read-only export,
not a resume of the producer; the old producer implementation need not match
the exporter. Revalidating the saved field and CT history can take time on large runs.
The export retains a copy of the producer's CT hash ledger, so those expected
hashes also protect rendering after admission. Resume rejects lost producer rows
or a missing/symlinked export ledger instead of accepting fresh source bytes.

Default output frame: the saved field's frame identity, `voxel_um: 1`,
`origin_xyz_um: [0,0,0]`. Thus XYZ TIFFs contain physical micrometres; nonzero
CT origins and anisotropic spacing remain accounted for. Original mapping's
existing automatic raster pitch and 4 GiB memory-admission estimate are unchanged.
Do not treat a successful diagnostic export as physical-sheet acceptance.

The exporter creates `field.json` and `flattening.json` inside `OUT`, binding their
hashes and source receipts in `EXPORT.json`. Repeat the identical command with
`--resume`; edited/missing configuration or changed sources are rejected, never
silently regenerated. Use a fresh output for changed settings. The output must
be separate from the source run, not inside or above it.

To override output coordinates, pitch or memory admission, supply output-frame
flags, `--pitch NUMBER|auto`, `--memory-gib`, or optional `--flattening-config`
using the original recipe's format below. Do not combine
`--run` with `--source`, `--level`, `--voxel-um`, another input selector, patches,
or the solver/scope matrix: saved inputs are authoritative. `--levels` retains
the existing **raw field isovalue** contract, not automatic W recalibration.

The shared manual/quick/Docker installation already includes `plot` and `tifxyz`.
Only for an environment installed without these extras, run from the checkout:

```sh
uv pip install --constraint docker/cli.in '.[tifxyz]'
```

For external fields/meshes, keep using the explicit configuration routes below.

Remote field exports can use the same `zarr-v2` field descriptor documented in
[Prepared: remote Zarr v2](PREPARED.md#read-a-remote-zarr-v2-field), including
`--field-config` inputs. A flatten/export field-config contains `field` and
`geometry` from the [Paris4 example](../examples/paris4-remote.json); levels are
still supplied with `--levels` in raw phi units. This adds remote **field** reads,
not CT texturing or a different flattening algorithm.

## CPU flattening

For `run`, `plan` and `scroll render-ct`, select `--flattening-method default`
for local projection/LSCM charts. Omit `--flattening-scope sheet`, which requires
SLIM. Choosing `--device cpu` for inference alone leaves the native flattening
method unchanged. For a saved field, use the global LSCM export above.

## Native run flattening

New `winding-field run` and `plan` requests with `--surface-output native`
default to `--flattening-method slim` on Linux x86_64 (`default` elsewhere), and
native SLIM defaults to `--flattening-scope sheet`: each edge-connected piece is cut to
a disk, seeded with a global LSCM and solved by one native SLIM call, so there are no
welded chart seams (same route as `scroll render-ct`, see docs/SCROLL.md). A piece that
cannot be flattened whole uses the chart route below and is listed in `LEVEL.json`
`sheet_flatten.fallback`. A piece with holes keeps them (no cut from a hole to the
outline). A piece with handles (tunnels a few voxels wide, common in a fine scroll
field) first loses the faces around each tunnel: every handle is found along its own
short loop and the faces within a quarter of that loop's length leave the piece, as do
the few faces on which the seed folds. Those faces are flattened as small pieces of their
own and counted in `sheet_flatten.pieces[].aside_faces`; `handles` records the genus, the
loops and their lengths. What is left of such a piece can still close around the scroll
axis: a rim at least a quarter as long as the longest one is an end of the wrap, not a
hole, and gets the shortest seam to the outline, so the wrap unrolls to a strip instead
of mapping as a ring (`seam_vertex_copies` counts the seam). The seed is the global LSCM.
A piece that bends around one axis has a second seed, its unrolled map (arc length of its
median cross-section against the position along the axis, `initialization: unroll`): it
is used when LSCM folds on more than 5% of the area, and for a second solve when the
LSCM-seeded one ends outside the stretch gate, or uses all its steps without converging
and with its median edge more than 2% off scale or its p01 to p99 edge range wider than
0.45 (`sheet_flatten.pieces[].scale_retry` names the map that was kept and the edge
stretch of the first one; the LSCM map stays when the unrolled solve is no nearer to
scale). It folds on more faces than LSCM, so it is not the first choice. When neither is valid, the seed is the mean-value map of the piece
with its holes capped.
`--flattening-scope charts` selects the chart route for the
whole run; runs created before 2.0.0 keep their saved chart scope on resume.

With `--flattening-scope charts`, each
bounded local chart gets the existing near-planar projection or LSCM seed; seeded
charts from consecutive face batches (up to 65,536 faces) are then optimized together
by **one SLIM batch solve** (symmetric Dirichlet, at most 200 iterations, tolerance 1e−6).
Charts are laid out in disjoint UV boxes for the call; translation does not change
the energy, and overlapping seeds would make the solve ~30× slower.

Seeds and optimized UVs must pass the unchanged finite, positive-area,
non-overlap and edge-stretch gates (0.25–4). A chart whose SLIM result fails is
split and re-solved. A chart that cannot be split further is recorded as failed.
A recoverable numerical failure can split the batch to isolate the failing chart.
There is no silent fallback to seed UVs. Exact source geometry/IDs
and the existing seam welding, cuts, recovery and rendering remain unchanged (the
bounded weld recovery step still uses libigl). This is local optimization, not a
whole-sheet or globally injective SLIM map.

`--flattening-method default` keeps projection/LSCM charts;
`--flattening-method original --flattening-config FILE` retains global LSCM.
Explicit `slim` is rejected for `--surface-output atlas|tifxyz`; omitting the
method on those branches keeps their historical behavior. Mesh-derived TIFFs are
always added to native renders.

The CLI saves the resolved method in `RUN.json`. For native CUDA SLIM, the
identity includes the solver, recipe, runtime, iteration bound, tolerance
and batch size. Implementation/runtime changes require the original package or a new
output. Completed charts are verified/reused; interruption within a SLIM group restarts
only that uncommitted group on continuation.

## Experimental solver × scope matrix

For CPU exports from a mesh or field, specify both flags. On Linux x86_64 a
scope alone can select a historical solver. Omit both flags for the default
native CUDA sheet route.

| Selection | Domain | Algorithm |
| --- | --- | --- |
| `--flattening-solver lscm --scope patches` | Deterministic independent patches | libigl LSCM |
| `--flattening-solver lscm --scope sheet` | Whole connected component | libigl LSCM |

Minimal `matrix.json` for LSCM:

```json
{
  "output_frame": {
    "id": "my-scroll/my-scan",
    "origin_xyz_um": [0, 0, 0],
    "voxel_um": 9.6
  },
  "pitch_um": 19.2,
  "memory_gib": 6
}
```

```sh
winding-field export-sheets --mesh-bundle /data/meshes \
  --flattening-solver lscm --scope sheet --flattening-config matrix.json \
  --source /data/scan.zarr --voxel-um 9.6 --output exports/lscm-sheet
```

Use `--scope patches` and a fresh output directory for independent patches.
`--field-config field.json --levels -59 -60 -61` may replace `--mesh-bundle`;
it uses the existing supported field formats and preserves unsupported holes.
Validated RANGE wrappers are also accepted; their stored slot is not a constant
W label. Separate stored mesh levels are always exported independently.

### Preparation and comparison

- Patch membership depends only on geometry and `max_patch_faces` (default4096),
  not on solver success. `max_charts` defaults to4096. These two settings are
  accepted only for `patches`.
- Sheet scope uses each complete connected component. It never switches to
  patches to evade a memory/topology limit. Disconnected components are retained
  and placed separately.
- Both scopes use existing-edge disk cuts. With sheet scope, optional
  `centerline` (an XYZ array with increasing Z) selects the current +X reference
  seam. Optional `reference_z` records the anchor for every component crossing
  that height. These coordinates use the declared **output frame's voxel units**.
- Every source face and its orientation survive the cuts. Seam copies retain
  the source vertex IDs and exact source coordinates in `field_xyz`.
- UVs receive isotropic edge-length calibration and increasing-Z orientation
  where Z varies. Independent domains are then translated into separate atlas
  regions, without welding or nonlinear seam deformation. Their layout is
  recorded; patch mode does not reproduce whole-sheet optimization.
- Solver failures abort publication. Inverted/distorted/overlapping regions are
  reported with diagnostic and scientific masks; no physical acceptance is
  claimed.

### Outputs and resume

```text
exports/lscm-sheet/
├── EXPORT.json, CT-IDENTITY.json, MATRIX.json
├── ct/ct-chunks.sqlite
└── level-0000/
    ├── LEVEL.json, map.npz, MAPPING.json, keys.sqlite, ct-used.sqlite
    ├── flattening/                 # partition/cut/solver reports and checkpoints
    └── render/tile-*/              # image.png, mask.png, mapping.npz, TILE.json
```

The map contains exact source face/vertex IDs, face rows and domain IDs; use the
existing `winding_field.flattening.patch_mapping.PatchMapping` reader for original source
keys. Each tile's `mapping.npz` stores XYZ and source face rows. The existing
validated XYZ TIFF products are always added to nonempty tiles.

Repeat the identical command with `--resume`. Solver, scope, source geometry,
configuration, runtime, code and CT identity are bound. Completed levels are
hash-verified and reused. Interrupted rendering retains its previous directory
as `render-interrupted-*` and restarts that level's raster. CT ledger entries,
including previously missing chunks, are checked before reuse. Committed levels
carry a bound CT ledger snapshot.

Use SIGTERM or an output-root `STOP` file to stop the export. Remove stop
markers before resuming.

Sampling stays isotropic at `pitch_um` (default19.2), window0–255, with bounded
native CT caching. Common rendering settings are `tile_size`, `raster_workers`,
`ct_workers`, `cache_dir`, `cache_mib`, and `cache_gib`; they retain
the patch export validation. At least8GiB disk reserve is required. Geometry/
raster memory remains capped at6GiB, and existing topology/map bounds still
apply. Selecting the matrix does **not** establish feasibility for full fine
sheets or bypass their current admission limits.

### Historical compatibility

The Sprezzatura candidate excludes historical CPU SLIM, checkpointed matrix
SLIM, welded patch exports and constant-sheet checkpoint replay. The CLI still
recognizes legacy settings for compatibility. Those checkpoints cannot be
converted by changing the solver flag. Start a new CUDA or LSCM export from
the original geometry. The LSCM matrix keeps independent patch domains, while
the original global mapping uses its own domain selection and canvas.

## Configuration files

### `field.json`: the input field

Replace paths, hashes and geometry with your actual values:

```json
{
  "field": {
    "kind": "npy",
    "path": "/data/field.npy",
    "sha256": "REPLACE_WITH_FILE_SHA256"
  },
  "geometry": {
    "frame": "my-scroll/my-scan",
    "voxel_um": 1.0,
    "origin_xyz": [0.0, 0.0, 0.0],
    "spacing_xyz": [17.28, 17.28, 17.28],
    "shape_zyx": [100, 200, 200],
    "sheet_step": 1.0
  }
}
```

- Get the hash with `shasum -a 256 /data/field.npy`. Use absolute paths.
- The array is ZYX; origin and spacing are XYZ. With `voxel_um: 1`, coordinates
  are micrometres. With `voxel_um: 8.64`, spacing 2 means 17.28 µm.
- Optional `field.mask` is `{"path":"/data/mask.npy","sha256":"MASK_SHA256"}`:
  a boolean array of the same shape. Nonfinite field values are unsupported.

For a CLI block checkpoint, replace the `field` object with:

```json
{
  "kind": "chunks",
  "path": "/data/run/field/CHECKPOINT.json",
  "sha256": "REPLACE_WITH_CHECKPOINT_SHA256",
  "support_policy": "observed"
}
```

Copy `geometry` from that run's `FIELD.json`. Keep the immutable checkpoint and
its chunk files together. The existing field determines coarse/fine resolution.
Missing chunks are unsupported; `observed` also requires observation support.
Scalar `--levels` are raw field isovalues. For a nominal winding value W, use
`raw_level = W * sheet_step`; the values coincide only when `sheet_step` is 1.

### `flattening.json`: the output coordinates

```json
{
  "output_frame": {
    "id": "my-scroll/my-scan",
    "origin_xyz_um": [0.0, 0.0, 0.0],
    "voxel_um": 8.64
  },
  "memory_gib": 4.0
}
```

Set the ID, origin and voxel size to the destination scan's frame. This writes
XYZ in 8.64 µm voxels; it does not change field resolution. Conversion is
`xyz = (physical_xyz_um - output_origin_um) / output_voxel_um`. Mesh-derived TIFFs
use float32, nonnegative valid XYZ and −1 for invalid nodes. The separate
[UVW exporter](UVW.md#products) uses float64 and NaN instead; do not interchange
their validity conventions.

`--source` must be the matching CT. `--voxel-um` supplies its scale if metadata
lacks units, separately from the output frame. Select CT pyramid level with
`--level`; select winding values with `--levels`.

## Reuse an existing mesh

In the README export command replace `--field-config field.json --levels -31`
with `--mesh-bundle /data/run/meshes`. The immutable bundle must contain
`MESH.json`, `RUN.json` and `mesh.sqlite`; it already records its levels.

**Chained after extraction.** `prepared mesh ... --then-flatten DIR` runs that export
as a second, separate step once the extraction is `MESH_READY`, and never otherwise:

```sh
wf prepared mesh --config surface-run.json --output /outputs/meshes \
  --then-flatten /outputs/flat --flatten-cli-config flatten.yaml
```

The second step is an ordinary `export-sheets --mesh-bundle /outputs/meshes --output
DIR` process with its own receipts and exit code; `--flatten-cli-config` is its
`--cli-config` (`source`, `voxel_um`, `flattening_solver`, `scope`, `stages`,
...). Without `output_frame_id` or `flattening_config` there, the output frame is the
mesh publication's (`MESH.json` → `metadata`). An existing DIR is resumed with
`--resume`. `CHAIN.json` in the mesh output records both steps (status, command,
return code); a failed flatten step keeps the mesh step's receipts and returns its own
exit code. DIR must be outside the mesh output. It is mesh-only: not with
`--parallel-levels`, `surfaces` or `render`.

## New CT run with original mapping

After preparing `flattening.json` and installing the `tifxyz` extra:

```bash
winding-field run --source /data/scroll.zarr --voxel-um 8.64 \
  --field-spacing-um 17.28 --levels -31 \
  --flattening-method original --flattening-config flattening.json \
  --output runs/original
winding-field resume runs/original
```

Add `--roi` for a region or `--until mesh` to checkpoint before mapping.
Choose the method when creating the run; do not edit saved configuration.
TIFXYZ is always written; 2.0 removed `--export-tifxyz` and `--no-export-tifxyz`.

## Resume and inspect results

For standalone `export-sheets`, repeat the same command with `--resume`.
The output's parent must already exist (for example, `mkdir -p exports`).
Remove an `OUT/STOP` marker before resuming. Changed inputs or settings need a
new output directory.

Each requested level produces `original/level-NNNN/`:

- `image.png`: flattened original CT, fixed 4096² canvas, contrast 0–180.
- `mask.png`: 0 unmapped, 1 mapped/CT missing, 2 observed, 3 ambiguous.
- `map.npz`, `LEVEL.json`: source correspondence, mapping diagnostics and hashes.
- Optional `tifxyz/`: XYZ TIFFs, `valid-mask.png`, metadata and readback receipt.

`level-0000` means the first requested level, not W=0. Copy the **whole**
`tifxyz/` directory. CT missingness and geometry validity are separate; black
image pixels alone cannot distinguish them. Readback is not physical acceptance.

The recipe selects the largest-area connected component, retains holes and
reports excluded source area. It tries curvature cuts to obtain a genus-zero
domain before global LSCM; unresolved handles/degeneracy fail. Fine geometry can
exceed available memory: `memory_gib` is an admission estimate, not a hard cap.
The full component and sparse solver are resident; no automatic decimation occurs.

The default fits eligible UV extent into the canvas. Optional `"pitch": NUMBER`
in `flattening.json` is a minimum in output-frame voxels per pixel; larger domains
increase it to fit. This is independent of CT and field resolution.

## Native output

`mesh RUN`, `flatten RUN` and `render RUN` honor the run's saved branch. New runs
default to native, with meshes and CT under `surfaces/`; `flat/` and `index.html`
belong to `--surface-output atlas`. Choose W values with `--levels` at creation.

Native `--coverage-target` measures mapped mesh area, not observed CT or certified
field coverage. `--surface-time-limit` defaults to 1800 active seconds per W.
`resume RUN --extra-surface-seconds 600` extends unfinished work, but a published
PARTIAL level is immutable. Optional native TIFXYZ can be unavailable or partial
even when OBJ/PNG products exist. Inspect `LEVEL.json` and `TIFXYZ.json`.

## Experimental direct-field TIFXYZ

This separate **Linux-only** route projects a bounded coarse guide onto the fine
field without native OBJ extraction. Install `.[tifxyz]` first. Save `export.json`:

```json
{
  "schema": "winding-field-tifxyz-v1",
  "levels": [-4.0],
  "output_frame": "selected-source",
  "memory_gib": 3,
  "scratch_gib": 16,
  "reserve_disk_gib": 12.25,
  "max_pixels": 64000000
}
```

Choose a W present in your field. `selected-source` means its SHA-bound isotropic
CT level, not necessarily L0. The output parent must exist, outside the source run:

```bash
mkdir -p exports
winding-field tifxyz runs/old-field --output exports/direct --config export.json
winding-field tifxyz runs/old-field --output exports/direct --resume
winding-field verify-tifxyz exports/direct
```

Standalone export never opens CT and preserves the producer run. For integrated
new runs select `--surface-output tifxyz --tifxyz-config export.json`; do not
combine with original mapping. `mesh`/`flatten` do not apply to that branch.

Ctrl-C requests a stop. Standalone exports also honor `OUT/STOP`; remove it before
resume/verification. If admission created no output root, retry the initial command.

Strict coverage is default. Set `"coverage_policy":"allow_partial"` **before**
starting to permit partial coverage after geometry gates pass. READY and PARTIAL
are distinct final markers; only READY passes the exporter's coverage checks for
the declared supported ROI at the recorded tolerance. Verification exits 0 for verified READY, 2 for verified
PARTIAL; resource blocks exit 75. Neither proves physical-sheet correctness.
macOS production runtime is unsupported. No whole-W throughput guarantee is made.

## Technical reference

- [Original mapping and coordinate conventions](FORMATS.md#original-recipe-products)
- [Native masks, time and coverage](FORMATS.md#native-global-surfaces)
- [Direct request, resource and verification contracts](FORMATS.md#direct-tifxyz-experimental)

### Code layout

All parameterization code lives in `src/winding_field/flattening/`. The old top-level
module names (`winding_field.patch_pipeline`, `python -m winding_field.patch_continue`, …)
were removed in 2.0.0; import and run the modules below as `winding_field.flattening.<module>`.

| Module | Was | Role |
|---|---|---|
| `selection` | — | Valid `--flattening-method`, `--flattening-solver`, `--scope` and export method names |
| `lscm` | — | Shared libigl LSCM primitive; every LSCM solve goes through it |
| `flatboi`, `flatboi_checkpoint` | `flatboi_checkpoint` | Shared native chart/sheet dispatcher and historical checkpoint compatibility |
| `native_charts` | `native_geometry` | Native-run local charts, seam welding, assembly |
| `native_sheet` | `native_global` | Cut-to-disk, mean-value and ARAP whole-sheet maps |
| `handles` | — | Short loop per handle of a sheet piece; faces set aside around each tunnel |
| `native_global` | — | Default sheet route (`flatten_sheet`) for every lane |
| `native_export` | — | `export-sheets` passes the same `scroll.RenderCTRequest` as `scroll render-ct` to the renderer for each level, range piece or spiral turn. The UV and CT workers share that request. |
| `matrix`, `matrix_pipeline` | `flattening_matrix`, `matrix_pipeline` | Experimental `export-sheets` solver × scope matrix |
| `patches`, `patch_mapping`, `patch_continue`, `patch_visuals` | `patch_pipeline`, … | Historical welded patches and patch map readers |
| `original`, `original_pipeline`, `original_tifxyz` | `original_recipe`, … | Original global LSCM recipe |
| `sheet_prepare`, `sheet_finish`, `sheet_atlas*`, `constant_sheet`, `run_sheet_export` | same | Whole-sheet preparation, publication, atlases |
| `legacy_charts` | `flatten` | Legacy linked-chart LSCM for `--surface-output atlas` |

Kernel and code identities hash the moved files, so the refactor changes recorded code
hashes but not numerical outputs.
