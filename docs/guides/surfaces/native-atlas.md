# Build and check a CT sheet atlas

Place independent sheets side by side. This command keeps the UV coordinates
of each mesh. It aligns one reference point per sheet and leaves 32 columns
between sheets. It cannot prove that adjacent sheets form a continuous surface.

## Prepare the inputs

Use [native OBJ meshes](native-mesh.md) with one UV pair per vertex.
For example, use `flatten/data/uv.obj` from each completed flattening run.
Use the same physical XYZ frame and micrometre units for all meshes and
the CT. Supply one local ZYX NPY or Zarr v2 volume. Give its first voxel
centre and spacing in XYZ order.

Set `w` to the normalized winding level of each sheet. Check the levels
and frame before you run the command. The command uses these labels as
supplied. Choose a UV point on a triangle of each mesh at the same physical
Z. The interpolated Z at each anchor must match `reference_z_um` within
0.000001 µm. Use charts with increasing Z toward positive V if you want
Z to increase toward the top.

Save a recipe as `job.json`. Replace the example paths, frame, winding
levels and coordinates. Paths are relative to the recipe. You can replace
an input path with `{"path":"name","sha256":"digest"}` to require a known
digest. Keep the sources immutable until publication.

```json
{
  "schema": "sprezzatura-atlas-v1",
  "frame": "scan-1",
  "ct": "ct.npy",
  "ct_origin_xyz_um": [0, 0, 0],
  "ct_spacing_xyz_um": [4, 4, 4],
  "reference_z_um": 200,
  "pitch_um": 4,
  "sheets": [
    {"mesh": "first/flatten/data/uv.obj", "w": 3, "anchor_uv": [120, 200]},
    {"mesh": "second/flatten/data/uv.obj", "w": 4, "anchor_uv": [60, 180]}
  ],
  "pixels_xy": [[30, 10], [150, 25]]
}
```

Use an existing parent directory and a new output name.

```sh
sprezzatura build-atlas --config job.json --output run
```

## Read the atlas

Open `run/atlas/atlas.png`. The sheets appear in order of increasing W.
Rows run toward decreasing V. The command matches the nearest reference
rows. The vertical rounding error is at most half a pixel. Inspect the
offsets, UV origins, hashes and support counts in `run/atlas/ATLAS.json`.

Brightness uses the CT intensity at zero normal offset, rounded and clipped
to 0 through 255. Inspect `run/atlas/mask.png` as numeric bytes to tell a
black CT sample from a gap.

| Mask | Meaning |
| --- | --- |
| 0 | No geometry or outside the layout |
| 1 | Geometry without a CT sample |
| 2 | Observed CT sample |

Each `sheet-N` directory contains the original OBJ, a face index array
and a [verified TIFXYZ product](../../ref/native-render.md). These arrays keep the
native row direction toward increasing V. Subtract the sheet offset from
the atlas pixel and reverse the local row to index them.

## Query pixels

The optional `pixels_xy` list uses zero-based column and row pairs from
the upper left. See `run/RESULT.json` for the answers in request order.
Only mask 2 returns physical XYZ, unclipped intensity and a source face ID.
The ID is the zero-based triangle row in the copied OBJ. The first covering
face wins on a shared edge. XYZ comes from the delivered float32 grid.

To query later without the CT, save this second recipe as `query.json`.
Replace `DIGEST` with the trusted `atlas_sha256` from `run/RESULT.json`.

```json
{
  "schema": "sprezzatura-atlas-query-v1",
  "atlas": {"path": "run/atlas", "sha256": "DIGEST"},
  "pixels_xy": [[30, 10], [44, 8]]
}
```

```sh
sprezzatura build-atlas --config query.json --output answers
```

The command checks the complete atlas digest and reads the requested
sheets. It writes `answers/RESULT.json`.

## Verify a previous run

Add `"verify_against": "run/atlas"` to the original build recipe. Save it as
`verify.json`. Keep the same executable, compression libraries and inputs.

```sh
sprezzatura build-atlas --config verify.json --output replay
```

The command rebuilds the product from the original CT and meshes. It
requires identical file names and bytes. Check for `replay_verified` set
to true in `replay/RESULT.json`. A mismatch prevents publication.
Neither a successful replay nor a valid digest proves physical acceptance.

## Limits

The native format uses full sheet grids. It does not import historical
Python atlas directories. Allow up to 1,024 sheets, 16 million pixels per
sheet, 512 million pixels per atlas and 16,384 queries per recipe.
Budget two bytes per atlas pixel plus the working memory for one sheet.
Allow disk space for another full product during replay.
