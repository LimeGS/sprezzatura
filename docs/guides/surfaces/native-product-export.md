# Export curves and prediction channels

Use the standalone C++ executable. Write each product to a new directory.
Keep all inputs unchanged until the command finishes. Keep the recipe
and the resulting `EXPORT.json` together.

## AFV v1

Run `sprezzatura export-afv --config curves.json --output curves`.

```json
{
  "schema":"sprezzatura-export-afv-v1",
  "source":{
    "source":"example-ct","level":0,"shape":[4,4,5],
    "origin_xyz":[0,0,0],"spacing_xyz":[1,2,3]
  },
  "curves":[
    {"id":4,"family":"V","xyz_um":[[1,2,3],[2,2,3],[3,2,3]]}
  ]
}
```

Use positive unique integer identifiers and at least two physical XYZ
points per curve. Select `V`, `H` or `unknown`. The shape is ZYX. The source
origin locates voxel zero. The exporter converts the points to the selected
source level, rejects out-of-bounds points, writes blocks of at most 256
segments and rebuilds the spatial index. Use the resulting `fibres.afv` with
[the native solver](../field/native-afv.md) or [the tile selector](../field/native-split-afv.md).

The command accepts a JSON recipe of up to 16 MiB and needs SQLite with
R-tree support. It records the supplied classification. It cannot recover
original annotations or provenance from points alone. It does not resume
a partial historical SQLite export.

## Lasagna OME-Zarr

Run `sprezzatura export-lasagna --config maps.json --output maps`.

```json
{
  "schema":"sprezzatura-lasagna-export-v1","chunk":32,
  "origin_xyz":[0,0,0],"spacing_xyz":[3,1,4],
  "normals":"normals.npy","density":"density.npy","support":"support.npy",
  "tangents":"tangents.npy","presence":"presence.npy","surface_phase":"phase.npy"
}
```

Supply local NPY files or Zarr v2 arrays. All inputs use the same ZYX
shape. Normals and tangents have a final axis of three physical XYZ
components. Supply nonnegative density and normalized support, presence
and phase values.

Omit both tangents and presence if you use external
fibres. The phase channel is optional. Select a chunk side from 1 to 64.

The exporter scales normals by voxel spacing and divides tangents by
spacing. It orients both toward positive Z. The output has one OME 0.4
group per channel and one resolution level, `0`. Read the stored scale
and translation in ZYX order. The gradient magnitude uses float32.

All other channels use unsigned bytes with nearest-even rounding and
saturation. Compression uses zlib. If the reference uses Blosc, compare the
decoded values and coordinate metadata. The command processes one tile
at a time. It does not resume an interrupted export.
