# Freeze a candidate evaluation split

Supply geometry and source identifiers. Omit labels, predictions and scores.
Use the same coordinate frame for all inputs. Select one command.

```sh
sprezzatura split-fibres --config fibres.json --output fibres
sprezzatura split-geometry --config collections.json --output geometry
```

Both commands write `split.json` to a new directory. The manifest includes
its own digest. Keep the original configuration and the CLI receipt.
The input and output JSON reader accepts up to 16 MiB per file.

## Fibre families

```json
{
  "schema":"sprezzatura-fibre-split-v1",
  "afv_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "calibration_ids":[1],
  "records":[
    {"fibre_id":1,"length_mm":9,"source_lineage":[["scan","trace-1"]]},
    {"fibre_id":2,"length_mm":2.2,"source_lineage":[["scan","trace-2"]]}
  ]
}
```

Replace the example digest with the digest of your AFV file. The command
records the supplied digest. It cannot verify the AFV bytes from this input.
Shared source pairs link fibres transitively. Calibration families and missing
lineage stay in training. Each family uses its maximum length for stratification.

The defaults are `seed=20261012` and `reserved_fraction=0.2`.
The quota applies to families in each stratum. A small stratum can reserve none.

## Spatial groups

```json
{
  "schema":"sprezzatura-geometry-split-v1",
  "frame":"scan-01/world-voxels",
  "collections":{"a":[[0,0,1]],"b":[[800,0,1]]},
  "development_ids":["a"],
  "buffer_voxels":256
}
```

Each box expands on both sides. Overlap and shared `surface_ids` link
collections. Supply optional `development_boxes` with `id`, `min_xyz` and
`max_xyz`, a half-open `development_z_context` pair and a `min_z` threshold.
Any development overlap excludes the whole group from validation and test.
The command stops after 50 million box comparisons. The split cannot establish
independence from unseen training data or missing surfaces.
