# Resume from a Flatboi chart

Stop the writer. Keep the original untextured OBJ and a trusted copy of
the two SHA-256 values. Save a request beside the original OBJ.

```json
{
  "schema":"sprezzatura-chart-recovery-v1",
  "source":"historical-run",
  "original":"input.obj",
  "identity_sha256":"replace with the SHA-256 of IDENTITY.json",
  "latest_sha256":"replace with the SHA-256 of LATEST.json"
}
```

Run `sprezzatura recover-chart --config request.json --output recovered`.
Use a new directory outside the source. The original OBJ path is relative
to the request. The checkpoint needs a matching batch receipt, valid
positive energy, 1 to 200 iterations and a matching identity. The command
checks the original digest, geometry, face order, checkpoint OBJ digest,
UV orientation and contacts. It does not start a historical executable.

Use `recovered/mesh.obj` in a [new SLIM recipe](native-disk.md) with
`surface.seed` set to `existing`. The new solver starts from the recovered
UV coordinates. It reconstructs its internal state. Examine metric quality.

Sample the CT again. This import does not authorize reuse of old PNG
tiles or validate a historical binary. The native OBJ limits apply.

## Recover completed historical PNG tiles

Run `sprezzatura recover-tiles --config tiles.json --output saved` on
offline copies. Place the output outside all source project directories.
Each source level must have `map.npz`, a `render` subdirectory and
an `IDENTITY.json` file in its parent directory.

```json
{
  "schema":"sprezzatura-tile-recovery-v1",
  "levels":["previous/level-0"],
  "identity_sha256":"replace with the IDENTITY.json digest",
  "map_sha256":"replace with the map.npz digest",
  "tiles":[{
    "level_index":0,
    "receipt_sha256":"replace with the TILE.json digest",
    "canvas":{"width":512,"height":512,"pitch":1,"global_u0":0,"global_v_top":511,
              "column_offset":0,"row_offset":0,"u0":0,"v_top":511}
  }]
}
```

Use trusted digests and the exact recorded canvas for each tile. The method
requires a common CT identity, mapping, grid and historical sampler identity.
It accepts up to 64 levels and 65,536 tiles.

The command checks receipt and
payload hashes. It copies completed PNG, mask and mapping files to a new
directory. It does not decode images, infer missing tiles or run the historical
sampler. A successful copy leaves `coverage_verified` false. For new pixels,
render the entire chart with one supported native configuration.
