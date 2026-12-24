# Custom-input ROI coverage

Studio intersects declared acquisition domains with the selected native CT (level 0). Bounds are integer, half-open `[Z0, Z1, Y0, Y1, X0, X1]` voxels. Numeric fields, drawings and presets stay in the selected covered region; **Full scroll with custom inputs means that covered region**, not the whole CT. Multiple disjoint regions are selectable individually, never replaced with an outer box spanning gaps.

The API independently recomputes coverage when planning and before starting a saved plan. Outside-coverage requests are blocked. The read-only, project-scoped `POST /v1/projects/{project_id}/input-coverage` takes `parameters` and `input_revisions`, like planning, but never accepts client-provided bounds as authoritative metadata.

The query accepts `field` alone for intrinsic NPY bounds, or `source`,
`lasagna_input` and `fibres` revision IDs for custom coverage. Parameters
are `scroll` and `scan` for public CT selection, `level`, `voxel_um`,
`lasagna_input` and `fibres`. Older clients may send `shape_zyx` and
`coverage` as preview hints; both are ignored. Unknown keys return 422.
When declaring bare NPY mesh geometry, omit `shape_zyx` or supply the
exact integer dimensions from the field header.

## Lasagna

Use a v2 JSON manifest with:
- `ct_source`: the full CLI `Volume.identity` object: `source`, `level`, `shape`, `spacing_xyz`, `origin_xyz`, and `metadata_sha256`. It must equal the selected CT's identity, not just its path or shape. The metadata digest binds the actual Zarr attributes and array metadata using the CLI's canonical JSON hash.
- `base_shape_zyx`: the native CT grid shape.
- `crops`: `[x, y, z, width, height, depth]` boxes in that grid. Omitting crops declares the whole grid; an empty list declares no coverage.
- If present, `world_origin_xyz_um` and `world_spacing_xyz_um` must match the selected CT.

ROI-local output grids are not yet supported by the current CT/Lasagna execution reader. A matching array shape alone does not establish CT identity. Masked coverage requires mask-aware bounds; Studio currently blocks `groups.mask`, `groups.validity` and top-level mask declarations rather than treating their outer box as complete coverage.

## AFV fibres

Sparse fibre extrema do **not** describe an acquisition domain. AFVs need their existing embedded `frame.source`, origin, spacing, shape, level and XYZ/voxel declarations, plus this JSON-valued row in the SQLite `metadata` table:

```json
{
  "key": "coverage",
  "value": {
    "coordinate_frame": "selected-source",
    "boxes_zyx": [[300, 600, 200, 700, 100, 500]]
  }
}
```

`value` above is JSON-encoded text in the database, not a new table. The boxes declare the region where fibres were acquired, not a promise that every voxel contains a fibre. They must use the bound native CT grid. Empty boxes mean no coverage.

Older AFVs, including current CLI exports without this acquisition declaration, are reported as **coverage unknown** and blocked in custom-input runs. Their producer must supply the real acquisition domain and the updated AFV must be imported as a new resource revision. Do not manufacture this declaration from point bounds. Standalone geometry descriptors do not provide acquisition coverage and cannot substitute for the AFV itself.

## Existing fields

An NPY field supplies its intrinsic array shape only. Studio displays its ZYX node dimensions and extracts the **entire array** with the supplied spacing/origin; it does not claim CT alignment or send unsupported CT ROI flags. Internal NaNs/masks are not advertised as fully valid coverage. Spacing and explicit extraction levels retain their existing requirements.

## Limits

Metadata reads are bounded; each acquisition and their intersection may contain at most 128 boxes. Unsupported geometry, missing acquisition/source metadata, incompatible grids and empty overlap block custom-input planning with an explanation. CT-only and Offline demo runs retain their prior behavior.
