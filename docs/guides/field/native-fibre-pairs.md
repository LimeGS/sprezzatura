# Read same-fibre pairs

The ridge tracer writes `pairs.bin` when `pair_lags_um` is nonempty.
A pair represents the hypothesis that two points lie on the same sheet.
The reader adds one equality constraint for each retained pair.
The resident field stage and [global disk sweeps](native-sweeps.md) consume these rows.

## Recipe

This fragment shows the `fibres` member of a recipe.
Supply registered `winding` or `winding_manifest` data for the cut test.
Omit `cut_min_cosine` for WSM v3 because it has no embedding.

```json
{
  "fibres": {
    "fibre_pairs": "pairs.bin",
    "spacing_um": [
      8.64,
      8.64,
      8.64
    ],
    "origin_um": [
      0,
      0,
      0
    ],
    "weight": 250,
    "min_weight": 0.2,
    "lags": [
      0,
      1
    ],
    "lag_scales": [
      1.0,
      0.5
    ],
    "winding_cuts": true,
    "cut_phase_turns": 0.45,
    "soft_phase_turns": 0.25,
    "max_pairs": 67108864
  }
}
```

| Key | Meaning | Default |
| --- | --- | --- |
| `fibre_pairs` | The `pairs.bin` file. | Required |
| `spacing_um` | Physical XYZ step of one source sample, from `spacing_xyz` of the fibre receipt. | Required |
| `origin_um` | Physical XYZ position of source sample (0, 0, 0). | 0, 0, 0 |
| `weight` | Row weight of a pair of weight 1. | 250 |
| `min_weight` | A pair below this weight gives no row. | 0.2 |
| `lags` | Indices into `pairs.lags_um` of the fibre receipt. | Each lag |
| `lag_scales` | Positive scale per lag index `0..max_lag`, multiplying row weights. | 1 |
| `winding_cuts` | Cut or attenuate pairs crossing a `winding` surface jump. Requires `winding` or `winding_manifest`. | false |
| `cut_phase_turns` | Minimum sampled winding-phase difference in turns for a hard cut. Requires `winding_cuts`. | 0.45 |
| `cut_min_cosine` | Minimum winding-embedding cosine when a cut candidate spans >= 0.25 turns. Requires `winding_cuts` and an embedding. | 0.25 |
| `soft_phase_turns` | Optional cosine taper start in turns below `cut_phase_turns`. Zero disables soft attenuation. | 0 |
| `path_cuts` | Also sample the winding phase along the straight path between the pair ends. Requires `winding_cuts`. | false |
| `require_support` | Drop a pair when any nonzero trilinear stencil corner falls on an unobserved mask node. Set `false` to keep pairs bridging sparse winding gaps. | true |
| `max_pairs` | Limit on the rows. | 67,108,864 |

A recipe uses one fibre source: `afv`, `qual` or `fibre_pairs`.

When `path_cuts` is `true`, the cut test also samples the winding tile
along the segment between the two pair ends. The step count is
`clamp(ceil(2 * distance), 2, 16)` in grid nodes. Samples with probability
below 0.3 do not contribute. The effective phase change is the larger of the
end-to-end span and 0.75 times the total variation along the path.

A path
with fewer than two valid samples keeps the factor 1. The end-point test
alone cannot detect a path that leaves a sheet and returns to it. The path
test detects this case. The default `false` keeps the end-point test
and gives the same rows as before.

## File

The file starts with the eight bytes `SPZPAIR1`. Each record has 32 bytes in little-endian order.
The first two values are binary32 XYZ points in source sample indices.

A binary32 weight from 0 to 1 and an unsigned 32-bit tag follow the points. The low byte of
the tag is the family, 0 or 1. The next byte is the lag index. An integer
index is the center of a source sample.

## Rows

The reader converts each point to physical micrometres and takes the
trilinear stencil of the field grid at that point. A row states that the
field at the first point equals the field at the second point. The row
weight is `weight` times the pair weight, `lag_scales` entry (when supplied),
and any smooth `soft_phase_turns` winding attenuation. Serial bridges inside
the fibre tracer reduce pair weights multiplicatively across two or more
Hermite bridges while keeping `min_trust` across zero or one bridge.

Rows keep
the record order. The resident reader converts records on up to eight threads.
The disk reader checks the support mask in record order using bounded crops.

A pair gives no row in these cases:

* The lag index is not in `lags`.
* The pair touches a winding-surface cut when `winding_cuts` is `true`
  (`FibrePairCounts::winding_cut`).
* The original or attenuated pair weight is zero or below `min_weight`.
* A point lies outside the field grid.
* A stencil touches an unobserved node (unless `require_support` is `false`).
* Both points have the same stencil.

`FibrePairCounts` reports the number of pairs in each case.

The reader rejects an incorrect file signature, an incomplete record or a non-finite value.
It also rejects a weight outside 0 to 1, a family above 1 or nonzero high tag bytes. It
rejects the file when the rows exceed `max_pairs`. The reader checks SHA-256
before and after it reads the file. The workflow confirms the digest itself.

## Disk preparation and verification

Supply the same `fibres` object to [disk preparation](native-prepare-grid.md).
When `winding_cuts` is `true`, disk preparation filters the `fibre_pairs` stream against the prepared `winding` tiles.
It writes the filtered `pairs.bin` under `complete/` and pins the file in `solve.json`.
It removes the cut keys before the solve.
The generated `complete/solve.json` pins the file path and digest.

The disk solver rebuilds up to 4,096 rows per page from whole records.
Each nonzero corner requires support in the saved observation mask.
A failed import discards all pages, including pages before a row-limit error.
Set `solver.spill_rows` to true to page the local solver rows too.

Examine `stencil_rows` in the solver receipt. Zero rows means no pair
contributed. The separate `pair_rows` count covers only integer node pairs.
[Streamed verification](native-stream-verify.md) rebuilds the same pages.

## Limits

* The separate resident `solve_schwarz` route still requires discrete pairs.
* The default weight and the least weight have no calibration on a real
  scroll.
* No run used a `pairs.bin` from a real scan.
