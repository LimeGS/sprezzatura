# Read same-fibre pairs

The fibre stream writes same-fibre pairs to `pairs.bin`. Two points of one
fibre lie on one sheet, so the field has the same winding at both. The
reader turns each pair into one field constraint row. Both the resident field stage and
[global disk sweeps](native-sweeps.md) consume these rows.

## Recipe

```json
"fibres": {
  "fibre_pairs": "pairs.bin",
  "spacing_um": [8.64, 8.64, 8.64],
  "origin_um": [0, 0, 0],
  "weight": 250,
  "min_weight": 0.2,
  "lags": [2, 3],
  "max_pairs": 67108864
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
| `max_pairs` | Limit on the rows. | 67,108,864 |

A recipe uses one fibre source: `afv`, `qual` or `fibre_pairs`.

## File

The file starts with the eight bytes `SPZPAIR1`. Each record holds 32
little-endian bytes: two binary32 XYZ points in source sample indices, a
binary32 weight from 0 to 1 and an unsigned 32-bit tag. The low byte of
the tag is the family, 0 or 1. The next byte is the lag index. An integer
index is the centre of a source sample.

## Rows

The reader converts each point to physical micrometres and takes the
trilinear stencil of the field grid at that point. A row states that the
field at the first point equals the field at the second point. The row
weight is `weight` times the pair weight. Rows keep the record order. The
resident reader converts records on up to eight threads. The disk reader
checks the support mask in record order using bounded crops.

A pair gives no row in these cases:

* The lag index is not in `lags`.
* The weight is below `min_weight`, or is zero.
* A point lies outside the field grid.
* A stencil touches an unobserved node.
* Both points have the same stencil.

`FibrePairCounts` reports the number of pairs in each case.

The reader rejects a wrong magic, a partial record, a non-finite value, a
weight outside 0 to 1, a family above 1 and nonzero high tag bytes. It
rejects the file when the rows exceed `max_pairs`. The reader checks
SHA-256 before and after reading. The workflow confirms the digest itself.

## Disk preparation and verification

Supply the same `fibres` object to [disk preparation](native-prepare-grid.md).
The generated `complete/solve.json` pins the file path and digest.
The disk solver rebuilds up to 4,096 rows per page from whole records.
Each nonzero corner requires support in the saved observation mask.
A failed import discards all pages, including pages before a row-limit error.
Set `solver.spill_rows` to true to page the local solver rows too.

Check `stencil_rows` in the solver receipt. Zero rows means no pair
contributed. The separate `pair_rows` count covers only integer node pairs.
[Streamed verification](native-stream-verify.md) rebuilds the same pages.

## Limits

* The separate resident `solve_schwarz` route still requires discrete pairs.
* The default weight and the least weight have no calibration on a real
  scroll.
* No run has used a `pairs.bin` of a real scan.
