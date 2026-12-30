# Prepared constraint storage

The [scientific adapter](../../python/sprezzatura/src/sprezzatura/prepared.py)
examines the six numeric NPY members in the same open file that it uses for SHA-256 verification. The members are `shape_zyx`, `nodes`,
`coefficients`, `weights`, `targets` and `groups`. It accepts NPY header
versions 1 and 2, little or big endian, C or Fortran order, stored or
DEFLATE-compressed members. It rejects repeated names, unsupported types,
incorrect dimensions and payload lengths. The maximum size is 10,000 bytes for each header and 1 MiB for the ZIP directory.

The adapter limits the total uncompressed member size and the normalized
input size independently. Each limit is 24 MiB in resident mode or
8,704 MiB with row spill. For N rows of width
K, the normalized charge is `8 * (2*N*K + 3*N + 3)` bytes. It includes the two
slot matrices, broadcast weights and targets, group IDs and the grid shape.

With spill, each source row can have up to 131,072 raw slots.
This count includes slots that later cancel. A WFROWS1 output row can contain at most 65,536 nonzero terms.
Row, term and byte limits also apply to the full encoded problem.
Refer to the [conversion contract](../specs/science.md#c-num-008-file-backed-stencil-conversion)
for checks at the row and width limits.

## File-backed conversion

This section describes the internal Python converter used by the [conversion fixture](../../python/sprezzatura/tests/sdk_without_core.py).
For `PreparedRun.execute`, set `solver.spill_rows` in the native session recipe.
For the standalone solver, use `--spill-rows`.

With spill enabled, the converter validates headers before it expands arrays. It streams member data in 64 KiB blocks into anonymous files.
The adapter validates windows of at most 8,192 rows and 65,536 slots, or one
wider row. The canonical row view has read-only, coalesced rows.
It keeps the source slot order and the first nonzero occurrence of each repeated node.

Temporary mappings hold the canonical values, a sorted
group index, diagonal checks and verification work buffers. A sparse label
such as `2^62` does not trigger a label-sized allocation.

Before pair enumeration, the converter counts one row for each plain constraint with positive weight. It adds `k * (k - 1) / 2` rows for each selected group of
`k` positive-weight members. If the group exceeds the budget, the converter rejects it before pair enumeration. A group under the
67,108,864-row ceiling can have at most 11,585 positive members. The gauge
check keeps each active group together. An absolute witness that is reliable has priority over an ambiguous earlier window.

The encoder emits plain rows first, then groups by their first positive
source row. It keeps the source order in each group. The weight of pair
`i, j` is `min(wi, wj) * (max(wi, wj) / W)` with an accurately summed group
weight W. Two scans keep the sorted columns of the left row first.
The columns only in the right row come next. Pair expansion takes quadratic time for each group.

## Independent verification and scratch space

The verifier indexes the source coalesced rows by owned grid core.
For each crop, the verifier evaluates interior coefficients in column order.
It subtracts exterior contributions in source slot order and centers each
affected group across all its members. It accumulates contributions in source order
for the saved field and the fixed-node right-hand side. It does not
construct the global sparse restriction or use the expanded pair rows for verification.

Set `TMPDIR` to a writable disk. Allow space for decompressed inputs,
mapped arrays, indexes, canonical text and native scratch files. Scratch
usage scales with input and grid size. Temporary directories in RAM use memory.
The OS can keep mapped file pages resident. The recipe
verification chunk controls the separate in-memory flux and halo arrays.

Use the matching SDK and native executable together.
To resume an older session, use the same builds that started it. Refer to [prepared storage](../ref/sdk.md#prepared-storage-and-concurrent-reads)
for workspace compatibility and concurrent readers.
