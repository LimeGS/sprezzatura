# Prepared constraint storage

The [scientific adapter](../../python/sprezzatura/src/sprezzatura/prepared.py)
checks Core's six numeric NPY members on the same open file used for
SHA-256 verification. The members are `shape_zyx`, `nodes`,
`coefficients`, `weights`, `targets` and `groups`. It accepts NPY header
versions 1 and 2, little or big endian, C or Fortran order, stored or
DEFLATE-compressed members. It rejects repeated names, unsupported types,
incorrect dimensions and payload lengths. Each header is limited to 10,000
bytes and the ZIP directory to 1 MiB.

The adapter limits the total uncompressed member size and the normalized
input size independently. Each limit is 24 MiB in resident mode or
8,704 MiB with row spill. For N rows of width
K, the normalized charge is `8 * (2*N*K + 3*N + 3)` bytes. It includes both
slot matrices, broadcast weights and targets, group IDs and the grid shape.
Spill accepts up to 131,072 raw slots per source row, including slots that
later cancel. A WFROWS1 output row can contain at most 65,536 nonzero terms.
Row, term and byte limits also apply to the complete encoded problem.
See the [conversion contract](../specs/science.md#c-num-008-file-backed-stencil-conversion)
for checks at the row and width limits.

## File-backed conversion

With `--native-spill-rows` the converter validates headers before expanding
any arrays. It streams member data in 64 KiB blocks into anonymous files.
Core validates windows of at most 8,192 rows and 65,536 slots, or one wider
row. `StencilConstraints.canonical_rows()` exposes its read-only, coalesced
rows. Original slot order and the first nonzero occurrence of each repeated
node are preserved. Temporary mappings hold the canonical values, a sorted
group index, diagonal checks and verification work buffers. A sparse label
such as `2^62` does not trigger a label-sized allocation.

Before pair enumeration, the converter counts one row per positive-weight
plain constraint. It adds `k * (k - 1) / 2` rows per selected group of
`k` positive-weight members. It rejects an over-budget group before
enumerating pairs. A group under the
67,108,864-row ceiling can have at most 11,585 positive members. The gauge
check keeps each active group together. A reliable absolute witness takes
precedence over an ambiguous earlier window.

The encoder emits plain rows first, then groups by their first positive
source row. Within each group it retains source order. The weight of pair
`i, j` is `min(wi, wj) * (max(wi, wj) / W)` with an accurately summed group
weight W. Two scans retain the left row's sorted columns followed by the
right-only columns. Pair expansion still takes quadratic time per group.

## Independent verification and scratch space

The verifier indexes the original coalesced rows by owned grid core.
For each crop, the verifier evaluates interior coefficients in column order.
It subtracts exterior contributions in source slot order and centers each
touched group over its complete membership. It accumulates contributions in source order
for both the saved field and the fixed-node right-hand side. It does not
construct the global sparse restriction or verify against the expanded
pair rows.

Set `TMPDIR` to a writable disk. Allow space for decompressed inputs,
mapped arrays, indexes, canonical text and native scratch files. Scratch
usage scales with input and grid size. RAM-backed temporary directories
consume memory, and the OS can keep mapped file pages resident. The recipe
verification chunk controls the separate in-memory flux and halo arrays.
Use the matching SDK, Core and CLI together. Resume an older session with
its original builds. See [prepared storage](../ref/sdk.md#prepared-storage-and-concurrent-reads)
for workspace compatibility and concurrent readers.
