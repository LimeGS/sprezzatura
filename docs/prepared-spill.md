# Prepared constraint storage

Before loading constraints, the native adapter checks the six numeric NPY
members written by Core (header versions 1 and 2) on the same open file
used for SHA-256 verification. It checks unique names, dimensions and
payload lengths. Both the total uncompressed member size and the normalized
input arrays must fit the prepared byte limit of 24 MiB in memory or
272 MiB with row spill. For N rows of width K, the normalized charge is
`8 * (2*N*K + 3*N + 3)` bytes. It includes both slot matrices, expanded
weights and targets, group IDs and the grid shape. Compression, compact
dtypes and scalar weights cannot bypass the budget. These are input limits.
Plan additional RAM for Core copies, sparse indices and scratch space.

Core's `StencilConstraints` checks the source arrays, coalesces repeated
nodes and builds the full-grid restriction. The converter reuses its sparse
group membership matrix instead of keeping a second Python index of every row.

A preflight pass counts one row per positive-weight plain constraint and
`k * (k - 1) / 2` rows per group of `k` positive-weight members. This keeps
the conservative row admission rule even when identical terms later cancel.
The converter emits plain rows first and visits groups in order of their first
positive-weight row. Within a group the CSR columns supply the original row
order. The weight of pair `i, j` remains `min(wi, wj) * (max(wi, wj) / W)`,
where `W` is the accurately summed group weight.

With `--native-spill-rows`, the group flags use one byte per group in a
temporary file mapping. Each group index tuple holds at most 2,048 entries
under the 2,097,152-row limit. For Core's sorted, duplicate-free CSR rows,
each contrast uses two forward scans. The first emits left coefficients
minus any shared coefficients, the second emits right-only terms. This
preserves the resident byte order without a Python dictionary for the
union of both rows. The encoder buffers one row of text and stops at the
first nonzero term beyond the 65,536-term limit after cancellation. The
pair stream still needs quadratic time and temporary file space. Row, term and byte limits apply before solving.

The full-grid restriction is released before loading observation crops. Its
construction and the original NPZ still require RAM. The independent residual
check uses Core's original stencils with the recipe's verification chunks.
See [prepared storage](sdk.md#prepared-storage-and-concurrent-reads) for
the other temporary files and the workspace compatibility rules.
