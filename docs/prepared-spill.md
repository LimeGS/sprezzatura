# Prepared constraint storage

The scientific adapter loads the original six-member NPZ with Core's
`StencilConstraints`. Core checks the source arrays, coalesces repeated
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
