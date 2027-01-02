# Prepared constraint storage

[`PreparedRun`](../../python/sprezzatura/src/sprezzatura/prepared.py) delegates
prepared build, resume and verification to native commands implemented in
[`engine/src/workflow/arrays.cpp`](../../engine/src/workflow/arrays.cpp),
[`engine/src/workflow/solve.cpp`](../../engine/src/workflow/solve.cpp),
[`engine/src/workflow/sweep_archive.hpp`](../../engine/src/workflow/sweep_archive.hpp),
[`engine/src/workflow/stream_verify.cpp`](../../engine/src/workflow/stream_verify.cpp)
and [`engine/src/solvers/prepared.cpp`](../../engine/src/solvers/prepared.cpp).

## Native NPZ admission

The archive reader in `engine/src/workflow/arrays.cpp` reads the six numeric
NPY members (`shape_zyx`, `nodes`, `coefficients`, `weights`, `targets` and
`groups`), plus optional `indptr_v1` for CSR stencils. It accepts NPY header
versions 1, 2 and 3, little or big endian, C or Fortran order, and stored or
DEFLATED ZIP entries. It rejects duplicate keys, overlapping or gapped entries,
unsupported types, invalid dimensions and payload length mismatches.

Limits per archive and member are defined in
`engine/src/workflow/arrays_detail.hpp` and `engine/src/workflow/arrays.cpp`:
* NPY header length: 10,000 bytes (`max_header`).
* ZIP central directory: 1 MiB and at most 4,096 entries.
* Uncompressed member payload: `64 Mi` values (`512 MiB + 10,012` bytes,
  `max_payload`).

For paged reads, `unpack_npz` streams each member in 64 KiB blocks through
`read_member` into an unlinked scratch file inside `TMPDIR` and exposes bounded
crop readers without expanding the archive in RAM.

## Native `WFROWS1` conversion

For `PreparedRun.execute`, set `solver.spill_rows` in a
`sprezzatura-native-v1` session recipe (legacy `winding-field-run-v1` enables
spill automatically when the grid exceeds resident bounds). For the standalone
solver, pass `--spill-rows`.

`engine/include/wf/prepared.hpp` defines the `WFROWS1` ceilings enforced by
`prepare_rows` in `engine/src/workflow/solve.cpp` and parsed by
`Problem::parse_input` in `engine/src/solvers/prepared.cpp`:
* Resident mode: 65,536 nodes, 131,072 rows, 262,144 terms and 24 MiB
  (`problem_byte_limit`).
* Row spill mode: 16,777,216 nodes (`256^3`), 67,108,864 rows, 134,217,728
  terms and 8,704 MiB (`spill_byte_limit`).

Before expanding groups, `prepare_rows` counts all grid edge rows and adds
`k * (k - 1) / 2` rows for each group of `k` positive-weight members. If a
group exceeds the remaining row budget, conversion fails before pair
enumeration and publishes no file.

Plain rows precede groups ordered by their first positive source member. Each
pair `(i, j)` in a group emits contrast weight
`min(wi, wj) * (max(wi, wj) / W)` using compensated summation for `W`. The
contrast scan cancels matching columns before enforcing the 65,536-term output
row width cap (`prepared stencil too wide`). Refer to the
[conversion contract](../specs/science.md#c-num-008-file-backed-stencil-conversion)
for acceptance checks.

## Independent verification and scratch space

Streamed verification in `engine/src/workflow/stream_verify.cpp` and
`engine/src/workflow/sweep_archive.hpp` opens the original constraint NPZ via
`unpack_npz` and never uses the expanded `problem.rows` pair file. Rows are
grouped into batches of `min(4096, 65536 / width)` and projected onto each
verification window with exact dense group labels covering exterior-only
members. With `spill_rows=true`, each window replays through paged scratch
storage instead of resident matrices.

Set `TMPDIR` to a writable disk. Allow space for unpacked NPZ scratch files,
canonical `WFROWS1` text and native paged vectors. Scratch usage scales with
input and grid size. Temporary directories in RAM consume memory, and the OS
can keep mapped file pages resident. The verification chunk controls the
separate in-memory flux and halo arrays.

Use the matching SDK and native executable together. To resume an older
session, use the same builds that started it. Refer to
[prepared storage](../ref/sdk.md#prepared-storage-and-concurrent-reads) for
workspace compatibility and concurrent readers.
