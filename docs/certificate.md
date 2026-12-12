# Native exact-minimum witness

Run `python -I tools/native_certificate.py /path/to/sprezzatura-native`
with the installed Core verifier and its pinned Lean toolchain on PATH.
The root `make verify-lean` campaign checks the wheel and source distribution
independently. The command emits a JSON summary. Proof ZIP files are
temporary. Preserve the summary together with distribution hashes.

All four sessions solve the same integer problem. The anchor is 2 and the
three differences from it are 1, 2 and 3. The independent specification
has one observation per free node. The checker decodes the native generation
without the solver, checks the requested solver, cursor and problem digest,
and requires full finite support in all three vectors. The expected field is
exactly (2, 3, 4, 5). The installed verifier publishes the kernel-checked
owner proofs and global composition. The harness rechecks publication
hashes and demands one distinct proof for each contiguous singleton range.

The installed verifier must reject a different objective under the original
request and a truncated volume before publication. A unit perturbation on
the last node must fail at the corresponding owner for each session.
The proof concerns the decoded dyadic values under the specified exact
objective. The harness checks translation, partition and publication in
Python. It does not prove the recurrence, floating point arithmetic, native
code, or the correctness of arbitrary checkpoint state. AMG uses only its
coarsest solve for this four-node problem. Larger multilevel comparisons
are numerical evidence from `tools/amg_oracle.py`.
