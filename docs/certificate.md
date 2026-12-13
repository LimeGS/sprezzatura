# Native exact-minimum witness

Run `python -I tools/native_certificate.py /path/to/sprezzatura-native`
with the installed Core verifier and its pinned Lean toolchain on PATH.
The root `make verify-lean` campaign checks the wheel and source distribution
independently. The command emits a JSON summary. Proof ZIP files are
temporary. Preserve the summary together with distribution hashes.

The first four sessions solve the same integer problem. The anchor is 2 and the
three differences from it are 1, 2 and 3. The independent specification
has one observation per free node. The checker decodes the native generation
without the solver, checks the requested solver, cursor and problem digest,
and requires full finite support in all three vectors. The expected field is
exactly (2, 3, 4, 5). The installed verifier publishes the kernel-checked
owner proofs and global composition. The harness rechecks publication
hashes and demands one distinct proof for each contiguous singleton range.

The two paged Schwarz sessions publish the zero-sweep field (2, 0, 0, 0)
and resume to sweep one in a fresh process. Their initial weighted energy
and squared free residual are both 50. Both vanish at the solution. The
coupled PCG fixture resumes from iteration one to two under its own model.
For each restart the checker compares exact model metrics with the report,
matches each commit event to the generation and objective, and checks that
a repeated absolute target leaves the report and generation unchanged and
emits no further event. The resumed generation must match an uninterrupted
solve byte for byte. The `generations` array records both checkpoint hashes.
The installed verifier receives the decoded final field from the restarted
session for these three cases.

Three additional sessions exercise a coupled difference across proof owners
with AMG and both paged Schwarz variants. The preceding three-term row is
outside AMG's accepted graph class, so this fixture uses two conflicting
observations of the first difference and a second difference of −2. Starting
from (1, 0, 0), the saved zero-step generation resumes to (1, 2, 0) at step
one. The exact weighted energy drops from 18 to 2 and the squared free
residual from 80 to zero. Changing the last value to 1 creates a residual
in both owners. Omitting the cross-owner edge would hide the error.

The installed verifier must reject a different objective under the original
request and a truncated volume before publication. A unit perturbation on
the last node must fail at the corresponding owner for each session.
The proof concerns the decoded dyadic values under the specified exact
objective. The harness checks translation, partition and publication in
Python. It does not prove the recurrence, floating point arithmetic, native
code, or the correctness of arbitrary checkpoint state. AMG uses only its
coarsest solve for this four-node problem. Larger multilevel comparisons
are numerical evidence from `tools/amg_oracle.py`.
