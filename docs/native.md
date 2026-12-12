# Native prepared-row pilot

This isolated CPU pilot exercises a small, global, explicit-gauge FP64 least-squares
problem. Its checkpoint is private to this pilot. Do not point it at a Studio run
or an existing solver workspace. No default scientific backend changes.

## Build and run

Use C++20, CMake 3.20 or later and the OpenSSL 3.x development package on a
local POSIX filesystem with directory flock and fsync. The reference build
used GCC 14.2 and OpenSSL 3.5.10. Only libcrypto from OpenSSL is requested,
for SHA-256 through EVP. Reusing the system implementation avoids embedding
a hash implementation. The tradeoff is a native runtime dependency. Pin the
exact system build for each release before qualifying or distributing it.
The library and executable use no Python, CUDA, inference or geometry packages.

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --parallel 2
ctest --test-dir build/native --output-on-failure
cmake --install build/native --prefix "$PWD/build/runtime"
exe=build/runtime/bin/sprezzatura-native
casefile=tests/native/ramp.rows
work=$(mktemp -d)
"$exe" inspect "$casefile"
"$exe" plan "$casefile"
"$exe" solve "$casefile" "$work/session" 1
"$exe" resume "$casefile" "$work/session" 7
"$exe" verify "$casefile" "$work/session"
```

Expect a one-iteration budget stop, followed by a field near [2, 3, 4, 5].
Use a fresh working directory for each new run. To test the direct compiler
build use `bash tests/native.sh build/direct`. For ASan and UBSan configure
a separate Debug build with `-DWF_SANITIZE=ON`. Tests use Bash, standard
file utilities and, on Linux, flock from util-linux.

## WFROWS1

The stream is ASCII decimal text, independent of endianness, with whitespace
separators. Integers are unsigned. Floating tokens are finite binary64 values
in the general format accepted by C++ from_chars, without leading plus. The pilot rejects subnormal inputs, subnormal
intermediates and products or quotients rounded to zero from nonzero operands.
Every index is zero-based. The full (Z,Y,X) grid is active. Index
`(z*Y+y)*X+x` references an unknown in turns. This is an already assembled
problem. Fold spacing and observation scaling into coefficients and targets
before writing. No implicit gauge, centering, clipping or physical units
conversion occurs.

1. Header `WFROWS1 Z Y X A M`.
2. A unique hard anchors, each `index value`.
3. M rows, each `weight target K index_1 coefficient_1 ... index_K coefficient_K`.
   Each row has strictly positive weight, K positive, unique indices and nonzero
   coefficients. Every free node must have a positive diagonal.

Maximum 24 MiB, 128 bytes per token, 65,536 nodes, 131,072 rows and 262,144
terms total. The input must be a regular file. The canonical writer
(`canonical INPUT`) sorts anchors by index and preserves row and term order.
It uses one header, anchor or row per LF-terminated line, single spaces and
17 significant digits in classic-locale defaultfloat. The problem identifier
is the lowercase SHA-256 of those bytes. Source path and session directory
are excluded.

The objective is the sum of weight times squared row misfit. Fixed values
enter the right-hand side through exact elimination. Jacobi PCG starts at
zero on free nodes. A fresh free residual AᵀW(b−Ax) is evaluated after
every step and after reloading the checkpoint. Convergence requires its
Euclidean norm to be at most 1e-12 times the initial norm, with unit scale
for a zero initial norm. The test concerns stationarity. Callers must supply
a well-scaled system with positive definite reduced normal matrix. The pilot
does not certify rank, forward error or physical correctness. Extreme
arithmetic, singularity or lack of progress can prevent convergence.

## WFPCG1 and recovery

`solve` creates a directory. A finite iteration budget including zero is the
pause mechanism. `resume` supplies an additional budget. Maximum total
1,000,000 iterations. Both commands return 0 on durable checkpoint and
successful reload even if unconverged. Check JSON `converged` before using
any field. `verify` uses a shared reader lock and returns 2 for an
unconverged state, 0 for convergence. Errors return 1 with a diagnostic.
No success implies physical review. Inspect and plan report the selected strategy.

One exclusive directory lock spans each update. Each immutable generation
has a header `WFPCG1 problem_sha256 iterations` followed by full field,
recurrence residual and direction vectors as round-trip decimal text.
The generation filename is its SHA-256. The writer syncs a staging file,
renames it, syncs the directory and repeats that protocol for the CURRENT
pointer. After interruption, resume from the last published pointer.
Without a valid CURRENT, preserve the directory and start fresh elsewhere.
To roll back deliberately, copy a quiescent session, put the known earlier
64-character generation name without a newline in the copy's CURRENT,
and verify it against the original problem before resuming. Never edit
the original. Hashes detect accidental corruption. A trusted private
directory and trustworthy inputs are required, since checksums do not
authenticate a writer. Keep the same build, architecture and floating-point
environment across resumes.

Pending work includes PCG cancellation, broader crash and resource fault injection,
legacy checkpoint conversion, out-of-core Schwarz, richer masks and group
semantics, Python bindings and cross-platform qualification. The tests here
cover only explicit prepared rows, restart and rejection. Numerical
comparisons require an independent oracle.

## Multiplicative Schwarz for prepared rows

Select the ordered block solver explicitly. The default remains Jacobi PCG.
Each budget unit is a complete sweep. Blocks partition flattened ZYX node
indices consecutively. The final block can be shorter.

```sh
exe=build/runtime/bin/sprezzatura-native
casefile=fixtures/oracle/coupled.rows
work=$(mktemp -d)
"$exe" --block-size 4 solve "$casefile" "$work/session" 2
"$exe" --block-size 4 resume "$casefile" "$work/session" 126
"$exe" --block-size 4 verify "$casefile" "$work/session"
python tools/schwarz_oracle.py "$exe"
```

The SDK accepts `Session(problem, workspace, backend="cpu", block_size=4)`.
Each local PCG solve starts from zero correction, touches only incident rows
and uses at most 64 iterations or the block width, whichever is smaller.
Exterior values are read from the latest field, including hard anchors and
nonlocal terms. One worker is the default. The guard evaluates the difference
of squared errors from the rounded update in long double. A positive change
rejects the update. Only a recomputed global residual can stop the solver.

WFSCHWARZ1 stores the block size before the problem hash and committed sweep
count. Generation zero and every completed sweep are published under one
writer lock. A crash within a sweep replays that sweep from CURRENT.
Use the same method and partition on resume and verify. Previous WFPCG1
sessions use the default method. Immutable generations require disk space
proportional to the number of sweeps times the field size.

## Two-level Schwarz

Use the same options on each command for a given workspace.

```sh
"$exe" --block-size 4 --coarse-factor 2 solve "$casefile" "$work/two" 1
"$exe" --block-size 4 --coarse-factor 2 --spill-rows resume "$casefile" "$work/two" 127
"$exe" --block-size 4 --coarse-factor 2 verify "$casefile" "$work/two"
```

The SDK accepts `coarse_factor=2` with `block_size=4`. Supply a spacing
from 2 to 65536 fine indices. The last index on each axis is always kept.
The transfer P interpolates from the tensor grid at free nodes and is zero
at fixed nodes. For row matrix R, weights W and current field x, the
correction solves the weighted least-squares problem with rows R P and
targets b − R x. Repeated coarse coefficients within a row are combined.
Zero diagonal columns receive zero correction. Jacobi PCG is capped at
64 iterations or the coarse dimension, whichever is smaller. The native
path does not implement positive diagonal flooring or AMG. The prolonged
FP64 candidate must decrease the global objective before local solves.
At a nonzero converged residual, the two-level path attempts one final
diagonally preconditioned residual correction within the same sweep. It
requires a strict decrease in both global energy and residual norm to keep
the rounded field. The transfer is resident. Projected rows honor `--spill-rows`.

The header is `WFSCHWARZ2 block_size coarse_factor problem_sha256 sweeps`.
Changing or omitting the factor invalidates a restart. A coarse correction
and all local steps share a single publication boundary. See
[decision 0007](migration/decisions/0007-coarse.md).
Run `python benchmarks/coarse.py "$exe" "$work/measurements"` for the
paired synthetic comparison with one-level Schwarz. Both sides include
durable publication and an independent rational check.

## Guarded parallel execution

`--workers N` allows 1 to 32 workers on a Schwarz solve. `schedule INPUT`
returns exclusive batch ends in ascending block order. A shared non-fixed
row closes the current batch before the next conflicting block. This includes
long rows, pairs and centered groups. Multiple workers may read the same
fixed anchor. Each batch joins before dependent reads. A worker failure
leaves the last committed generation visible. No block publishes on its own.

`--spill-rows` stores both global and restricted coefficients in anonymous
temporary files on the host's default temporary filesystem. Each traversal
reads a private window of 16 KiB or one oversized row. The canonical input
hash is computed in streaming order once per invocation. Input text, offsets,
incidence, diagonal and field vectors still require RAM. Host file cache and
tmpfs usage count against system memory. A tmpfs benchmark cannot establish
performance on physical disks. Scratch is rebuilt on restart. Either
execution option can change without changing the objective or partition.

## Publication and recovery

`snapshot INPUT DIRECTORY` obtains a shared lock, verifies the committed state
and includes `generation_sha256` with the field. An unconverged snapshot can
still be read successfully. `resume-to INPUT DIRECTORY N` takes an absolute
iteration target under the writer lock. A target preceding the current cursor
is refused. An equal target performs no additional iterations. Convergence
can stop a larger request early. This is an invocation budget, with no
persistent reservation for a future process.

`--events` writes SweepCommitted JSON lines to stderr for each newly
published Schwarz sweep. Each includes the cursor and the problem and
generation digests. Publication precedes delivery. On a failed event write,
check the committed snapshot before retrying. Consumers must reconcile lost
notifications with CURRENT. There is no durable event queue. SIGINT or SIGTERM
during Schwarz execution requests a stop at a sweep boundary. The process
returns 128 plus the signal number. Inspect a snapshot before resuming.
Schwarz verification recomputes both stored vectors. PCG recurrence vectors
can differ from freshly evaluated residuals and follow the original policy.

## Independent proof fixture

With an installed Core distribution, its dependencies and Lean 4.19.0 on PATH,
run `python -I tools/native_certificate.py "$exe"`. The checker decodes the
native checkpoint directly and binds the expected input, solver, cursor and
four-node field to an independent exact integer specification. It checks a
nonzero external anchor with one owner per node and requires perturbed fields
to remain uncertified. This fixture tests the translation and exact minimum
on that problem. General floating point, CUDA, arbitrary CT inputs and the full
implementation remain outside the theorem.
