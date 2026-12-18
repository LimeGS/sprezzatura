# Native prepared-row pilot

Use `sprezzatura-native` or `sprezzatura wfrows` to solve an assembled
FP64 least-squares problem on the CPU. Supply the gauge explicitly.
Use these commands only on dedicated prepared-row sessions. Keep Studio
runs, workflow directories and other solver workspaces separate. For
recipe-based reconstruction, use the [standalone workflow](../tutorials/native-workflow.md).

## Build and run

Use C++20, CMake 3.20 or later and the OpenSSL 3.x development package on a
local POSIX filesystem with directory flock and fsync. The reference build
used GCC 14.2 and OpenSSL 3.5.10. Only libcrypto from OpenSSL is requested,
for SHA-256 through EVP. Reusing the system implementation avoids embedding
a hash implementation. The tradeoff is a native runtime dependency. Pin the
exact system build for each release before qualifying or distributing it.
The prepared-row library and executable use no Python, CUDA, inference
or geometry packages. The commands below also build the standalone
workflow in a full checkout or C++ source archive. Install the
[workflow prerequisites](../tutorials/native-workflow.md#build-and-try-a-complete-run)
for that build. For the small build without zlib, add `-DWF_WORKFLOW=OFF`
to the configure command.

Use the full integration checkout for the Python SDK, Make targets,
comparison tools, proof fixtures and benchmarks in this guide.
The standalone source archive contains the native examples and tests.

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --parallel 2
ctest --test-dir build/native --output-on-failure
cmake --install build/native --prefix "$PWD/build/runtime"
exe=build/runtime/bin/sprezzatura-native
casefile=engine/tests/ramp.rows
work=$(mktemp -d)
"$exe" inspect "$casefile"
"$exe" plan "$casefile"
"$exe" solve "$casefile" "$work/session" 1
"$exe" resume "$casefile" "$work/session" 7
"$exe" verify "$casefile" "$work/session"
```

Expect a one-iteration budget stop, followed by a field near [2, 3, 4, 5].
Use a fresh working directory for each new run. To test the direct compiler
build use `bash tests/scripts/native.sh build/direct`. For ASan and UBSan configure
a separate Debug build with `-DWF_SANITIZE=ON`. Tests use Bash, standard
file utilities, sha256sum or shasum and, on Linux, flock from util-linux.

## Run a coupled case and resume it

From the repository root, use the build directory from the [CPU demo](../tutorials/quick-start.md). Use a fresh directory for each session.

```sh
cmake --build build/cpp --target sprezzatura-native --parallel 2
solver="$PWD/build/cpp/sprezzatura-native"
casefile=tests/fixtures/oracle/coupled.rows
sessions=$(mktemp -d)
"$solver" plan "$casefile"
"$solver" solve "$casefile" "$sessions/session" 1
"$solver" resume "$casefile" "$sessions/session" 99
"$solver" verify "$casefile" "$sessions/session"
```

The first solve stops after one iteration. The next command allows 99 more iterations.
Only the native executable writes the session. Keep the input, architecture, binary and arithmetic settings fixed.

For ordered Schwarz sweeps, run these commands in the same shell.

```sh
"$solver" --block-size 4 solve "$casefile" "$sessions/blocked" 2
"$solver" --block-size 4 snapshot "$casefile" "$sessions/blocked"
"$solver" --block-size 4 --workers 3 --spill-rows --events resume-to "$casefile" "$sessions/blocked" 128
"$solver" --block-size 4 verify "$casefile" "$sessions/blocked"
```

The fixtures have full support and explicit anchors. They test synthetic cases only.
See [managed recovery](../explanation/recovery.md), [the CPU oracle](../explanation/oracle.md) and [remote CPU checks](../guides/operations/remote-cpu.md).

## Run without Python in the image

On an Ubuntu x86-64 host with Docker, `jq`, the root packaging environment and
the release build above, run the installed SDK comparison from the repository
root. Use a local Docker daemon.

```sh
run=$(mktemp -d)
PATH="$PWD/build/native:$PATH" WF_SOLVER_LIBRARY="$PWD/build/native/libwf_solver.so" \
  make test-profiles PYTHON=python OUT="$run/sdk" BARE_RUNTIME=1
```

The [Bash runner](../../tools/qualification/bare_runtime.sh)
stages a trusted binary in a scratch image with the glibc loader
and an allowlist of native libraries. Unexpected runtime dependencies fail
the build. For a nonzero user, the runner mounts the fixture read-only and
binds a fresh output directory. With rootless Docker, container user `0:0`
maps to the daemon owner. For `0:0`, the runner copies only the checked
fixture into the image and uses a private output volume. It exports the
volume after the [SDK check](../../python/sprezzatura/tests/runtime_parity.py)
accepts the native responses. Each command runs with no network, a read-only
root and no Linux capabilities. The runner removes the temporary volume and
image on exit.

The coupled case fixes nodes 0 and 11 and includes rows spanning three
blocks. The executable inspects and plans the input, stops at two sweeps,
verifies the pause, resumes to a target of 128 and verifies convergence.
The installed SDK runs the same problem continuously on the host. The
report, generation and checkpoint bytes must agree. The independent
rational oracle checks the field, anchors and residual. See
`bare_runtime` in the resulting `summary.json`. This checks a small CPU
fixture on the same host, without claiming cross-machine reproducibility
or release-image qualification.

## WFROWS1

The stream is ASCII decimal text, independent of endianness, with whitespace
separators. Integers are unsigned. Floating tokens are finite binary64 values
in the general format that C++ `from_chars` accepts without a leading plus.
The pilot rejects subnormal inputs and intermediates. It also rejects
products or quotients that round to zero from nonzero operands.
Every index is zero-based. The full (Z,Y,X) grid is active. Index
`(z*Y+y)*X+x` references an unknown in turns. This is an already assembled
problem. Fold spacing and observation scaling into coefficients and targets
before writing. No implicit gauge, centering, clipping or physical units
conversion occurs.

1. Write the header `WFROWS1 Z Y X A M`.
2. Supply `A` hard anchors at unique indices. Write `index value` for each.
3. Supply `M` rows, each `weight target K index_1 coefficient_1 ... index_K coefficient_K`.
   Each row has strictly positive weight, K positive, unique indices and nonzero
   coefficients. Every free node must have a positive diagonal.

The reader requires a regular file. Each token is at most 128 bytes and a
single row has at most 65,536 terms. Counts are checked before allocation.

| Storage | File size | Nodes | Rows | Total terms |
|---|---:|---:|---:|---:|
| Resident | 24 MiB | 65,536 | 131,072 | 262,144 |
| `--spill-rows` | 8,704 MiB | 16,777,216 | 67,108,864 | 134,217,728 |

The 64-bit spill profile admits a 256³ grid with space for three forward
edge rows and one scalar observation per node. All constraints share the
same aggregate budget of four rows and eight terms per node at this size.
Individual inputs must meet every limit. The file ceiling allows short
decimals to expand to 17 significant digits and includes room for eight-digit
indices. The canonical stream uses at most 128 bytes for the header, 34 per
anchor, 56 per row header and 34 per term. These are admission ceilings.
Choose smaller inputs to fit available time, scratch and checkpoint storage.

The canonical writer (`canonical INPUT`) sorts anchors by index.
It preserves row and term order.
It uses one header, anchor or row per LF-terminated line, single spaces and
17 significant digits in classic-locale defaultfloat. The problem identifier
is the lowercase SHA-256 of those bytes. Source path and session directory
are excluded.

The objective is the sum of weight times squared row misfit. Fixed values
enter the right-hand side through exact elimination. Jacobi PCG starts at
zero on free nodes. A fresh free residual AᵀW(b−Ax) is evaluated after
every step and after reloading the checkpoint. Convergence requires its
Euclidean norm to be at most 1e-12 times the reference norm. The reference
uses the prescribed anchors and zeros on free nodes, even for a warm start.
If that norm is zero, use unit scale. The test concerns stationarity.
Supply a well-scaled system with a positive definite reduced normal matrix. The pilot
does not certify rank, forward error or physical correctness. Extreme
arithmetic, singularity or lack of progress can prevent convergence.

## Start from a field

Use `seed INPUT DIRECTORY WFSEED1` for a new session. Supply a regular
file with the ASCII header `WFSEED1 problem_sha256` and one LF. Use the
digest from `inspect`. Append exactly one little-endian IEEE binary64
value per node in C order. Match every hard anchor. The reader rejects
a different digest, a truncated payload, extra bytes or an invalid field.
The solver recomputes the residual and direction at cursor zero.
Use `resume` or `resume-to` to advance. The seed transfers no iteration
history. The CLI rejects `--events` for `seed`.

## WFPCG1 and recovery

Use a new directory with `solve`. Give `solve` and `resume` a finite
budget, including zero for a pause. The maximum total is 1,000,000
iterations or sweeps. Inspect `converged` before using the field.
Solver success gives no physical assessment.

| Operation | Budget | Normal return |
| --- | --- | --- |
| `inspect`, `plan` | None | Exit 0 with the selected strategy |
| `solve`, `resume` | Additional iterations or sweeps | Exit 0 after durable publication and successful reload, even if unconverged |
| `resume-to` | Absolute target | Exit 0 after successful reload, even if unconverged |
| `snapshot` | None | Exit 0 with the verified generation digest and field, even if unconverged |
| `restart` | None | Exit 0 after it reloads a new session at cursor zero |
| `verify` | None | Exit 0 for convergence or 2 for an unconverged state |

Errors return 1 with a diagnostic. See [publication and recovery](#publication-and-recovery)
for signals and lost notifications. `verify` and `snapshot` share a reader
lock. The session rejects conflicting locks without waiting.

One exclusive directory lock spans each update. For Jacobi PCG, each
immutable generation starts with `WFPCG1 problem_sha256 iterations`.
The full field, recurrence residual and direction vectors follow in
round-trip decimal text. AMG and Schwarz use the tags described below.
The generation filename is its SHA-256. The writer syncs a staging file,
renames it and syncs the directory. It repeats the protocol for the
`CURRENT` pointer. Before any solve step the writer commits generation
zero, even for ordinary PCG. On Linux and macOS, the writer prepares this first generation in
a private sibling directory, then atomically installs it without replacing
an existing path. This requires no-replace rename support on the filesystem.
The directory lock spans that rename. A hard kill during initialization can
leave a private `.wf-init-*` directory. Preserve it for inspection and never
resume from it. If the requested session path is absent and all writers
have stopped, start a fresh solve. After publication, resume from the last
committed pointer with the original solver and problem.
Keep the same build, architecture and floating-point environment across resumes.
For a managed session, follow the SDK recovery procedure in the integration
checkout at `docs/explanation/recovery.md`.

### Start a new session from a saved generation

Use `restart INPUT SOURCE GENERATION NEW_DIRECTORY` for a dedicated
prepared-row session. You can use an earlier generation even if `CURRENT`
is missing or damaged. This operation reads only the selected generation.
It does not search the directory or repair `CURRENT`.

1. Stop the old writers.
2. Keep the original problem, session and executable.
3. Get the 64 lowercase SHA-256 digits from a trusted snapshot or commit event.
4. Set `PIN` to that digest. Choose a new directory outside the source.
5. Repeat the original method, block width and coarse factor on each command.
6. Inspect the restart report before you advance the new session.

For Jacobi PCG, use these commands.

```sh
sprezzatura-native restart problem.rows old-run "$PIN" new-run > restart.json
sprezzatura-native snapshot problem.rows new-run
sprezzatura-native resume-to problem.rows new-run 128
sprezzatura-native verify problem.rows new-run
```

The new process holds a shared lock on the source. It checks the SHA-256,
canonical encoding, problem, solver, anchors and vectors. Only the field
transfers. The solver recomputes the residual and direction at cursor zero.
The report records `source_generation_sha256`, `source_iterations` and
the new `generation_sha256`. Keep it with your run records. If output fails,
inspect the destination with `snapshot` before you retry.

The restart test in `tests/scripts/native.sh` uses one-step generations from
`2c2ffb93de5cb84082484c918c9b223471b0877d`. It covers `WFPCG1`,
`WFAMG1`, `WFSCHWARZ1` and `WFSCHWARZ2`. The test also transfers
resident PCG and Schwarz fields into paged sessions. A new PCG trajectory
can require a different iteration count. Use the original build to
continue the original trajectory.

A generation hash detects corruption. It cannot authenticate the writer
or show that a generation was committed. Without a trusted pin, preserve
a damaged session and start a fresh solve elsewhere. For a scientific
`CHECKPOINT.json`, see `docs/guides/field/checkpoint-migration.md` in the integration checkout.
This command cannot restore managed decisions, CT workspaces, observation
masks or group metadata. The Python SDK invokes the prepared executable.
Direct Python bindings for `wf::Session` remain separate work.

### Use a writer handle

Keep a prepared session or field store writer in the process that opened
it. A child process cannot use an inherited handle. The prepared writer
serializes calls on one handle. Use one coordinator to order solver steps.
Load the committed generation before you publish to an existing session.
The writer checks the directory, pointer and solver identity. It rejects
a lower cursor or different bytes at the same cursor. Close a stale handle
and inspect the session before you retry.

## Resident smoothed-aggregation PCG

`--amg` opts into a CPU FP64 preconditioner on a bounded class of prepared
graphs. It keeps the original WFROWS1 objective, anchor elimination, global
residual test and PCG iteration budgets. Use the flag on every invocation.
`plan` builds the hierarchy and reports `method="amg-pcg"` and `amg_levels`,
including the coarsest solve. The default method remains Jacobi PCG.

```sh
"$exe" --amg plan "$casefile"
"$exe" --amg solve "$casefile" "$work/amg" 0
"$exe" --amg --events resume "$casefile" "$work/amg" 64
"$exe" --amg verify "$casefile" "$work/amg"
```

Use resident inputs of at most 8,192 nodes and 32,768 rows. A row must be
a scalar observation or have two exactly opposite coefficients. Each
connected component of free nodes needs a scalar observation or an edge
to a fixed node. Unsupported rows and floating components fail before
session creation. The CLI rejects `--spill-rows`, `--block-size`,
`--coarse-factor` and `--workers` with AMG. C++ callers select the same
path with `Problem::use_amg()` before constructing a resident state.

The setup follows Core's Torch hierarchy in the integration checkout
in the [archived Core](https://github.com/LimeGS/sprezzatura/blob/2a158bd47a8ef9ac188b89c1467e47cd8d433306/components/core/src/field_amg.py).
Three passes of pairwise matching use six mutual-choice rounds per pass
on strong negative edges with a relative threshold of 0.25. One damped
Jacobi step smooths the tentative prolongator using a 20-step power
estimate. The solver drops entries below 0.2 times the row maximum and
rescales the retained weights to preserve the row sum. It forms symmetric
Galerkin coarse operators. A fixed symmetric V-cycle applies degree-two
Chebyshev-Jacobi before and after each coarse correction. The upper endpoint
uses the smaller of the scaled absolute row-sum bound and 1.3 times the
40-step power estimate. The lower endpoint is one thirtieth of that value.
The native setup checks a tighter estimate using positive diagonal scaling
or, on levels of up to 1,024 unknowns, a Cholesky test of the shifted operator
`upper * D - A`. An unverified bound fails setup.

The coarsest level has at most 64 free unknowns and uses an FP64 Cholesky
solve. In particular, small graphs can have just this level. The pilot
rejects singular or poorly conditioned pivots and coarsening that retains
more than 90 percent of the nodes above the coarse limit. For example,
65 independent scalar observations on 65 nodes have no matching edges.
Setup allows at most 12 levels, 1,048,576 cumulative sparse entries and
16,777,216 sparse accumulation operations including temporary products.
Exceeding a limit fails the command. There is no automatic solver switch.

`WFAMG1 problem_sha256 iterations` precedes the same three decimal vectors
as WFPCG1. The tag identifies this setup and recurrence. Cross-method
resume and verification are refused. The hierarchy is derived from the
problem and rebuilt on restart. The problem hash still identifies the
canonical rows alone. Normal PCG publication and event rules apply.

Run the independent C++ V-cycle check from the repository root:

```sh
bash tools/oracles/run.sh amg_oracle "$exe"
```

For the [historical comparison](../explanation/oracle.md#historical-core-comparison),
set `SCIENCE_PYTHON` to the Python 3.12 interpreter with the pinned Core
distribution, NumPy and CPU Torch. The checker verifies the installed
Core version and AMG source against the archived files, compares
the initial direction against the Core V-cycle with `max_coarse=64` and
checks the resumed field against a known dyadic solution. It covers
uniform and weighted problems with anchors and nonlocal pairs across
one to four levels. The acceptance bounds on absolute error are 1e-10
for the direction and 1e-8 for the field. This check is separate from
the pure native CTest and introduces no runtime dependency.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    ORACLE_PYTHON="$SCIENCE_PYTHON" bash tools/oracles/replay.sh amg_oracle "$exe"
```

## Multiplicative Schwarz for prepared rows

Select the ordered block solver explicitly. The default remains Jacobi PCG.
Each budget unit is a complete sweep. Blocks partition flattened ZYX node
indices consecutively. The final block can be shorter.

```sh
exe=build/runtime/bin/sprezzatura-native
casefile=tests/fixtures/oracle/coupled.rows
work=$(mktemp -d)
"$exe" --block-size 4 solve "$casefile" "$work/session" 2
"$exe" --block-size 4 resume "$casefile" "$work/session" 126
"$exe" --block-size 4 verify "$casefile" "$work/session"
bash tools/oracles/run.sh schwarz_oracle "$exe"
```

The integration Python SDK accepts
`Session(problem, workspace, backend="cpu", block_size=4)`.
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

The integration Python SDK accepts `coarse_factor=2` with `block_size=4`.
Supply a spacing from 2 to 65,536 fine indices. The last index on each axis is always kept.
The transfer P interpolates from the tensor grid at free nodes and is zero
at fixed nodes. For row matrix R, weights W and current field x, the
correction solves the weighted least-squares problem with rows R P and
targets b − R x. Repeated coarse coefficients within a row are combined.
Zero diagonal columns receive zero correction. Jacobi PCG is capped at
64 iterations or the coarse dimension, whichever is smaller. The Schwarz
path uses Jacobi PCG without positive diagonal flooring. The prolonged
FP64 candidate must decrease the global objective before local solves.
At a nonzero converged residual, the two-level path attempts one final
diagonally preconditioned residual correction within the same sweep. It
requires a strict decrease in both global energy and residual norm to keep
the rounded field. Resident jobs cache three one-dimensional interpolation
tables. With `--spill-rows`, the solver recomputes each axis weight from the
node coordinate. Both paths expand tensor products in a scratch row of at
most eight entries. Projected rows honor `--spill-rows`.

The header is `WFSCHWARZ2 block_size coarse_factor problem_sha256 sweeps`.
Changing or omitting the factor invalidates a restart. A coarse correction
and all local steps share a single publication boundary. See decision
0007 in `docs/adr/0007-coarse.md` in the integration checkout.
From the integration checkout, run `make bench-build BUILD=build/cpp`
and `build/benchmarks/coarse "$exe" "$work/measurements"` for the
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
reads a private window of 16 KiB or one oversized row. Problem parsing and
checkpoint publication and reload use 16 KiB buffers. The native file reader
never needs the full input text or a text copy of a generation in RAM.

## File-backed Jacobi PCG and Schwarz

Use `--spill-rows` for a standalone Jacobi PCG session with paged vectors.
The same option covers the fine grid, coarse solve and local PCG corrections
in Schwarz. It applies to initialization, every iteration, checkpoint replay,
fresh residual evaluation and output.

```sh
casefile=tests/fixtures/oracle/coupled.rows
"$exe" --spill-rows solve "$casefile" "$work/paged" 1
"$exe" --spill-rows snapshot "$casefile" "$work/paged"
"$exe" --spill-rows --events resume-to "$casefile" "$work/paged" 128
"$exe" --spill-rows verify "$casefile" "$work/paged"
```

The CLI pages anchors, diagonal, field, recurrence residual, direction,
matrix products, preconditioned vectors and correction candidates. Each
FP64 vector above 4,096 values owns an anonymous file rounded up to a
4 KiB page, at most 128 MiB per vector. The same cache pages 32-bit index
arrays above 8,192 entries. This includes row offsets, the coarse column
lookup, the Schwarz block-to-row index and the ordered batch ends.
Each paged array needs one file descriptor. It holds eight pages, or
32 KiB of values. Smaller arrays stay in RAM. Copies of vectors have separate backing. Concurrent workers
synchronize individual accesses so disjoint blocks can share a page.

Schwarz visits each row's distinct free blocks in ascending order to
count entries and identify conflicts. A second pass fills each block's
range in the original row order. Sorting block IDs for scheduling preserves
the order of coefficients and floating-point additions within each row.
The native scheduler and `schedule` command stream the batch ends. C++
clients can use `batch_count()` and `batch_end(i)`. Calling `batch_ends()`
explicitly materializes the full list, up to 128 MiB on a 64-bit host.
Each resident bit mask uses at most 2 MiB at the grid limit. The largest
input row has 65,536 terms. A projected row has at most eight times as many.
Each traversal needs both a read window and a decoded row. Their payloads
can each reach 1 MiB for input rows or 8 MiB for projected rows, plus the
header, allocation overhead and temporary rows during assembly. Parallel
workers multiply local memory, scratch and descriptor demand. Scattered
access can trigger frequent eviction and readback.

The C++ `State`, `initial()` and `Session::load()` retain their resident
vectors. The CLI uses `PagedState`, `initial_paged()` and
`Session::load_paged()` with `--spill-rows`. Both paths use the same
arithmetic, problem digest and checkpoint encoding. Within resident input
limits a session can resume in either mode. Larger inputs need
`--spill-rows` on every invocation, including verification and resume.
The in-process C binding and AMG remain resident.

Reserve temporary storage for fine, projected and restricted rows in
addition to the arrays and durable generations. Scratch is rebuilt on
restart. A scratch error fails the command. Check the committed snapshot
before retrying. Input limits alone cannot guarantee admission under a
particular memory or file descriptor budget.

For R input rows and T terms the temporary row payload uses 16(R + T)
bytes on Linux x86-64, plus 4(R + 1) bytes for offsets before page rounding.
Offsets count eight-byte slots, so a disk-backed coarse projection can
exceed 4 GiB while retaining 32-bit indices. With trilinear transfers allow
up to 16(R + 8T) bytes for that additional payload. At the limits these
two payloads can occupy 3 GiB and 17 GiB. The block-to-row index has at
most T entries of four bytes each plus starts, insertion positions and
batch ends. Concurrent local restrictions consume additional space.
Each durable checkpoint needs at most 256 + 75N bytes for N nodes.
Keep room for generation zero and every committed sweep. A RAM-backed
temporary filesystem charges scratch to host memory. Native files use
`std::tmpfile` (normally `/tmp` on glibc). Check that mount separately
from Python's temporary directory. Use isolated storage, resource quotas
and a suitable worker count for untrusted workloads.

### Spill and restart regression

On Linux run the following from the repository root with a fresh path.

```sh
make -f benchmarks/Makefile build/benchmarks/spill_scale
build/benchmarks/spill_scale "$exe" /tmp/new-spill-check
```

The fixture has 1,048,576 nodes, 2,097,153 observations and 4,194,306 terms.
It streams a one-node-per-block schedule, then starts, resumes and verifies
a 1,024-block solve. It compares the field, receipt, generation digest and
checkpoint against a continuous run. In the historical Python run, the Linux x86-64 development build
recovered every value exactly with zero residual under a 24 MiB virtual
address limit per solver process. The largest child peak RSS from `wait4`
was 6,844 KiB, including any inherited pages at launch. This measurement
excludes the Python harness, temporary file storage on tmpfs and kernel
page cache. It covers a synthetic diagonal reduced system with a shared
exterior anchor. It does not establish performance at the grid ceiling.
Under the same address limit, a separate check parsed and hashed every
node of an all-anchored 256³ grid with 16,777,216 nodes. It contained no free variables or rows.

An earlier Linux Schwarz stress run used a 64×64×128 grid, one worker,
width 1,024 and a 26,627,563-byte input. Node zero was fixed at 3.
Every other node had one unit-weight equation with target
`((937 * i) % 524287) / 1048576` for `x[i] - x[0]`. Writing targets with 30 decimal places, solving with budget
zero and resuming for one sweep reproduced all 524,288 exact dyadic values.
Under a 20 MiB process address-space limit the paged implementation reached
10,824 KiB maximum child RSS. The prior row-only implementation at
`69031f4` failed allocation at that limit and reached 39,404 KiB at 96 MiB.
Both successful runs produced the same generation digest.

On the same synthetic grid, a Linux x86-64 Release build completed
standalone PCG with a 20 MiB process address-space cap. A zero-budget start,
resume to iteration one and verification reached a maximum of 4,992 KiB
child RSS across those commands. All 524,288 values were exact and the
global residual was zero. The earlier PCG build at `2c2ffb9` failed
allocation at 20 MiB. At 96 MiB it used 27,052 KiB peak child RSS and
produced byte-identical generations. The final generation SHA-256 was
`bd163e2218f854612ab03a00e679fa1787b96cb520b0fc62fb843cb391f3da86`.
Both stress tests used tmpfs. These individual process measurements
exclude temporary file storage and kernel page cache. Physical disk
performance, system memory pressure and full-volume admission remain
unmeasured.

To reproduce the PCG case with a Linux Release build and a fresh workspace,
run the following commands in Bash. The subshell limits virtual memory
for the solver commands.

```sh
probe=$(mktemp -d)
LC_ALL=C awk 'BEGIN {
    print "WFROWS1 64 64 128 1 524287"
    print "0 3"
    for (i=1; i<524288; ++i)
        printf "1 %.30f 2 %d 1 0 -1\n", ((937*i)%524287)/1048576, i
}' > "$probe/max.rows"
(
    set -e
    ulimit -v 20480
    "$exe" --spill-rows solve "$probe/max.rows" "$probe/run" 0 > /dev/null
    "$exe" --spill-rows resume-to "$probe/max.rows" "$probe/run" 1 > "$probe/result.json"
    "$exe" --spill-rows verify "$probe/max.rows" "$probe/run" > "$probe/check.json"
)
cmp "$probe/result.json" "$probe/check.json"
cat "$probe/run/CURRENT"
```

## Publication and recovery

`snapshot INPUT DIRECTORY` obtains a shared lock, verifies the committed state
and includes `generation_sha256` with the field. An unconverged snapshot can
still be read successfully. `resume-to INPUT DIRECTORY N` takes an absolute
iteration target under the writer lock. A target preceding the current cursor
is refused. An equal target performs no additional iterations. Convergence
can stop a larger request early. This is an invocation budget, with no
persistent reservation for a future process.

After generation zero, Schwarz commits each complete sweep. By default PCG
publishes at the end of each solve or resume that advances the cursor.
Use `resume-to` with the original absolute target after interruption.
The starting cursor generates no notification. With `--events`, PCG also
publishes every iteration. Allow storage for each generation. After
publication, the CLI writes one JSON line to stderr. The event name is
`IterationCommitted` for PCG and `SweepCommitted` for Schwarz.
Each record includes the cursor and the problem and generation digests.
Publication precedes delivery. A failed event write or result flush fails the
command. Check the committed snapshot before retrying. Reconcile lost
notifications with `CURRENT`. There is no durable event queue. SIGINT or SIGTERM
during a solve or resume requests a stop at the next complete PCG iteration
or Schwarz sweep boundary. After successful output, the process returns
128 plus the signal number.
Inspect a snapshot before resuming.
Schwarz verification recomputes both stored vectors. PCG recurrence vectors
can differ from freshly evaluated residuals and follow the original policy.

## Independent proof fixture

With an installed Core distribution, its dependencies and Lean 4.19.0 on PATH,
build the [independent checker](../explanation/certificate.md) and run
`build/certificate/native_certificate "$exe" --historical-core "$VIRTUAL_ENV"`. The checker decodes the
native checkpoint directly and binds the expected input, solver, cursor and
four-node field to an independent exact integer specification. It checks a
nonzero external anchor with one owner per node and requires perturbed fields
to remain uncertified. Each installed artifact also checks a second, coupled
three-node system with owner ranges [0, 2) and [2, 3). Its final observation
couples the two free nodes to the anchor. The checker compares the recovered
PCG generation with an uninterrupted solve and matches each commit event to
its generation. It computes the energy and squared free residual separately
using rational arithmetic. After one iteration these are 30 and 36. At the
exact solution [1, 2, −1] they are 24 and 0. Perturbing node 2 must fail the
first owner proof because node 1 depends on node 2.

The output retains the four-node cases and adds `coupled_recovery` with its
own input digest, generation hashes, receipts and rejection diagnostics.
The checker matches all declared integer rows and anchors to the prepared
input before solving. Both fixtures reject a changed request digest, a
different objective and incomplete support. The Lean theorems cover the
decoded final fields under these declared exact models. The event and recovery comparisons are runtime
checks. General floating point, CUDA, arbitrary CT inputs and the full
implementation remain outside the theorem.
