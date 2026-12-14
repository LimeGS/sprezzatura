# Bounded Qual splines on CPU

The optional C++20 library pools the two probability volumes, builds the
Gaussian structure tensors and computes ridge scores and seed priorities.
It also runs bidirectional tracing, split tests, coverage replay, constrained
smoothing, Catmull–Rom evaluation and family sampling. Tiles are ZYX. Vertices
and tangents use XYZ order. ABI 2 requires rebuilding earlier native binaries.

Build from the monorepo root on Linux with the same toolchain as the host
engine. Use only a trusted, immutable library.

```sh
cmake -S . -B build/qual -DWF_QUAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/qual --target wf_qual
export WF_QUAL_LIBRARY="$PWD/build/qual/libwf_qual.so"
```

Use this environment for a **new** bounded Qual run without an input AFV.
The stage records the library SHA-256 in its dependencies, input binding,
raw journal and final receipt. A different selection requires a new workspace.
Restore the original binary in a fresh process to resume an existing native
run. A missing or incompatible explicitly selected library fails the run.
Unset `WF_QUAL_LIBRARY` for the pinned Numba reference. Importing a prebuilt
AFV bypasses both tracers. The unbounded generator runs separately.

Each read view borrows one contiguous tile until the next miss or return.
A nested coverage replay can hold a reference to one evicted tile per outer
geometry view until that view advances. Size caches and provider buffers
accordingly. A single seed retains its complete path through every tile.
A half-path that reaches 32,768 vertices fails instead of producing an
artificial endpoint. The largest accepted axis is 2²⁴ samples. All points
are stored as float32. Compilation must disable fast math and contraction.

## Numerical boundary

A native read covers up to 256 samples per axis in each probability volume.
Pooling by 2 or 4 preserves the reference binary32 summation order. The
largest tensor window is 128³. The stencil keeps five float32 volumes at
most (40 MiB), plus the nine float32 tensor entries per selected sample
and caller buffers. It mirrors at half-sample boundaries, including axes
shorter than a filter radius. Each separable pass uses binary64 symmetric
pair sums and rounds to binary32 before the next axis.

Python selects supported samples, calls the same compiled LAPACK eigensolver
through `numpy.linalg.eigh` in batches of up to 250,000, and packs the two
signed components. The eigenbasis is observable at repeated eigenvalues.
On a 32³ block with vertical probability bytes `z + y + x` and a zero
horizontal channel, 21,648 sites pass the threshold. Substituting
`scipy.linalg.eigh` for the NumPy call changed 5,409 encoded pairs on the
CPU used for this check (NumPy 2.4.6, SciPy 1.18.1). The native path keeps
the pinned basis choice. The diagonal-gradient test compares the final
bytes directly with the original generator.

The Python layer also owns volume reads, model inference, segment batches
for the caller's original-resolution sampler and restartable journal writes.
The opt-in native path can calculate axes and trace from supplied probabilities
with SciPy, Numba and the external generator absent.

## Verification

With the CLI, test dependencies and pinned external generator installed,
run from the monorepo root.

```sh
python -m pytest -q components/cli/tests/test_qual_native.py
WF_QUAL_LIBRARY="$PWD/build/qual/libwf_qual.so" python -m pytest -q \
  components/cli/tests/test_bounded_pipeline.py -k bounded_fibres_publish
```

The first suite uses the configured library when supplied. Otherwise it
builds a separate strict CPU library from the packaged C++ source. It checks exact arrays
against the pinned reference, including noisy traces, crossing and split
paths, a presence gap and constrained fits. It also exercises a failed tile
load, interrupted recovery, binary replacement and a process with the
generator and Numba disabled. The second command checks publication and
restart with synthetic native predictions at both downsampling factors.
Real model weights, scroll-scale timings and physical quality require
separate evidence.
