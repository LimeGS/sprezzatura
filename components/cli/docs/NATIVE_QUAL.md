# Bounded Qual splines on CPU

The optional C++20 library runs the global ridge scores and seed priorities,
bidirectional tracing, split tests, coverage replay, constrained smoothing,
Catmull–Rom evaluation and family sampling. The Python adapter handles the
existing volume provider, SciPy and NumPy structure tensors, segment
validation, model inference and journal. The engine reads the same bounded
ZYX tiles. Vertices and tangents use XYZ order.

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

## Verification

With the CLI, test dependencies and pinned external generator installed,
run from the monorepo root.

```sh
python -m pytest -q components/cli/tests/test_qual_native.py
WF_QUAL_LIBRARY="$PWD/build/qual/libwf_qual.so" python -m pytest -q \
  components/cli/tests/test_bounded_pipeline.py -k bounded_fibres_publish
```

The first suite builds a separate strict CPU library. It checks exact arrays
against the pinned reference, including noisy traces, crossing and split
paths, a presence gap and constrained fits. It also exercises a failed tile
load, interrupted recovery, binary replacement and a process with the
generator and Numba disabled. The second command checks publication and
restart with synthetic native predictions at both downsampling factors.
Real model weights, scroll-scale timings and physical quality require
separate evidence.
