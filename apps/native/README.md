# Sprezzatura C++20

This private development build processes calibrated CT and frozen predictions.
Classical CT and frozen inputs need no inference provider.

## Build from source

On Linux, use CMake 3.20+, a C++20 compiler, OpenSSL 3 and zlib
development packages. Install LP64 LAPACK, SQLite 3, Blosc and Zstandard
for all CPU tests. The test harness uses Bash and standard Linux utilities.
From the source root, use a fresh `scan` directory name.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DWF_WORKFLOW=ON -DWF_CT=ON
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --no-tests=error
build/sprezzatura demo --output scan
build/sprezzatura verify --output scan/run
```

## Use the binary archives

The CLI and combined archives contain the executable. The SDK and combined
archives contain the CMake package and the shared and static libraries.
Set `CMAKE_PREFIX_PATH` to the extracted SDK or combined directory.
See `docs/ref/workflow-sdk.md` for the C, C++ and Python interfaces.
Python bindings are available separately.

The CMake build of `sprezzatura-native` also provides the SDK console.
Use `sprezzatura-native sdk --help` for options. Prepared CPU sessions and
`doctor --profile solver` run without Python. Use the matching wheel's
`sprezzatura-sdk` launcher to inspect Python distribution metadata or call
the scientific checkpoint adapters for `archive` and `rollback`. Put the
matching `sprezzatura-native` on `PATH` before you run the launcher.
The launcher checks `sprezzatura-native sdk --version` before dispatch.
To select an older prepared solver, keep the current console on `PATH`
and pass the solver path in `--executable`. A prepared-only binary cannot
serve as the console. The wheel reads checkpoint arguments directly and
does not run a solver for `archive` or `rollback`.

Run `bin/sprezzatura doctor` to check executable identity. Use
`bin/sprezzatura demo --output scan` with an unused output name.
Run `bin/sprezzatura verify --output scan/run`. Expect exit 0 and
`COMPLETE` for the synthetic example. Exit 3 indicates a paused
workflow. On error, read stderr before you retry.

## Select a guide

Paths start at the archive or repository root.

| Task | Guide |
| --- | --- |
| Select a recipe, check limits or restart | `docs/tutorials/native-workflow.md` |
| Read Winding Surface NPZ inputs | `docs/guides/field/native-winding-import.md` |
| Process calibrated tiles | `docs/guides/field/native-scroll.md` |
| Run multi-GPU sub-2 TB whole-scroll solves and batch extraction | `docs/guides/field/native-whole-scroll-cuda.md` |
| Extract turns | `docs/guides/surfaces/native-turn.md` |
| Check global residuals | `docs/guides/field/native-stream-verify.md` |
| Process CT on disk through sheet rendering | `docs/tutorials/native-volume.md` |
| Render a batch of sheets | `docs/guides/surfaces/native-sheets.md` |
| Monitor a run from its local event log | `docs/guides/operations/native-events.md` |
| Use a private job queue | `docs/ref/native-worker.md` |
| Connect a local MCP client | `docs/ref/native-mcp.md` |
| Deploy the CPU container | `docs/guides/operations/native-package.md` |
| Compare a crop on CPU and CUDA | `docs/tutorials/native-gpu.md` |
| Add an external inference provider | `docs/guides/models/native-infer-tiles.md` |

Keep all component notices. This distribution contains the standalone
scientific workflow. The complete application and historical references
remain in the private integration repository. Real-volume equivalence,
physical interpretation and GPU qualification remain open.
