# Sprezzatura C++20

Private development build for calibrated CT and frozen predictions.
For source builds on Linux use CMake 3.20+, a C++20 compiler, OpenSSL 3
and zlib development packages. Install LAPACK, SQLite 3, Blosc and Zstandard
for all CPU tests. The test harness uses Bash and standard Linux utilities.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DWF_WORKFLOW=ON -DWF_CT=ON
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --no-tests=error
build/sprezzatura demo --output scan
build/sprezzatura verify --output scan/run
```

The [workflow guide](docs/native-workflow.md) covers
[Winding Surface NPZ inputs](docs/native-winding-import.md),
[calibrated tiles](docs/native-scroll.md), [turns](docs/native-turn.md)
and [global residuals](docs/native-stream-verify.md). No provider is
needed for classical CT or frozen model outputs. Start with the
[CT-to-sheet example](docs/native-volume.md) for a disk-backed workflow,
the [worker](docs/native-worker.md) for a private job queue and the
[CPU container](docs/native-package.md) for deployment. The
[GPU smoke test](docs/native-gpu.md) compares a crop on CPU and CUDA. See
[tiled inference](docs/native-infer-tiles.md) to add an external provider.

The binary archive includes the executable under `bin/`. In a binary
installation, start with `bin/sprezzatura doctor` and then
`bin/sprezzatura demo --output scan`.

Read `docs/native-workflow.md` for input recipes, supported routes,
limits and restart instructions. Use `docs/native-sheets.md` for batch
rendering and `docs/native-mcp.md` for local agent access. Keep all
component notices. This source distribution contains the standalone
scientific workflow. The complete application and historical references
remain in the private integration repository. Real-volume equivalence,
physical interpretation and GPU qualification remain open.
