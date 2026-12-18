# Standalone CPU oracles

Use a POSIX host, CMake 3.20 or later, C++20, Boost headers with
Multiprecision, nlohmann JSON and OpenSSL 3 development files. On Debian
the development packages are `libboost-dev`, `nlohmann-json3-dev` and
`libssl-dev`. These tools do not link the solver. Start at the checkout root.

```sh
cmake -S tools/oracles -B build/oracles
cmake --build build/oracles --parallel 1
ctest --test-dir build/oracles --output-on-failure --no-tests=error
exe=build/cpp/sprezzatura-native
build/oracles/oracle --native "$exe"
build/oracles/schwarz_oracle "$exe"
build/oracles/amg_oracle "$exe"
```

The pilot uses `bash tools/oracles/run.sh oracle --native "$exe"` and
`bash tools/oracles/run.sh schwarz_oracle "$exe"` to build on demand.
The executables run without Python. Keep the checkout and its frozen
fixtures available. Each run uses private temporary workspaces.

- `oracle` validates the three [exact CPU cases](../../docs/explanation/oracle.md).
  Select one with `--case ramp`, `--case coupled` or `--case constant`.
  Omit `--native` for a fixture check with solver status `NOT_RUN`.
- `schwarz_oracle` checks eight ordered block solves and an interior
  trilinear transfer using exact rational restricted systems.
- `amg_oracle` checks twelve graphs against an independently assembled
  CPU V-cycle and known dyadic fields. Its receipt identifies the C++
  reference. The [installed Core check](amg_oracle.py) remains necessary
  for the historical Torch source, version, depth and direction comparison.

## In-memory tile merge

For a build with the workflow enabled, link the candidate probe to the
selected workflow archive. Use matching headers in this checkout.

```sh
cmake -S tools/oracles -B build/oracles \
  -DWF_CANDIDATE_BUILD="$PWD/build/cpp"
cmake --build build/oracles --parallel 1 --target tile_probe tiles_oracle
build/oracles/tiles_oracle build/oracles/tile_probe
```

The separate checker solves the two-tile affine fit with rational
arithmetic on 71 shared samples. It checks the in-memory mask, field,
coefficients, polarity, prior, seams and levels. Its receipt identifies
the probe binary. The [historical comparison](tiles_oracle.py) additionally
requires both CLI environments, reader views, file payloads, acceptance
flags and module pins. Retain that comparison for stored products.

Explicit `--core` comparisons still use the Python entry points and the
pinned original Core environment. The original modules also support
historical evidence replay, benchmarks and differential tests.
