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

- `oracle` validates the three [exact CPU cases](https://limegs.github.io/sprezzatura/explanation/oracle/).
  Select one with `--case ramp`, `--case coupled` or `--case constant`.
  Omit `--native` for a fixture check with solver status `NOT_RUN`.
- `schwarz_oracle` checks eight ordered block solves and an interior
  trilinear transfer using exact rational restricted systems.
- `amg_oracle` checks twelve graphs against an independently assembled
  CPU V-cycle and known dyadic fields. Its receipt identifies the C++
  reference.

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
the probe binary.

## Active callers

- `make check-fast` runs the C++ oracle regressions.
- `make parity` and `make verify-pilot` use `tools/repo/check.sh` with
  the native oracle arguments.
- The CPU campaign pairs `amg-native` with the other native checks.
  `--transfer` on Schwarz and `--vectors` on AMG expose the checked data.
- The SDK runtime comparison sends a field and the SHA-256 of its input
  to `oracle --compare coupled` on standard input. The checker uses the
  frozen full-support mask, ZYX shape and units of turns.
