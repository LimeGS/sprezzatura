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

## Historical comparison

Run [replay.sh](replay.sh) explicitly with Bash, Git and Python 3.12.
It reads the original Python tools, fixtures and tests from commit
`666a4cb7ee12f948e6507d7556e330d719bf91f1`. Use a full local checkout.
For a shallow checkout or a source export, set `ORACLE_HISTORY` to the
root of a separate local Git repository containing the pinned objects.
The script disables Git replacement objects, lazy fetching and network
protocols. Missing objects, a wrong repository and failed comparisons
stop the run. The script checks each extracted blob before execution.
Ordinary C++ builds and solver runs never invoke it.

```sh
bash tools/oracles/replay.sh oracle --native "$exe"
bash tools/oracles/replay.sh schwarz_oracle "$exe"
bash tools/oracles/replay.sh unit
ORACLE_PYTHON="$CORE_PYTHON" bash tools/oracles/replay.sh oracle --core "$CORE" --native "$exe"
ORACLE_PYTHON="$CORE_PYTHON" bash tools/oracles/replay.sh schwarz_oracle "$exe" --core "$CORE"
ORACLE_PYTHON="$SCIENCE_PYTHON" bash tools/oracles/replay.sh amg_oracle "$exe"
ORACLE_PYTHON="$SCIENCE_PYTHON" bash tools/oracles/replay.sh tiles_readers
ORACLE_PYTHON="$SCIENCE_PYTHON" bash tools/oracles/replay.sh tiles_oracle \
  --reference-python "$REFERENCE_PYTHON" --reference-cli "$CLI"
```

The exact and Schwarz comparisons need a clean original Core checkout
and its CPU dependencies for `--core`. AMG requires the installed Core,
NumPy and CPU Torch. The stored tile comparison needs both historical
CLI environments. Source checks use Core `2a158bd47a8ef9ac188b89c1467e47cd8d433306`
and CLI `d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2`.
`tiles_readers` needs NumPy. `unit` builds the original standalone checks.
Historical runs preserve the checks at that revision. Always run the
current C++ checks for convergence and generation integrity.

For a frozen ramp campaign, use `bash tools/oracles/replay.sh export "$ORACLE_ROOT"`
with a new directory. The export includes the original verifier, fixtures
and benchmark scripts. Keep that directory read-only for the campaign.
All other replay modes clean up their temporary directory.

## Active callers

- `make check-fast` discovers `tests/unit/oracle_test.py`. It runs the C++
  regressions and the same historical fixture comparison as CTest
  `oracle_reference`. The latter requires the local history above.
- `make parity` and `make verify-pilot` use `tools/repo/check.py`.
  The direct C++ path covers exact and Schwarz. `CORE=...` selects the
  Python adapters for the original Core API; `make baseline` runs Core alone.
  `run.sh` also accepts `--core` with `CORE_PYTHON` set to the interpreter.
- `tools/qualification/qualification.py` uses the Python entry points for
  `pcg`, `schwarz` and installed `amg` in the CPU campaign. They run the
  C++ checks. The optional `--transfer` and `--vectors` outputs carry the
  validated data for the SciPy and Torch comparisons.
- `tools/qualification/evidence.py`, `runtime_parity.py`, `benchmarks/coarse.py`
  and `benchmarks/ramp.py` import `oracle.py`. It uses `ctypes` to load the
  CMake module `oracle_adapter` for in-process C++ checks. A first call
  builds the module under `build/oracles`. The coarse benchmark freezes
  the reference before timing. `make bench` uses the selected paired lock.
- `benchmarks/tiles_e2.py` uses `tiles_oracle.py` for installed module
  identities and field writes. `tests/integration/tiles_readers.py` checks
  the NumPy adapter against the C++ reader checks. The two explicit
  reference flags on `tiles_oracle.py` select historical Bash replay.
