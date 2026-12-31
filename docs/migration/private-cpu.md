# Isolated Linux CPU pilot

The [migration workflow](../../.github/workflows/migration.yml) defines two independent
artifacts for isolated CPU verification. Each artifact covers its own job.
This pilot uses the minimal Python SDK with the prepared CPU engine.
For the standalone C++ CLI and static SDK, use the [C++ archives](../guides/operations/native-package.md).
If the CPU replay fails with a receipt, an additional
`cpu-diagnostic-<sha>-<attempt>` exposes that failure before the longer
integration checks complete. Keep it separate from passing evidence.
The name identifies the exact checkout SHA and workflow attempt on `main`.
Use the matching workflow run. Download the artifacts within three days.

* `cpu-evidence-<sha>-<attempt>` keeps the available CPU comparison, dependencies,
  prepared mesh, CT, recovery and CLI replay receipts even when the comparison
  fails. The CPU profile comparison runs immediately after installing
  the wheels. A failed comparison still fails the job.
* `cpu-pilot-<sha>-<attempt>` contains a tar and its `recovery.json` receipt
  for internal evaluation. The tar includes the verified SDK wheel,
  native executable, solver and CT shared libraries, coupled rows fixture,
  SDK profile and checksums. The native engine
  requires a compatible Linux x86-64 system with OpenSSL 3 and libstdc++.
  A pilot artifact can exist while scientific or release checks are failing.
  Review those results independently before any promotion.

## Create a local archive

Use an isolated Ubuntu x86-64 host with Docker, the root [build tools](../../README.md)
and a clean checkout. Choose a new private absolute directory outside the
checkout for `RUN`. The example reproduces the native build and grid checks.
Reuse the existing build and profile when already verified together.
No CUDA, Studio, models or scientific package environments are distributed.

```bash
set -eu
cmake -S . -B "$RUN/cpu" -DWF_CT=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$RUN/cpu" --parallel 2
ct_digest=$(sha256sum "$RUN/cpu/libwf_ct.so")
ctest --test-dir "$RUN/cpu" --output-on-failure --no-tests=error -R 'grid'
export PATH="$RUN/cpu:$PATH"
export WF_SOLVER_LIBRARY="$RUN/cpu/libwf_solver.so"
make test-profiles PYTHON=python OUT="$RUN/profiles" BARE_RUNTIME=1
PYTHON=python bash tools/packaging/package_cpu.sh --build "$RUN/cpu" --profile "$RUN/profiles" \
  --ct-sha256 "${ct_digest%% *}" --output "$RUN/cpu-pilot"
```

The packager checks the installed profile, [standalone restart](../ref/native.md#run-without-python-in-the-image)
and oracle receipt, wheel payload against Git, executable and library hashes.
It refuses an existing output directory. It unpacks the archive in a temporary directory and checks the hashes.
It installs the wheel offline in a clean virtual environment.
It tests the shared solver and compares the SDK and native plans. The native
process stops after two sweeps. The packager verifies a copy before resuming
it to an absolute budget of 128. It requires the same report as a continuous
solve and the same checkpoint digest as the tested profile. The original
must remain intact.

Keep the printed tar SHA-256 in the trusted build record. Require the matching
`candidate`, `archive_sha256` and `PASS` in `recovery.json` before accepting the
pilot. The receipt covers the coupled fixture on the build host only. It
does not establish recovery across architectures, a CT result or a release.

## Verify and use on a compatible host

Extract the Actions ZIP to a private directory. Set `ARCHIVE` to the absolute
path of the tar and `DIGEST` to the digest from its trusted assembly log.
The internal checksums alone cannot authenticate an untrusted archive.
Use a compatible Linux host with Python 3.12 and venv.
The example uses a fresh temporary directory on an executable filesystem.
Retain the printed directory path with the results.

```bash
set -eu
printf '%s  %s\n' "$DIGEST" "$ARCHIVE" | sha256sum --check --strict -
work=$(mktemp -d)
printf '%s\n' "$work"
cd "$work"
tar -xf "$ARCHIVE"
sha256sum --check --strict SHA256SUMS
export PATH="$work:$PATH"
export WF_SOLVER_LIBRARY="$work/libwf_solver.so"
./sprezzatura-native --block-size 4 solve coupled.rows stopped 2 > paused.json
cp -R stopped session
rc=0
./sprezzatura-native --block-size 4 verify coupled.rows session > copy.json || rc=$?
test "$rc" = 2
cmp paused.json copy.json
./sprezzatura-native --block-size 4 resume-to coupled.rows session 128 > resumed.json
./sprezzatura-native --block-size 4 verify coupled.rows session > verified.json
./sprezzatura-native --block-size 4 solve coupled.rows continuous 128 > direct.json
cmp resumed.json verified.json
cmp resumed.json direct.json
cmp session/CURRENT continuous/CURRENT
sha256sum resumed.json
python3.12 -m venv env
env/bin/python -I -m pip install --no-index --no-deps ./*.whl
env/bin/sprezzatura-sdk doctor --library "$WF_SOLVER_LIBRARY"
env/bin/sprezzatura-sdk --block-size 4 plan coupled.rows
```

For a replay in the same floating-point environment, compare the report
checksum with `report_sha256` in `recovery.json`. Check the final iteration
count and `session/CURRENT` against the `bare_runtime` results in
`summary.json`. Keep the executable and its libraries together.
Follow the [recovery procedure](rollback.md) with
stopped copies and one writer. Never point this pilot at a legacy session.
