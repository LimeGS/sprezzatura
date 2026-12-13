# Private Linux CPU pilot

The migration workflow keeps two independent artifacts on a private repository.
If the CPU replay fails with a receipt, an additional
`cpu-diagnostic-<sha>-<attempt>` exposes that failure before the longer
integration checks complete. Keep it separate from passing evidence.
The name identifies the exact checkout SHA and workflow attempt. On a pull
request this is the tested merge ref. Use the matching push for a main build.

* `cpu-evidence-<sha>-<attempt>` keeps the available CPU comparison, dependencies,
  prepared mesh, CT, recovery and CLI replay receipts even when the comparison
  fails. The recorded nine-product comparison runs immediately after installing
  the wheels. A failed comparison still fails the job.
* `cpu-pilot-<sha>-<attempt>` is the pilot job's tar for internal evaluation.
  It contains the verified SDK wheel, native executable, solver and CT shared
  libraries, coupled rows fixture, SDK profile and checksums. The native engine
  requires a compatible Linux x86-64 system with OpenSSL 3 and libstdc++.
  A pilot artifact can exist while scientific or release checks are failing.
  Review those results independently before any promotion.

## Create a local archive

Use an isolated Ubuntu x86-64 host with Docker, the root [build tools](../../README.md)
and a clean checkout. Choose a new private absolute directory outside the
checkout for `RUN`. The first three commands reproduce the workflow's native
build. Reuse the existing build and profile when already verified together.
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
python tools/package_cpu.py --build "$RUN/cpu" --profile "$RUN/profiles" \
  --ct-sha256 "${ct_digest%% *}" --output "$RUN/cpu-pilot"
```

The packager checks the installed profile, [standalone restart](../native.md#run-without-python-in-the-image)
and oracle receipt, wheel payload against Git, executable and library hashes.
It refuses an existing output directory. Preserve the printed tar SHA-256 in
the trusted build record.

## Verify and use on a compatible host

Extract the Actions ZIP to a private directory. Set `ARCHIVE` to the absolute
path of the tar and `DIGEST` to the digest from its trusted assembly log.
The internal checksums alone cannot authenticate an untrusted archive.

```bash
set -eu
printf '%s  %s\n' "$DIGEST" "$ARCHIVE" | sha256sum --check --strict -
work=$(mktemp -d)
cd "$work"
tar -xf "$ARCHIVE"
sha256sum --check --strict SHA256SUMS
export PATH="$work:$PATH"
export WF_SOLVER_LIBRARY="$work/libwf_solver.so"
./sprezzatura-native --block-size 4 solve coupled.rows session 2
./sprezzatura-native --block-size 4 resume-to coupled.rows session 128
./sprezzatura-native --block-size 4 verify coupled.rows session
python3.12 -m venv env
env/bin/python -I -m pip install --no-index --no-deps ./*.whl
env/bin/sprezzatura plan coupled.rows
```

Compare the final iteration count and `session/CURRENT` with the
`bare_runtime` results in `summary.json`. Keep the executable and its
libraries together. Follow the [recovery procedure](rollback.md) with
stopped copies and one writer. Never point this pilot at a legacy session.
