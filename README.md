# Sprezzatura

Sprezzatura reconstructs sheets from volumetric scans. **Private development candidate. Do not deploy.**
Read the [specification standard and contract index](docs/specification.md),
[glossary](docs/glossary.md) and [import guide](docs/imports.md) before changing interfaces.
Run `make spec-check` from a Git checkout with Python 3.12.
Use `make spec-trace` for the requirement matrix. See the [audit](docs/spec-audit.md) for verification scope.

## Standalone scientific workflow in C++20

Build and test the [native CLI and SDK](docs/native-workflow.md) from this
checkout or the [standalone source package](docs/native-package.md). Both
run without a Python interpreter. The workflow accepts local CT volumes,
observations, frozen predictions, AFV, fields, meshes and TIFXYZ. It can
[render several isovalues](docs/native-sheets.md) from one field and serve
[local MCP tools](docs/native-mcp.md) over standard input and output.
Load [Winding Surface archives](docs/native-winding-import.md), plan
[scrolls](docs/native-scroll.md), extract [spiral turns](docs/native-turn.md)
and [verify the global residual](docs/native-stream-verify.md).
Fresh predictions can use an isolated [PyTorch provider](providers/pytorch/README.md)
through [single-window inference](docs/native-infer.md) or
[resumable tiled inference](docs/native-infer-tiles.md).

Use [scroll run](docs/native-volume.md) for a disk-backed CT-to-sheet
workflow. The same CLI handles [calibrated maps](docs/native-resample.md)
and [local worker jobs](docs/native-worker.md) from a private queue.

```sh
cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release -DWF_WORKFLOW=ON -DWF_CT=ON
cmake --build build/cpp --parallel 2
ctest --test-dir build/cpp --output-on-failure --no-tests=error
build/cpp/sprezzatura demo --output scan
build/cpp/sprezzatura verify --output scan/run
```

The native route is a development candidate with explicit size and
algorithm limits. The integrated applications, Python references, model
runners and qualification harness are still present in the full repository.

## Integration checkpoint

The prepared executable and SDK implement FP64 Jacobi PCG, bounded AMG-PCG and paged ordered Schwarz.
Studio requires a candidate contract from the integrated CLI image.
Container, hardware and real-volume qualification remain open.

The [Python pilot](python/sprezzatura/README.md) and [C++ workflow](apps/native/README.md) both install a command named `sprezzatura`.
Select the intended executable by path. Keep the pilot's matching `sprezzatura-native` on its own search path.

Choose `--field-kernel native` in the [scientific CLI](docs/field-pipeline.md)
to run the [block engine](docs/field-dispatch.md) in C++20. It schedules
overlapping blocks, restricts constraints, solves the local and coarse
systems, checks energy, publishes checkpoints and verifies the stored field.
Python supplies observations, geometry, callbacks and file formats. This integrated CLI selects the
Python kernels by default.

Use `--field-dtype float32` with native Jacobi to opt into mixed precision.
FP64 remains the default. Both modes check the true residual in FP64.
The [scientific SDK](docs/sdk.md) accepts typed reconstruction requests,
verifies published global fields and reuses extracted surfaces. The optional
[bounded fibre generator](components/cli/docs/NATIVE_QUAL.md) uses `-DWF_QUAL=ON`
and `WF_QUAL_LIBRARY` with the matching binary.

Build `wf_solver` and set `WF_SOLVER_LIBRARY` for every native block run.
Use [CPU](docs/field-cpu.md) Jacobi or AMG, or add `wf_cuda` and
`WF_CUDA_LIBRARY` for [CUDA](docs/field-cuda.md) Jacobi. The
[in-memory SDK](docs/field-sdk.md) also offers CPU Schwarz and nonlinear
solves, absolute error bounds and a
[spectral preconditioner](docs/field-preconditioners.md) for suitable grids.

See [current status](docs/migration/STATUS.md), [current sources](provenance/active.lock.json), [historical sources](provenance/sources.lock.json),
[reviewed changes](provenance/import.json) and [rollback](docs/migration/rollback.md).
Use a full Git checkout containing the pinned P02 tree. The GitHub and original histories include it.
For the historical P05 bundle only, run these commands from the unpacked delivery directory.
For the current checkout, start at `git status` in the repository root.

```sh
git clone -b migration/p05-recovery Sprezzatura.bundle sprezzatura
cd sprezzatura
git status --short
make doctor
make verify-pilot PYTHON=python3
```

The pilot checks require Python 3.12, Bash, Git, Make, g++ with C++20 support
and OpenSSL 3 development headers. On Linux the native tests also use flock.
The local SSH transport test requires unzip.
No model, CT, CUDA, Python scientific library or running service is required.
Discovery of tools is informational. A missing capability does not pass its tests.
The pilot does not run the original Python suites. See [the native protocol](docs/native.md)
and [the installed SDK](docs/sdk.md) for the standalone and Python examples.

For [scientific NPY recipes](docs/sdk.md#scientific-npy-recipes), select
`winding-field prepared build --engine native` with a matching installed SDK.
The [CPU mesh notebook](notebooks/prepared_mesh.ipynb) constructs a small
field, resumes a paused solve and extracts a surface at a chosen level.
See the [CT and TIFXYZ example](docs/sdk.md#from-a-verified-field-to-ct-and-tifxyz)
for an indexed mesh bundle and its matching scan.
Read [the campaign guide](docs/migration/qualification.md) before running
`make verify` or `make qualify`.

For an in-process FP64 solve, use the [installed Python binding](docs/sdk.md#in-process-cpu-solve)
or run the [prepared CPU notebook](notebooks/prepared_cpu.ipynb). The
[Studio runbook](studio/docs/RUNBOOK.md) describes opt-in prepared jobs and
the required image identity.

## Run a prepared case

```sh
exe=build/pilot/sprezzatura-native
casefile=fixtures/oracle/coupled.rows
work=$(mktemp -d)
"$exe" plan "$casefile"
"$exe" solve "$casefile" "$work/session" 1
"$exe" resume "$casefile" "$work/session" 99
"$exe" verify "$casefile" "$work/session"
```

The first stop is intentional. Verify returns 2 for an unconverged iterate.
Only the native executable writes this session. Use a separate empty directory
for each solve. Keep inputs, architecture, binary and arithmetic settings fixed.
The synthetic examples have full support and explicit anchors. They do not
certify an unrolled sheet, CT reconstruction, out-of-core recovery or CUDA.

For block sweeps use the following commands with the same input and executable.

```sh
"$exe" --block-size 4 solve "$casefile" "$work/blocked" 2
"$exe" --block-size 4 snapshot "$casefile" "$work/blocked"
"$exe" --block-size 4 --workers 3 --spill-rows --events resume-to "$casefile" "$work/blocked" 128
"$exe" --block-size 4 verify "$casefile" "$work/blocked"
```

See [integrated image builds](docs/migration/image.md) and the
[Studio runbook](studio/docs/RUNBOOK.md) for deployment prerequisites.

## Reproduction

* `make sources-check` verifies the frozen map, the three import trees, all
  materialized active bytes and modes and the reviewed path delta. Add
  `SOURCES=/absolute/path` to verify the six original Git identities from clean
  sibling reference clones. `make deps-audit` checks the [active static catalog](docs/migration/catalog.md).
* `make affected BASE=<commit>` selects pilot checks. `make check-fast` runs
  specification, source, root unit and historical metadata checks. `make history-check HOST=1`
  compares the installed scientific environment's parser from tracked source.
  A passing comparison still leaves image execution unqualified.
* With the frozen external core checkout and CPU dependencies, run
  `make parity CORE=/path/to/winding-field CAMPAIGN=/new/external/path`.
  The same command without CORE uses only the exact rational oracle.
  `make baseline CORE=/path/to/winding-field CAMPAIGN=/different/new/path`
  records the original API separately. Never overwrite an earlier campaign.
  See [measurement protocol](docs/migration/benchmarks.md) and [ramp](benchmarks/ramp.md).
* To build local wheels and sdists install build 1.6.1, setuptools 84.2.1,
  wheel 0.48.0 and their prerequisites in a dedicated Python 3.12 environment.
  Run `make test-packages OUT=/new/build/path`. Git exports the tracked
  trees into temporary directories. The staged CLI metadata replaces the upstream
  core Git URL with an exact local distribution version and carries the spiral
  notebook in the sdist. The original files stay intact for comparison.
* In the resulting directory, use separate pre-provisioned science and control
  environments. Run `python -m pip install --no-index --no-deps --require-hashes -r science.txt`
  in the science environment and use `control.txt` in the other. These lists pin
  the local wheels only. They require existing third-party dependencies.
  For the historical Studio test only, verify `sha256sum -c SHA256SUMS` inside
  `studio-reference-B`, set STUDIO_CONTRACT_PATH to that directory's absolute
  cli-contract.snapshot.json and run Alembic from that directory on a disposable
  database. The wheel requires external contract and migration resources.
  Keep this B test separate from the pending candidate.
* Review the [migration jobs](.github/workflows/migration.yml), [Lean pilot](.github/workflows/lean-pilot.yml)
  and [GPU campaign](.github/workflows/gpu-qualification.yml) separately.
  Root CI defines CPU, CLI preflight, installed science, Studio web and standalone C++ checks.
  Require the pilot, numerical CPU, CLI preflight and Lean jobs through branch protection.
  Require independent review of fixtures, thresholds, manifests, workflow and verifier changes.
  Check the actual job results. The Studio web job alone cannot qualify the service image.

## GPU sheet flattening

On Linux x86-64, new native [integrated sheet and chart exports](docs/migration/slim.md)
default to FP64 CUDA SLIM unless the configuration overrides it.
On other platforms the integrated CLI defaults to LSCM.
The standalone [C++ mesh stage](docs/native-workflow.md) uses LSCM when the recipe omits `surface.flattening`.
Field and mesh preparation can run on CPU.
Install the CUDA SLIM extra in the integrated CLI environment.
After you install the candidate wheel, run `make test-slim-cuda PYTHON=/path/to/cli/bin/python` to
solve a planar chart and verify the actual backend, UV orientation and energy.
The check exits nonzero when a CUDA solve cannot complete. The upstream L4
measurements and their scope are in [the SLIM migration note](docs/migration/slim.md).

## Access and license

Keep this repository and its artifacts private. No license is asserted for the
combined project. The MIT licenses in [core](components/core/LICENSE) and
[CLI](components/cli/LICENSE) apply to their respective projects. Preserve
[third-party notices](components/cli/THIRD_PARTY.md). Studio has no declared
root license. Never treat historical install or publication scripts as a release plan.

## Additional CPU paths

See [managed restart](docs/recovery.md), [surface-grid sampling](docs/native-ct.md),
[installed certificates](docs/certificate.md) and [tile initialization](docs/tiles.md).
The [SSH instructions](docs/remote-cpu.md) explain how to check the archive
on a trusted Linux host and rerun the frozen CPU comparison.
