# Replay the Studio operation routes on a host

Use this check after you change a CLI parser, a Studio adapter or a client route.
Use the Studio test environment and a separate environment with the installed CLI
wheel. Follow the installed science job in
[migration.yml](../../.github/workflows/migration.yml) to prepare both environments.
Set `SCIENCE_PYTHON` to the Python executable in the CLI environment.

From the repository root, select a new output file.

```sh
studio/.venv/bin/python -I -B tools/operation_replay.py \
  --cli-python "$SCIENCE_PYTHON" --output /tmp/operations.json
```

The check creates a temporary project and SQLite database. It disables access to
the science service. It removes the project and database when it exits.

| Check | Expected result |
| --- | --- |
| CLI and worker | The CLI digest and 59 operations match the [host matrix](compatibility.csv). The installed parsers accept the arguments from the adapters. The worker selects the expected command or Python module. |
| Catalog | REST and MCP return the same operations and 71 recipes. Each recipe exposes the parser parameters. The generated client and the Catalog, Plan and Run screens reference the expected routes. |
| Empty project | REST and MCP reject execution. They return 45 invalid plans, 25 missing input errors and one missing mesh source error. |
| Run actions | The API queues 11 stage requests and one resume request on synthetic runs. An MCP retry returns the original receipt. |
| Invalid requests | Both interfaces reject client output paths and a resume request on a completed run. Each adapter rejects an unknown option. |

The JSON report records the contract digest, the matrix hash and the results for
each operation. `HOST_CHECKS_PASSED` applies only to the checks in this table.
The report keeps `qualified` false. The replay does not launch containers, use
a browser or run the scientific commands. Run the separate browser checks and
the [qualification campaign](qualification.md) for those results.

## Run the installed operations on synthetic inputs

Run the [product checks](../../tools/operation_science.py) separately from
the route replay. Use the installed Linux science environment from the
[CPU job](../../.github/workflows/migration.yml), including pytest and the
locked reader, plotting, AFV and geometry dependencies. Set `BUILD` to
the CMake build directory containing the
[surface test adapter](../../tests/native/surface_app.cpp).
Use a private temporary filesystem with more than 9 GiB free and a runner
that exposes its effective memory limits. Keep the resource guards enabled.

```sh
export SPREZZATURA_SURFACE_APP="$BUILD/engine/src/workflow/workflow_surface_app"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' WINDING_FLATBOI_OFFLINE=1
"$SCIENCE_PYTHON" -I -B tools/operation_science.py --profile cpu \
  --output "$RUNNER_TEMP/operation-science.json"
```

The CPU profile requires successful execution and product checks for 55
operations. It also requires success for each optional case with supplied
inputs. The default profile (`all`) requires all 59. Use a fresh output
path for every attempt. The [research checks](../../tools/operation_research.py)
exercise two surface operations with the C++ SLIM adapter. The result
records the adapter digest. Historical Flatboi equivalence remains unmeasured.

| Additional operation | Local inputs |
| --- | --- |
| `models` | Set `SPREZZATURA_QUAL_MODEL` to the pinned Qual V2 checkpoint. The check compares its digest with the CLI pin. |
| `constant-sheet flatten`, `constant-sheet import-native` | Set `SPREZZATURA_CHECKPOINT_APP` to the verified AppRun for the `installed-2f89bfc9` recipe. Use the required cgroup v2 memory and swap limits. The importer reads the fresh flattening checkpoint. |
| `surface-geometry-check` | Supply the original tools directory in `SPREZZATURA_HELENA_TOOLS` and independently trusted pins in `SPREZZATURA_HELENA_GATE_SHA256` and `SPREZZATURA_HELENA_POLICY_SHA256`. |

The runner compares installed Core and CLI Python sources with the checkout.
It generates temporary examples using the [CLI fixtures](../../components/cli/tests).
A zero exit code alone cannot produce a passing result. The runner checks
each command's products or diagnostics before it records `PASS`.

- The CT example checks stage receipts, mesh and UV files, chart assembly
  and observed CT samples. The prepare continuation starts from an empty
  synthetic stage journal. Resume completes a separate run paused after preparation.
- The prepared field checks an analytical gradient, exact restart from one
  committed block and a fresh global residual. The spiral examples measure
  the fitted drift, radial crossing error and ownership of cut faces.
- The tiled cases solve a planned tile using generated Winding Surface
  observations and AFV input. An independent example measures overlap
  correction on three biased tiles. A generated sheet index supplies the
  viewer with a real rendered level.
- The sheet export case checks CPU LSCM UV publication. Constant-sheet
  validation and CT rendering start from a planar checkpoint fixture.
  The status case distinguishes calculated iterations from durable progress.
  Each external flattening operation has its own result.
- The direct TIFXYZ commands run in fresh controller processes. The checks
  read the plane height and verify that the published receipt stays unchanged.

A resource refusal or failed product check fails the profile. Operations left
unexecuted after a failure retain `NOT_RUN`. Unavailable external inputs
retain `BLOCKED`. The report includes the matrix and runner digests, package
versions, operation IDs, per-operation outcomes and selected observations.
A report always keeps `qualified` false. Host execution on synthetic inputs
cannot establish candidate image dispatch, Web UI or MCP delivery, standalone
C++ parity, or physical sheet correctness.

The report keeps known refusal categories in `cause`. It records digests of
captured command output on failure. It omits raw private paths from failure
messages. For a group that fails before dispatch, inspect `errors` alongside
the `NOT_RUN` rows. A resource refusal during dispatch is a failure even
when the program describes it as blocked.
