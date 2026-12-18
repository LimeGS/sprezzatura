# Replay the Studio operation routes on a host

**Historical comparison.** The instructions below require the former CLI.
For current route coverage use the [native checklist](native-studio.md)
and the [Studio runbook](../guides/studio/runbook.md).

Use this check after you change a CLI parser, a Studio adapter or a client route.
Use the Studio test environment and a separate environment with the installed CLI
and Core wheels. Export `SCIENCE_PYTHON` as the absolute path of that environment's
Python executable. The current distribution omits the retired CLI.

From the repository root, select a new output file.

```sh
studio/.venv/bin/python -I -B studio/tools/operation_replay.py \
  --cli-python "$SCIENCE_PYTHON" --output /tmp/operations.json
```

The check creates a temporary project and SQLite database. It disables access to
the science service. It removes the project and database when it exits.

| Check | Expected result |
| --- | --- |
| CLI and worker | The installed CLI digest matches the [active matrix](../../records/compatibility.csv). It retains the [original 59 operation IDs and invocations](../../records/compatibility-59.csv) and adds `wf.scroll_surface`. The installed parsers accept the arguments from the adapters. The worker selects the expected command or Python module. |
| Catalog | REST and MCP return the same operations and 71 recipes. Each recipe exposes the parser parameters. The generated client and the Catalog, Plan and Run screens reference the expected routes. |
| Empty project | REST and MCP reject execution. They return 45 invalid plans, 25 missing input errors and one missing mesh source error. |
| Run actions | The API queues the original 11 stage requests and one resume on synthetic runs. It separately queues `scroll surface` on a scroll plan. An MCP retry returns the original receipt. |
| Invalid requests | Both interfaces reject client output paths and a resume request on a completed run. Each adapter rejects an unknown option. |

The [host replay](../../records/evidence/host-routes-60.json) records the contract digest, the matrix hash and the results for
each operation. `HOST_CHECKS_PASSED` applies only to the checks in this table.
The report keeps `qualified` false. The replay does not launch containers, use
a browser or run the scientific commands. Run the separate browser checks and
the [qualification campaign](qualification.md) for those results.

The Studio candidate tests also verify project roles, server-owned paths,
workspace binding and worker claim. The worker rechecks the original plan and
window digests before dispatch and at publication. The API binds the manifest to
tile bytes, the v2 run identity, ordered sidecar hashes and grid metadata. Its numerical state remains `UNMEASURED`.

## Run the installed operations on synthetic inputs

Use a full Git clone for the [historical product checks](../../tools/qualification/operation_history.sh).
The launcher extracts the scripts, both matrices, the check inventory and the
source audit from `b2fd36dc8a1ecc0592647b7349c203a0ff1da8dd` into a fresh
temporary directory. It checks their SHA-256 digests before execution.
The active `records/operation-checks.json` must match the archived bytes.
The science, tile and native differential checks restore the integrated CLI and its fixtures from
`7f490220a1b0afb495482d8ac4fd537898c063e7` and the Core Python files from
`2a158bd47a8ef9ac188b89c1467e47cd8d433306` there. The scripts compare the
installed modules with those sources. Install the reference wheels in a separate
environment outside the checkout. A private virtual environment can add that
environment's `site-packages` through a path-only `.pth` file.
The launcher rejects editable installations and shadowed imports.
It removes the directory on exit.

Run the 23 historical unit tests and the launcher checks without science packages:

```sh
bash tests/unit/operation_science_test.sh python3.12
```

Append `"$SCIENCE_PYTHON"` as the second argument to check both installed
wheels and the `science` help output without starting the campaign.

### Compare candidate binaries with the historical wheels

Export `SCIENCE_PYTHON` as above and set `BUILD` to the absolute path of a
workflow build. Set `TMPDIR` to a private writable directory. Each command
runs the original test against the specified executable. The launcher
prints its SHA-256 digest and verifies it again after a successful run.
The fibres test locates the exchange executable relative to `libwf_solver`
in the same build. Geometry requires libigl, scikit-image and tifffile.

```sh
cmake --build "$BUILD" --target sprezzatura workflow_field_inputs_test wf_solver
unset WF_GEOMETRY_LIBRARY
bash tools/qualification/operation_history.sh chart "$BUILD/sprezzatura"
bash tools/qualification/operation_history.sh correction "$BUILD/sprezzatura"
bash tools/qualification/operation_history.sh geometry "$BUILD/sprezzatura"
bash tools/qualification/operation_history.sh fibres "$BUILD/engine/tests/workflow_field_inputs_test"
```

To inspect the verified originals under `tests/integration` at `b2fd36dc8a1ecc0592647b7349c203a0ff1da8dd`,
run `bash tools/qualification/operation_history.sh source MODULE` with
`chart_reference`, `correction_reference`, `geometry_reference` or `native_fibres`.
The [parallel fibre comparison](../guides/field/native-correction.md#historical-cli-comparison)
retains the original tolerances and reports any disagreement as a failure.

### Run the historical product checks

For product checks, use the separate Linux CLI environment with pytest and the
locked reader, plotting, AFV and geometry dependencies. Set `RUNNER_TEMP`
to a private absolute path. Set `BUILD` to the absolute CMake build directory containing the
[surface test adapter](../../engine/tests/surface_app.cpp).
Use a private temporary filesystem with more than 9 GiB free and a runner
that exposes its effective memory limits. Keep the resource guards enabled.

```sh
export SPREZZATURA_SURFACE_APP="$BUILD/engine/tests/workflow_surface_app"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' WINDING_FLATBOI_OFFLINE=1
bash tools/qualification/operation_history.sh science "$RUNNER_TEMP/operation-science.json" --profile cpu
```

The CPU profile requires successful execution and product checks for 55
operations. It also requires success for each optional case with supplied
inputs. The default profile (`all`) requires all 59 historical products and
the `scroll surface` product. The runner reports the latter under `extensions`,
outside the original counts. A missing checkpoint remains `BLOCKED`. Use a fresh output
path for every attempt. The [research checks](https://github.com/LimeGS/sprezzatura/blob/b2fd36dc8a1ecc0592647b7349c203a0ff1da8dd/tools/qualification/operation_research.py)
exercise two surface operations with the C++ SLIM adapter. The result
records the adapter digest. Historical Flatboi equivalence remains unmeasured.

Add `--isolate-groups` to start each group in a fresh Python process.
Use the script directly. A launcher that runs the campaign on import can
restart it inside a `scroll merge` worker. Set `TMPDIR` to the private
filesystem before starting Python. The runner creates a new directory there
and keeps it until the last group finishes so later checks can open earlier
products. Isolation preserves the resource limits and the product assertions.

The parent reopens the files for each group. It checks the workspace digest,
installed package identity, matrix and runner against the child record.
The workspace digest covers fixtures and outputs. Each executed row names
its [product check](../../records/operation-checks.json). A worker crash or
inconsistent record fails the profile. Independent groups still run. The
runner never imports groups from another attempt. Keep partial reports
separate, even when they cover complementary operations.

For each passing check, both modes record the digest of the
parsed response and the number and digest of new or modified files at the
assertion boundary. It hashes the sorted map of relative paths to file
digests before the next command runs. `FILE_CHANGE` includes incidental
writes such as cache updates. `RESPONSE` means that the assertions passed
without a file change. Neither label establishes delivery.

The runner checks which command may produce each intermediate state.
The isolated parent reopens the stage receipts, mesh objects, charts and
field checkpoints against their recorded hashes. Later stages modify
`RUN.json` and the chart databases, so the report keeps their hashes from
the time of observation. The final workspace digest covers their later
contents separately.

Even if every host check passes, the report sets `delivery_verified` and
`qualified` to `false`. The [release gate](qualification.md) rejects
host reports, extracted observations and intermediate states offered as
products. It rejects a skipped check or a declared fallback even if the
execution and assessment both claim `PASS`. A nested result or a row
keyed by operation ID can also report a checkpoint, a skipped check or a
diagnostic outcome. The checker follows the current result and leaves
prior pauses in the history of a completed restart. Retain the actual outputs and
the independent assessment for every operation in the deployed campaign.

The [restart replay](../../records/evidence/host-products-restart.json)
matched field chunks and 40 image files across both paths. Each render
contained eight TIFXYZ components and 4,308 observed CT pixels. The prepared
field also matched its uninterrupted reference after a one-block stop.

The full profile failed. Of 59 historical checks, 45 passed, six failed,
five did not run and three lacked inputs. The 45 observations comprise
29 file changes, six responses and ten checkpoints. Four commands failed
memory admission. The geometry check lacked the upstream surface and
`sheet-atlas verify` lacked the required 8 GiB of free disk space.
The Atlas model extension remained blocked outside the historical count.
Keep these results separate from earlier attempts.

The [earlier replay with per-operation hashes](../../records/evidence/host-products-checkpoints.json)
passed 46 of the 59 historical checks, including `scroll merge` and
`sheet-atlas verify`. Of those 46 checks, 29 recorded file changes, seven
checked responses without file changes and ten observed intermediate states.
The report counts them separately under `observation_counts.CHECKPOINT`
and records their individual file digests under `product.checkpoint_sha256`.

| State | Checks | Evidence at the time of observation |
| --- | ---: | --- |
| `PAUSED` | 7 | Run and stage receipts for preparation, fibres and field, then mesh objects, UV charts and mapped chart databases. |
| `RUNNING` | 1 | Unchanged status, latest durable checkpoint and progress log for the interrupted batch. |
| `SWEEP_BUDGET_REACHED` | 2 | Field checkpoints after build and resume. The separate verify command tests convergence. |

Keep the [earlier group inventory](../../records/evidence/host-products-isolated.json)
separate. The host lacked a visible cgroup memory controller.
Four dispatches failed memory admission and the geometry check lacked a
surface. Five operations did not run. Two historical launcher operations,
the Qual V2 model and the separate Atlas extension lacked their inputs.
The full profile failed.

| Additional operation | Local inputs |
| --- | --- |
| `scroll surface` | Set `SPREZZATURA_WINDING_MODEL` to the pinned Atlas checkpoint. The replay checks the manifest, CT and tile digests and compares two overlapping reduced windows with full-resolution CPU predictions. |
| `models` | Set `SPREZZATURA_QUAL_MODEL` to the pinned Qual V2 checkpoint. The check compares its digest with the CLI pin. |
| `constant-sheet flatten`, `constant-sheet import-native` | Set `SPREZZATURA_CHECKPOINT_APP` to the verified AppRun for the `installed-2f89bfc9` recipe. Use the required cgroup v2 memory and swap limits. The importer reads the fresh flattening checkpoint. |
| `surface-geometry-check` | Extract the two pinned Helena scripts as described below. The check verifies their digests, the gate receipt and the fold mask on the planar chart. |

The runner compares installed Core and CLI Python sources with the isolated reference.
It generates temporary examples using the [CLI fixtures](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/tests).
A zero exit code alone cannot produce a passing result. The runner checks
each command's products or diagnostics before it records `PASS`.

- The CT example checks stage receipts, mesh and UV files, chart assembly
  and observed CT samples. The prepare continuation starts from an empty
  synthetic stage journal. Resume completes a separate run paused after preparation.
  The two runs must produce identical field chunks, rendered PNGs and XYZ
  TIFFs. The runner reopens each mask and sheet, checks the four mask counts
  and compares the alpha channel with the observed CT pixels. It also checks
  the render and TIFXYZ receipts and the byte lengths and hashes of the
  published coordinates and metadata.
- The prepared field checks an analytical gradient, exact restart from one
  committed block and a fresh global residual. The build and restart must
  agree on the bytes of every committed chunk. The spiral examples measure
  the fitted drift, radial crossing error and ownership of cut faces.
- The tiled cases solve a planned tile using generated Winding Surface
  observations and AFV input. The runner checks the plan against the CT,
  binds its AFV and plan digests across execution, then reopens the field
  and verifies the checkpoint and chunk hashes. It checks the complete
  observation mask and the direction of every X row. For the five known
  sheet centres, the nearest relative turn must match the sheet index
  without ties. A second check evaluates the stored CPU field on all
  5,119 free nodes. It reconstructs the observations from the prepared maps,
  the 60 fibre rows from SQLite and the 4,096 model rows from the tile.
  The relative residual of the normal equations must be at most `1e-6`
  with the origin fixed at zero. The runner rejects a changed tolerance.
  This check covers one complete chunk only. The receipt retains the solver's
  original convergence flag alongside `independent_residual`. Neither check
  establishes native parity or physical acceptance. Run the corruption checks with
  `bash tools/qualification/operation_history.sh tiles`.
  An independent example measures overlap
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

## Select the external inputs for a complete replay

The default checkpoint recipe is `installed-2f89bfc9`. Select the matching
launcher and binary from the [Flatboi pins](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/provenance/flatboi.json).
To measure the historical AppImage separately, set
`SPREZZATURA_CHECKPOINT_RECIPE=historical` and supply its extracted launcher.
Both commands use the same explicit recipe. A wrong binary fails before
dispatch. The report identifies the recipe and records the launcher,
binary, runner, checkpoint, OBJ and import hashes. A pass applies only to
the selected recipe. It cannot establish equivalence between the binaries.

Set `HELENA_REPO` to an independent checkout of
[LimeGS/helena-framework](https://github.com/LimeGS/helena-framework/tree/94b07965d2687446f47ce9b7274b7477193bb74c/framework/stages/04-validation/scripts).
Supply the model and launcher from the table above. Use the same installed
environment and CPU settings. Extract only the two original files from the
specified commit into a fresh directory outside either checkout.

```sh
(
  set -eu
  unset PYTHONPATH
  export PYTHONNOUSERSITE=1
  : "${HELENA_REPO:?}" "${SPREZZATURA_QUAL_MODEL:?}" "${SPREZZATURA_CHECKPOINT_APP:?}"
  : "${SPREZZATURA_WINDING_MODEL:?}"
  rev=94b07965d2687446f47ce9b7274b7477193bb74c
  src=framework/stages/04-validation/scripts
  tools=$(mktemp -d "${RUNNER_TEMP:?}/helena.XXXXXXXX")
  export SPREZZATURA_HELENA_TOOLS="$tools"
  export SPREZZATURA_HELENA_GATE_SHA256=f209a23de37504c879feb70b2bfb1cae17ef070e202d8435f23a88799ae55ac6
  export SPREZZATURA_HELENA_POLICY_SHA256=503ffc0db06d720001bce38e776f4756e9e092472327ea1c51a4598de37814e6
  for file in helena_tifxyz_geometry_gate.py helena_audit_mesh_integrity.py
  do
    git -C "$HELENA_REPO" cat-file blob "$rev:$src/$file" > "$tools/$file"
  done
  bash tools/qualification/operation_history.sh science "$RUNNER_TEMP/operation-science-all.json" \
    --profile all --isolate-groups
)
```

The check rejects altered pins or files. It requires a complete measurement,
a certified surface, zero hard defects and a verified, empty fold mask for
this synthetic plane. Physical sheet acceptance remains `UNMEASURED`.
