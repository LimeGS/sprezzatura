# Studio contract audit, 20261211-main-01

This page records a historical comparison. For the current deployment see [Studio](../../studio/README.md).

The frozen B and B1 inputs coincide at Studio f2dd65b675a577e1ebf332934c1a18a2d3e0fb5c.
The CLI 2.0.3 CUDA image declaration, CLI and core commits, runtime capabilities,
workflow inventory, parser digest and 55 coverage rows agree. All 55 rows are
UNQUALIFIED for execution. The Studio generator rebuilt the same 55 operations
from the saved parser captures. The historical snapshot and coverage remain in
the Studio import. Keep them frozen for future comparisons.

## Reproduce the audit

1. Verify the source snapshots.
2. Use Python 3.12 from the repository root for the first two commands.
3. For the optional third command, activate the CLI scientific environment.
   Set `CLI` and `CORE` to the historical source checkouts.
   Use only trusted source paths. The host check loads code from these paths.

```sh
python studio/tools/studio_matrix.py
python -m unittest discover -s studio/tests/standalone
python studio/tools/studio_matrix.py --host --cli "$CLI" --core "$CORE"
```

The root `check-fast` and `verify-pilot` targets run the standalone Studio tests with the Python standard library.
Studio also collects them with pytest. Use `--studio PATH` to select another Studio checkout for the audit.
Set `STUDIO_B_ROOT` for unit tests outside the imported layout.
The host check runs Studio's introspector in a fresh subprocess and checks
the origins of the CLI, contracts and Core modules.
Use `--host --output NEW.csv` to write a provisional matrix at a new path.
Without `--output`, the host check compares against the existing matrix.
The tool reports `host_status` as `INCONCLUSIVE`. A successful comparison
does not qualify the [deployed contract](qualification.md#release-evidence).

## Host comparison

The reviewed 2.1.1 [host matrix](../../records/compatibility.csv) has 39 roots and
60 operations. Relative to B, 42 are unchanged, 13 changed and five were added.
The installed parser digest is
`865863a26590bb1e538452b8cb077060a1e30924e1fbe9ca5a6e2a3cb7a2b5cd`.
The [prior 59](../../records/compatibility-59.csv) retain their original bytes and
parser digest `45fb9c497ac433837f569995a7c8f937d877e213af5657ff682bbf339b6edef8`.
The current CLI adds whole-scroll inference as a stage of `wf.scroll_plan`.
That plan also gained winding batch, overlap, inference, air and compiler options.
The prior `f6451904` digest included the old 2.1.0 version. Running the
introspector as a script also changed the default argparse program names
and produced `99f979f8` on 2.1.1. The installed wheel and image capture
now share the same Python entry point. CI checks the installed operation
IDs and digest against the host matrix. Studio repeats this comparison
with the parser captured inside the selected immutable CUDA image before
generating or verifying its runtime lock. The parser digest excludes the
interpreter and package paths. Review a mismatch before freezing any
new contract. Use
`python studio/tools/studio_matrix.py --host --cli "$CLI" --core "$CORE"`
with the historical scientific interpreter to compare the source capture. All
four candidate results per operation still require deployment evidence.

### Earlier comparisons

On Linux x86-64 with Python 3.12.16, CLI ce32ca0981124f48cdaff64d4c01411054ab105e
and core 3107852b06012b55603d8ffd274ead4bee573999, 39 root commands yielded
59 operations. Compared with the 35 roots and 55 operations of B, 46 operations
were identical, nine changed, four appeared and none disappeared. The first probe
failed on missing scikit-image. The successful probe added scikit-image 0.26.0,
libigl 2.6.3, imageio 2.38.2 and lazy-loader 0.6 to the CPU environment.

- Review roles, paths, artifacts, validation and permissions for calibrate-spiral,
  correct-field, cut-range and extract-spiral before dispatch.
- Review winding-surface model options in plan, run, doctor and models. Check
  scroll plan input requirements and scroll tiles cache cleanup.
- Extend the export-sheets turn pipeline, export-spiral-crossings support mask
  and extract-range correction controls. See compatibility.csv for each parameter.

The integrated candidate preserved the 39 roots and 59 operations. Its updated
parser descriptions changed the reported differences for export-sheets, plan
and run. The host digest is
`2c299e5a55a57e247f48e37807dddee335d7ba81cefdbde09c05fee9412aa5ac`
including the opt-in native field and tile kernels.
Studio requires an explicitly selected candidate CLI image to run jobs.

The host digest is diagnostic. The probe applies Studio's existing normalization
of host-dependent defaults. The matrix compares parameter names and attributes.
Its digest also covers the complete parser, including default values. Candidate
container contract, deployment and end-to-end science require the actual image.
The host-only tests exercise API/MCP routing using the installed CLI parser.
No Docker executable was available to inspect the integrated image. Re-run
Studio's image capture in an isolated copy with a verified local build before
regenerating contracts or promoting any runtime. The local lock now matches Studio 2.0.0. The CLI 2.0.3
identity remains in the historical fixture.

## Publication trace from source

For a project run, `studio_api/routers/execution.py` calls
`plans_service.build_plan` and `runs_service.create_run` with the authenticated
project context. The run endpoint uses an idempotency key. The worker loop in
`studio_worker/main.py` claims work through the API, executes the assignment via
the worker launcher and reports completion. The scheduler handles reconciliation.
The completion handler in `studio_api/services/worker_service.py` selects the
appropriate adapter, observes receipts and records the result. For COMPLETED or
PARTIAL runs, `artifacts.publish_run_bundle` uses verified artifacts, hashing
sorted paths and hashes. The resource records numerical state, publication state,
execution state and physical review separately. This trace is static. A successful
exit alone cannot establish scientific or physical validity.

## Local Python candidate

The host comparison predates changes to the private control package.
The lock now tracks Studio 2.0.0. See [development requirements](../adr/0003-studio-dev.md).
The science service now builds the CT frame with the same backend and native
library hashes as CLI 2.1.0 Volume.identity. This fixes false COVERAGE_UNKNOWN
for valid Lasagna inputs. It still checks the entire identity. Missing or
changed native provenance must be reviewed before rebinding a historical
manifest. Keep the original bytes. An absent native reader or its Python API
blocks CT validation. A positive frame check alone does not validate all
codecs, chunks or downstream products. The API does not import the CT reader.

The integration suite exercises the existing B operation snapshot in a test
environment with the candidate scientific libraries. This mixed environment is
only for tests. The stream-registration test uses an in-memory HTTP dataset and
a host-checked DNS fixture. The public network was not exercised. The other
tests still check that private addresses are rejected before HTTP transport.
