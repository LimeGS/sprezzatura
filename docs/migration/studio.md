# Studio contract audit, 20261211-main-01

The frozen B and B1 inputs coincide at Studio f2dd65b675a577e1ebf332934c1a18a2d3e0fb5c.
The CLI 2.0.3 CUDA image declaration, CLI and core commits, runtime capabilities,
workflow inventory, parser digest and 55 coverage rows agree. All 55 rows are
UNQUALIFIED for execution. The Studio generator rebuilt the same 55 operations
from the saved parser captures. The historical snapshot and coverage remain in
the Studio import. Keep them frozen for future comparisons.

Run from the monorepo root after verifying the source snapshots.

```sh
python tools/studio_matrix.py
python -m unittest discover -s tests -p 'studio*.py'
python tools/studio_matrix.py --host
```

For separate reference checkouts pass `--studio PATH --cli PATH --core PATH`.
Set `STUDIO_B_ROOT` for unit tests outside the imported layout. The first two
checks need only Python 3.12. The optional host check needs the CLI scientific
imports. It uses Studio's introspector in a fresh subprocess and checks where
the CLI, contracts and core modules were loaded. Use only trusted source paths.
Use `--host --output NEW.csv` to inspect a new matrix without replacing a file.

## Host comparison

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

The host digest is diagnostic. The probe applies Studio's existing normalization
of host-dependent defaults. The matrix compares parameter names and attributes.
Its digest also covers the complete parser, including default values. Candidate
contract, UI/API/MCP, receipt execution and science remain independently NOT_RUN.
No Docker executable was available to inspect the integrated image. Re-run
Studio's image capture in an isolated copy with a verified local build before
regenerating contracts or promoting any runtime. Reconcile the README badge
(2.0.0), deploy image (2.0.3), uv.lock project version (0.1.0) and Studio
manifest (2.0.0) against one active lock.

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
