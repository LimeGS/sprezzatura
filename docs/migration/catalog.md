# P00 static inventory

Use CPython 3.12 from the repository root. Run `python tools/catalog.py --check` to compare the imported components with the recorded inventory. Use `python tools/catalog.py --sources .. --check` to compare sibling Git checkouts. Omitting `--check` replaces both generated inventory files. Generate new snapshots only after deliberate review of the source changes. Use Git history to recover a prior inventory. The script reads the current contents of tracked files. Verify the Git trees separately.

`dependencies.csv` contains 950 declarations, constraints, lock entries and references in the initial snapshot. The CLI and Lasagna CPU locks have 48 and 168 requirement rows respectively. Their cu128 variants have 66 and 186. Studio has 86 production and 159 development npm lock entries, plus 72 uv package entries across all markers excluding Studio itself. These counts include platform alternatives and duplicates. Measure unique installed packages in each clean profile separately.

Studio's uv lock records 0.1.0 while the manifest declares 2.0.0. The inventory records this inherited discrepancy in `studio.drift`. Regenerate the lock and demonstrate a frozen install before promoting Studio. Inventory PASS covers exact reproduction only.

To inspect the catalog use `gzip -dc docs/migration/catalog.json.gz | python -m json.tool`. The JSON checksum covers uncompressed canonical bytes. Per component, the catalog records the following observations.

* Python syntax trees identify imports, top-level public function and class candidates, test definitions, parser additions and selected dynamic calls. Import rows contain line, module, from-import member and scope. A nested statement can run at import time. Top-level functions in tests and helpers may be private by convention. Definition counts differ from collected cases.
* Web text patterns identify import and export candidates and some named tests. Lean declarations are a text index. Neither replaces the language toolchain. Manifest hashes, CLI provenance, assets, selected automation commands, npm package paths, uv edges and optional profiles preserve supporting detail.
* Consumer counts use static package-name matches with a short alias table, including tests. Zero matches do not authorize removal. Plugin discovery, shell commands, dynamically linked libraries, transitive reachability and import latency still need runtime verification. Unknown license or size values require distribution metadata and installation measurements. Byte counts for bundled assets and models describe source files and declared artifacts respectively. Dependency decisions remain NOT_RUN.

## Owners and exit tests

| Target profile | Owner | Required evidence before promotion |
|---|---|---|
| CPU executable | Engine | Standalone prepared solve, restart, link inspection without Python or CUDA |
| Basic SDK | Packaging | Clean import and help without model, GPU or web initialization |
| Solver | Engine | Independent decoded residual and anchors, absence of scientific Python dependencies on native path |
| CUDA | Engine | Explicit backend, device and precision with actual kernels and no fallback |
| Inference | Models | Pinned checkpoints and isolated model environments, frozen observation parity |
| Fibres | Geometry | AFV import without generator, separate trace and clipping parity |
| Geometry | Geometry | Topology, coverage, orientation and UV checks on CPU and applicable GPU paths |
| Visualization | Rendering | Texture alignment, raster parity and TIFF roundtrip |
| Studio | Product | Web static build, isolated API, scheduler, worker, preview, science and migration images, receipts and rollback |
| All | Integration | Combined clean installation with compatible external runtimes and developer tools absent |
| Reference, CI and development | Verification | Isolated Python verification, Lean bridges, type and lint checks against pinned sources |

For each image variant record the real digest, base, resolved versions, installed layers and effective backend. Keep each dependency until its owner can show the alternative passes the relevant exit test and performance gate. Restore the last accepted lock and artifact together on regression.
