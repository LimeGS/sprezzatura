# P00 static inventory

## Reproduce the inventory

1. Use CPython 3.12 from the repository root.
2. Run `python tools/repo/catalog.py --check` to compare imported components with the recorded inventory.
3. Check the exit code and JSON status. A matching comparison returns zero and `PASS`.
4. If the comparison fails, inspect source changes before regenerating any files.
5. Verify the Git trees separately. The script reads current contents of tracked files.

For historical siblings, use the P02 snapshot commit in
[import.json](../../provenance/import.json). Supply `--sources` with the
parent of the read-only checkouts. Keep `--check` for comparisons.

**Write mode.** Omitting `--check` replaces `catalog.json.gz` and
`dependencies.csv` in this directory. Regenerate only after deliberate review
of the source changes. Use Git history to recover a prior inventory.

## Interpret the snapshot

The initial snapshot contained 950 declarations, constraints, lock entries and
references in `dependencies.csv`. The CLI and Lasagna CPU locks had 48 and
168 requirement rows respectively. Their cu128 variants had 66 and 186.
Studio had 86 production and 159 development npm lock entries. Its uv lock
had 72 package entries across all markers excluding Studio itself.
These counts include platform alternatives and duplicates. Measure unique
installed packages in each clean profile separately.

Studio inherited a 0.1.0 uv lock with a 2.0.0 manifest. The control branch
regenerated it with uv 0.13.13 and checked the resulting 2.0.0 resolution.
Inventory `PASS` covers exact reproduction only.

To inspect the catalog, run `gzip -dc records/inventory/catalog.json.gz | python -m json.tool`.
The JSON checksum covers uncompressed canonical bytes. For each component,
the catalog records the following observations.

* Python syntax trees identify imports, top-level public function and class
  candidates, test definitions, parser additions and selected dynamic calls.
  Import rows contain line, module, from-import member and scope.
  A nested statement can run at import time. Tests and helpers can contain
  top-level functions that are private by convention. Definition counts
  differ from collected cases.
* Web text patterns identify import and export candidates and some named tests.
  Lean declarations form a text index. Both still require the language toolchain.
  Supporting records include manifest hashes, CLI provenance, assets, selected
  automation commands, npm package paths, uv edges and optional profiles.
* Consumer counts use static package-name matches with a short alias table,
  including tests. Zero matches do not authorize removal.
  Plugin discovery, shell commands, dynamic libraries, transitive reachability
  and import latency still need runtime verification.
* Unknown license or size values require distribution metadata and installation
  measurements. Byte counts describe source files for bundled assets and declared
  artifacts for models. Static analysis leaves dependency decisions at `NOT_RUN`.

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

For each image variant, record its digest, base, resolved versions, installed
layers and effective backend. Retain the dependency until its owner demonstrates
the applicable exit test and performance gate for the alternative.
On regression, restore the last accepted lock and artifact together.
