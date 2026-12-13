# P01 CLI CPU golden comparison

Use the `installed-science` job's locked CPU interpreter on Linux with a
readable memory controller, full Git history and a fresh output directory
outside the checkout.

```sh
"$SCIENCE_PYTHON" -I tools/golden_cpu.py --output "$RUNNER_TEMP/golden-cpu"
```

The command resolves the CLI and its pinned core directly from the P02
snapshot tree. It checks both tree IDs against `cli` and `cli_core` in
`provenance/sources.lock.json`, then checks the historical core files against
the frozen CLI's SHA-256 manifest. The original commit IDs in the receipt
identify the upstream pins. The monorepo supplies the tree objects, so
neither sibling clones nor synthetic commits are required. For A1 it also
checks the full upstream tree IDs in a disposable index, then exports the
unmodified 2.1.1 science inputs and checks the current CLI's own Core pin.
The receipt distinguishes the upstream and exported trees. The seven
hash-only upstream paths in `provenance/active.lock.json` cover author maps,
documentation and the external notebook with its test. They are outside the
CPU probe. The archived launcher and executable are removed from both
reference exports before any probe starts. The candidate wheel excludes
both assets. The adapted Colab workflow has its own CI checks. The candidate
comes from `HEAD` with both active tree IDs checked against
`provenance/import.json`.

The runner checks `components/cli/tools/verify.py` from review #10
(`c800023`) against SHA-256
`6a902b7721ec4c85b761bb868bb63081fc1f8c4c282ddc846af1f052c3ebe83c`
before any probe starts. Each process uses a private copy of the
verified bytes. The P02 verifier invokes historical Flatboi and is excluded.
Review any change to the CPU probe before updating this pin.

Each side runs the same CLI golden probe in a fresh process with its own
exported sources, tests, home and work directory. The reference export is
removed before the candidate starts. Normal memory admission applies to
both LSCM scopes and the native sheet mean-value map.

The receipt records a single observation per side in `measurements`.
`wall_s` covers interpreter launch through probe exit, excluding Git export,
pin checks and receipt parsing. `peak_rss_bytes` is the per-child high-water
mark from `wait4`. Concurrent worker memory is not summed. `shared_runtime`
lists the host platform and installed distribution names and versions in the
common science environment. Each probe loads the source trees identified by
`source`. The package list does not reconstruct each original installation.
Only the product hashes enter the equality check. Use repeated paired runs
before drawing performance conclusions.

Keep `dependencies.json` beside the receipt. Its SHA-256, distribution count
and number of requirement entries are recorded in
`shared_runtime.dependency_graph`. The `declared` section uses the verified
CLI and Core exports for `baseline` (A), `current` (A1) and `candidate` (C).
Each component records its project name, version, manifest hash, build and
base requirements and optional groups. The `installed` section contains
the shared interpreter's distributions and sorted `Requires-Dist` metadata.
Markers and extras are retained even if inactive. Only the distribution
list identifies installed packages. Direct URLs are represented by SHA-256
to keep local paths and credentials out of the report. The parser uses
`packaging` from the existing CPU lock. Collection happens outside probe
timings and does not install or execute any additional product.

A successful `receipt.json` requires exactly the nine products defined in
`tools/verify_cli_import.py`, with identical SHA-256 digests across A, A1 and the candidate.
Resource denials, missing or additional products, and mismatches fail the
command. A source or probe error can abort before a receipt is written.
Only a zero exit and a matching PASS receipt establish this CPU comparison.
The result covers neither CUDA SLIM nor the complete P01 campaign.

## Replaying the 2.1.1 reference

On the locked Ubuntu 24.04 x86-64 job with Python 3.12.12, pass
`--recorded` to the command above. The job requires the SHA-256 of
[the reviewed receipt](evidence/20261212-cpu.json), both upstream identities
and all nine prior product hashes. It fails even if the same discrepancy
affects A, A1 and the candidate. The receipt identifies the original
[hosted run](https://github.com/LimeGS/sprezzatura/actions/runs/48996171007).
The candidate commit may change. A new campaign, verifier or reference
requires separate review before the pin changes. Other platforms can run
the three-way comparison without claiming replay of the Linux reference.

## Hosted evidence

The installed Linux job uses the locked science interpreter for
`tests/installed_dependencies.py`. It requires nonempty
`golden-cpu/receipt.json`, `golden-cpu/dependencies.json` and
`prepared-mesh.json` before uploading the three files together. The
artifact name includes the tested commit and workflow attempt. Check
the graph digest in the golden receipt before using it. The mesh receipt
comes from the installed CLI and SDK handoff fixture. The notebook uses
a separate analytic ramp. Neither fixture provides physical CT evidence.
