# Engine API reference

Use the [command catalogue](ref/commands.md), [Python signatures](ref/python.md) or [four-client tutorial](developers/first-workflow.md).
The public headers live in [engine/include/wf](../engine/include/wf) and [engine/include/sprezzatura](../engine/include/sprezzatura).
The `*.h` headers form the versioned C SDK. The `*.hpp` headers form the C++ API.
Use the header at your installed revision for exact signatures and ownership rules.

## Build the reference

Install Doxygen 1.9 or later. Run this command from the repository root.

```sh
make docs-check
```

Open `build/docs/api/index.html` in a browser.
The command fails on warnings enabled by the [Doxygen configuration](https://github.com/LimeGS/sprezzatura/blob/main/docs/Doxyfile).
Review parameter meanings, units and lifetimes independently. The [fast CI checks](../.github/workflows/ci-fast.yml) run it.

The published copy is at <https://limegs.github.io/sprezzatura/reference/>.

## Build the documentation site

The site at <https://limegs.github.io/sprezzatura/> serves each guide in `docs/` with
Fumadocs and React. Doxygen publishes this reference under `reference/`. The C++20 auditor uses
`pkg-config` and the libxml2 development files to parse the HTML.
It does not request remote URLs.

On Debian, install `g++ pkg-config libxml2-dev`.
Use Bash, Git, Python 3.12, Node.js 22.12 or later and npm.
Use the [locked UI packages](../tools/docs-ui/package-lock.json) for the site build.

```sh
python -m pip install --require-hashes -r docs/requirements.txt
npm ci --prefix tools/docs-ui --ignore-scripts --no-audit --no-fund
make docs-ste PYTHON=python
make docs-site PYTHON=python
```

The [build script](../tools/repo/docs_site.sh) runs the [C++20 preprocessor](../tools/repo/docs_site.cpp)
in a temporary directory. It stages the guides, assets and [status archive](../records/status-history.md)
for the [article converter](../python/sprezzatura/docs_tools/render_articles.py). Repository links use the checkout revision. The archive uses the
[path map](../records/path-moves.csv) and pinned Git revisions for retired CLI and auxiliary files.

The [reference generator](../python/sprezzatura/docs_tools/generate_reference.py) adds command pages and Python declarations to the staged tree.
It checks navigation coverage and marks pages with the build revision and editorial status.
The script removes the temporary directory even if the build fails.

The [Fumadocs build](../tools/docs-ui/build.mjs) writes HTML for each guide. It also builds the search index.
The browser loads Three.js for the mesh viewer. Use the diagrams and code without JavaScript.
The preprocessor and auditor tests in `make docs-audit-test` need no Node.js installation.

To check the public site in Chromium, run these commands after the build.

```sh
node tools/docs-ui/node_modules/playwright/cli.js install --only-shell chromium
make docs-browser-test
```

For a private test, set `DOCS_TEST_SITE` to the absolute path of the private site.
Set `DOCS_TEST_CT=1`. Run the same browser check. Keep all results private.
The [language review](engineering/writing.md#check-the-language) needs the PDF reader in the site environment.

Run `make docs-serve` to serve the existing build on this computer.
Open `http://127.0.0.1:8735/`. If port 8735 is busy, use `PORT=8736`.
Press Ctrl+C to stop the server. Rebuild after a source change.

If CI is active, the [Pages workflow](../.github/workflows/pages.yml) runs this build on GitHub-hosted `ubuntu-latest` after a push to main.
It uploads the site artifact. Deployment requires `SPREZZATURA_PAGES_READY=true`.

## Shared conventions

These conventions describe the numerical `wf_*` interfaces where the header gives no exception.
The [workflow ABI](developers/native.md) and [CUDA surface interface](../engine/include/wf/surface_cuda.h)
have their own version, result, buffer and release rules.

| Topic | Rule |
| --- | --- |
| Versions | Each symbol ends in its ABI suffix, currently `_v1`. `wf_engine_abi_v1` returns the ABI version. |
| Layout | Arrays are contiguous and in C order. Grid coordinates are ZYX. Physical points and spacings are XYZ. |
| Ownership | The caller owns each buffer. Calls borrow inputs until they return, unless a comment states a longer life. |
| Aliasing | Outputs do not overlap inputs or each other. |
| Status | Zero means success. Any nonzero status invalidates each output. |
| Errors | An optional error buffer holds 256 bytes. `wf_last_error_v1` returns the complete text of the last failure on the thread. |
| Backends | `libwf_solver` runs on the CPU. Only `libwf_cuda` exports the CUDA calls in `field.h` and `field_cells.h`. |

## C headers

| Header | Purpose |
| --- | --- |
| [attributes.h](../engine/include/wf/attributes.h) | Shared function attributes for the versioned C and C++ headers. |
| [blocks.h](../engine/include/wf/blocks.h) | Block sweep geometry, crop preparation and the durable sweep cursor. |
| [checkpoint.h](../engine/include/wf/checkpoint.h) | Durable block checkpoints: chunk codec, leased writer and manifest publication. |
| [coarse.h](../engine/include/wf/coarse.h) | Host coarse space of the two-level block solver: assembly, factorization and correction. |
| [consensus.h](../engine/include/wf/consensus.h) | Weighted sparse consensus constraints evaluated on the CPU. |
| [ct.h](../engine/include/wf/ct.h) | Sample CT layers along a surface, from a resident volume or a chunked reader. |
| [energy.h](../engine/include/wf/energy.h) | Energy guard, residual and interval checks on binary64 field crops. |
| [error.h](../engine/include/wf/error.h) | Thread-local text of the last failure reported by a wf_* call. |
| [exact.h](../engine/include/wf/exact.h) | Exact rational verification of a small field solve. |
| [field.h](../engine/include/wf/field.h) | One resident field solve on the CPU (libwf_solver) or a CUDA device (libwf_cuda). |
| [field_cells.h](../engine/include/wf/field_cells.h) | Compact cell description of CSR rows for CUDA field solves. |
| [global.h](../engine/include/wf/global.h) | Streaming global residual of a stored field, chunk by chunk. |
| [grid.h](../engine/include/wf/grid.h) | FP64 grid operators, trilinear stencils and field sampling. |
| [plan.h](../engine/include/wf/plan.h) | Single-writer block sweep plan: ordering, hazards and the event-driven runner. |
| [relations.h](../engine/include/wf/relations.h) | Robust (Huber) relation solves and their row weights. |
| [restrict.h](../engine/include/wf/restrict.h) | Restrict constraint archives to blocks and check their gauge. |
| [schwarz.h](../engine/include/wf/schwarz.h) | Resident two-level Schwarz field solve on the CPU. |
| [solver.h](../engine/include/wf/solver.h) | Solve a serialized WFROWS1 problem in one call. |
| [surface_cuda.h](../engine/include/wf/surface_cuda.h) | Optional surface extraction, projection and refinement on CUDA. |

## C++ headers

Doxygen scans the top-level headers. It excludes nested headers such as `wf/multi_turn/*.hpp`. The C++ API lives in
namespace `wf` (solvers and grids) and `wf::flow` (workflow, products and checks).
Names in a `detail` namespace are internal and excluded from the reference.
The [documentation map](README.md) lists the module guides.
