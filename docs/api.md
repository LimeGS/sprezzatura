# Engine API reference

The public headers live in [engine/include/wf](../engine/include/wf).
The `*.h` headers form the versioned C SDK. The `*.hpp` headers form the C++ API.
Every public declaration in both carries a Doxygen comment.

## Build the reference

Install Doxygen 1.9 or later, then run this command from the repository root.

```sh
make docs-check
```

Open `build/docs/api/index.html` in a browser.
The command fails on any undocumented public symbol or comment error, so a passing run
also proves the headers are fully documented. The [fast CI checks](../.github/workflows/ci-fast.yml) run it.

The published copy is at <https://limegs.github.io/sprezzatura/reference/>.

## Build the documentation site

The site at <https://limegs.github.io/sprezzatura/> serves every guide in `docs/` with
MkDocs Material and this reference under `reference/`. The C++20 auditor uses
`pkg-config` and the libxml2 development files to parse rendered HTML without
fetching remote URLs. On Debian, install `g++ pkg-config libxml2-dev`.
Use Bash, Git and Python 3.12 with the pinned MkDocs tools:

```sh
python -m pip install --require-hashes -r docs/requirements.txt
make docs-site
```

The [build script](../tools/repo/docs_site.sh) runs the [C++20 preprocessor](../tools/repo/docs_site.cpp)
in a temporary directory. It stages the guides, assets and [status archive](../records/status-history.md)
for MkDocs. Repository links use the checkout revision. The archive uses the
[path map](../records/path-moves.csv) and pinned Git revisions for retired CLI and auxiliary files.
The script removes the temporary directory after the build, including on failure.
Run `make docs-audit-test` to check the preprocessor and auditor without installing MkDocs.

Open `build/site/index.html`. The [Pages workflow](../.github/workflows/pages.yml) runs the
same build on gpu-1 after each push to main, uploads the site artifact, and deploys it when
GitHub Pages is enabled (`SPREZZATURA_PAGES_READY=true`).

## Shared conventions

These rules apply to every C header unless its own comment says otherwise.

| Topic | Rule |
| --- | --- |
| Versions | Each symbol ends in its ABI suffix, currently `_v1`. `wf_engine_abi_v1` returns the ABI version. |
| Layout | Arrays are contiguous and in C order. Grid coordinates are ZYX. Physical points and spacings are XYZ. |
| Ownership | The caller owns every buffer. Calls borrow inputs until they return, unless a comment states a longer life. |
| Aliasing | Outputs never overlap inputs or each other. |
| Status | Zero means success. Any nonzero status invalidates every output. |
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

## C++ headers

Each `*.hpp` header starts with a brief and a link to its guide. The C++ API lives in
namespace `wf` (solvers and grids) and `wf::flow` (workflow, products and checks).
Names in a `detail` namespace are internal and excluded from the reference.
The module guides are listed in the [documentation map](README.md).
