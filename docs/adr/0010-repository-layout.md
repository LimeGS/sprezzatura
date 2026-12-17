# 0010 · Repository layout and records separation

Organize documentation by [Diátaxis](https://diataxis.fr/) under
[docs/README.md](../README.md) (`docs/tutorials/`, `docs/guides/`, `docs/ref/`,
`docs/explanation/`, `docs/adr/`), keeping Markdown references under
`docs/ref/` so Doxygen continues to publish generated API HTML to
`build/site/reference/` without colliding. Separate generated inventories,
historical status archives, evidence receipts, specification reports, and
[path-move maps](../../records/path-moves.csv) out of `docs/` into top-level
`records/`, preserving [state](../../records/state.json),
[compatibility](../../records/compatibility.csv), and `evidence/` as sibling
entries.

Group maintenance scripts under domain subpackages in `tools/`
(`repo/`, `qualification/`, `oracles/`, `ci/`, `packaging/`, `studio/`) with
`__init__.py` markers so isolated `python -I` runs resolve package imports.
Split tests by role into `tests/unit/`, `tests/integration/`, `tests/scripts/`,
`tests/data/`, and `tests/fixtures/`, and move C++20 native tests beside the
library in [engine/tests](../../engine/tests/CMakeLists.txt) under modular
per-directory CMake build files ([engine](../../engine/CMakeLists.txt),
[upstream helpers](../../engine/cmake/upstream.cmake),
[workflow SDK](../../engine/src/workflow/CMakeLists.txt), and
[native CLI](../../apps/native/CMakeLists.txt)).

Keep the provenance-locked upstream trees
([Core](../../components/core/README.md), [CLI](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/README.md),
and [Studio](../../studio/README.md)) and `python/sprezzatura` at their pinned
prefixes so [snapshot hashes](../../provenance/sources.lock.json) and offline
image staging remain unchanged. This reorganization changes file paths and
build module boundaries only; it makes no numerical changes and confers no
release qualification.
