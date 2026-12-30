# Repository map, CLI tiers, and maturity

Use this page to find active tools, command tiers, and capability status. You do not need to read the full migration log.

## Top-level directory map

| Path | Status | Purpose |
| --- | --- | --- |
| `engine/` | Active | Core C++20 solvers (`src/solvers/`), workflow engine (`src/workflow/`), native model worker (`src/nn/`), whole-scroll tools (`src/scroll/`), and optional CUDA plugins (`backends/cuda/`). |
| `apps/native/` | Active | `sprezzatura` workflow CLI, `sprezzatura-native` prepared solver, `sprezzatura-mesh`, and `libsprezzatura` C ABI SDK. |
| `tools/scroll/` | Active | Multi-GPU sub-2 TB whole-scroll runner (`run_whole_scroll.sh`). |
| `tools/docs-ui/` | Active | Fumadocs static portal UI, navigation map (`navigation.yml`), and browser checks. |
| `tools/qualification/` | Active | Qualification campaign runners, matrix checks, and oracle harnesses. |
| `tools/repo/` | Active | Repository auditors (`docs_audit.cpp`, `docs_site.cpp`, `specs.cpp`, `sources.cpp`). |
| `python/sprezzatura/` | Active | Python SDK (`src/`), generator (`generate_commands.py`), runtime verifier (`verify_runtime.py`), and portal/STE tools (`docs_tools/`). |
| `notebooks/` | Active | Six Google Colab and GPU `%%bash` workflows for whole-scroll reconstruction. |
| `docs/notebooks/` | Active | Portal interactive calculation (`patch.ipynb`) and local PHerc0139 replay (`real-ct.ipynb`). |
| `studio/` | Private | Web UI and queued worker stack. Excluded from the root MIT license ([Studio notice](../../studio/README.md)). |
| `benchmarks/` | Evidence | Historical Paris4 campaign logs and `ribbon_schwarz.cpp`, plus `paired` and `fibre_quality` harnesses. |
| `components/core/` | Frozen | Provenance-locked Core snapshot holding active Lean 4 proofs and README figures. |
| `providers/pytorch/` | Retired | Historical provider notice retained for specification traceability (`SDK-054`, `SDK-055`, `SDK-082`). |

## CLI command tiers

The [command catalogue](../ref/commands.md) defines 88 subcommands for `sprezzatura`.
Start with the primary workflows before you use low-level commands.

| Tier | Commands | When to use |
| --- | --- | --- |
| Primary workflows | `demo`, `reconstruct`, `winding`, `fibres`, `scroll run`, `extract-sheet`, `audit-surface`, `verify-tifxyz`, `benchmark`, `doctor` | Everyday reconstruction, synthetic checks, throughput tests, and surface audits. |
| Stage and ops | `run`, `prepare`, `field`, `mesh`, `flatten`, `render`, `export-sheets`, `resume`, `verify`, `status`, `monitor`, `report`, `logs`, `scroll plan`, `scroll prepare`, `scroll solve`, `scroll verify`, `resources inspect`, `worker`, `mcp` | Stepwise execution, recovery, monitoring, and automation. |
| Interop and export | `calibrate-spiral`, `correct-field`, `export-spiral-crossings`, `export-afv`, `export-lasagna`, `export-uvw`, `query-uvw`, `sheets`, `build-pyramid`, `multi-turn` | `villa` spiral-fit interop, visualization, and multi-turn studies. |
| Standalone whole-scroll binaries | `sprezzatura-scroll-cuda`, `sprezzatura-scroll-pairs`, `sprezzatura-scroll-audit`, `sprezzatura-scroll-cpu`, `tools/scroll/run_whole_scroll.sh` | Multi-GPU compact `SPZOBS1` whole-scroll solves and blind 3-turn physical audits. |
| Low-level plumbing | Remaining catalogue entries (range indexes, tile stores, cuts, handles, chart recovery, `prepared *`, `wfrows`, `remote *`) | Internal debugging, scripted recovery, and specialized chart workflows. |

## Capability maturity matrix

No capability has production qualification. Always verify candidate sheets directly on the original CT scan.

| Capability | Maturity | Notes |
| --- | --- | --- |
| Synthetic CPU pipeline (`demo`, `run`, `verify`) | Ready for research | Deterministic end-to-end checks without weights or scan data. |
| Native WSM v3 and Qual V2 / ridge streaming (`sprezzatura-nn`) | Ready for research | Requires pinned local checkpoints. Production replacement weights remain unqualified. |
| Whole-scroll CUDA MG-PCG + 2-level Schwarz (`sprezzatura-scroll-cuda`) | Ready for research | Promoted to `engine/src/scroll/`. Runs 14/14 CUDA self-test controls. Real whole-scroll runs require CT review. |
| Sheet extraction, sheet-lock, and SLIM / CUDA SLIM (`extract-sheet`) | Ready for research | Includes row-striped VRAM-bounded GPU rasterization and CPU OOM fallback. |
| Surface audits (`verify-tifxyz`, `audit-surface`, `sprezzatura-scroll-audit`) | Ready for research | Numerical and file consistency only (`physical_review: "unassessed"`). |
| `villa` spiral-fit interop (`calibrate-spiral`, `export-spiral-crossings`, `export-afv`, `export-lasagna`) | Ready for research | Exports crossings and masks for external comparison or downstream reading. |
| Joint multi-turn CT-first and hybrid tracking (`multi-turn`) | Experimental | Active R&D mode. Inspect coverage and distortion maps before reuse. |
| `bf16` FPCG / FP8 probes / Galerkin coarse solver | Experimental | Research options. Keep `mixed` precision and `arith` coarsening as defaults. |
| Studio Web UI and queued worker (`studio/`) | Private pilot | Keep private. Excluded from the root MIT license (`SRC-003`, `SRC-004`). |
| Python PyTorch provider (`providers/pytorch/`) | Retired | Replaced by native C++20 `sprezzatura-nn`. |
| WSM v1 and v2 checkpoints | Retired | Replaced by explicitly pinned WSM v3 checkpoints. |

See [research status and qualification](../qualification/README.md) and the full [handoff log](../migration/STATUS.md) for revision-specific evidence.
