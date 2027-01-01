# Expert view

> **Legacy note (`wf` / `winding-field-cli`).** The recipe catalog and `wf …` preflight preview described
> here belong to the historical compatibility mode. For native C++20 `sprezzatura` Studio usage, see
> [studio/README.md](../../README.md) and [docs/operator/studio.md](https://limegs.github.io/sprezzatura/operator/studio/).

Switch **Expert** in the top-right corner. The sidebar becomes: Catalog, Resources, Plan a run, Runs,
Mesh extractor, Mesh flattener, Mesh viewer, Explorer, Experiments, Admin & library.

## Catalog (`/`)

Every recipe, grouped by category, with its CLI command, runtime needs and implementation and qualification status.
Open one to plan it.

## Plan a run (`/plan`)

The way to run **any** recipe with **any** variable.

1. **Recipe**: choose one ([[Recipes]] lists them all).
2. **Inputs**: for each asset input pick a revision from [[Assets]]; for each run reference pick a completed run.
   Required inputs are marked `*`.
3. **Parameters**: one field per CLI variable. Choice lists come from the CLI parser. Leave a field empty to use
   the default.
4. **Preflight plan**: shows the compiled `wf …` command, disk and memory estimates and any blocking errors.
5. **Start run** with a name. The plan must still be valid (15 minutes).

Studio owns `output`, `run` and `field_run` paths; you never type them.

## Runs (`/runs`)

The same runs list as the bottom of [[WF Builder]], plus a **New plan** button.

## Explorer (`/explorer`)

Browse Zarr arrays of assets and run artifacts as tiles. Missing chunks are marked red, never painted as air.

## Experiments (`/experiments`)

Parameter sweeps: pick a recipe, fix the inputs and base variables, list the values to vary, launch. Each trial is
a run. Failed, blocked and empty trials stay in the comparison; evaluations are recorded separately.

## Admin & library (`/admin`)

Runtimes and workers, model tools, storage (roots, reservations, pins, retention preview and apply), archives and
restores, bookmarks and the audit log.
