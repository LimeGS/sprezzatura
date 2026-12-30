# Winding Field Studio

Studio is the web app, API and MCP server for the `wf` command line (winding-field-cli).
Every CLI command is reachable from Studio, with the same variables, in three equivalent ways:
the web UI, the REST API and MCP.

This wiki explains how to do each task and lists every variable.

## Start here

- [[Typical workflows]]: the common jobs, step by step (field, meshes, flattened sheets, viewer).
- [[WF Builder]]: start a field run on a CT (full scroll, a section, or the offline demo) and follow your runs.
- [[Mesh extractor]]: extract meshes (OBJ) and optional sheets directly with native C++ `sprezzatura`.
- [[Mesh flattener]]: flatten native C++ `.obj` products or registered `.obj` assets with `sprezzatura`.
- [[Mesh viewer]]: look at 3D and flattened meshes.
- [[Assets]]: import CT, AFV fibres, Lasagna, fields and other inputs.
- [[Run page]]: progress, logs, stop, resume, and CLI stages on an existing run.
- [[Expert view]]: every recipe (Plan a run), catalog, explorer, experiments, admin.

## Reference

- [[Recipes]]: all recipes and **every variable** (type, default, allowed values, how to set it).
- [[Stage actions and resume]]: commands that run on an existing run, and what can change on resume.
- [[CLI command coverage]]: each `wf` command and where Studio exposes it.
- [[API and MCP]]: how to do the same tasks without the web UI.
- [[Configuration]]: server and worker environment variables.

## Two views

The top-right switch picks the view. It is remembered per browser.

- **Simple**: WF Builder, Mesh extractor, Mesh flattener, Mesh viewer, Assets. Studio picks the recipe and fills
  safe defaults.
- **Expert**: Catalog, Resources, Plan a run, Runs, Mesh extractor, Mesh flattener, Mesh viewer, Explorer,
  Experiments, Admin & library. Every recipe and every variable is available here.

## Rules that apply everywhere

- **Plan, preflight, run.** A task first becomes a plan. Preflight checks it with the same rules as the CLI and
  reports each problem with a code. Only a READY plan can start a run. A plan expires after 15 minutes
  (`STUDIO_PLAN_TTL_SECONDS`).
- **Studio owns paths.** Each run gets its own output directory; you never type `--output`. Inputs are
  immutable asset revisions or earlier runs (`run:<id>`), never free-form paths.
- **Receipts.** A run counts as completed only when the CLI wrote its receipt. "Exited, no receipt" is not a
  success.
- **Roles.** Viewers can look; operators and admins can start, stop and resume runs.

The reference pages are generated from the code by `tools/wiki.py` (source in `docs/wiki/` of the repository),
so the variables shown are the ones Studio accepts.
