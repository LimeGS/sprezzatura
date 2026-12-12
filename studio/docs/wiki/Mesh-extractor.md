# Mesh extractor

Sidebar → **Mesh extractor** (`/mesh-extractor`). Extracts OBJ meshes for chosen winding levels from a saved field,
without solving a new field. Recipe: `prepared.field.mesh` (`wf prepared mesh`), see
[Prepared](Recipes-Prepared#existing-field--mesh-extraction).

## Field source

Pick one source (**Refresh sources** reloads the list; the search covers every page):

- a field from a finished Studio run (the run's stable saved checkpoint);
- a registered field revision from [[Assets]];
- a public stream: **Public stream URL** plus an optional **Stream name**.

## Geometry

Filled from the source when it declares it; check or complete it.

| Field | Meaning |
|---|---|
| Coordinate frame | frame of the field coordinates |
| Micrometres per world unit | scale of world units |
| Origin XYZ, Spacing XYZ | field grid origin and node spacing |
| Sheet step | raw phi per winding; W × sheet step = raw phi |
| Support policy | *Stored field support*, or *Observed* (chunked sources only) |

## Which layers?

| Layer sampling | Fields | Rule |
|---|---|---|
| Winding levels (W) | W start, W end, W step | integers, start ≤ end, step ≥ 1 (1 = every layer). Studio shows the detected W range |
| Exact raw phi list | Raw phi levels | comma or space separated, 1 to 4096 distinct finite values |
| Exact raw phi range | Range start, end, step | finite, end ≥ start, step > 0 |

You can also tick levels one by one in the W list (search with **Search W**).

## Then (optional)

**Continue with flattening and CT render**: when the meshes are ready, Studio starts the flattening as a second
run (same options as [[Mesh flattener]]):

| Flattening algorithm | Domain |
|---|---|
| Default sheet route · SLIM (render-ct) | Whole sheet (fixed) |
| Experimental · SLIM matrix | Whole sheet or Patches |
| Experimental · LSCM matrix | Whole sheet or Patches |

## Preflight and launch

Preflight, then launch. The page shows the extraction job, the **Meshes** produced per level (downloadable) and
the job logs. The run also appears in the runs list ([[WF Builder]]).
