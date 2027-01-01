# WF Builder

> **Legacy (`wf` / `winding-field-cli`).** This page documents the historical Python `wf run` builder.
> For native C++20 `sprezzatura` workflows, use [studio/README.md](../../README.md), [[Mesh extractor]],
> and [[Mesh flattener]].

Simple view, first item in the sidebar (`/simple`). It builds a **winding field** from a CT and lists your runs
below the form. In the expert view the same runs list is **Runs**, and every recipe is in **Plan a run**
([[Expert view]]).

WF Builder runs the legacy CLI's `wf run` up to the field stage (`--until field`). For native C++ `sprezzatura`
mesh extraction and flattening, use [[Mesh extractor]] and [[Mesh flattener]] (see [[Typical workflows]]).

## 1. Choose a workflow

| Workflow | What it does | Recipe |
|---|---|---|
| Full scroll | The whole selected CT volume | `ct.run.ct-only.qual-v2.native` (or the custom-input recipe below) |
| Specific section | Only a Z / Y / X box of the CT | same recipe, with `roi` |
| Offline demo | A small synthetic CT, no files needed; checks the installation | `ct.demo.classical` |

## 2. Inputs

| Field | Variable | Values |
|---|---|---|
| CT source | `source` (an imported CT) or `scroll`, `scan`, `voxel_um` with `ct_mode=stream` (a public S3 scan) | *Imported* CTs from [[Assets]], or the *Public S3 catalog · Qual V2 spacing* list |
| Custom inputs → Reuse | picks the recipe | None, AFV fibres, Lasagna surfaces, AFV + Lasagna, Existing field, Prepared asset set |
| AFV | `fibres` | an AFV asset from the same CT acquisition |
| Lasagna input | `lasagna_input` | a Lasagna receipt, bundle manifest or directory bundle (local or streaming manifest) |
| Existing field | `field` | an imported `.npy` winding field |
| Prepared asset set | `prepared_asset_revision_id` | an AFV + Lasagna set prepared in [[Assets]]; its ROI and spacing are fixed |

Recipe per reuse mode:

| Reuse | Recipe |
|---|---|
| None | `ct.run.ct-only.qual-v2.native` |
| AFV fibres | `ct.run.afv.qual-v2.native` |
| Lasagna surfaces | `ct.run.lasagna.qual-v2.native` |
| AFV + Lasagna, Prepared asset set | `ct.run.afv-lasagna.qual-v2.native` |
| Existing field | `prepared.field.surfaces` |

With **Existing field** the form asks for the field geometry instead of a CT:

| Field | Variable | Rule |
|---|---|---|
| Spacing X, Y, Z | `spacing_xyz` | required, µm, > 0 |
| Origin X, Y, Z | `origin_xyz` | optional, µm, default 0 |
| Levels | `levels` | required, raw phi values, comma separated, 1 to 4096 distinct values |

## 3. Region (Specific section, or when AFV/Lasagna limit coverage)

`roi` = `z0 z1 y0 y1 x0 x1`, half-open CT voxel bounds. Draw it in the 3D preview, type the numbers, or use a
preset (lower, middle or upper third along Z). When AFV or Lasagna cover only part of the CT, Studio reads their
coverage, offers each **Covered region**, and keeps the box inside it. Gaps between regions are never bridged.

## 4. Field solver

| Field | Variable | Default | Values |
|---|---|---|---|
| Field spacing (µm) | `field_spacing_um` | observation spacing | > 0; larger is coarser. Required with AFV + Lasagna (automatic preparation) |
| On nonconvergence | `nonconvergence_policy` | `fail` | `fail` (stop at the first nonconverged block), `continue` (finish all blocks and sweeps; approximate result kept) |
| Relative residual tolerance | `rtol` | `0.000001` | > 0; measures the equation residual, not geometric error |
| Iterations per block | `maxiter` | `2000` | integer > 0 |
| Sweeps | `sweeps` | `4` | integer > 0 |
| Coarse correction | `field_coarse_factor` | off | off, 8, 16 (two-level Schwarz; fixed for the run, resume keeps it). Shown only when the CLI supports it |

Every other `wf run` variable is available in the expert view: see [CT runs](Recipes-CT-runs).

## 5. Preflight and start

1. **Run preflight**. Studio compiles the CLI command and checks it. Errors block the run and name the field.
2. **Run name** (defaults to the workflow and the time).
3. **Start run**. The run appears in the list below.

## Runs list

Below the form: totals (all runs, in flight, needing attention), a state filter, a name search and the table
(state, execution, numerical status, publication, attempts, last update). It refreshes every 4 seconds.
Click a run to open its [[Run page]].

States: Queued, Dispatched, Running, Stop requested, Completed, Failed, Exited (no receipt), Reconciliation
required, Cancelled, plus Stopped, Paused and Blocked for resumable runs.
