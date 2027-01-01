# Typical workflows

> **Legacy note (`wf` / `winding-field-cli`).** Field-building steps referencing [[WF Builder]] and
> `wf export-sheets` below document the historical compatibility CLI. For native C++20 `sprezzatura`
> execution, see [studio/README.md](../../README.md), [[Mesh extractor]], and [[Mesh flattener]].

Step-by-step recipes for the common jobs. Each step links to the page with every variable.

## Check that the installation works

1. [[WF Builder]] → **Offline demo** → **Run preflight** → **Start run**.
2. Open the run from the list below. It builds a small synthetic CT and runs the whole pipeline.

## Build a winding field for a whole scroll or a section

1. [[Assets]]: import the CT (or use a public scan from the CT list). Optionally import AFV fibres and Lasagna
   from the same acquisition.
2. [[WF Builder]] → **Full scroll** or **Specific section**.
3. Pick the CT. Under **Custom inputs** choose what to reuse (None, AFV, Lasagna, AFV + Lasagna, Prepared asset set).
4. For a section, set the region (draw, type or preset). With AFV or Lasagna, stay inside a covered region.
5. Field solver: field spacing, nonconvergence policy, tolerance, iterations, sweeps, coarse correction.
6. **Run preflight**, fix any error, name the run, **Start run**.
7. Follow it in the runs list and on its [[Run page]]. If the field stops without converging, use **Continue from the
   saved field checkpoint** to add sweeps, or **Resume**.

Need a variable that WF Builder doesn't show (for example `--ct-mode`, memory limits or another flattening branch)?
Use [[Expert view]] → **Plan a run** with the same recipe ([CT runs](Recipes-CT-runs)).

## Extract meshes from a field

1. [[Mesh extractor]] → **Field source**: a completed/paused native C++ engine field (`engine:<run_id>/field.npy`),
   an imported field asset, or a public stream descriptor.
2. Check the geometry (sheet step, origin, spacing).
3. **Which layers?**: W start, end and step, or exact raw phi values.
4. Optionally select a CT asset, meshing mode, and flattening mode.
5. Launch through the native C++ `sprezzatura` engine and follow progress in `NativeRunMonitor`.

## Flatten meshes into sheets

1. [[Mesh flattener]] → pick a completed/paused native C++ engine run's `.obj` product or a registered `.obj` asset.
2. Optionally pick a CT revision (`offsets_um` is supported via the `POST /v1/projects/{project_id}/mesh-flatten` API).
3. Pick `slim`, `lscm`, `fibre-slim`, or `cuda-slim` and launch via `POST /v1/projects/{project_id}/mesh-flatten`.

## Flatten straight from a field run (no separate extraction)

[[Expert view]] → **Plan a run** → **Export sheets · from a Studio field run** (`export.sheets.run`):

1. `run`: pick the finished field run (it must have `FIELD.json`).
2. `levels`: raw field isovalues, W × sheet step. For W −66 and −65 with sheet step s, enter −66·s and −65·s.
3. Preflight, start. Same result as extraction plus flattening, through `wf export-sheets --run`.
   See [Export](Recipes-Export#export-sheets--from-a-studio-field-run).

## Direct TIFXYZ from a field run

**Plan a run** → **Direct-field TIFXYZ · export** (`tifxyz.direct`), `field_run` = the finished field run.
See [TIFXYZ](Recipes-TIFXYZ).

## Crossings for the spiral fit

**Plan a run** → **Spiral-fit crossings · from a field** (`export.spiral_crossings`): `run` = the finished field
run, `fit_voxel_um` = voxel size of the spiral fit volume (PHercParis4: 9.6), optional `w_range` bands.
See [Export](Recipes-Export#spiral-fit-crossings--from-a-field).

## Run another CLI stage on an existing run

[[Run page]] → **Run a CLI stage on this run** → pick the command (mesh, flatten, assemble, render, status,
field-advice …) and its variables. See [[Stage actions and resume]].

## Look at the results

- [[Mesh viewer]]: 3D and flattened meshes with CT textures.
- [[Run page]] → **Results & validation**: downloads.
- [[Assets]]: published outputs (fields, meshes, flattened sheets, renders) for reuse.

## Large scrolls: tiles

The scroll-tile route (counted density → plan → tiles → merge → render-ct → site) is in **Plan a run** under
[Scroll](Recipes-Scroll); `scroll tiles` runs as a stage on a scroll-plan run.
