# 04 · Solve the winding field

Estimate a scalar field W that fits the measured gradients and the selected constraints.

## Inputs and outputs

Use prepared targets, weights, support, grid geometry and any hard values or sparse rows.
A native `run` solve writes `field/data/field.npy` and `field/data/observed.npy`.
For disk sweeps, resolve the returned `field` path relative to the sweep workspace.
Keep the original observations for verification.

## How it works

![Both ramps have the same slope. With a reference of 7, the old level lies below every node.](../assets/pipeline/field.svg)

Both ramps have the same slope. With a reference of 7, the old level lies below every node.

[Enlarge the diagram](../assets/pipeline/field.svg) · [Test step 04](../notebooks/patch.ipynb)

**Related notebooks** · [CPU field](../../python/sprezzatura/examples/prepared_cpu.ipynb) · [Field from Drive](../../notebooks/02_field/05_build_field_from_drive.ipynb) · [Spiral calibration](../../notebooks/02_field/04_spiral_calibration_and_field_correction.ipynb)

### Real CT example

The reference solve uses one window with `chunk` set to 80. Its relative residual is approximately 9.22 × 10⁻¹¹.
After one sweep with `chunk` set to 32 and nine windows, the relative residual is 0.727. The second solve has no global convergence. Keep that checkpoint separate.

[Replay step 04 on PHerc0139](../notebooks/real-ct.ipynb) · [Show private figures](../notebooks/README.md#replay-a-real-crop)

<div data-ct-stage="field"></div>

### Method

Two paths across noisy observations can predict different changes between the same endpoints.
We want one value of W at each node. Then all paths between the same endpoints give the same total change.

For the [quadratic model](../science/field.md#from-gradients-to-increments), each edge uses the mean target component along its axis.
The solver multiplies that component by the physical length of the edge.
It compares this target difference with the difference between the two unknown field values.
The objective sums the weighted squared errors and the penalties for the selected constraints.

If we add the same constant to all values, the differences stay the same.
A fixed value at one node can remove this freedom in a connected problem.
The iterative solver adjusts the free values to reduce the error in the equations.
For disk sweeps, each window updates its core. Later updates can affect earlier windows, so the final residual must cover the whole grid.

### Worked example

Take the [target of 0.25 raw units/µm](preparation.md#worked-example) and an X spacing of 2 µm.
The target increase on each X edge is 0.5 raw units. Fix W at zero on the first node of this row.

| X (µm) | 24 | 26 | 28 | 30 | 32 |
| --- | --- | --- | --- | --- | --- |
| W | 0 | 0.5 | 1 | 1.5 | 2 |

With a reference of 7, the same increments give `[7, 7.5, 8, 8.5, 9]`.
The same surface then needs level 7.75 in place of 0.75.
Always interpret a raw level with the reference of its field.

## Procedure

1. Select the [solver profile](../ref/native-solve.md) for the required constraints and memory.
2. Record the gauge, tolerances, precision and iteration or sweep budget.
3. For prepared disk inputs, run `scroll solve` with `complete/solve.json` as the configuration.
4. Compare the reported row counts against the intended constraints.
5. Run the matching [field verification](verification.md).
6. Examine the field on the source CT. Examine orientation, coverage and changes near sheet contacts.

### Set the sweep budget

Use the [prepared grid](preparation.md#select-a-disk-input). Start with a new `solution` directory.
To check the initial field and then permit up to four sweeps, use these commands.
If the first result is complete, stop.

```sh
sprezzatura scroll solve --config grid/complete/solve.json --output solution --sweeps 0
sprezzatura scroll solve --config grid/complete/solve.json --output solution --sweeps 4
```

These controls apply to [disk sweeps](../guides/field/native-sweeps.md).
Set the solver keys in the input recipe before preparation.

| Control | Disk default and range | Selection |
| --- | --- | --- |
| `solver.chunk`, `solver.halo` | Core edge of 32 nodes. The halo is one node. | Use a positive edge that fits in memory with its halo. Smaller cores can need more sweeps. |
| `solver.rtol`, `solver.local_rtol` | Global `1e-8`, local `1e-12`. Both lie strictly between 0 and 1. | Examine the global result before you change the local tolerance. |
| `solver.maxiter`, `--sweeps` | Default 32. Range 0 to 1,000,000. | The flag overrides the absolute limit. Use zero to check a seed. Increase the limit for a valid pause. |
| `solver.local_maxiter` | Default 4000. Range 1 to 1,000,000. | If a local solve fails, examine this limit. |
| `--keep-sweeps` | Omit to keep all fields. Supply a positive count to limit retention. | Keep earlier fields for comparison. A smaller count can remove them. |

The example budget of four gives no guarantee of convergence.
Use [sweep verification](verification.md#variants) before extraction.

## Variants

| Case | Method | Important distinction |
| --- | --- | --- |
| Resident arrays | [CPU](../ref/field-cpu.md) or [CUDA](../ref/field-cuda.md) solve | A successful library call can return an unconverged field. |
| One large objective | [Disk sweeps](../guides/field/native-sweeps.md) | The verifier evaluates all free nodes after a sweep. |
| Independently solved regions | [Overlapping tiles](../guides/field/native-scroll.md) | A merged field needs a separate global check. |
| Multi-GPU sub-2 TB scroll | [Whole-scroll CUDA solver](../guides/field/native-whole-scroll-cuda.md) | Runs `scroll whole-solve` with compact `SPZOBS1` slabs and 2-level Schwarz bands. |
| Suspected slow drift | [Field correction](../guides/field/native-correction.md) | Keep the original and corrected fields separate. Examine held-out chains. |

## Check and recover

For a sealed sweep, expect global convergence, exact hard values and a matching `complete/receipt.json`.
A local success gives no global decision.
For a valid `PAUSED` sweep, remove `STOP` if present.
Use the same command and workspace with a sufficient absolute sweep target.
An explicit target below the committed count is invalid.
For a native `run`, use the [session recovery procedure](../tutorials/native-workflow.md#recover-a-workflow) instead.

See the [field equations](../science/field.md), [sweep implementation](../../engine/src/workflow/sweeps.cpp)
and [regression cases](../../engine/tests/sweeps.cpp).

**Next** · [Extract a candidate sheet](extraction.md).
