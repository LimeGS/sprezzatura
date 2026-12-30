# Recover a historical winding field

Use `recover-field` to read a stopped `winding-block-solve-v1` checkpoint
in C++. You can save the field alone or start a new native solve from it.
For an existing native Schwarz workspace, use [scroll solve](native-sweeps.md)
directly.

## Recover the field and the observation mask

1. Stop the old writer and supervisor. Keep the snapshot read-only in a
   private local POSIX directory. Keep the original lock files.
2. Get the SHA-256 digests of `CHECKPOINT.json` and `RUN.json` from a
   trusted record. Compare them to the files in your snapshot.

   ```sh
   sha256sum old/CHECKPOINT.json old/RUN.json
   ```

3. Save this example as `recover.json`. Replace both placeholders with
   the 64 lowercase hexadecimal digits from your trusted record. Use the
   directory that contains both files as `source`. All relative input
   paths start at the directory of `recover.json`.

   ```json
   {
     "schema": "sprezzatura-recover-field-v1",
     "source": "old",
     "checkpoint_sha256": "<checkpoint digest>",
     "run_sha256": "<run digest>"
   }
   ```

4. Select a new output directory outside the old run. Its parent must exist.

   ```sh
   sprezzatura recover-field --config recover.json --output recovered
   cat recovered/RECOVERY.json
   ```

The command checks the historical run identity, grid, sweep history and
all referenced core files. It checks the size, digest, array types, dimensions
and packed mask of each core. It writes the decoded field to `field.npy`
(float64) and its observation mask to `observed.npy` (boolean), both in
ZYX order. `RECOVERY.json` records their hashes, the grid and the source
sweep count. Recovery preserves any quantization in the stored values.
It does not certify convergence or physical accuracy.

For a detached, immutable scroll tile with its own geometry in
`identity.source_identity.geometry`, set `"detached_tile": true` and omit
`run_sha256`. This mode requires that `RUN.json` be absent. It accepts
tiles without a writer lock. It can only recover the field and mask.

## Start a fresh solve

If you have the original prepared NPY arrays, use this option for a managed
`winding-field-construction-v1` run. Add an `inputs` object to
the request before you run `recover-field`. Include `fixed` and
`constraints` only if the original run used those files.

```json
{
  "target": "target.npy",
  "weights": "weights.npy",
  "observed": "observed.npy",
  "fixed": "fixed.npy",
  "constraints": "stencils.npz"
}
```

The importer uses the paths you supply. It treats the original paths as
receipt labels. It checks the input digests, crop receipts, observation
mask and fixed values. As in the historical loader, it converts the
target and weights to float32. It then runs a native check at sweep zero.

It rejects a changed gauge or seed. Examine the new residual and
`zero_sweep_converged` in the `restart` section of `RECOVERY.json`.

```sh
sprezzatura scroll solve --config recovered/solve.json --output restarted --sweeps 32
```

Keep the recovered directory and the original fixed and stencil files
at their current paths. The generated recipe pins them by absolute path
and digest. The solver uses the old chunk size and the current native
defaults, including a one-node halo. The sweep count starts at zero.
The old solver history, device, tolerances and search directions do not
transfer. Examine the [new solve report](native-sweeps.md) before you use
the output.

### Select restart resources

With managed `inputs`, add `restart_solver` at the top level of
`recover.json` to select the new solver resources. For example,
`"restart_solver": {"spill_rows": true, "preconditioner": "amg", "workers": 2}`
selects two CPU lanes and [paged rows](native-sweeps.md#page-the-local-rows).

The accepted keys are `spill_rows`, `preconditioner`, `workers` and
`device`. The request cannot override the source chunk size or gauge.
The importer applies the controls during the zero-sweep check and writes
them into `solve.json`. CUDA requires a working plugin at recovery time.
Zero-sweep verification does not exercise local PCG or spectral masks.

## Start from an interrupted sweep or a trilinear coarse solve

For a managed run, add `"committed_seed": true` to the top level of
`recover.json`. Supply the original prepared files in `inputs`. Use this
option only for a standard sequential traversal of the full domain with
at least one committed core.

The reader keeps each committed core at its stored value. In the first
sweep, it sets unvisited free nodes to zero and copies the prescribed
values to fixed nodes. It takes the observation mask from the prepared
inputs. In later sweeps, each core must exist. For a coarse solve, keep
the operator and correction files with the snapshot. The reader checks
their digests and discards any pending update.

Look for `SEED_RECOVERED` in `RECOVERY.json`. Examine `source_next_block`,
`initialized_cores` and `discarded_pending_correction` before you start
the new solve. This seed can mix values from two sweeps. Use the new
residual to assess convergence.

## Compatibility and limits

- By default, supply a complete full-domain sweep without coarse updates.
  Partial-domain orders and unknown codec revisions fail. The reader accepts
  the original codec without a revision and revisions 1 and 2.
- A restart requires prepared inputs with matching receipts and the
  standard traversal. A custom order can only transfer the field.
- Each JSON document and each decoded core or halo crop must fit the
  native reader limits. Allow disk space for the field, mask, converted
  observations and temporary sweep-zero workspace.
- The command checks existing locks and rejects active writers. Keep
  all inputs immutable. It publishes the output only after all checks
  pass. A failure leaves the historical files in place.

See the [C++ entry point](../../../engine/include/wf/recovery.hpp) and
[recovery tests](../../../engine/tests/recovery.cpp).

## Test a native restart after an abrupt stop

On Linux, use a Release build and a C++ compiler. Run
`tests/scripts/native-recovery-faults.sh build` as a regular user. The test
injects a full-disk error and then a kill signal into separate test
solves. Each solve writes to a temporary directory.

The test checks
that the previous checkpoint stayed intact and compares the restarted
output with an uninterrupted solve. The paged test interrupts a sweep
with an 8,193-row NPZ archive and simulates a full disk during scratch
regeneration. It checks for leftover stencil files and compares each
restarted field and receipt with the uninterrupted result.

A separate probe refuses to reserve
the next field until the solver reclaims the oldest field. It repeats
the solve with [retention](native-sweeps.md#reserve-storage) and compares
the final field and receipts with the uninterrupted run. The probes do
not fill the disk.
