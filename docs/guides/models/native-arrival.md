# Estimate unsigned arrival time

Use `solve-arrival` to estimate the cost of reaching each supported node from
a set of seeds. Reversing a director leaves the result unchanged. This CPU
reference solver keeps the grid in memory. Use it on a bounded region.

Save a recipe such as `arrival.json`. Paths are relative to the recipe.
Use NPY files or Zarr v2 arrays. Select a new output directory under an
existing parent directory outside all input arrays. Supply direct input paths.
The solver rejects a symbolic link at the input path.

```json
{
  "directors": "directions.npy",
  "spacing_xyz": [1, 1.3, 0.8],
  "seeds": "seeds.npy",
  "support": "observed.npy",
  "c_parallel": 0.1,
  "c_perp": 1,
  "maxiter": 500,
  "tolerance": 0.00001,
  "chunk": 1024,
  "max_cache_bytes": 16777216
}
```

```sh
sprezzatura solve-arrival --config arrival.json --output trial
```

## Prepare the grid

- Store the directors in an array of shape `[Z,Y,X,3]`. The components are
  X, Y and Z. Use finite values. The norm must be at least `1e-8` at each
  supported node. Use at least two nodes on each axis.
- Supply positive physical spacing in X, Y, Z order. The seed and support
  masks are boolean arrays of shape `[Z,Y,X]`. Support defaults to the full
  grid. Include at least one seed. Every seed must have support.
- Alternatively, replace `seeds` with `material` and `observed_air`. These
  boolean masks must be disjoint. On a complete domain, air connected to
  an X or Y boundary by six-neighbor steps supplies the seeds. The two Z
  faces alone do not establish exterior membership. **For a crop, also
  supply the boolean mask `verified_exterior`.** Only observed air inside
  this mask supplies seeds.
- The costs must be finite and positive. Use numbers or array paths.
  Array dimensions align from the right. A dimension of length one
  repeats along that axis. Tangential cost `c_parallel` defaults to 0.002.
  Normal cost `c_perp` defaults to 1.
- Optional `charts` is an integer array of shape `[Z,Y,X]`. Negative labels
  remove support. Different labels block passage unless a direct transition
  connects them. For example, `"transitions": [[0,1,2.5]]` permits both
  directions and adds 2.5 to the offset of chart 1 relative to chart 0.
  The smallest label in each connected component has offset zero.
  Inconsistent cycles stop the solve.

## Read the results

Open `trial/receipt.json` first. Before you use the field, examine `converged`.
A complete update must keep the set of reachable nodes and change
each finite value by at most `tolerance`. The defaults allow 500 iterations
and an absolute change of 0.00001. If the iteration limit is reached first,
the command publishes the last estimate with `converged` set to false.

`trial/arrival.npy` stores float32 values in Z, Y, X order. Add each
chart's value from `chart_offsets` to recover the common potential. Use
zero for an absent label. Unknown and unreachable samples are NaN.
The receipt reports these counts separately.

Each update uses 26 local directions and six grid directions. The solver
samples the metric at four points along each ray. Positive interpolation
weights require observed support and a permitted crossing. This estimate
cannot establish layer identity or topology.

The default block contains up to 32768 supported nodes. The default cache
holds up to 256 MiB of stencil data. Use `max_cache_bytes` of zero to
recompute all blocks. Each node uses 2600 bytes of stencil data. Allow
memory for one additional uncached block, the grid and the result arrays.
The signed 32-bit stencil indices limit the grid to 2147483647 nodes.

Run `ctest --test-dir build -R '^workflow-arrival$' --output-on-failure`
to check plane, oblique and curved examples, sign invariance, support,
chart transitions, exterior seeds, convergence and partial caching.
