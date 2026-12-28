# E13. Does fibre direction improve material UV?

Run the benchmark on a complete turn grid or a CT crop. Use the extraction
recipe with a SPZFIBR1 path, CT geometry and physical pitch. Each grid
directory contains xyz.npy in micrometres and mask.npy. Python 3.12, NumPy
and SciPy suffice. SciPy supplies nearest-neighbour searches and sparse LU.
Keep data and results outside Git.

```sh
export OPENBLAS_NUM_THREADS=1
python benchmarks/turn_slim/fibre_uv_test.py
python benchmarks/turn_slim/fibre_uv.py recipe.json material out --recto sampler
```

Use a sampler only if it shares source indices with the material surface.
The script checks dimensions and mask identity. Verify correspondence from
the extraction record separately. Without a sampler the script projects the
fibres directly onto the material surface.

## Matched controls

A source vertex starts at (column, row) in pixels. Each eligible cell has
four valid corners and uses the same diagonal as turn_metric. An as-rigid-as-
possible prior fits a planar rotation per triangle. It uses the physical
metric divided by pitch squared. The area weight is clipped to [0.25, 4].
A weak exterior scaffold anchors disconnected pieces to a fixed rectangular
border. Every accepted step preserves positive orientation on that whole
rectangle. There are no cuts or deleted cells.

For each traced sample, find up to eight nearby triangle centres. Clamp the
least-squares barycentric projection on each face and retain the closest
candidate. Keep contiguous samples within four CT voxels by default. Use the
smallest CT spacing for anisotropic data. Chords span five to eight trace
intervals at stride two. Require chord length at least three pixels, mapped
span between half and twice that length and two eligible chords per trace.
The matching heuristic can still pair a trace to a neighbouring turn.

The penalty uses squared transverse change divided by squared chord length.
A vertical trace penalizes u change. A horizontal trace penalizes v change.
The penalty is invariant to reversing a chord. The distance weight is
exp(-2g²) for the larger endpoint gap g relative to the radius. A fixed
Cauchy factor 1/(1+(s/0.35)²) attenuates large initial transverse slopes s.
Compare equal iteration counts (default 16) with and without this term.
This solver minimizes an aggregate error and does not optimize worst stretch.

## Interpret results

- uv.npy and baseline_uv.npy are forward maps from source samples to planar
  pixel coordinates. Both use the original mask. No sampled XYZ, normal or
  CT value changes at a source vertex. Rasterization can change sampling
  and needs a separate check before deployment.
- metrics.json records hashes, support and errors. Direct vertices have a
  nonzero chord coefficient. The distortion per triangle is the larger
  absolute deviation of either singular value from one. Numbers are
  fractions. Peak, p95 and RMS use every eligible material triangle.
  The paired run also scores the same maps against the sampler geometry.
- The two folds hold out entire traces, alternating by ID within family.
  Each trace score is its median absolute chord angle in degrees. Pool the
  per-curve values across test folds once per crop and trace. For a control
  against upstream leakage re-extract with fibres omitted and use the
  original recipe only for matching at this stage. A shared input field or
  neighbouring traces can still correlate observations. This is a proxy for
  orientation and does not establish ink accuracy or independent ground truth.
- Check the held-out improvement against simultaneous non-increase of peak,
  p95 and RMS versus the identical geometry-only solve. Also inspect the raw
  grid and paired sampler before considering a method for production.
