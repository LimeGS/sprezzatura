# Principal stretch certificates

Use Python 3.12 and NumPy for verification. Keep all data and receipts outside Git.

```sh
python benchmarks/turn_slim/test_fan_bound.py
python benchmarks/turn_slim/fan_bound.py /data/sheet --certify-count > /tmp/grid.json
python benchmarks/turn_slim/fan_bound.py /data/sheet.pos /data/sheet.tri --interior --certify-count > /tmp/mesh.json
```

A grid directory contains xyz.npy and mask.npy. The raw files contain little-endian
float64 XYZ triples and zero-based int32 triangle indices. Use consistent length
units. The optional interior screen requires all ring points in the central 80%
of Z and every angle of every incident triangle at least 20 degrees.

A locally injective continuous piecewise affine flattening preserves the cycle of
faces around each interior vertex. Its planar angles sum to one full turn. If all
singular values are in [1-e, 1+e], a sector with half-angle tangent t must map
to a sector with half-angle tangent in [t/K, Kt], where K=(1+e)/(1-e).
If even the extreme angles cannot sum to one turn, that e is impossible.
The integer verifier bounds the half-angle tangents outward on the original
binary coordinates. It tests a strict inequality. The optional count checks
every screened violation at e=0.01. A skipped or degenerate fan gives no proof.

For angle deficits, a second test couples the stretches of edges shared by
two faces. The search also needs SciPy. Prepare one or more deficit receipts
in an inputs directory. Use distinct filenames.

```sh
python benchmarks/turn_slim/ring.py /data/inputs/*.json > /tmp/brackets.json
python benchmarks/turn_slim/ring.py --verify /tmp/brackets.json /data/inputs
```

Verification uses integer bounds on positive semidefinite Gram inequalities
and maximizes the possible angle sum over a cyclic interval partition. The
lower endpoint is exclusive. The upper endpoint is the verified distortion
of an explicit planar chart on that isolated fan. Only the lower bound
extends to every containing mesh with the same fan. Recheck source hashes
and topology with fan_bound.py when changing the mesh. Neither certificate
survives a cut through that fan or a change to its 3D metric.
