# E25 · Native paired extraction at two PHerc1447 sites

**Decision.** Keep the local CT update experimental. Two new extractions
already have zero proper crossings at D without it. The update increases CT
signal in both regions, but increases the p95 error of the edge estimate in
all four comparisons. No whole-turn output has passed a coverage test.

## Inputs and outputs

Use baseline de1319824e562ee50d69b93b6b067e70e3923903. The CLI must support
guarded recto edges and native turn-slim. This benchmark does not change
the CLI, the remote field, the E24 tetrahedral experiment or the archive.
The runner applies the E24 **scalar** to the input of Surface Nets. Its
output connectivity is not the tetrahedral connectivity of E24.

The HTTPS defaults in native_sources.py pin the WSM fibre field revision
c58fda022e2522da49bc8affa3eebdbbef437ad5 and level zero of CT 20250521151220.
The field step is 17.28 µm. Pixel pitch and CT spacing are 8.64 µm. The
44-point axis uses µm, h = −1, phase = 0, and turn step = 1.016. Place the
two private PHerc.1447-sheets metadata files below in this directory.
The deployment kit includes copies. Do not commit them.

| File | SHA-256 |
| --- | --- |
| pherc1447_umbilicus_smooth.json | 463c0e8a9a26104185f3869ac429dbd1b6221df3aef28782cae69eef610d6576 |
| field_wsm_fibres.zarr.chunk_minmax_v1.bin | 57c4f0789dea216cb708ca1f9b44916cf0c7207c14afa7b7c4636b518e677313 |

Run on Linux with Python 3.12 and g++ with C++20 support. Use a fresh
working directory, a dedicated shared cache, and an absolute CLI path.
The local test suite uses synthetic fixtures and needs no private files.

```sh
N=$PWD
export PYTHONPATH="$N" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install -r requirements.txt matplotlib
sh checks.sh "$SPZ_CLI"
cd "$WORK"
mkdir -p export
run_site () {
    sh "$N/run.sh" run "$SPZ_CLI" "$1" --sigma 1 --min-faces 24 \
        --only 100 5 4 --cache "$WORK/cache" --cache-gib 0 "${@:2}"
}
run_site base100 --control
run_site smooth100 --smooth-only
run_site block100
export NATIVE_SETTINGS="$WORK/block100/settings.json"
# I is the folder with the E22 native field.npy, ct.npy and frame.json.
# ANCHORS contains E2390.npz, E2391.npz and unresolved.npz from E24.
export I ANCHORS
python "$N/measure/pilot.py" Dbase raw
python "$N/measure/pilot.py" Dsmooth smooth
python "$N/measure/pilot.py" D joint
python "$N/measure/anchor.py"
python "$N/measure/check_roi.py" export/coverage.json Dbase D
python "$N/measure/check_roi.py" export/coverage100.json \
    base100/b_0100_0005_0004 block100/b_0100_0005_0004
cp -LR "$N/measure/edge" "$WORK/edge"
bash edge/replay.sh "$WORK" "$WORK/cache"
python "$N/measure/show.py"
```

Use Bash for this sequence. The D pilot extracts directly from raw arrays.
The archived files enter only the distance audit. The edge replay needs
unpacked outputs and the original block cache. It verifies slab hashes
before sampling. See [the protocol](PROTOCOL.md) for region definitions.
Refer to [the grid notes](measure/grid/grid_readme.md) for the archived
before-only measurements.

## Scaling beyond the two sites

Use the following commands with the same options for each action. Run
multiple ranks as separate processes with one shared cache and output
directory. Give each rank a different zero-based number and use the same
worker count. Run summarize after all ranks finish. The summary fails if
candidate blocks lack verified receipts.

```sh
run_pair () {
    sh "$N/run.sh" "$1" "$SPZ_CLI" "$WORK/atlas" --sigma 1 --min-faces 24 \
        --pack --jobs 6 --cache "$WORK/cache" --cache-gib 12 "${@:2}"
}
run_pair plan
run_pair run --workers 1 --rank 0
run_pair summarize
```

The index has 51,680 entries. The conservative halo selects 8,494 blocks
across 169 z bands. Their union contains 14,932 distinct field chunks.
The 344 verified shard footers give 127,329,122,982 compressed bytes for
one fetch of each chunk. This is neither a RAM requirement nor an elapsed
time estimate. Cache eviction may cause repeat transfers. CT is additional.
SPZ_FIELD_FOOTERS can point to the verified footer cache. The launcher
validates its control block on the requested backend first.

Each result owns full quads by their 3D centroid in a half-open core.
Every local UV chart has its own origin. No cross-block seam is certified.
When using --pack, open rasters.zip inside the turn directory to retrieve
ct0.npy, owned.npy, sheet/xyz.npy, sheet/mask.npy and atlas.npz. Use
charts.Atlas to recover strip UV and source indices. A block summary
cannot establish a continuous whole-turn image or physical coverage.
