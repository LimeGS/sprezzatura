# Complete PHerc1447 segment with E6

## Scope

The [whole OBJ interface](../../docs/guides/surfaces/native-recto.md) corrected
all supported vertices of the public normalized segment
20250502182142-auto_grown_20250502161324419. The entire input has 12,631
vertices and 24,156 triangles. This segment covers part of one scroll.
No manual crop, sheet level, original extraction or node table was used.
The goal was alignment to a CT edge on the preselected segment. See the
[protocol](OBJ_PROTOCOL.md). The native baseline at
61314adb9f7d67a9a457aec1fd49365a040e855e had only patch mode. Use the
unaltered OBJ as the comparator. Do not compare this percentage directly
with the earlier native-lock patch benchmark.

CT is the full 24,297 × 8,343 × 8,343 ZYX uint8 level 0 array of scan
20250521151220. WSM-only is a sharded float32 v3 field on a 17.28 µm
grid with origin [0,480,0] in CT XYZ voxels. The input file SHA-256 is
d3adbf36bf04af6f1a8d47af8621e0d6bc6f0f06354def303adabfadb748774e.
No segment vertex fell in a CT chunk from the earlier 18 crops. The
frozen model was trained on ten of those crops. This test uses the same
scroll. The dense fibre scores are absent at inference.

## Quality

Recompute the original area normals independently. Orient toward increasing
W and sample the fixed reference on the original CT normal. Both scores
use the same rays, with the original OBJ at depth zero. The 268 visible
profiles (2.12% of all vertices) include 16 unchanged points. The model
and reference share the CT signal. No anatomical labels establish the
physical recto or the identity of adjoining sheets.

| Half-height error | Original | E6 |
| --- | ---: | ---: |
| Mean absolute, µm | 33.00 | 10.54 |
| Median absolute, µm | 33.09 | 4.11 |
| P95 absolute, µm | 66.90 | 41.77 |
| Within 8.64 µm | 30 / 268 | 176 / 268 |

The mean fell by 68.05%. Of these vertices, 244 improved, eight worsened
and 16 were unchanged. At fixed threshold 80, mean error fell from 37.25
to 13.53 µm (63.67%). As a post hoc depth-only control, applying the
old pilot median of −4.163029589280854 voxels to every reference would
give 17.50 µm MAE. This control does not impose the geometry guard.

The pass moved 5,054 vertices. It retained 6,772 due to weak CT and 805
due to ambiguous normals. Of the longer 31-sample reference profiles,
5,327 were entirely zero. The CT is masked. Verify coverage and registration
before extrapolating. An independent check found identical non-position
records, no face violations under the stretch and normal tests and a
maximum absolute W change of 0.349766 turn. Global self-intersections
and physical acceptance remain untested.

## Performance

A Linux x86-64 CPU run on a Xeon Platinum 8573C used a Release build
with -O1 -g0 and WF_CURL. The timing includes process startup, I/O,
estimation, global face checks and publication. Warm times are medians
of three separate processes with 64-voxel blocks. Peak RSS is the
maximum per mode. The host was shared with other work.

| Mode | Wall time | Peak RSS | Input vertices/s |
| --- | ---: | ---: | ---: |
| Local cache as Zarr directories | 6.70 s | 345 MiB | 1886 |
| Remote URLs, offline populated cache | 8.32 s | 345 MiB | 1518 |
| Remote URLs, online empty cache, single run | 181.80 s | 484 MiB | 69 |

The cold run downloaded 372 CT chunks and 155 inner field chunks
(2,172,258,713 payload bytes). It recorded 228 absent CT chunks with declared
zero fill. A separate preparatory pass requested a slightly larger halo.
Its counts differ from those for the final CLI. Local block sizes 16, 64
and 128, URL replay, installed CLI and SDK produced the same OBJ digest
85386368d0ef75bc5bfa1c4b9ff399def259c6ce5290a768c1fba6bbca364d2b.
The field and CT are blockwise. RAM for topology and the final global
guard scales with the mesh. Timings cannot predict whole-turn cost.

## Reproduction

Prepare the external forest and CLI as described in the guide. Use an
empty working directory under the repository. The analysis needs the
earlier recto replay's Python dependencies. Downloading the input and
populating a fresh cache needs about 2.2 GB of payload. The optional
reference check requests additional CT chunks for its wider halo.

```sh
set -eu
root="$PWD"
mkdir -p build/obj-e6
cd build/obj-e6
curl -fsSL 'https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447/segments/20250502182142-auto_grown_20250502161324419/mesh/intermediate/20250502182142-auto_grown_20250502161324419_normalized.obj' -o original.obj
ct='https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0'
field='https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/c58fda022e2522da49bc8affa3eebdbbef437ad5/wsm_only/field_wsm_only.zarr'
cli="$root/build/e6/sprezzatura"
"$cli" correct-mesh --mesh original.obj --ct "$ct" --field "$field" --method e6 --online --cache-dir cache --output refined.obj > receipt.json
"$cli" correct-mesh --mesh original.obj --ct "$ct" --field "$field" --method e6 --cache-dir cache --block-size 128 --output offline.obj
cmp refined.obj offline.obj
ctdir=$(python3 -c 'import json;print(json.load(open("receipt.json"))["ct"]["local_cache_root"])')
wdir=$(python3 -c 'import json;print(json.load(open("receipt.json"))["field"]["local_cache_root"])')
"$cli" correct-mesh --mesh original.obj --ct "$ctdir" --field "$wdir" --method e6 --block-size 16 --output local.obj
cmp refined.obj local.obj
python3 "$root/benchmarks/hv_boundaries/obj_quality.py" original.obj refined.obj "$ctdir" "$wdir" quality --fetch-extra-ct labels
```

Native CLI and SDK builds, installed model discovery, existing native
correction regression, H/V checks, 29 SDK tests and 21 focused Python
tests passed. Independent review checked the paired scores and geometry.
Full qualification remains pending. ICU, nlohmann_json and libxml2
development files, complete Git history and the imported verification
script were unavailable in the partial workspace.
