# Calibrate and validate a native precision profile

Use the [three-arm benchmark](native-quant-bench.md) to check the published
Qual V2 or Winding Surface V2 weights first. The profile workflow adds named
layer selection, SmoothQuant, independent geometric validation and optional
window retries. The runtime remains C++20. The offline driver uses Python
3.12 and NumPy. SciPy speeds up nearest-neighbour checks on large crops.

## Run a study

Build the [native workers](native-networks.md) with `WF_NN=ON` and
`WF_WORKFLOW=ON`. Do not mix binaries from different builds. Run from
the repository root. Keep the checkpoints, staged maps and output outside Git.

```sh
cmake --build build/cpp --target sprezzatura sprezzatura-nn sprezzatura-nn-quant
python -m unittest discover -s tools/repo -p 'test_quant*.py'
python tools/repo/quant_dataset.py /tmp/qual-ct --side 64 --pilot
python tools/repo/quant_pipeline.py run --model qual \
  --binary build/cpp/sprezzatura-nn-quant --checkpoint checkpoint_final.pth \
  --dataset /tmp/qual-ct/manifest.json --output /tmp/qual-study \
  --sensitivity-budget 1 --budget 3 --adaptive
python tools/repo/quant_dataset.py /tmp/winding-ct --side 32 --pilot
python tools/repo/quant_pipeline.py run --model winding \
  --binary build/cpp/sprezzatura-nn-quant --checkpoint wsm_v2_ckpt_025000.pt \
  --dataset /tmp/winding-ct/manifest.json --output /tmp/winding-study \
  --sensitivity-budget 1 --budget 3
```

The pilot exercises the protocol. A single held-out crop cannot qualify a model.
For larger studies use the full manifests below. Use side 128 for Qual and
192 for Winding. Set the border to match the intended core. Qual requires an
even border of at least eight. Start with an explicit budget. The default
sensitivity sweep can require hundreds of whole-model passes. Allow space
for the raw cubes, both reference splits and a temporary trial. For Winding
at 192³ with 64 windows per evaluation split, each set of five float32 maps
occupies about 8.44 GiB. Calibration temporarily writes 16.88 GiB for 128 windows.

Replace `run` with a single stage to work in steps using the same arguments.

| Stage | Evidence |
| --- | --- |
| `calibrate` | Per-channel input and weight maxima, activation histograms, RMS, tensor dimensions and MAC counts in `calibration.json` |
| `sensitivity` | Individual geometry scores and trial formats in `sensitivity.json` |
| `optimize` | Joint scores in `search.json` and the selected rule set in `candidate.json` |
| `validate` | One held-out comparison, retry audit, `validation.json` and a window-validated or rejected `profile.json` |

The driver checks file digests, locks the output directory while running,
caches complete scores and binds the holdout to the chosen candidate.
Do not start a fresh study on a previously inspected validation region to tune
its score. If no plan passes search, the least-penalized tested plan is reported
for diagnosis and remains rejected. A successful command means the study ran.
Read `status` before using the result. The native streams accept only
`validated` profiles. BF16 remains the default without a profile.

Choose `--objective quality|memory|throughput|balanced|experimental` and
`--formats fp8,nvfp4`. Experimental uses balanced scoring. Include
`--device cuda:0` for CUDA. Add `--accelerate` for packed dispatch and measured
forward times. This mode excludes unequal operand formats and rejects trials
with no accelerated calls. Inspect the actual counts for partial coverage.
Reported times exclude loading and map export, include conversion work, and
do not establish steady-state throughput. Adaptive ranking estimates the
additional BF16 work from the search retry fraction.

## Accept or reject

Each search and validation window is tested against the same backend in
channel-first BF16. The CPU keeps convolution weights in FP32. The following
are initial agreement limits. They cannot substitute for labels or a review
of the reconstructed surfaces.

| Model | Default gates |
| --- | --- |
| Qual | Per-family Dice ≥ 0.995, probability MAE ≤ 0.001, node-count change ≤ 0.5%, median nearest displacement ≤ 0.1 sample and median axis angle ≤ 0.5° |
| Winding | Band Dice ≥ 0.995, phase MAE ≤ 0.005 turns, level changes ≤ 0.1%, median axis angle ≤ 0.5°, P95 ≤ 2° and new adjacent half-turn discontinuities ≤ 0.1% |

Set limits before search, for example `--limit max_level_change=0.001`.
The file `tools/repo/quant_geometry.py` lists every key. The raw penalty
is the maximum ratio of observed error to allowed error. Empty masks
leave some metrics undefined. Include foreground-rich regions and inspect
per-window counts. A phase rounding change alone cannot establish a jump
between sheets.

With `--adaptive`, fit the risk cutoff only on search windows. The driver
counts a retry as a BF16 result. A profile fails if any bad window bypasses
the retry, if none use the candidate, or if retries exceed `--max-retry`
(default 0.25) on either split. The audit reports raw failures separately.
No observed failures means the empirical false-negative rate is undefined.
Verify end-to-end latency and the actual retry path before deployment.


## Build disjoint CT cohorts

These commands use the public [PHercParis4 Scroll1A scan](https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/volumes_zarr_standardized/54keV_7.91um_Scroll1A.zarr/0/) at 7.91 µm.
Follow the [data terms](https://dl.ash2txt.org/LICENSE.txt). Keep raw data and manifests outside Git.
The downloader uses NumPy and the optional Python package `numcodecs` to decode Blosc chunks.
The manifest verifier uses Python 3.12 with the standard library alone.

```sh
python tools/repo/quant_dataset.py /tmp/quant-pilot --pilot --side 64
python tools/repo/quant_dataset.py /tmp/quant-qual --side 128
python tools/repo/quant_dataset.py /tmp/quant-winding --side 192
python tools/repo/quant_dataset.py /tmp/quant-qual/manifest.json --verify
```

Choose fresh directories. A complete build needs 512 MiB for 128³ crops and 1,728 MiB for 192³ crops, plus manifests.
Only a successful build publishes `manifest.json`. The downloader uses a fixed grid of 256 disjoint regions.
Z chunk bands 34 and 48 supply 128 calibration cubes, 62 supplies 64 search cubes and 76 supplies 64 validation cubes.
Crops at different sizes from the same grid site stay in the same split.
The three-window pilot uses separate regions at Z chunks 58, 44 and 72, respectively.
The grid samples scan locations. It has no verified anatomical labels.
Keep the validation split out of calibration, threshold selection and search.

For a labelled cohort, pass `--regions regions.json` with a JSON array.
Each element needs `volume` set to `PHercParis4-Scroll1A-7.91um`, `source` set to the scan URL above including its trailing slash,
`origin_zyx` as the inclusive corner in level-zero voxel indices and `split` set to
`calibration`, `search` or `validation`. Supply `label` as a nonempty string where known.
The builder preserves labels and rejects overlaps, missing splits, duplicate payloads and out-of-bounds crops.
For other scans, prepare a trusted local `sprezzatura-ct-v1` manifest with the same fields,
a common `side` and a `windows` list. Include each file's `sha256` and `path` relative to the manifest.
Use a stable volume identifier across all regions of one scan.
A cube holds unsigned bytes in ZYX order with X contiguous. The loader verifies size and digest on every load.
Hashes detect changes against the saved manifest. They do not authenticate the upstream scan.

## How the search chooses layers

Each trial uses a fixed profile across all search cubes. An omitted layer
retains its reference settings. Calibrate input-channel maxima on the
calibration split. The search can multiply each weight channel by
`max(abs(X))^alpha / max(abs(W))^(1-alpha)` and divide its input by the
same factor before rounding. Zero channels retain unit scale. The diagonal
is bounded between 1/4096 and 4096.

The optional sensitivity sweep changes one layer at a time. Within each
format, it visits layers in descending order of multiply-accumulate count.
FP8 and NVFP4 can round weights and inputs together. In emulation the
search can also keep reference inputs, try NVFP4 weights with FP8 inputs,
or use per-token FP8 in Winding. Accelerated search restricts trials to
matching formats with tensor or block scaling.

A budget counts candidate evaluations. With a short budget the first
Qual trials target encoder stages 4–6 and then stage 6. Winding begins
with FC2 in the last two blocks and then all MLPs. A third trial applies
SmoothQuant with alpha 0.5 to the initial plan. Larger budgets explore
isolated layers, jointly test combinations, drop lower-priority layers
and try local precision changes. The FP8 clipping proposals include
P99.9, P99.99 and a mean squared rounding error sweep over histogram
bin midpoints. Every proposal still needs an actual geometry evaluation.
A short search can miss a better allocation or stop before exploring
every option.

The memory score counts nominal weight bits for the calibrated layers.
A BF16 weight costs 16 bits, FP8 costs 8 and NVFP4 costs 4.5 including
one 8-bit scale per 16 weights. The compute proxy weights operation counts
by the wider operand's bit cost relative to 16. Both exclude the rest of
the network, layout, padding, copies, auxiliary buffers and conversion
overhead. They do not measure VRAM or wall time. Balanced gives memory
and compute equal weight. Quality ranks passing quantized profiles by the
lowest penalty. A joint geometry failure disqualifies the combination
even when each isolated layer passed.

## Native streams

Opt in for one invocation with the path to a validated JSON profile. The
normal worker remains unchanged when the variable is unset. The CLI also
accepts `--precision-profile FILE` on `fibres` and `winding`. For CPU Winding
set `SPREZZATURA_NN_PRECISION=bf16` with either method.

```sh
SPREZZATURA_NN_PRECISION_PROFILE="$PWD/qual-profile.json" \
  sprezzatura fibres --config fibres.json --checkpoint checkpoint_final.pth --device cpu --output new-fibres
SPREZZATURA_NN_PRECISION_PROFILE="$PWD/winding-profile.json" SPREZZATURA_NN_PRECISION=bf16 \
  sprezzatura winding --config winding.json --checkpoint wsm_v2_ckpt_025000.pt --device cpu --output new-plan
```

Use the native worker built with this version of the coordinator. Each invocation
takes one device, batch size one, channel-first BF16 storage and the exact
validated checkpoint, device and side. For Winding, use scaled input and ensure
that every non-air padded window matches the calibrated side. For
Qual, the border must match as well. The workflow passes the digest of the
profile bytes to the Qual worker and records it in the receipt. Winding
incorporates the digest in its device and implementation identities. A profile
change invalidates the identity. Only use trusted profiles. The validated status
is a local assertion, not a digital signature.

When the profile contains an adaptive policy, the worker evaluates one risk
score per window. Qual uses mean 4p(1−p) over the two core probability maps.
Winding uses mean twice the absolute distance from the nearest integer phase
inside the core band. Empty bands score one. The worker rounds to six decimal
places and retries in native BF16 at or above the calibrated threshold. A null
threshold retries every window. It reports retries on standard error and loads
a separate reference model on the first retry. Reserve memory for both models.
A rejected configuration stops the stream. Without a policy, the profile is
fixed for the run. The surface-maps diagnostic accepts only fixed profiles.

## Packed CUDA execution

Build with `WF_CUDA=ON`, cuDNN 9 and CUDA 12.8 or newer, including
cuBLASLt. Set the target SM for the deployment device. Try `nn-quant-cuda`
on that device before benchmarking. CTest reports a skip when the GPU,
driver, toolkit or requested cuBLASLt plan is unavailable. This test exercises
two layouts, partial tiles, bias, repeated calls, BF16 filter restoration,
zero input and FP8 strided 3D convolutions. On Blackwell it also checks NVFP4 linear
projections. It compares to the CPU quantize/dequantize calculation at
a relative L2 tolerance of 0.015. Passing it does not establish geometry
agreement on the scroll.

Acceleration is opt-in. On profile installation, each eligible operation
packs its smoothed weights once. Both packed and BF16 weights must fit at
startup. After the first successful packed dispatch of a layer, the worker
copies its emulated BF16 filter to host memory once, then releases the
device copy. A later unsupported shape restores those bytes on demand.
The next successful packed dispatch releases the restored copy again.
Measure peak and steady-state VRAM separately.

The worker caches up to four cuBLASLt plans per packed layer, keyed by
the padded tile size. Each plan retains its activation scale buffer.
Plans of the same backend can reuse equal-size scale buffers because
the kernels run sequentially on the default stream. The backend uses
the following dispatch rules.

| Operand pair | Supported shape | Minimum device |
| --- | --- | --- |
| FP8 E4M3 | Non-transposed Conv3D or linear, K multiple of 16 | SM 89 |
| NVFP4 E2M1 | Unit-stride 1×1×1 or linear, K multiple of 32 | SM 100 |

Both paths require output channels divisible by eight, tensor activation
scales and a cuBLASLt plan for the actual device. K counts input channels
times kernel taps. Other formats, unsupported shapes and missing plans
use emulation. Check the accelerated operation counters. Execution errors
propagate to the caller.

The worker divides the input by the smoothing vector on device. The
activation maximum covers the input batch, before padding and tiling.
FP8 uses one weight scale per output channel. NVFP4 stores one E4M3
factor per group of 16 consecutive reduction channels in cuBLASLt
128×4 tiles. The worker lowers at most 8192 output positions at a time.
It uses FP32 accumulation and a BF16 product, restores scales and adds
the bias. A second rounding and different summation order can change the
result relative to emulation. Validate on the actual deployment GPU with
the same batch size, layout and acceleration settings.

## Replay paired native workflows

This optional check uses a trusted native coordinator and worker built from the
same sources. Supply a profile that passed independent validation. Use a
new output directory and a small immutable CT crop saved as a uint8 NPY.
The plan resolves the CT, checkpoint and winding plan from its own parent.

```sh
python tools/repo/quant_replay.py --binary build/cpp/sprezzatura \
  --worker build/cpp/sprezzatura-nn --profile study/profile.json \
  --plan replay.json --output comparison
```

A minimal Qual replay plan uses the [native fibre stream](native-fibres.md).

```json
{
  "checkpoint": "checkpoint_final.pth",
  "ct": "crop.npy",
  "stream": {"spacing_xyz": [7.91, 7.91, 7.91], "pair_lags_um": [80, 160]}
}
```

Add a native `recipe` object to run the field solver and surface stages after
tracing. Each arm then requires nonempty [same-fibre pairs](native-fibre-pairs.md).
The driver supplies the fibre pair path, sample pitch and CT. Set the physical
source origin in `recipe.fibres.origin_um` for a displaced crop.

For Winding, supply a [window plan](native-winding.md) and a matching
[native import recipe](native-winding-import.md). The following example
assumes a 32³ crop, unit reduction and an isolevel supported by both solutions.
Replace those values with the geometry of the actual scan. Additional data
paths inside the recipe must be absolute and immutable.

```json
{
  "checkpoint": "wsm_v2_ckpt_025000.pt",
  "ct": "crop.npy",
  "stream": {"readers": 1, "writers": 1},
  "winding_plan": "PLAN.json",
  "recipe": {
    "schema": "sprezzatura-native-v1",
    "frame": "local",
    "calibration": "7.91 um sample spacing",
    "sheet_step": 1,
    "grid": {"shape_zyx": [32, 32, 32], "spacing_xyz": [7.91, 7.91, 7.91]},
    "surface": {"level": 0.05, "width": 64, "height": 64, "offsets_um": [0]}
  }
}
```

Both runs use batch size one. Only the second receives the profile. The
driver verifies the stream identity and runs native verification on each
reconstruction. Use indexed LSCM or SLIM output with the same frame and
raster dimensions. A changed parameterization can change paired pixel
distances even on identical surfaces. Inspect the sampled Hausdorff
distance and the UV diagnostics as well.

The output includes argument arrays, logs, digests and `comparison.json`.
Only a passing replay with a reconstruction emits `deployment-profile.json`.
It preserves the exact tested bytes. Use this file for deployment. The worker
also accepts window-validated study profiles so that replay itself can run.
A failed replay does not revoke the study file.
Exit status 2 indicates a geometry rejection. A failed or incomplete
workflow keeps its logs and produces no passing report. The default Qual
limits allow 0.5% lost trace length, 1% excess trace count and one sample
at the symmetric nearest-point 95th percentile in each family. Excess
count is a proxy for fragmentation. The reconstruction gates use 0.995
support and raster Dice, 0.1% level changes on shared observed voxels,
0.005 turns mean absolute field error, 1 µm distance and 1% relative
area change. Changes in Euler characteristic or increases in nonmanifold
edges, degenerate triangles or negative UV orientations also fail.
Override numeric thresholds in the plan's `limits` object using keys
from `quant_replay.LIMITS`. These checks cannot certify individual sheet
correspondence. Review suspected sheet jumps against the CT.

## CPU pilot on PHercParis4

The two 256-window cohorts were downloaded and verified. The following
inference studies used only three windows each, one per split. They used the
published checkpoints, four CPU threads and three joint trials. Each result
measures agreement with the native BF16 reference on one held-out crop.

* Qual at 64³ selected FP8 weights and inputs in encoder stage 6. Family Dice
  was 0.999404 and 0.999683. Ridge counts changed from 294 to 292 and from
  201 to 202. The first change exceeded 0.5% and the risk score missed it.
  The adaptive profile was rejected.
* Winding at 32³ with adaptive retry obtained raw Dice 0.998433 and zero
  level changes in 1,276 reference voxels. The only validation window
  triggered a retry, exceeding the 25% budget. The profile was rejected.
* A separate fixed Winding study used central 32³ crops of zero-based entries
  27, 155 and 219 in the 192³ cohort with a sensitivity budget of zero.
  Only the FC2 projections of blocks 8 and 9 used FP8 weights and inputs.
  SmoothQuant with alpha 0.5 passed selection where the unsmoothed pair failed.
  Held-out Dice was 0.998668, phase MAE 0.000391 turns, median axis error
  0.04062° and zero of 751 band voxels changed level. This passed the
  window limits. It does not establish full-volume performance.
* A diagnostic NVFP4 ablation kept those two projections and smoothing
  factors, switching both operands. It passed on the search crop with Dice
  0.996983. On a fresh central 32³ crop at index 220 it failed with Dice
  0.994717 and 2 of 1,328 changed levels (0.151%). This separate crop
  cannot support a direct FP8 versus NVFP4 ranking.

The fixed FP8 profile also ran on the central 32³ crop from chunk
`42/25/26` through the native stream, solver, surface extraction, flattening,
rendering and verification. BF16 failed flattening at levels 0.05 and 3.
Level 4 was chosen using BF16 only. Both arms verified there. The mesh had
44 vertices and 40 faces in each arm. Of 18,460 shared field samples,
38 changed level (0.206%). Raster Dice was 0.970909 on a 64² grid.
Both metrics failed. A separate Qual forced-retry fixture yielded no
reference traces and could not establish agreement. No pilot profile is
recommended for deployment. CUDA execution remains unverified.
