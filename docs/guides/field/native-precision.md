# Calibrate and validate a native precision profile

Historical procedure. The worker rejects the retired winding digests.
Normal inference accepts [pinned Qual V2](native-networks.md#qual-v2). Keep these examples for interpreting archived
[benchmark](native-quant-bench.md) results.

The profile workflow adds named
layer selection, SmoothQuant, independent geometric validation and optional
window retries. The offline C++20 program `quant-offline` fits adapters,
searches layer profiles, evaluates geometry and audits retries. Its `dataset`,
`pipeline`, `surface` and `replay` commands run the studies described below.

## Build the offline tools

Use a POSIX system with `posix_spawn_file_actions_addchdir_np`, OpenSSL,
zlib, LAPACKE, libcurl 7.85 or later, Blosc and nlohmann-json 3.10 or later.
Tests require Bash and jq. LAPACKE supplies the linear solve and SVD.
The offline tools use nlohmann-json for the mutable study records.
The worker keeps its own profile reader. These tools have a separate build
and do not enter the worker package.

```sh
cmake -S tools/repo/quant -B build/quant -DCMAKE_BUILD_TYPE=Release
cmake --build build/quant --parallel 1
ctest --test-dir build/quant --output-on-failure
export SPREZZATURA_QUANT_OFFLINE="$PWD/build/quant/quant-offline"
```

The examples use `SPREZZATURA_QUANT_OFFLINE` for the executable path.
A study binds its SHA-256 under `code.quant-offline`. Replay records
`sha256.offline`, matches the study pin when present and checks the executable
again before it publishes the profile.
Provide the trusted `SPREZZATURA_NN_CHECKPOINT_SHA256` independently for
workers that require it. Keep the same pin across both arms and resume.
When you change from the historical Python tools, select a new study directory.

Use `quant-offline geometry KIND REFERENCE CANDIDATE` for two native exports
in the same spatial frame. Select `fibres`, `field`, `mesh`, `uv` or `grid`.

The [native array reader](../../ref/native-arrays.md) controls NPY and NPZ
input limits. Use `quant-offline distill PROFILE TEACHER STUDENT [RANK [STEPS]]`
with a base profile in worker JSON format and paired native float32 NCZYX
calibration maps. The output is the `output_adapter` object. The layer digest
uses the number tokens in the profile. When you attach the adapter, keep these tokens.

`quant-offline search` reads one JSON line with `calibration` and the study
options (`formats`, `objective`, `budget`, `native_only`, `sensitivity`,
`sensitivity_history`, `reference_ms`, `baseline_ms`, `alphas`, `clips`).
For each `{"evaluate": layers}` line, supply one JSON line with the measured
`passed` and `penalty` and any timing or retry fields. The final line includes
`layers` and `history`. Only a measured passing trial can populate `layers`.
The driver keeps the best supported rejection separately for diagnosis.

`quant-offline evaluate` reads one JSON line with `model`, `side`, `border`,
`reference` and `candidate`. Supply the two file paths in native float32
NCZYX order. Each window has two channels for Qual or five for Winding.
Qual also needs a `worker` path. The optional `device` defaults to `cpu`.

Use `limits` to override named thresholds. The output contains one row per
window. Pass these rows as `{"rows": [...]}` to `quant-offline fit-policy`.
Use `quant-offline audit` with `policy` and held-out `rows` to count missed
failures and retries before substitution.

## Run a study

Build the [native workers](native-networks.md) with `WF_NN=ON` and
`WF_WORKFLOW=ON`. Do not mix binaries from different builds. Run from
the repository root. Keep the checkpoints, staged maps and output outside Git.

```sh
cmake --build build/cpp --target sprezzatura sprezzatura-nn sprezzatura-nn-quant
"$SPREZZATURA_QUANT_OFFLINE" dataset /tmp/qual-ct --side 64 --pilot
"$SPREZZATURA_QUANT_OFFLINE" pipeline run --model qual \
  --binary build/cpp/sprezzatura-nn-quant --checkpoint checkpoint_final.pth \
  --dataset /tmp/qual-ct/manifest.json --output /tmp/qual-study \
  --sensitivity-budget 1 --budget 3 --adaptive
"$SPREZZATURA_QUANT_OFFLINE" dataset /tmp/winding-ct --side 32 --pilot
"$SPREZZATURA_QUANT_OFFLINE" pipeline run --model winding \
  --binary build/cpp/sprezzatura-nn-quant --checkpoint wsm_v2_ckpt_025000.pt \
  --dataset /tmp/winding-ct/manifest.json --output /tmp/winding-study \
  --sensitivity-budget 1 --budget 3
```

The pilot exercises the protocol. A single held-out crop cannot qualify a model.

For larger studies use the full manifests below. Use side 128 for Qual and
192 for Winding. Set the border to match the intended core. Qual requires an
even border of at least eight. Start with an explicit budget.

The default
sensitivity sweep can require hundreds of whole-model passes. Allow space
for the raw cubes, both reference splits and a temporary trial. For Winding
at 192³ with 64 windows per evaluation split, each set of five float32 maps
occupies about 8.44 GiB. Calibration temporarily writes 16.88 GiB for 128 windows.

Replace `run` with a single stage to work in steps using the same arguments.

| Stage | Evidence |
| --- | --- |
| `calibrate` | Per-channel input and weight maxima, activation histograms, RMS, tensor dimensions, MAC counts and synchronized BF16 layer times in `calibration.json` |
| `sensitivity` | Individual geometry scores and trial formats in `sensitivity.json` |
| `optimize` | Joint scores in `search.json` and the selected rule set in `candidate.json` |
| `validate` | One held-out comparison, retry audit, `validation.json` and a window-validated or rejected `profile.json` |

The driver checks file digests, locks the output directory while running,
caches complete scores and binds the holdout to the chosen candidate.
On resume, the driver checks the SHA-256 of each reused score and verifies
that the window verdicts agree with the recorded violations. Repeating
`validate` must reproduce the saved validation report.

Keep `sensitivity-digest.json` with `sensitivity.json`. Before it ranks the
layers, `optimize` checks the recorded SHA-256 hashes of the sweep and calibration.
Do not start a new study on a previously inspected validation region to tune
its score. If no plan passes search, the least-penalized tested plan is reported
for diagnosis and remains rejected. A successful command means the study ran.

Before you use the result, read `status`. The native streams accept only
`validated` profiles. BF16 remains the default without a profile.

Select `--objective quality|memory|throughput|balanced|experimental|speed-quality` and
`--formats fp8,nvfp4`. Experimental uses balanced scoring. Include
`--device cuda:0` for CUDA. Add `--accelerate` for packed dispatch and measured
forward times. This mode excludes unequal operand formats and rejects trials
with missing packed calls.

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
| Qual | Per-family Dice ≥ 0.995, probability MAE ≤ 0.001, node-count change and fraction unmatched ≤ 0.5% each. Median nearest displacement ≤ 0.1 sample and median axis angle ≤ 0.5° |
| Winding | Band Dice ≥ 0.995, phase MAE ≤ 0.005 turns, level changes ≤ 0.1%. Median axis angle ≤ 0.5°, P95 ≤ 2° and new adjacent half-turn discontinuities ≤ 0.1% |

Qual pairs mutual nearest neighbours within half a sample. Missing and
extra nodes can cancel in the total count. Winding retains the original
core checks at probability 0.5. It also checks the full cube and its rim at
probability 0.2, including a gradient MAE limit of 0.005 turns per sample.

The report separates rounded level changes, differences exceeding half
a turn and changes of side at the extracted isolevel. The full support
is a pre-solver approximation. Real support depends on the blended probability,
invalid samples and a nonzero gradient.

Set limits before search, for example `--limit max_level_change=0.001`.
Run `quant-offline defaults qual` or `quant-offline defaults winding` to list each key. The raw penalty
is the maximum ratio of observed error to allowed error. Empty masks
leave some metrics undefined. Include foreground-rich regions and examine
per-window counts. A phase rounding change alone cannot establish a jump
between sheets.

With `--adaptive`, fit the risk cutoff only on search windows. The driver
counts a retry as a BF16 result. A profile fails if any bad window bypasses
the retry, if none use the candidate, or if retries exceed `--max-retry`
(default 0.25) on either split. The audit reports raw failures separately.
No observed failures means the empirical false-negative rate is undefined.

Before deployment, measure end-to-end latency. Examine the actual retry path.


## Build disjoint CT cohorts

These commands use the public [PHercParis4 Scroll1A scan](https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/volumes_zarr_standardized/54keV_7.91um_Scroll1A.zarr/0/) at 7.91 µm.
Follow the [data terms](https://dl.ash2txt.org/LICENSE.txt). Keep raw data and manifests outside Git.
The downloader uses HTTPS and the Blosc C library. Verification runs locally.

```sh
"$SPREZZATURA_QUANT_OFFLINE" dataset /tmp/quant-pilot --pilot --side 64
"$SPREZZATURA_QUANT_OFFLINE" dataset /tmp/quant-qual --side 128
"$SPREZZATURA_QUANT_OFFLINE" dataset /tmp/quant-winding --side 192
"$SPREZZATURA_QUANT_OFFLINE" dataset /tmp/quant-qual/manifest.json --verify
```

Select new directories. A complete build needs 512 MiB for 128³ crops and 1,728 MiB for 192³ crops, plus manifests.
Only a successful build publishes `manifest.json`. The downloader uses a fixed grid of 256 disjoint regions.
Z chunk bands 34 and 48 supply 128 calibration cubes, 62 supplies 64 search cubes and 76 supplies 64 validation cubes.
Crops at different sizes from the same grid site stay in the same split.

The three-window pilot uses separate regions at Z chunks 58, 44 and 72, respectively.
The grid samples scan locations. It has no verified anatomical labels.
Keep the validation split out of calibration, threshold selection and search.

For a labelled cohort, pass `--regions regions.json` with a JSON array.
For each element, set these values.

* Set `volume` to `PHercParis4-Scroll1A-7.91um`.
* Set `source` to the scan URL above. Include the final slash.
* Set `origin_zyx` to the inclusive corner in level-zero voxel indices.
* Set `split` to `calibration`, `search` or `validation`.
* If you know the label, supply `label` as a nonempty string.

The builder preserves labels and rejects overlaps, missing splits, duplicate payloads and out-of-bounds crops.
For other scans, prepare a trusted local `sprezzatura-ct-v1` manifest with the same fields,
a common `side` and a `windows` list. Include each file's `sha256` and `path` relative to the manifest.

Use a stable volume identifier across all regions of one scan.
A cube holds unsigned bytes in ZYX order with X contiguous. The loader verifies size and digest on each load.
Hashes detect changes against the saved manifest. They do not authenticate the upstream scan.

## Search by BF16 layer time

Select `--objective speed-quality` to maximize speed subject to **all** the
existing geometry gates. A lower worst normalized error breaks speed ties.
Leave BF16 enabled when the study selects no feasible profile. For example,
run the following commands with disjoint CT manifests and new output paths.

```sh
"$SPREZZATURA_QUANT_OFFLINE" pipeline run --model winding \
  --binary build/cpp/sprezzatura-nn-quant --checkpoint wsm_v2_ckpt_025000.pt \
  --dataset /tmp/winding-ct/manifest.json --output /tmp/winding-cost \
  --objective speed-quality --formats fp8,nvfp4 --sensitivity-budget 0 --budget 18
"$SPREZZATURA_QUANT_OFFLINE" pipeline run --model qual \
  --binary build/cpp/sprezzatura-nn-quant --checkpoint checkpoint_final.pth \
  --dataset /tmp/qual-ct/manifest.json --output /tmp/qual-cost \
  --objective speed-quality --formats fp8 --sensitivity-budget 0 --budget 14
```

Calibration times 74 Qual and 77 Winding operations. The Winding inventory
contains 17 embedding convolutions, 40 transformer projections and 20 decoder
convolutions. The output heads and FP32 refinement keep their original
precision. The legacy Winding benchmark and other search objectives still
target the original 30 projections.

Each BF16 layer runs once to warm up, then three times on the first
calibration input. The first window contributes their median. Each further
window contributes one sample. The layer cost `cost_ms` is the median across
windows.

Device synchronization brackets the operation. Activation download
and histogram updates are outside the timer. The first calibration pass
therefore takes extra time. The reference for speed is a separate full BF16
forward on the corresponding split.

The planner considers matching weight and activation formats. It checks
packed matrix dimensions and gives NVFP4 credit only for pointwise products.

For each operation with `r` output positions, round up to complete tiles of
`min(8192, 128 * ceil(r / 128))` positions, yielding `p` padded positions.
Assume a compute ratio `k` of 2 for FP8 or 4 for NVFP4. Rank operations by
positive estimated milliseconds saved, `cost_ms * (1 - p / (k * r))`.

Set `T` to the larger of the BF16 forward time and the sum of layer medians
to handle synchronization overhead. With total estimated savings `S` and
retry fraction `f`, the modeled speedup is `1 / (1 - S / T + f)`.
This scenario omits packing, scale reductions, scatter and bandwidth
constraints. CPU timings describe the local reference backend. They cannot
predict the GPU cost distribution. Repeat calibration at the intended size
and on the intended device.

With no preliminary sensitivity sweep, trials start with the smallest
prefixes of this ranking that reach 1.25×, 1.5× and 1.8×, when reachable.
The search also tests maximum coverage. With both formats enabled, it
tries FP8 first and then a mixed plan. Isolated probes, SmoothQuant, removal
of failing layers and joint retests follow.

With preliminary probes, the
first trial rechecks a promising passing singleton. No target relaxes a
geometry gate. Every profile receives a joint evaluation before selection.

Read `frontier.json` alongside `search.json`. It reports zero-based trial
indices, the non-dominated speed and error points and the lowest penalty
at or above each target. A null entry means no trial reached that speed.
Rejected points remain visible for diagnosis. Before you evaluate the results,
examine `passed`. Only the selected profile reaches the locked holdout.

For packed measurements use a new study with `--device cuda:0 --accelerate`.
Exclude the first time measurement for each arm.
Compare the median forward times on the same split. A single-window split runs an extra warmup in each
process.

Every selected layer must dispatch a packed product on each
scored window. The speed objective rejects a slowdown or tie on either
split. An adaptive retry adds estimated BF16 work to the measured forward
time. Measure the full production stream separately.

## Other search objectives

Each trial uses a fixed profile across all search cubes. An omitted layer
retains its reference settings. Calibrate input-channel maxima on the
calibration split. The search can multiply each weight channel by
`max(abs(X))^alpha / max(abs(W))^(1-alpha)` and divide its input by the
same factor before rounding. Zero channels keep unit scale. The diagonal
is bounded between 1/4096 and 4096.

The optional sensitivity sweep changes one layer at a time. Each format starts
with the last two Winding FC2 projections when present. Other probes
follow descending multiply-accumulate count.
FP8 and NVFP4 can round weights and inputs together. In emulation the
search can also keep reference inputs, try NVFP4 weights with FP8 inputs,
or use per-token FP8 in Winding. Accelerated search restricts trials to
matching formats with tensor or block scaling.

A budget counts candidate evaluations. With a short budget the first
Qual trials target encoder stages 4–6 and then stage 6. Winding begins
with FC2 in the last two blocks and then all MLPs. A third trial applies
SmoothQuant with alpha 0.5 to the initial plan.

Larger budgets explore
isolated layers, jointly test combinations, drop lower-priority layers
and try local precision changes. The FP8 clipping proposals include
P99.9, P99.99 and a mean squared rounding error sweep over histogram
bin midpoints. Every proposal still needs an actual geometry evaluation.
A short search can miss a better allocation or stop before it examines all
options.

The memory score counts nominal weight bits for the calibrated layers.
A BF16 weight costs 16 bits, FP8 costs 8 and NVFP4 costs 4.5 including
one 8-bit scale per 16 weights. The compute proxy weights operation counts
by the wider operand's bit cost relative to 16. Both exclude the rest of
the network, layout, padding, copies, auxiliary buffers and conversion
overhead.

They do not measure VRAM or wall time. Balanced gives memory
and compute equal weight. Quality ranks passing quantized profiles by the
lowest penalty. A joint geometry failure disqualifies the combination
even when each isolated layer passed.

## Precision and geometry controls

CPU studies use `fp32_qdq` by default. The reference convolution accepts
the FP32 result of rescaling and simulated operand rounding directly. The
layer still rounds its output as usual. Use `--legacy-qdq` to reproduce the
earlier BF16 upload. Existing profiles without the flag keep the old path.

When both operands are unquantized, the new path cancels the two diagonal
transforms analytically. For a selected smoothed CPU plan the driver compares
the control against BF16 on the search split and records exact agreement in
`search-control.json`. This checks the identity path only. Measure each
quantized configuration separately.

The search tries continuous scales, nearest powers of two and protected
reduction channels. The protection order uses the product of the input and
weight maxima from the calibration split. The first two budgets protect
up to 1/64 and 1/16 of channels. The emulator excludes those channels from
scale estimation, keeps their positions in 16-value blocks and restores
their reference operands. Packed dispatch cannot use protected channels.

Before you run the Winding study, select these options.

| Option | Effect and cost |
| --- | --- |
| `--overlap-power 2` | Square the native feather to prefer the center of overlapping tiles. The default is 1. Replay requires measured overlap between non-air windows. Incompatible with adaptive retry. |
| `--reference-border 8` | Replace the outer eight samples on each face of all five maps from BF16 before you calculate gradients. The worker needs a full-sized window and a second network pass. |
| `--protect-phase` | Use BF16 phase throughout the window. Shares the same extra pass with border protection. |
| `--distill` | Fit a bounded rank-one residual on paired calibration maps. Requires additional storage for the calibration teacher and a student pass for each candidate. |
| `--coordinator build/cpp/sprezzatura --reconstruction-plan plan.json` | Score the specified windows through the native solver, meshing, flattening, rasterization and verification. |

Use `--objective quality` or `--objective experimental` for dual-pass studies.
The driver reuses paired reference maps and flags the extra pass in the timing
record. The nominal memory and compute scores exclude the BF16 model and
its second pass. Neither a dual pass nor an adaptive retry is free. The native
stream reports both counts separately.

Use the paired driver for dual-pass
profiles. The raw benchmark executable accepts single-pass maps only.

The optional adapter updates only two small quantized factors with 16
straight-through steps. The original backbone and heads stay frozen. Features
include phase, band logit and distance to the border. Corrections are bounded
to 0.02 logit units and 0.005 turns.

The worker checks the layer digest,
checkpoint, device and operand precision. CUDA uses a host round trip for
the adapter. Unless the metrics improve on held-out data, keep this option off.

### Include a reconstruction in search

Key the JSON object by the raw cube SHA-256 from the dataset. Supply a
`recipe` matching the single-window Winding example below and `tile_sign`
of 1 or −1 from the BF16 reference. Omit CT and tile paths. For example,
generate a plan from a preselected search row and its reference recipe.

```sh
jq --slurpfile recipe reference/recipe.json '
  first(.windows[] | select(.split=="search")) as $row |
  {($row.sha256): {recipe: ($recipe[0] | del(.ct,.winding_manifest)), tile_sign: -1}}
' study-ct/manifest.json >plan.json
```

The driver hashes the same CT bytes it exports for reconstruction.
Use isotropic spacing, unit reduction and fixed geometry. The driver refuses
calibration rows. Only listed search or validation rows receive this extra
check.

A failed BF16 reference stops the study. A candidate failure rejects
that trial. The driver approximates single-tile export in C++ and uses a
fixed gauge. Review actual stream synchronization, tile reduction, adaptive
counts and coupled overlaps with native replay before deployment. An
unchanged isolevel classification can coexist with a changed UV raster.

## Native streams

Opt in for one invocation with the path to a validated JSON profile. The
normal worker remains unchanged when the variable is unset. The CLI and
command SDKs accept `--precision-profile FILE` on `fibres` and `winding`.

Python uses `precision_profile=path`. The explicit file takes precedence
over the inherited variable in the provider and its identity probe. The
coordinator leaves the caller's environment unchanged. Winding requires
the provider to attest the file digest for each device. For CPU Winding
set `SPREZZATURA_NN_PRECISION=bf16` with either method.

```sh
SPREZZATURA_NN_PRECISION_PROFILE="$PWD/qual-profile.json" \
  sprezzatura fibres --config fibres.json --checkpoint checkpoint_final.pth --device cpu --output new-fibres
SPREZZATURA_NN_PRECISION_PROFILE="$PWD/winding-profile.json" SPREZZATURA_NN_PRECISION=bf16 \
  sprezzatura winding --config winding.json --checkpoint wsm_v2_ckpt_025000.pt --device cpu --output new-plan
```

Use the native worker built with this version of the coordinator. Each invocation
takes one device, batch size one, channel-first BF16 storage and the exact
validated checkpoint, device and side. For Winding, match both the calibrated
[input scale](winding-input.md) and the padded side on each non-air window.

The default is `scaled`. A legacy profile without a top-level `surface_input`
also means `scaled`, even if it captured a different environment setting.
Only raw Winding uses `sprezzatura-precision-v2`. Older workers reject that
schema.

Calibration, adapter, profile, worker and replay must agree. For
Qual, the border must match as well. The workflow passes the digest of the
profile bytes to the Qual worker and records it in the receipt. Winding
incorporates the digest in its device and implementation identities.

A profile
change invalidates the identity. Only use trusted profiles. The validated status
is a local assertion, not a digital signature.

When the profile contains an adaptive policy, the worker evaluates one risk
score per window. New Qual policies use the [local ridge margins](native-ridge.md)
of winning and losing candidates. The underlying inequalities and quadratic
fit remain unchanged. New Winding policies count logits within 0.0625 of
the 0.2 probability cutoff and supported phases within 0.02 turns of a
rounding boundary.

Divide their sum by the supported voxel count and
cap at one. An empty band scores one. Profiles without a named metric
keep their legacy risk formula. The worker rounds to six decimal
places and retries in native BF16 at or above the calibrated threshold.

A null
threshold retries each window. It reports retries on standard error and loads
a separate reference model on the first retry. Reserve memory for both models.

A rejected configuration stops the stream. Without a policy, the profile is
fixed for the run. The surface-maps diagnostic accepts fixed single-pass profiles only.

## Packed CUDA execution

Build with `WF_CUDA=ON`, cuDNN 9 and CUDA 12.8 or newer, including
cuBLASLt. Set the target SM for the deployment device. Try `nn-quant-cuda`
on that device before you run the benchmark. CTest reports a skip when the GPU,
driver, toolkit or requested cuBLASLt plan is unavailable.

This test exercises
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
use emulation. Examine the accelerated operation counters. Execution errors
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
"$SPREZZATURA_QUANT_OFFLINE" replay --binary build/cpp/sprezzatura \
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

For a paged Winding plan, keep the indexed `windows-0.json`, `windows-1.json`
and subsequent pages beside `PLAN.json`. The driver checks page lengths and
SHA-256 hashes, copies each page into both runs and checks the input and
staged hashes again after reconstruction.

Both runs use batch size one. Only the second receives the profile. The
driver verifies the stream identity and runs native verification on each
reconstruction. Use indexed LSCM or SLIM output with the same frame and
raster dimensions. A changed parameterization can change paired pixel
distances even on identical surfaces. Examine the sampled Hausdorff
distance and the UV diagnostics as well.

The output includes argument arrays, logs, digests and `comparison.json`.
Only a passing replay with a reconstruction emits `deployment-profile.json`.
Use this file for deployment. It preserves the exact tested bytes.
For these runs, replay verifies the deployed profile before it publishes
`comparison.json`. If publication fails, replay preserves existing files.

The worker also accepts window-validated study profiles so that replay itself can run.
A failed replay does not revoke the study file.
Replay returns 1 for an operational error, such as a checksum mismatch,
and 2 for a completed comparison that fails the acceptance criteria.
A failed or incomplete workflow keeps its logs and produces no passing report.

The default Qual limits allow 0.5% lost trace length, 1% excess trace count and one sample
at the symmetric nearest-point 95th percentile in each family. Excess
count is a proxy for fragmentation. The reconstruction limits are 0.995 for support and raster Dice and 0.1% for level changes on shared observed voxels.

Other limits are 0.005 turns for mean absolute field error, 1 µm for distance and 1% for relative area change. Changes in Euler characteristic or increases in nonmanifold
edges, degenerate triangles or negative UV orientations also fail.
Override numeric thresholds in the plan's `limits` object using keys
from `tools/repo/quant/replay.cpp`. These checks cannot certify individual sheet
correspondence. Review suspected sheet jumps against the CT.

Replay checks actual worker retry counts. All-retry runs, retry budget
overruns, unverified overlap and missing protection passes prevent export.
Trace checks include broken and merged links. Reconstruction also reports
the change in local UV area distortion and rejects differences above half
a turn on shared support.

## Original CPU pilot on PHercParis4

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
* A separate fixed Winding study used central 32³ crops of zero-based entries 27, 155 and 219 in the 192³ cohort.
  The sensitivity budget was zero.
  Only the FC2 projections of blocks 8 and 9 used FP8 weights and inputs.
  SmoothQuant with alpha 0.5 passed selection where the unsmoothed pair failed.

    Held-out Dice was 0.998668, phase MAE 0.000391 turns, median axis error
    0.04062° and zero of 751 band voxels changed level. This passed the
    window limits. It does not establish full-volume performance.
* A diagnostic NVFP4 ablation kept those two projections and smoothing
  factors, switching both operands. It passed on the search crop with Dice
  0.996983. On a new central 32³ crop at index 220 it failed with Dice
  0.994717 and 2 of 1,328 changed levels (0.151%). This separate crop
  cannot support a direct FP8 versus NVFP4 ranking.

The fixed FP8 profile also ran on the central 32³ crop from chunk
`42/25/26` through the native stream, solver, surface extraction, flattening,
rendering and verification. BF16 failed flattening at levels 0.05 and 3.
Level 4 was chosen using BF16 only. Both arms verified there.

The mesh had
44 vertices and 40 faces in each arm. Of 18,460 shared field samples,
38 changed level (0.206%). Raster Dice was 0.970909 on a 64² grid.

Both metrics failed. A separate Qual forced-retry fixture yielded no
reference traces and did not establish agreement. No pilot profile is
recommended for deployment. CUDA execution remains unverified.

## Corrective CPU trials on PHercParis4

Use the pinned checkpoints and the same BF16 reference within each
comparison. The following measurements use GCC with `-O3 -march=native`.

The new Winding study uses central 32³ crops of the 192³ cohort. Calibration
uses zero-based entries 25 and 26, search 153 and 154, and validation 217
and 218. Use `--sensitivity-budget 0 --budget 4 --objective quality --formats fp8`
with border 8. The fourth proposal, smoothed FC2 in block 9, passed search.
Its folded control matched BF16 byte for byte. Validation rejected the
proposal on core Dice in one window and level changes in the other.

The table uses the 42,335 BF16 samples at probability 0.2 or higher on
the two validation windows. All results are before adaptive retry.
A crossing is a change of rounded phase. The first, third and fourth
rows are diagnostic comparisons using the initial calibration at entry 27.
Those comparisons share validation data with the search study. Future
selection requires a new holdout.

| Winding configuration | Crossings | Phase MAE in turns |
| --- | ---: | ---: |
| Original FP8 blocks 8 and 9 with SmoothQuant | 94 | 0.002494 |
| New search selection, block 9 | 40 | 0.001129 |
| Block 9 with 216 of 3,456 input channels protected | 24 | 0.000982 |
| Same protection plus an eight-sample BF16 rim | 1 | 0.000069 |

The protected single-pass candidate failed the original core Dice limit
on entry 217 (0.993655). Its support mask differed at 136 samples,
down from 216. The dual pass preserved the same core error. Distilling
a rank-one residual on the original two-block predictions reduced
crossings from 94 to 92 while increasing MAE to 0.002503 turns.

Neither variant qualified. A separate diagnostic compared two windows
with 16 samples of overlap from entry 28. Squaring only the candidate's
feather increased support disagreements with the original BF16 blend from
26 to 376. Keep the original weighting.

The table below reuses the original 32³ replay at isolevel 4. The offline
map scorer runs the native reconstruction using a fixed sign of −1.
The original native comparison and offline scorer agreed on the original
crossing count and raster Dice. Field counts use the shared observed mask,
which varies with the profile.

| Configuration | Field crossings | Field MAE in turns | Raster Dice |
| --- | ---: | ---: | ---: |
| Original FP8 blocks 8 and 9 | 38 | 0.002286 | 0.970909 |
| FP32 operand staging on the same two FP8 projections | 50 | 0.003417 | 0.833948 |
| Same two projections with NVFP4 | 123 | 0.008183 | 0.651685 |
| FP8 block 9 with SmoothQuant | 30 | 0.001816 | 0.987433 |
| Same block with an eight-sample BF16 rim | 3 | 0.000293 | 0.991023 |
| Block 9 with protected channels, BF16 rim and BF16 phase | 2 | 0.000339 | 0.987433 |

The two-pass cases still failed mesh area, UV area and raster coverage.
The fewer crossings do not establish better physical sheet recovery.

Qual used a 64³ pilot window and central 64³ crops of entries 217 and 218
from the 128³ cohort. With the stage 6 FP8 profile, the original pilot
search window gave a margin threshold of 0.0502135. The three evaluation
scores were 0.122383, 0.059331 and 0.216773. The policy flagged both raw
failures and the passing window.

Three retries out of three exceed the
25% budget. The protected variant retained five input channels per
convolution. On the pilot it produced 293 and 202 nodes against 294 and 201.
Only 200 nodes of the second family matched. The unmatched fraction
exceeded 0.5%. Neither the isolated final convolution nor the full
stage with FP32 operand staging passed all three windows.

Keep BF16 as the default. The study provides agreement evidence on small
unlabelled crops. It does not qualify CUDA performance, memory savings,
whole-scroll geometry or a deployment profile.

## Cost-ranked CPU pilot on PHercParis4

The pilot used the pinned Qual V2 and Winding Surface V2 weights, four
CPU threads and the native GCC build with `-O3 -march=native`. The center
crops came from zero-based entries 29 for calibration, 158 for search,
and 221 and 222 for validation in the disjoint cohorts above. Winding
used 32³ crops from the 192³ cohort and Qual used 64³ from the 128³ cohort.
Both used an eight-sample border, the default limits and the budgets in
[the timing procedure](#search-by-bf16-layer-time). A separate run of
each BF16 search input produced byte-identical maps. Timings varied.

These comparisons measure agreement with the native BF16 reference.
The speed column uses the optimistic cost model on the **search** window.

The CPU runs quantize and dequantize operands. They cannot measure native
FP8 or NVFP4 throughput. The metric for Winding is the fraction of changed
rounded levels across the full support. The Qual metric is the larger of
the two unmatched node fractions. The decision also checks all other limits.

| Search profile | Modeled speed | Measured geometric error | Search |
| --- | ---: | ---: | --- |
| Winding, 15 FP8 layers | 1.250× | 4.970% | Failed |
| Winding, 65 FP8 layers | 1.289× | 8.915% | Failed |
| Winding, 13 FP8 and 2 NVFP4 layers | 1.252× | 16.384% | Failed |
| Winding, 16 FP8 and 53 NVFP4 layers | 1.474× | 31.511% | Failed |
| Winding, FP8 on `decoder.block_192.first` | 1.026× | 0.097% | Failed core limits |
| Qual, 9 FP8 layers | 1.252× | 2.920% | Failed |
| Qual, 20 FP8 layers | 1.504× | 4.461% | Failed |
| Qual, 35 FP8 layers | 1.797× | 7.435% | Failed |

All 18 Winding trials failed search. The least-penalized trial quantized
both operands of the first convolution in the full-resolution decoder
block. Core Dice was 0.990315 on the search crop. Its two held-out crops
had 10 changed levels among 28,040 full-support samples in total. In the
first crop, two of 1,161 core samples changed level (0.172%), above the
0.1% limit. A combined result for the windows hides this failure.

The same trial also used the earlier reconstruction at isolevel 4.
Levels changed in 43 of 18,470 shared field samples. Raster Dice was 0.754159. Mesh and UV Euler characteristics also changed.
The input maps had full-support Dice of 0.997731. The reconstruction
remains a diagnostic because the crop was used before this study.

One of 14 Qual trials passed the search gates. The selected profile
used FP8 weights and activations only for `decoder.stages.5.convs.0.conv`.

The search model estimated 1.039× speed with a worst unmatched fraction
of 0.227%. The worst unmatched fractions on the two reserved windows
were 4.651% and 1.600%. The limit was 0.5% per family per window.
On the first window the first family retained 43 nodes but only 41 matched.
The validation verdict was `rejected`.

No trial reaching the modeled 1.25× target met the existing geometry
limits in this pilot. The small unlabelled crops cannot establish
accuracy, production speed or VRAM use. Keep BF16 as the default.
