# Fiber9Q at 9 µm

**Decision. Keep the published BF16 route in production.** Fiber9Q is an
experimental fibre detector. It has a separate worker, model ID, checkpoint
format and experiment directory. No result changes the published Qual or
Winding hash lists. The [precision guide](native-precision.md) describes
the original benchmark. The [training module index](../../../tools/fiber9q/README.md)
lists the Python entry points and tests.

## Scope and acceptance

The primary constraint is geometry. A comparison MUST use the same
checkpoint in both precision modes, the same native build, device, window
order, shape and batch of one. Training comparisons also use the same
initialization, crops, augmentations, optimizer and update count. Window
averages MUST NOT override any failed gate.

| Requirement | Observable check | Evidence |
| --- | --- | --- |
| Preserve manual supervision | Reject changed source identities, reviewed masks without provenance, overlap between roles and an unguarded final split | `test_data.py`, `test_pipeline.py`, run `cohort.json` |
| Simulate both low precision operands | Compare encoded filters, activation rounding, scale restoration and gradients | `test_quant.py`, `test_quant_native.py`, `nn-quant-cuda` |
| Preserve the graph | Rebuild from config, check hashes, reject inconsistent topology, check logits for each export | `nn-fiber9`, `test_model.py`, `test_pipeline.py`, run `preflight/check.json` |
| Preserve supervision during transfer | Suppress harmful teacher gradients at known sites and use no teacher label on unknown sites | `test_losses.py` |
| Separate selection from validation | Measure layer costs, search isolated and joint profiles, check per-window drift, topology and seams | `test_search.py`, `test_geometry.py`, `test_stream.py`, variant `report.json` |
| Check the downstream products | Compare authenticated reconstructions and reject corrupt inputs | `test_downstream.py`, separate comparison report |

The model predicts fibre families. It does not predict absolute winding
phase. Apply phase and mesh controls to the downstream products when
available. The target speed ratios are 1.25, 1.50 and 1.80. They apply
only to matched native GPU trials that satisfy all geometric constraints.
No code in this study promotes a profile.

## Design

The main configuration has 6,920,368 FP32 master parameters, 107 operations
and 44 bias-free convolutions. The widths are 32, 64, 128 and 192. The
encoder depths are 1, 2, 3 and 3. Stride-two 3D convolutions reduce the
grid. Each residual block uses a dense 3³ spatial filter and two 1³
projections with a twofold expansion. The last group scale starts at
0.25. The decoder projects on the coarse grid before trilinear resize,
adds the fine skip and applies a residual block. This retains a direct
fine-grid path to the output and avoids a concatenation buffer. The
native graph releases each activation after its last consumer.

Full-resolution spatial filters have large arithmetic costs. For example,
one 32-to-32 3³ filter on a 64³ grid uses 7.25 billion multiply-adds.
That is a shape calculation. Actual ranking uses the synchronized BF16
operation times. The one-channel stem has an unaligned reduction dimension.
The final refinement filter, the stem and the joint geometric projection
have high sensitivity or low potential gain. The initial policy protects
these operations. Of the 44 convolutions, 42 can be probed in FP8.
Normalizations use double moments, FP32 channel coefficients, SiLU where
specified, and BF16 output by default. Residual sums and resize can keep
FP32 output. The last projection uses FP32 by default. Change the
`protect` list and the named operation policies in the JSON files. A
shape check still applies. See [an example](../../../tools/fiber9q/configs/fp8-example.json).

The caller supplies normalized CT. Convert each 9 µm uint8 window to
FP32, subtract its own mean and divide by the larger of its population
standard deviation and 10. Use NCDHW with spatial axes Z, Y and X.
The worker returns 16 raw FP32 logits per location, in channel planes.

| Zero-based channels | Decode |
| --- | --- |
| 0, 1, 2 | Softmax over these three channels only. Background, vertical, horizontal |
| 3 | Sigmoid for the centre |
| 4–6 | Normalize XYZ. Axes have sign symmetry |
| 7–9 | Apply 0.5 times tanh for the local XYZ position offset in samples |
| 10–15 | Sigmoid for positive Z, Y, X edges at distances 1 and 4 |

The native Qual extractor consumes only the two family probabilities.
The direction, offset and link heads have additional metrics. They do
not silently replace its node extractor.

## Data and loss

Use the [Dataset004 source terms](https://dl.ash2txt.org/LICENSE.txt).
The preparation code checks SHA-256 for 31 human NML and TIFF pairs,
excludes the unusable pair and rejected geometry, then resamples 7.91 µm
CT and polylines onto the 9 µm grid. It retains 12,368 runs. It does not
read model predictions. All training starts from independent initialization.
The original AFV attribution and license are in `tools/fiber9q/fiber9`.

| Role | Physical source | Cubes | Windows in the pilot |
| --- | --- | ---: | ---: |
| Train | S5 | 9 | One sampled crop per update |
| Calibration | S5 | 3 | 15 |
| Search | S5 | 3 | 15 |
| Validation | S1A | 8 | 40 |
| Final | S3 | 7 | 0 of 35 |

The partition uses sorted physical source boxes and a minimum gap of
192 original samples between roles on the same scroll. It keeps complete
cubes together. Earlier R2 prototypes saw all S5 and S1A. Do not reuse
their weights. Evaluation uses a fixed anchor, an overlapping window,
a boundary, a difficult region and an extreme region per cube. The
anchor favors rare annotated families where possible. The search
partition has more H labels. These windows characterize the labeled
regions and do not estimate population prevalence.

The original sparse loss includes positive and unlabeled risk, conditional
family classification, centres, direction and directed affinities. The
assumed annotation coverage of 0.80 is a hyperparameter. Unknown voxels
are never assigned hard background. A reviewed mask needs its review
history and exclusion zone. A gap between parts of one trace does not
supply a negative link. Opposite confident families on different parents
can supply negative edges. There are no reviewed background voxels in
the pilot. A background false-positive rate cannot be inferred.

The default geometric weight is 1. The proxies are subvoxel displacement,
a local transverse soft ridge, continuity and a family count deficit.
Consistency compares the same crop and weights against the high precision
path without a gradient through the reference. Its weight is 0.25.
The frozen teacher in F is the completed A checkpoint. It only contributes
on supervised evidence with target-dependent gates and has weight 0.25.
Other arms have zero distillation weight. The activation penalty has
weight 0.001. It penalizes large channel peaks and imbalance. The teacher
gates reduce conflict locally. They cannot guarantee a global accuracy gain.

## Precision and search

The first 70 percent of updates use BF16. Over the next 10 percent each
selected convolution interpolates between its BF16 and simulated outputs.
The last 20 percent use the full target profile. The optimizer is AdamW
with FP32 states, gradient clipping and cosine decay after warmup.
Gradient accumulation preserves a single input per quantizer call.
Only the simulated path uses a straight-through gradient.

For FP8, divide each weight row by its own clipped maximum divided by
448. Use one dynamic activation maximum for the window. SmoothQuant
divides the input by a diagonal and multiplies the filter columns by
the same diagonal before clipping. E4M3 uses finite saturation and
round-to-nearest-even. A zero group gives zero codes. Reject invalid
data, scales and outputs. Keep the FP32 reduction, round its result to
BF16, multiply by the restoration factors, then round to BF16 again.
CUDA QAT represents the low-bit operands in BF16 for cuDNN. It does not
measure packed throughput. Reduction order can change individual
predictions. Numerical parity is measured separately from geometry.

The FP8 reduction size must be divisible by 16, with output width
divisible by 8. NVFP4 is experimental for unit-stride 1³ layers with
input width divisible by 32. E2M1 pairs use the low nibble first and
groups of 16 share E4M3 scales. The export pads the scale array for
cuBLASLt. CUDA must accept the packed path for every selected layer.
Unsupported paths fail the run.

Calibration records magnitude histograms, channel maxima, outliers,
layer times and clipping proposals. Search probes isolated layers,
combinations and reduced sets. It tests per-layer alpha, optional
power-of-two smoothing and clipping. Its ranking charges estimated
packing traffic, extra launches, alignment, padding and scratch space.
The 8,000 GB/s and 2 µs prior values are assumptions. The estimated
frontier memory covers affine storage and scratch. The GPU study uses
actual end-to-end timings to rank speed. A rejected search retains a
diagnostic trial for the controlled experiment. Its selected policy
remains BF16.

The validation report checks core, boundary and complete window. It
keeps all Qual controls from `quant_geometry.py`. Minimum family Dice
is 0.995. Probability MAE is at most 0.001. The node count change and
unmatched fraction are each at most 0.005. Median displacement is at
most 0.1 samples. Orientation, 26-connected component changes, centre,
offset, new edge failures and overlapping windows are also checked.
Each family must have mask and matched-node evidence across the set.
Use the validation shortlist to inspect intermediate checkpoints.
Its score averages available family recalls, continuity and centre
recall, plus complements of observed error rates. The fixed-step
comparison always uses the final weights.

## Reproduce the study

Start in the repository root with Python 3.12 and a fresh virtual
environment. Use a compatible PyTorch build for the target. The offline
Python dependencies serve training, TIFF preparation, geometric metrics
and tests only. Use an empty data directory and a new result path for
each run. Keep private files outside the checkout.

```bash
cmake -S . -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DWF_WORKFLOW=ON -DWF_NN=ON -DWF_WERROR=ON
cmake --build build/cpp --parallel 2
ctest --test-dir build/cpp --output-on-failure
python -m pip install -r tools/fiber9q/requirements.txt
export PYTHONPATH="$PWD/tools/fiber9q:$PWD/tools/repo"
export SPREZZATURA_NN_THREADS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tools/fiber9q/tests
python -m fiber9.prepare --cache ../cache004 --output ../data9 --jobs 1
python -m fiber9q.study ../data9/manifest.json ../smoke
python -m fiber9q.study ../data9/manifest.json ../probe --config tools/fiber9q/configs/probe.json --preflight-only
python -m fiber9q.study ../data9/manifest.json ../pilot --config tools/fiber9q/configs/pilot.json
```

Use `--offline` on the prepare command if all pinned files are cached.
An existing verified Fiber9 R2 manifest can be used directly. The default
smoke uses 20 updates. The pilot uses 200. Both use widths 8 and 32,
depths 0 and 1, 24³ windows and a small search budget. The probe checks
the main architecture at 24³. A study first trains a separate two-update
mixed model and verifies weight changes, save, reload, export and native
inference. When dimensions differ it also checks the configured model
and input size. The preflight stops for a logit MAE above 0.01 or a
family probability MAE above 0.001. These are transport checks. They
cannot grant acceptance.

For a Blackwell host with CUDA 13.1, cuDNN 9 and cuBLASLt, install
PyTorch with CUDA support. Set `CUDNN_ROOT` to the installation prefix.
For SM120 change the architecture from 100 to 120. Expose exactly one
target GPU to the whole run. Do not change the visible device between
experiments.

```bash
cmake -S . -B build/gpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DWF_WORKFLOW=ON -DWF_NN=ON -DWF_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=100 -DCUDNN_ROOT="$CUDNN_ROOT"
cmake --build build/gpu --target sprezzatura-nn sprezzatura-nn-fiber9 nn_gpu_quant_test --parallel 2
ctest --test-dir build/gpu -R '^(nn-fiber9|nn-quant-cuda)$' --output-on-failure
python -m fiber9q.study ../data9/manifest.json ../gpu-smoke --bin build/gpu --device cuda:0
python -m fiber9q.study ../data9/manifest.json ../gpu-study --bin build/gpu --device cuda:0 --config tools/fiber9q/configs/study.json
```

The full study uses 10,000 optimizer updates per trained arm and 64³
windows. It saves the A optimizer and weights at each branch point.
Calibration and search use the earliest common prefix at 5,000 steps
when both schedule alternatives are enabled. C applies this fixed
profile after A finishes. D and F reuse it for QAT. E searches again
with smoothing required. G requires both packed types. All use the same
absolute crop indices and LR schedule. F uses the independent final
A as teacher. Training time includes crop loading and the shared prefix
once per arm. It excludes checkpoint serialization, search and the
separate cost of fitting the teacher. See `teacher_training_s` and
`search/protocol.json`. The three “C”, “E” and “G” search reports
include sensitivity, history, frontier and protected layers.

On an A100 use the single-model trainer for BF16 or simulated QAT.
The A100 cannot measure packed FP8 or NVFP4 in this runtime. This
entry point runs its preflight with the CPU reference. Use the study
for native GPU measurements. Omit `--profile` to train the BF16 arm.
Use `--resume PATH SHA256` with the same configuration and a new
output directory to continue. A distilled resume also requires
`--teacher PATH SHA256`. Specify `--until` to stop at an earlier update.

```bash
python -m fiber9q.run ../data9/manifest.json ../qat --device cuda:0 --config tools/fiber9q/configs/study.json --profile tools/fiber9q/configs/fp8-example.json
```

### Run a pinned export

Obtain checkpoint and manifest digests from a trusted run record.
A digest stored next to an untrusted file is insufficient. The new
checkpoint schema is `fiber9q-train-v1`. The loader checks the expected
SHA-256 before restricted PyTorch deserialization. It verifies the FP32
state and operation policy. Use `--bf16` to export the shadow model or
`--profile JSON` to override the training policy.

```bash
python -m fiber9q.export "$CHECKPOINT" "$CHECKPOINT_SHA256" ../bundle --side 64
build/cpp/sprezzatura-nn-fiber9 ../bundle/manifest.json "$MANIFEST_SHA256" cpu 1 3 0 "$CHECKPOINT_SHA256" < window.f32 > logits.f32
```

Only the export step needs Python. The worker reads one or more
normalized little-endian float32 windows. Each record has `side³`
values. Its output has `16 * side³` values per record. The last four
arguments are warmup count, repeat count, profiling flag and optional
source checkpoint digest. The `fiber9q-v1` manifest binds the source
checkpoint, configuration, graph, precision policy and SHA-256 of the
adjacent `weights.bin`. The runtime checks shapes, graph order, profile
consistency, stream length, codes and scales before execution.

In graph order each BF16 convolution stores BF16-rounded values in FP32
containers. This is an interchange convention, not the runtime allocation
size. A packed convolution stores row-major codes, FP32 output factors,
the FP32 input diagonal and optional padded block scales. Normalizations
and the final head store weights then bias. No optimizer state enters
the bundle.

### Interpret the reports

`comparison.csv` and `comparison.json` contain the compact table. The
full study records each window and overlap in each variant's
`report.json`. A native timing sample covers normalized input upload,
forward, synchronization and output download. The timer excludes model
load, process startup, pipes, file I/O, ridge extraction and the solver.
A separate synchronized pass times each operation. The worker reports
inference throughput, P50 and P95 via the study aggregator. The ratio
uses the matching BF16 median divided by the candidate median.

CUDA memory counters track peak and steady reservations of the native
allocator and packed allocations, including cached blocks and workspace.
They exclude external library internals and CUDA context overhead.
The device-wide sample can include other processes. CPU memory figures
are null. `accelerated` must match the number of packed requests on CUDA.
The training simulator is never used to report accelerator speed.

Run `python -m fiber9q.final MANIFEST STUDY STUDY_SHA256 VARIANT` only
after freezing one study choice. For a GPU study also pass `--bin build/gpu`.
It checks the study digest, cohort, binaries, saved profile, completed
checkpoint and validation gates before writing an exclusive choice record
and reading S3. Each study allows only one such directory. The operator
must preserve it across copies. Never tune on this result.

For matched reconstructions with authenticated CT and pair constraints,
use the [downstream comparator](../../../tools/fiber9q/fiber9q/downstream.py).
Each trusted run manifest supplies the two physical inputs, model, traces,
recipe, receipts and verification hashes listed in that module. The
comparator checks the recipe digest and product chain. It cannot certify
that an external producer traced the stated predictions.

```bash
python -m fiber9q.downstream --bf16 B/run.json --bf16-sha256 "$SHA_B" --candidate Q/run.json --candidate-sha256 "$SHA_Q" --out comparison.json
```

The Fiber9Q worker accepts preprocessed windows. It is not a drop-in
provider for the pinned QualNet reconstruction stream. A matched real
trace producer, nonempty physical pairs and a verified solve from both
arms remain necessary before a deployment decision. A synthetic native
fixture exercises the solver, mesh, flatten, raster and verify stages.
It checks that displaced traces and altered products fail.

## Matched CPU pilot

Two updates of the **full** architecture on one training stream at
24³ completed, including reload, export and a native forward. For one
additional training crop the worst family MAE between PyTorch and native
CPU was 0.000307 in BF16 and 0.000000070 for the mixed 42-layer probe.
The full BF16 and mixed exports occupied 27,702,438 and 6,777,376 bytes
respectively. These are smoke checks. No 10,000-step training run or
GPU timings were obtained.

The table uses the smaller pilot architecture, 200 updates per trained
arm, 15 calibration windows, 15 search windows, 40 validation windows
and 8 overlaps. The CPU configuration used one PyTorch thread, two
native worker threads, seed 301018, batch one and a 24³ input. Each
window had one warmup and three measured trials, for 120 latencies per
arm. The worker executed BF16 or emulated the packed products in C++.
The CPU ratio is relative to each arm's own BF16 weights. CPU timing
variation can exceed the differences between profiles. All GPU speed,
peak VRAM and steady VRAM values remain **unmeasured**.

| Arm | Policy | Low layers | Balanced family accuracy | Axis error ° | Continuity | Worst family MAE | Failed windows |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | BF16 | 0 | 53.52% | 54.48 | 86.19% | 0.000000 | 0/40 |
| B | FP8 PTQ, all eligible | 4 | 53.53% | 54.46 | 86.11% | 0.000918 | 40/40 |
| C | Selective FP8 PTQ | 1 | 53.47% | 54.48 | 86.19% | 0.000302 | 14/40 |
| D | Selective FP8 QAT | 1 | 53.42% | 54.49 | 86.19% | 0.000316 | 17/40 |
| E | QAT with SmoothQuant | 1 | 53.46% | 54.48 | 86.19% | 0.000279 | 13/40 |
| F | QAT with teacher | 1 | 52.58% | 54.59 | 86.29% | 0.000231 | 13/40 |
| G | FP8 and NVFP4 QAT | 3 | 53.34% | 54.52 | 86.14% | 0.001034 | 36/40 |
| D1 | D with 50/20/30 | 1 | 53.13% | 54.49 | 86.19% | 0.000280 | 10/40 |
| D2 | D with 70/0/30 | 1 | 53.22% | 54.49 | 86.19% | 0.000304 | 14/40 |

| Arm | Median ms | P95 ms | Windows/s | CPU ratio | Train state KiB | Bundle KiB | Train s | Extra training |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 24.20 | 37.14 | 37.37 | 1.00× | 517.3 | 165.2 | 8.52 | +0.0% |
| B | 22.84 | 30.92 | 40.72 | 1.06× | 517.3 | 73.1 | 8.52 | +0.0% |
| C | 21.44 | 28.91 | 44.79 | 1.13× | 517.3 | 84.6 | 8.52 | +0.0% |
| D | 21.28 | 31.20 | 43.92 | 0.97× | 517.6 | 84.6 | 10.54 | +23.7% |
| E | 20.24 | 31.45 | 44.94 | 0.92× | 517.9 | 85.2 | 10.68 | +25.4% |
| F | 19.49 | 28.13 | 49.16 | 1.00× | 517.6 | 84.6 | 11.09 | +30.3% |
| G | 22.13 | 31.31 | 41.97 | 0.97× | 517.7 | 73.1 | 10.68 | +25.4% |
| D1 | 20.94 | 30.14 | 43.02 | 1.01× | 517.6 | 84.6 | 11.30 | +32.6% |
| D2 | 20.25 | 32.20 | 45.44 | 1.00× | 517.6 | 84.6 | 10.57 | +24.1% |

The [compact result file](../../../records/fiber9q-pilot.json) includes
node support, mask Dice, worst displacements, native binary hashes and
the protocol. Family accuracy is conditional on a labeled axis and
averaged across windows that contain both labels. Axis error is the mean
sign-invariant angle on valid tangents. Continuity is the fraction of
positive links whose endpoints and predicted link survive. MAE is the
worst full-window family mean relative to the same arm in BF16.
The failure count uses all individual window gates. Aggregate evidence,
overlap and framework parity checks apply separately.

### Findings and recommendation

No compressed arm passed. The anchor comparison for A has zero failed
windows against itself, but **the H mask lacks interior support at 0.5**.
The two family recalls at the independent Qual threshold are zero on
labeled axes. A combined foreground threshold gives 98.43% recall while
marking 66.12% of voxels as foreground. This is a weak detector.
Without reviewed background, that apparent recall does not establish
specificity. Keep the earlier production model unchanged.

The CPU BF16 profiler placed `enc1_0_spatial` first at 5.97 ms,
followed by `down1` at 3.21 ms and protected `refine` at 2.87 ms.
These are medians from 15 separate profiling forwards. The 1³ reduce
and expand layers took 1.05 and 1.04 ms. The C, E and G searches
each used 12 trials. None returned an acceptable frontier point.
C, D and F used the diagnostic FP8 spatial filter with a 0.995 weight
clip. E used that filter with alpha 0.5. G used FP8 for that filter
and the expansion, with NVFP4 for reduction. Compare these as complete
policies. E changes smoothing and clipping together.

The highest absolute framework discrepancy in mean family probability
was below 0.000048. Small changes still altered node counts or matches
in two windows for A, one for D and one for E. D1 had the fewest
failed windows of the compressed arms. It still failed 10 of 40.
The 50/20/30 schedule is a retest candidate only. Two complete pilot
runs gave identical geometry and supervision reports. CPU timings varied.
The tabulated second run used the persistent ridge worker. It completed
in 143.30 s, including a 16.89 s calibration and search stage.

Use the 32/64/128/192 model and high precision geometric head for the
next BF16 training experiment. Verify both families, human negatives,
orientation and real trajectories before ranking compressed alternatives.
Repeat isolated FP8 tests on measured GPU time leaders. If individual
node checks fail, protect those layers. Do not widen a tolerance to
obtain a speed target. No measured evidence supports 1.25×, 1.50× or
1.80× on a GPU. The genuine S3 evaluation remains sealed.

### Verification scope

The CPU checks include a 180-case exact host operand comparison, an
optimizer restart, malformed input rejections and the native downstream
fixture. Both workers and the CUDA quantization test compiled and linked
for SM100 with CUDA 13.1, cuDNN 9 and cuBLASLt. No GPU or compatible
driver was available for kernel execution. Hardware results, real
reconstruction and the full training campaign remain open.

### Replay after the BF16 kernel update

The CPU pilot above used the worker before the merge of upstream
`f38dda9`. Replaying its frozen exports after the merge gave identical
window metrics, ridge reports and overlap checks across **all nine arms**.
The binary changed. The [replay record](../../../records/fiber9q-replay.json)
identifies both workers through the replay digest and source study.
The following table supersedes the earlier CPU timings for this kernel
revision. It is a separate paired measurement. It does not isolate the
effect of any single optimization.

| Arm | Median ms | P95 ms | Windows/s | Own BF16 median ms | CPU ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 10.18 | 18.19 | 88.48 | 10.18 | 1.000× |
| B | 13.77 | 23.78 | 66.04 | 10.01 | 0.727× |
| C | 10.42 | 14.65 | 91.10 | 9.95 | 0.954× |
| D | 10.80 | 18.10 | 86.29 | 9.92 | 0.918× |
| E | 10.69 | 19.22 | 85.80 | 9.70 | 0.907× |
| F | 10.67 | 15.46 | 88.98 | 10.21 | 0.957× |
| G | 13.52 | 24.26 | 63.74 | 10.41 | 0.770× |
| D1 | 10.52 | 18.68 | 87.23 | 10.49 | 0.998× |
| D2 | 10.92 | 19.82 | 72.28 | 9.92 | 0.908× |

Use a trusted digest of the source study's `summary.json`. Replay
verifies the data fingerprint, window list, manifests, weight blobs,
source checkpoint identity and unquantized reference. It uses the saved
policies and does not train, select or read the final set. Retain the
original study directory with its bundles. Append `--bin build/gpu
--device cuda:0` on a compatible Blackwell host.

```bash
python -m fiber9q.replay ../data9/manifest.json ../pilot "$STUDY_SHA256" ../replay
```

## V2 BF16 training on a Blackwell GPU

This separate training recipe preserves the 16 output channels, 9 µm
lattice, BF16 graph, FP64 normalization moments and native worker. It
starts from seed 301018 with fresh FP32 master weights and AdamW states.
Use the same optional Python environment and compiler as the pilot.
Run from a checkout with the compiler, OpenSSL headers and native BF16
device support. The command builds a temporary CPU worker. Set
`PYTHONPATH` as shown in the training module index.

```bash
python -u -m fiber9q.v2_colab --base /content --out /content/drive/MyDrive/Fiber9Q_9um/Fiber9Q_V2_96_B2_01 --until 10000
```

The launcher reuses verified Dataset004 output under the base directory.
If the output is absent, it retrieves the original data under the
[dataset terms](https://dl.ash2txt.org/LICENSE.txt). Use the same output
directory to continue after a pause. The limit can increase without
changing the learning rate schedule. An optional `--reference PT SHA256`
checks a completed BF16 64³ reference only after training. A reference
failure leaves the V2 results available. `--uc-hour` estimates the units
for this invocation from a user-supplied hourly rate.

### Window and batch choice

A user-provided V1 benchmark on an RTX PRO 6000 Blackwell Server Edition
used PyTorch 2.14.1+cu130, two workers, eight warmup updates and 24 timed
updates. These observations exclude validation and checkpoint I/O.

| Side | Physical batch | Accumulation | ms per update | Million voxels/s | Peak reserved GiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1 | 2 | 91.23 | 5.75 | 1.54 |
| 64 | 2 | 1 | 66.07 | 7.94 | 2.85 |
| 64 | 4 | 1 | 120.56 | 8.70 | 5.67 |
| 96 | 2 | 1 | 225.24 | 7.86 | 9.54 |
| 96 | 4 | 1 | 421.80 | 8.39 | 18.87 |
| 128 | 2 | 1 | 524.34 | 8.00 | 22.34 |
| 128 | 4 | 1 | 995.31 | 8.43 | 44.89 |

V2 uses 96³ with two patches per forward and one forward per update.
This keeps the 20,000-patch budget over 10,000 updates and expands the
linear field from 576 to 864 µm. It has the shortest measured update
among configurations with this larger field or more. The 37.54-minute
extrapolation applies to V1 at this shape. Time V2 separately.

### Supervision and model selection

Each pair has one ordinary crop and one directed crop. Across eight
patches, two target negative links and two target collisions or ambiguous
traces near usable tangents. A missing pool falls back to ordinary sampling.
Reviewed background draws take priority. All sampling is on the nine S5
training cubes. A CPU comparison on the first 200 draws at 96³ increased
negative-link occurrences from 418 to 508 and batches containing a negative
from 86 to 93 of 100. Repeated links contribute to these sampling counts.

The loss retains positive-unlabeled supervision. Only known incompatible
edges receive the extra focal negative penalty. An absolute confidence
term averages the two known families separately. The orientation term
uses an acute angle with a smooth transition at eight degrees. Offset
supervision combines signed XYZ, transverse displacement and normal-plane
radius. The weights and the 80% coverage assumption are experimental.
A missing background review still prevents estimating specificity.

The preflight uses two temporary CPU updates with resume and native
inference. The full run stores a checkpoint every 250 steps and at a
pause. Every 500 steps it evaluates the same 40 fixed 64³ S1A views.
The selection score gives 40% to the harmonic mean of V and H strict
recall, 25% to continuity, 15% to negative edge rejection, 10% to
one minus mean angle divided by 90 degrees, and 10% to one minus the
mean of per-window median offset errors in voxels, clipped at zero.
Each distinct negative edge contributes its average over repeated views.
The rejection denominator has a floor of 32. Earlier steps win ties.
Report the last and selected steps separately because repeated selection
on S1A can bias the selected score. S3 stays closed.

| Requirement | Implementation | Evidence |
| --- | --- | --- |
| Preserve sampling across resume and keep unknown cells unlabelled | `v2_data.py`, `v2_loss.py` | `test_v2_data.py`, `test_v2_loss.py` |
| Compare identical physical targets and count each negative once for ranking | `v2_eval.py` | `test_v2_eval.py` |
| Recover optimizer, RNG, absolute patch index and prior candidates | `v2.py` | `test_v2_train.py` |
| Preserve separate exports bound to the selected weights | `v2_colab.py` | `test_v2_train.py`, `results.json` |

Inspect `last.json` for recovery and `best.json` for selection. They point
into `checkpoints/` with SHA-256 digests. The final `results.json` includes
both reports, per-cube diagnostics and an additional pass with 96³
context scored on the original 64³ targets. Larger inputs are shifted
inside the cube at its boundaries. That pass cannot change selection.
The 64³ and 96³ exports each check one CPU window against PyTorch.
These checks establish limited numerical evidence only. They do not
qualify GPU deployment or downstream reconstruction.

## Paired whole-cube tracing at 9 µm

Use `fiber9q.tracing.run` to compare a completed V1 BF16 reference, the
[published Qual V2 weights](https://huggingface.co/Qualzz20/afv_fiber_9um_v2/blob/2a8a26a70754a5d90aeca91f9ef8e7130e6e4f81/README.md)
and one or more V2 checkpoints. Run from a clean checkout with the
training dependencies, OpenSSL development files, g++ with C++20 support,
CUDA and cuDNN 9. Blackwell needs nvcc 12.8 or later. This experiment
leaves the native production commands and training pointers unchanged.

```bash
export PYTHONPATH="$PWD:$PWD/tools/fiber9q:$PWD/tools/repo"
python -m fiber9q.tracing.run --device cuda --base "$LOCAL" \
    --v1 "$V1" --pin "$V1_SHA256" --v2 "$V2_RUN" \
    --selection top3 --out "$OUTPUT"
```

Use an absolute local work directory for `LOCAL`. Dataset004 preparation
follows the V2 notebook. The worker receives only the eight S1A validation
cubes. The runner fetches Qual V2 into the local cache and checks both
the byte count and SHA-256. Use `--qual FILE` for a local copy with the
same pin. The optional `--colab` switch can install an isolated, versioned
CUDA 13.1 toolkit under the local cache if a CUDA 13 runtime lacks matching
build tools. The CPU worker is available with `--device cpu`.

| Selection | V2 candidates within the pinned checkpoint history |
| --- | --- |
| `top3` | Three highest S1A window scores plus the last saved update, without duplicates |
| `best` | Highest S1A window score, earliest step on a tie |
| `validated` | Every scheduled validation through the selected snapshot |
| `all` | Every saved update on the active SHA-256 parent chain |
| `1500,2500` | Only the listed saved steps |

By default the comparison requires 10,000 V2 steps. With `--partial` the
runner reads `last.json` once, verifies the referenced bytes and selects
from the checkpoint's saved history. A step without a window score is
eligible as the latest update but cannot win window selection. Avoid
concurrent training and inference on the same GPU. Repeat the command
after training. Each completed cube has an independent receipt bound to
the protocol, model and checkpoint. A changed or truncated trace is
recomputed. Reuse requires the same revision, cohort and device profile.
The output directory contains private traces. Keep these under the
[dataset terms](https://dl.ash2txt.org/LICENSE.txt).

### Geometry and evidence

The worker runs 412 overlapping 128³ windows per model with a reflected
16-sample halo. It assigns each centre to one tile in XYZ sample
coordinates. Both networks use their own input normalization and softmax
denominators. Only V and H probabilities go to the common
[native ridge detector](native-ridge.md). The Fiber9Q auxiliary predictions
are excluded. CUDA runs inference and the ridge kernels. C++ on the host
links the measured nodes over the full cube per family using the stream
tracer's ridge link and bridge limits. This benchmark uses straight gap
segments, no sheet consensus, a 50° kink cut over 69.12 µm on each side
and a minimum predicted length of 150 µm. These settings also affect
continuity. The production streaming pipeline can use interpolated gaps
and sheet priors. The benchmark does not validate field reconstruction.

The scorer reads human reference curves only after writing the predicted
`SPZFIBR1` file. The existing [fibre quality reader](../models/fibre-quality.md)
independently checks counts and physical lengths. The original human
centre lines yield 2,312 separate runs. The preparation heuristic infers
1,079 V and 1,186 H runs from geometry, excluding 47 ambiguous runs from
both families. S1A was used for checkpoint selection. Qual V2 lists
PHercParis4 among its training scrolls. Exact overlap with these cubes
is unknown. This is a descriptive comparison. S3 stays reserved.

| Measure | Definition and interpretation |
| --- | --- |
| Skeleton recall | Fraction of human arc length within 18 µm of a predicted segment of the same family. Midpoint integration intervals are at most 4.5 µm. |
| Longest fraction | Sum of the longest contiguous matched lengths per human run divided by total human length. One predicted path must keep a consistent sign, acute angle at most 45° and projected advance between −0.5 and 1.5 samples per interval. |
| Balanced continuity | Harmonic mean of V and H longest fractions. Rank by this value, then pooled recall. A tie on both uses the model label. |
| Fragmentation | Share of recovered runs requiring multiple compatible pieces. Missing runs still reduce recall and continuity. |
| Seam continuity | Share of human tile-face crossings with a same-family path crossing the same face within tolerance and angle. |
| Merge evidence | A predicted path follows different parents in opposite families within 9 µm and 30° for at least 36 µm each. Denominator is paths with at least one such stretch. This proxy misses within-family switches. |
| Axial error and distances | Mean acute angular error on covered samples and length-weighted closest segment distances. The capped forward distance assigns 36 µm to missing support. |

A path can support multiple nearby references. Inspect predicted length,
fragmentation, crossing and merge evidence together with the primary
metric. Observed Chamfer and centre-line F1 describe sparse agreement.
Unknown areas cannot establish precision or false-positive rate. Dense
clDice and background FPR remain null. No claim about corrected sheet
jumps is possible without sheet evidence.

`leaderboard.csv` and `cubes.csv` report joint and per-family rows.
`results.json` also records the selected updates, checkpoint hashes,
per-cube worker timings and the best V2 among the evaluated candidates.
Timings include initial execution costs and exclude model loading, Drive
transfers and compilation. The report is published after all models finish.

| Check | Evidence |
| --- | --- |
| Input identity, lineage and reuse | `test_trace_inputs.py`, `test_trace_ckpts.py`, `test_trace_run.py` |
| Coordinate frame and geometric support | `trace_metrics_test.cpp`, `test_trace_reader.py`, native `selftest` |
| CUDA discovery and weighted reduction | `test_trace_build.py`, `test_trace_report.py` |

A CPU control with reversed human curves as predictions recovered all
2,265 classified runs and 6,566 seam crossings. This checks the scorer.
The published Qual V2 and a one-update full Fiber9Q export passed one
real CT crop through native CPU inference, linking and scoring. The
CUDA worker compiled for SM120. GPU execution and a comparison of the
trained checkpoints require a separate run.

## Comparing inference context sizes

Run the following experiment once V2 training is complete. Point
`PRIOR` to the previous 22-model results directory. Use a separate
directory for `CONTEXTS`. The prerequisites and reference data are the
same as for the paired comparison above. Matplotlib is optional and is
used only for `--plot`.

```bash
export PYTHONPATH="$PWD:$PWD/tools/fiber9q:$PWD/tools/repo"
python -m fiber9q.tracing.contexts --base "$LOCAL" --v2 "$V2_RUN" \
    --previous "$PRIOR" --out "$CONTEXTS" --selection auto --top 3 --plot
```

The runner MUST freeze the same V2 steps for all four sides before
inference. The default selection reads a compatible complete report
from revision `439db54528128f8f62b670cd5e014b1d6348f6d0`. It checks the
snapshot, 20 scheduled V2 identities, both references, protocol and
cube support. It recomputes the ranking by balanced continuity and
recall. If no report qualifies, the runner announces the fallback to
the training run's S1A window ranking. Use `--selection traces` to
require the report or `--selection windows` to use window scores.
A comma-separated step list fixes the candidates explicitly. The
runner requires the selected weights and the final V2 snapshot.
It reads no V1 weights. The plan records the source and SHA-256.

| Inference side | Owned core width before overlap | Windows on eight S1A cubes | Models |
| --- | ---: | ---: | --- |
| 96³ | 64 | 1,408 | Fiber9Q V2 |
| 128³ | 96 | 412 | Fiber9Q V2 and Qual V2 |
| 160³ | 128 | 176 | Fiber9Q V2 |
| 192³ | 160 | 102 | Fiber9Q V2 and Qual V2 |

Three V2 checkpoints give 14 configurations, 112 whole-cube results
and 6,808 timed windows. Each context uses the same 9 µm voxels,
16-sample halo, BF16 batch of one, tracing settings and human curves.
Window size changes the normalization region and seam locations. The
128³ reference uses fresh timings under this protocol. Compare only
matching weights within this experiment. All selection and reporting
use S1A. A top-three shortlist at 128³ can miss another step that
performs better at a different size.

Each configuration starts a separate native process. The process
runs the first tile once to warm up before measuring the same tile.
After interruption, only missing or invalid cubes run again. Each
new process repeats the warm-up. Receipts bind the revision, device
profile, cohort, step identity, side and trace digest. A CUDA allocation
failure leaves that configuration out of the ranking and appears in
`state.json`. Other worker failures stop the run. Retry the same
command to reuse verified cubes. Use a new output root for a fresh
timing trial. Keep the GPU free of concurrent work.

| Field | Measurement |
| --- | --- |
| `network_s` | Synchronized wall time for input normalization, transfer, inference and probabilities. Included in `predict_ridge_s`. |
| `window_p50_ms`, `window_p95_ms` | Median and 95th percentile across timed calls to the network and ridge detector. |
| `trace_s` | Local CT read, tiling, inference, ridge selection and whole-cube links. Excludes compilation, weight loading, warm-up, scoring, output files and Drive copies. |
| `effective_mvox_s` | Unique input voxels divided by trace seconds and one million. Overlap adds compute time without increasing the numerator. |
| `pool_peak_gib` | Maximum reserved by the native CUDA allocator across workers for the configuration, including cached blocks, workspace and warm-up. |
| `process_peak_gib` | Maximum sampled GPU memory of the worker PID across sessions, including the CUDA context. NVML polls about every 25 ms. Short peaks can be missed. The cell stays empty if a session lacks observations. |
| `balanced_delta_pp`, `speedup_vs_128` | Change in balanced continuity in percentage points and ratio of 128³ trace time to measured trace time. Missing references leave these cells empty. |

`leaderboard.csv` compares complete configurations. In `cubes.csv`,
memory fields ending in `_so_far` accumulate through a worker session.
Use the leaderboard to compare memory. `results.json` retains per-family
support, latencies, failures and selection provenance. The optional
`comparacion.png` shows quality, speed and allocator peak.

The acceptance checks are `test_context_selection.py`,
`test_context_worker.py`, `test_context_memory.py`,
`test_context_report.py`, `test_context_matrix.py` and the native
worker's `selftest`. The matrix test uses simulated CUDA telemetry.
A real CPU crop at 128³ produced byte-identical traces and identical
geometry scores with and without profiling for both the published
Qual V2 weights and one-update Fiber9Q weights. CUDA 13.1 compiled for
SM120. Trained checkpoint rankings, throughput and device memory
measurements remain pending on the target GPU.

## Auxiliary predictions and wide windows

The tracing ablation keeps V2 step 6000 fixed. In the supplied Blackwell
128³ comparison it had the highest balanced continuity of 20 V2 steps.
The user measured 18.201% at 192³ on S1A for this checkpoint and 22.728%
for Qual V2. Those are historical observations. The new run measures
both baselines again and records the actual source digests.

Run from a clean checkout with the dependencies of the context comparison.
`V2_RUN` refers to the completed training directory. Use a new private
output root for each independent timing trial.

```bash
export PYTHONPATH="$PWD:$PWD/tools/fiber9q:$PWD/tools/repo"
python -m fiber9q.tracing.ablation --device cuda --base "$LOCAL" \
    --v2 "$V2_RUN" --out "$ABLATION" --plot
```

The benchmark MUST use only the three S5 calibration cubes for the
ridge threshold search. It compares 0.15, 0.20, 0.25, 0.30 and 0.35 at
192³ and ranks by balanced continuity, then recall. Ties favour proximity
to 0.25 and then the smaller threshold. Selection is complete before the
first validation trial. If 0.25 wins, B repeats A as a control. The
threshold applies to the smoothed ridge candidate strength. Calibration
uses no unreviewed region as a negative example.

| Variant | Change relative to the original V/H ridge tracer |
| --- | --- |
| A | Baseline with threshold 0.25. |
| B | Only the threshold changes, based on S5. |
| C | Move halfway toward the predicted centre in the plane transverse to the ridge direction. |
| D | Project the predicted tangent onto the measured sheet, align its sign, and average unit directions within 60°. Keep the ridge direction for a degenerate or incompatible estimate. |
| E | Add a learned penalty to the ranking cost of a geometrically admissible greedy link. |
| F | Apply H, D, C and E together with threshold 0.25. |
| G | Published Qual V2, official normalization and four-class softmax. |
| H | Multiply the node strength for thinning by 0.5 plus the centre probability. |

The worker assigns ownership using the unmodified ridge position. It
reads channels 3–15 at the nearest original voxel in each tile. CUDA
gathers sparse values before the host decodes the centre sigmoid, axial
XYZ vector, XYZ half-tanh displacement and six link sigmoids. Offset
targets refer to the voxel centre. Direct positive-axis links use Z, Y
and X at step one, then Z, Y and X at step four. E reads the lower
endpoint's probability p for a matching voxel pair and adds 1.5(1−p)
to the cost. Unrepresented pairs receive the neutral penalty 0.75.
The geometric gates and bridge rules stay in force. The coefficients
are experimental choices. A change in rank cannot establish the value
of an auxiliary training loss in isolation.

All workers use BF16, batch one and cuDNN heuristic algorithm selection
to avoid independent timing searches. Measure A and G again under this
setting. At 192³ run A–H. At 264³ run every
variant except G. At 224³, 256³, 288³, 320³ and 384³ compare A and F.
Also run G at 256³ and 320³. Qual requires compatible strides and
concatenates 64 channels before a spatial convolution. Its 384³ input
would exceed the signed cuDNN stride limit. At 384³ Fiber9Q uses cuBLAS
for the two wide pointwise expansions and reductions. The spatial
convolutions retain the cuDNN bound. Backend refusal of a large shape
or an allocation failure excludes that validation trial and is recorded
in `state.json`. Other failures stop the run. Run the same command to
recover valid cube receipts.

The complete validation plan contains 27 configurations, 216 whole-cube
evaluations and 1,634 measured windows. The calibration grid adds 15
cube evaluations and 120 windows. At 256³ the 224-sample core requires
eight tiles per 225³ cube. At 264³ a 232-sample core covers the same
cube once. Across all eight S1A cubes this reduces the window count
from 102 to 22. Larger windows include reflected data outside the
acquisition. Normalization and seam positions can change. At 384³,
79.9% of the samples in a tile for a 225³ cube are reflected. To assess
the effect of context on larger inputs, the leaderboard also pools
continuity, recall and throughput over just the two 450³ cubes. The
primary ranking still uses all eight cubes.

`protocol.json` records the fixed design. `plan.json` records the S5
ranking. The validation-only `leaderboard.csv`, `cubes.csv` and
`results.json` report changes from A at the same side and from the same
variant at 192³. Inspect counts of shifted nodes, accepted direction
estimates, centre reweightings and affinity-supported candidate links
alongside trace metrics. The last count precedes greedy edge selection.
Use the optional `comparacion.png` for the overview. S1A has already
informed model selection. Keep S3 reserved for independent evaluation.

Verify with `test_ablation.py`, `test_ablation_export.py`,
`test_ablation_report.py`, the native ridge suite and the worker self-test.
The CPU control uses an early Fiber9Q export. Compiling for SM120 and
loading the graphs do not establish device feasibility or quality.

## Refining V2 traces and comparing presence maps

The supplied Blackwell ablation finished 27 validation trials in 9.27
minutes including calibration and setup. At 264³, A measured 18.197%
balanced continuity over S1A in 8.396 trace seconds. F measured 16.848%.
The following protocol tests the changes separately. The step is still
6000 and the threshold is 0.25, selected on S5. These are validation
experiments. S3 is reserved. Qual V2 training includes PHercParis4 and
its exact overlap with the evaluation boxes is unknown.

Use the context benchmark dependencies and the completed V2 run.

```bash
export PYTHONPATH="$PWD:$PWD/tools/fiber9q:$PWD/tools/repo"
python -m fiber9q.tracing.refinement --device cuda --base "$LOCAL" \
    --v2 "$V2_RUN" --out "$REFINEMENT" --plot
```

The command verifies the training lineage and both source weights.
It writes `protocol.json` and `state.json` in a separate directory under
the output root. Repeating the command reuses verified cubes and map
receipts with the same protocol and retries missing work. Completed
trace trials publish `traces.json`, `leaderboard.csv`, `cubes.csv` and an
optional `comparacion.png`. The combined output is `results.json`.

### Trace design

The native C++ worker evaluates eight complete S1A cubes per trial with
BF16 and batch one. The 22 V2 trials at 264³ include A, C, D, E, F and
H from the previous study. The default halo is 16. Only A varies the
halo, with additional runs at 8, 24 and 32. The slab filter keeps a
12-sample radius with zero extension outside a tile. Changes of halo
can alter the number and positions of seams. The two controls at 256³
use a halo of 12. This gives the same 232³ core and ownership boundaries
as A at 264³. Qual requires a compatible stride. The 256³ pair uses
identical CT tiles and each network's own normalization.

| Code | Comparison |
| --- | --- |
| I | Apply D, E and H together. Compare with F to isolate C within the combination. |
| J, K, L | Apply 5%, 10% or 25% of the transverse displacement before linking. C uses 50%. |
| M | Compute the same positions as C. Use them after linking, duplicate removal and bridges. Kink cutting and the 150 µm length filter use the new positions. |
| N | Apply C only at centre probability of at least 0.5. |
| O | Align the projected tangent as in D. Its weight is half the centre probability times the clipped value of twice the absolute cosine minus one. Normalize the blend. |
| P, U | Match admissible node sides globally. P uses affinities as in E. U assigns neutral cost 0.75 to all candidates. |
| Q, T | Set the duplicate chain radius to 2.4 voxels or disable chain deduplication. A uses 1.8. Parallel thinning remains enabled. |
| R | Rotate the CT by 0, 90, 180 and 270 degrees around Z. Invert each XY permutation and average V/H probabilities before tracing. Family labels depend on inclination to Z. Timing includes the transfers and rotations. |
| S | Use C with predicted offset zero. This tests the attraction to the nearest voxel centre. |

P and U optimize the sparse assignment of admissible node sides, with
reward twice the reach minus the cost of a link and zero for an unused
side. A cost-ordered two-colouring resolves odd cycles. An auction with
epsilon 0.01 then approximates maximum total reward on the remaining
graph. This gives no guarantee of optimal full curves. Compare P with
U for affinity effects and P with E for assignment effects. The native
ridge tests include small exhaustive references. The protocol covers
24 configurations, 192 cube evaluations, 688 spatial windows and 754
network views before warmup, excluding map and batch measurements.

### Presence before tracing

The worker exports the two float32 planes of V and H probability from
each network without ridge extraction. It preserves Qual's four-class
softmax and V2's three-class presence softmax. It assigns each integer
CT sample to exactly one tile by the same half-open partition used
for trace nodes. The three map passes take 66 windows. Temporary dense
maps stay on local disk, with up to about 6 GiB for all cubes. The
comparison removes them after writing the paired statistics. The
optional `maps_by_cube/<id>/slice.png` compares the axial section with
the most labelled cells and displays the three probability sums on
the same scale. Selection uses only the annotations.

The `maps_264_vs_256` and `maps_256_vs_256` directories contain
`presence.csv`, `presence.json`, the input geometry and an optional
`presence.png`. Evaluate p(V) + p(H) at 0.25, 0.5 and 0.75 and at the
top 5%, 10% and 20% per cube. Report ties at each density cutoff.
Family assignment uses the larger channel, with ties left unassigned.
The denominator is the set of distinct human cells with known family.
Report exact and one-voxel recall using the six axial neighbours.
Map overlap and mean absolute differences describe agreement between
models. Unlabelled sites cannot establish precision or specificity.

For the same cells, compare the fixed A and G baseline traces with the
maps. Sample each trace segment at most half a voxel apart and include
cell crossings. Report the fractions covered by both representations,
by the map alone and by the trace alone with the family constraint.
A threshold changes the map mask only. The primary trace score still
uses continuous geometry with an 18 µm tolerance and physical lengths.

### Batch scaling

A separate PyTorch CUDA experiment uses the first real 264³ tile of
each S1A cube. It requests full batches 1, 2, 4 and 8 without padding
or gradient accumulation. cuDNN can internally split large operations.
It uses BF16 convolutions, FP32 normalization, resize and projection,
and the channels-last 3D memory layout. Independent channel groups in
normalization and resize can be processed separately to keep indices
representable. The code times the network and softmax on resident inputs
using CUDA events over three sweeps after warmup. It reports allocated
and reserved peaks and checks V/H probability changes and argmax
disagreement against the same PyTorch path at batch one. These times
exclude tracing and use a different backend from the native experiment.
Inspect `batch.json` for measurements and allocation or backend refusals.

The tests in `test_refinement.py`, `test_refine_batch.py`,
`test_refine_maps.py`, `test_refine_report.py`, the worker self-test and
the native ridge suite cover the schedule, signed inputs, resume checks,
sparse assignment, coordinates, rotations, map denominators and reports.
A real CUDA execution with the trained checkpoint remains necessary.

## B3 training and native selection

The supplied Blackwell run completed the 24 refinement trials. On S1A,
V2 step 6000 at 264³ with halo 8 achieved 18.319% balanced continuity
and 48.959% coverage. On matching 256³ inputs, the densest 10% of each
presence map covered 66.8% of known human sites with the correct family
for V2 and 75.2% for Qual V2. This motivates a localization experiment.
The benchmark cannot estimate specificity on unreviewed voxels.

Use the Colab environment from the refinement experiment. Set B3 to a
new durable directory for the first invocation. Run both commands in
separate processes to release the training allocator before tracing.

```bash
export PYTHONPATH="$PWD:$PWD/tools/fiber9q:$PWD/tools/repo"
export SPREZZATURA_NN_THREADS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u -m fiber9q.b3.colab train --base /content --out "$B3" --until 10000
python -u -m fiber9q.b3.colab select --base /content --out "$B3"
```

Training starts with fresh FP32 master weights and AdamW state. A
temporary two-step CPU run on 24³ crops checks the full architecture,
restart, export and native parity. B3 adds a second residual block
before the first downsample and retains the V2 channel layout. It uses
6,952,368 parameters, BF16 convolutions and a physical batch of two
96³ patches. Seed 301018, the 10,000-step learning rate schedule and
the five spatial roles are unchanged. No earlier checkpoints or model
predictions supply targets. Only nine S5 cubes supply training data.

One in eight crop requests seeks parallel traces of the same family
within four samples. Distinct parent trees and valid tangents are
required. Missing support falls back to the difficult V2 draw.
The proposal changes only the crop origin. Four extra loss terms use
the following evidence.

| Term | Evidence | Weight |
| --- | --- | ---: |
| Density ranking | Compare observed presence log odds with a detached 90th percentile on eligible sites | 0.25 |
| Reviewed ranking | Compare confirmed centres with up to 16 high-scoring reviewed background sites per crop | 0.25 |
| Crest contrast | Compare family log probabilities near a projected human centreline, weighting transverse axes | 0.35 |
| Weak endpoint | Penalize the larger family loss along each positive same-run edge with matching known families | 0.25 |

The verified background term is zero without reviewed sites. An absent
link never supplies a negative presence label. Unknown sites can affect
the marginal positive-unlabelled risk, the density cutoff and the local
profile. The initial PU weight is 1.25. The three offset weights are
0.25, 0.10 and 0.05. The native tracer uses only the two family maps.
The experiment changes several factors together. It cannot isolate an
individual gain without ablations.

Repeat the training command to recover verified checkpoints every
250 updates. A lower limit pauses the run without shortening the
schedule. Every 500 steps, 40 fixed validation views of 64³ supply
an exact family recall at 10% density. Overlapping views count separately.
The provisional window winner is in `best.json`.

After training, selection runs the ten multiples of 1000 plus the
window winner if distinct. The native worker runs both full-cube
traces and presence maps on eight S1A cubes at 264³, halo 8. The ridge
threshold stays at 0.25. Trace coverage uses an 18 µm tolerance.
The separate map score uses 715,646 known-family sites and the top
10% per cube, with flat ZYX ties. Map tolerance is zero or 9 µm.
Rank by balanced continuity, exact family recall, family recall at
9 µm, length coverage and earliest step, in that order.

`selected.json` identifies the final winner. The entry's `score`
remains the provisional window metric. See `results.json` under
`selection.ranking` for native scores and `export_264` for the
verified graph. Selection can resume individual traces and complete
map passes. S3 remains reserved. The B3 tests check sparse supervision,
deterministic continuation, candidate identity, native command lines,
receipt recovery and selection of a different winner from the window
probe. The 264³ CUDA run and generalization remain open.

## Matched maps and traces for B3, V2 and Qual V2

Use this comparison to separate localization, response width and path
continuity. Wait for B3 selection to finish. Use the same Colab setup
as above. Point `B3` and `V2` at the complete training directories and
`MAPS` at a separate directory on Drive.

```bash
python -u -m fiber9q.tracing.map_study --colab \
  --b3 "$B3" --v2 "$V2" --out "$MAPS"
```

The command uses `/content` by default. It loads both B3 steps 6000
and 10000, checks each 264³ export against the native ranking and
keeps the original selection intact. It checks the B3 winner in
`selected.json` against the final training history, the native ranking
in `results.json` and the 264³ export digest. It loads V2 step 6000
and checks the SHA-256 of the published Qual V2 checkpoint. It keeps
the training directories unchanged. A provisional B3 `best.json`
alone cannot identify the native winner.

All four checkpoints use 256³ windows with a 12-voxel halo on the same
eight Dataset004 S1A validation cubes at 9 µm. Each model runs 22
windows for a total of 88 plus warm-ups. Reuse each BF16 forward pass
for five temperatures. Set `p = P(V) + P(H)` and apply
`q = sigmoid(logit(p) / T)` before ridge extraction. Keep the V:H
ratio and preserve the endpoints. T = 1 leaves both channels unchanged.
The other values are 0.75, 0.50, 0.35 and 0.25. The native worker
uses a ridge threshold of 0.25 and links each cube independently.
This gives 160 complete traces. Count the shared network and map
transfer time once per model and cube when estimating the total cost.
The ridge timer includes the transform. Worker memory peaks include warm-up.

### Read the measurements

- **Localization.** Measure recall on 715,646 distinct human sites
  with a known family. The geometric rule assigns 1,079 human runs to
  V and 1,186 to H. It excludes 47 ambiguous runs from family scoring.
  Compare hits at the annotated voxel and within 9 µm. Family recall
  requires the correct V or H vote. Equal votes abstain. Pool counts
  across cubes. Compare thresholds of 0.25, 0.50 and 0.75 and equal volume budgets of 5%,
  10% and 20% per cube. Use the original rank with flat ZYX tie order.
  Temperature preserves rank and the family vote, so the budget scores
  stay fixed. A threshold of 0.50 also selects the same sites.
- **Response distribution.** Inspect histograms, mean binary entropy
  and the fraction with `0.1 < q < 0.9`. The report separates human
  sites from the whole volume. Low entropy alone cannot establish
  accuracy or calibration. Unmarked voxels can contain fibres.
- **Transverse profiles.** Use human geometry to choose up to 4,096
  candidate centres per cube and retain isolated sections with a
  usable tangent. This yields 29,792 centres and 119,168 profiles
  across the eight cubes. Sample four lines per centre from −36
  to +36 µm in 2.25 µm steps in the normal plane. Apply temperature on the voxel grid
  before trilinear interpolation. Report peak displacement and full
  width at half maximum for eligible detections. Read the detection
  and censored counts with the widths. Profiles and contrast at 27 µm
  include missed detections. Each valid cube summary has equal weight.
- **Shape controls.** Compare the responses with hypothetical binary
  tubes of radius 4.5, 9, 18 and 27 µm and a Gaussian with a standard
  deviation of 13.5 µm within 18 µm. The
  [public Qual training code](https://github.com/Qualzz/afv-fiber-9um-training-v2/blob/70b1f7bafe87872ba8c55d269a28adf229389bce/afv_training/augmentations.py#L134-L150)
  separates sparse semantic targets on curves from an auxiliary
  Gaussian target. These comparisons describe model responses.
  Human centre lines provide no physical diameter measurements.
- **Paired hits.** Compare the top 10% map with each rasterized trace
  on the same human sites. Count same-family hits at zero and 9 µm.
  A map hit can lack a corresponding path. The tracer uses the full
  field, so a path can also cross sites outside the top 10%.
- **Traces.** Compare balanced continuity and same-family length
  coverage at 18 µm using the [trace definitions](#geometry-and-evidence).
  Sharpening can change ridge detection and path linking even when
  the top 10% stays fixed. Compare models first at T = 1. Treat
  temperature choices on S1A as exploratory. B3 selection used S1A.
  Qual training overlap is uncertain. S3 stays reserved.

### Inspect and resume a comparison

Open `summary.png`, `profiles.png`, `shape.png`, `distributions.png`
`transfer.png` and `b3_delta.png` under
`$MAPS/<first 16 characters of the protocol digest>/`. Use `summary.csv`, `cubes.csv`, `scores.csv`
and `paired.csv` with `results.json` for the numeric comparisons.
Each `cubes/<id>/` directory contains `receipt.json`, 20 trace files
such as `b3_6000-1000.bin` for T = 1 and two figures. `maps.png` shows CT, total presence, family detail and the
top 10% mask. `temperatures.png` compares all five temperatures.
Human support determines the slice and detail region. The scores use
the full cubes. Repeat the command to reuse verified cube outputs.
Each receipt covers all four checkpoints. Version 2 uses a separate
protocol digest. It recomputes the four maps because the previous study
retained only rendered slices and summary statistics for the maps.
The B3 difference figure subtracts step 10000 from step 6000 for each
cube and temperature. The final row compares the pooled measurements. If interrupted, rerun the same
configuration to recompute cubes with incomplete or damaged results.
The report uses the peak of NVML samples when all workers have at
least one sample. Otherwise it labels the peak of the native pool.

The `test_map_*.py` tests cover input identity, score invariants,
profile geometry, image alignment, reporting and recovery. The native
self-test checks the temperature transform. On a 64³ CPU crop, the
T = 1 maps and curve files matched the single-pass outputs byte for
byte for three networks. That check used test weights for B3 and V2
and the published Qual V2 checkpoint. The CUDA worker compiled for
SM120. A full run with trained checkpoints on Blackwell remains open.

## Ensemble diagnostic before B4

Use the completed `B3` and `V2` directories from the matched comparison.
Set `DIAG` to a separate directory on Drive. Run from the same Colab
environment with the prepared Dataset004 cubes at 9 µm.

```bash
python -m fiber9q.tracing.diagnostic --colab --device cuda \
  --b3 "$B3" --v2 "$V2" --out "$DIAG" --base /content
```

The worker caches FP32 vertical and horizontal probabilities for each
256³ window, including a 12-voxel halo. Each full run uses nine S5
and 88 S1A inference windows, excluding warm-ups. Each tracer trial reuses
the predictions, applies temperature to total presence and recomputes
ridges and paths.

| Ensemble | V2-6000 | B3-6000 | B3-10000 |
| --- | ---: | ---: | ---: |
| E1 | 0.50 | 0 | 0.50 |
| E2 | 0.70 | 0 | 0.30 |
| E3 | 0.30 | 0 | 0.70 |
| E4 | 0.50 | 0.50 | 0 |
| E5 | 1/3 | 1/3 | 1/3 |
| E6 | 0.50 | 0.25 | 0.25 |

Each row defines three ensembles. `prob` takes the weighted arithmetic
mean of each probability channel.
`logit` takes the normalized weighted geometric mean of background,
vertical and horizontal probabilities, with a floor of 1e-7.
`rank` takes the weighted mean of presence midranks, then combines the
member quantiles at that rank with the same weights. It uses the family ratio
from `prob`. Presence and rank each use 65,536 levels. Each cube voxel
counts once in the empirical distributions, including in overlaps.

### Calibrate the tracer on S5

For each of the 21 candidates, compare T = 1, 1.25, 1.5 and 2 at
seven ridge thresholds from 0.10 through 0.40 in steps of 0.05.
This gives 1,764 traces over three cubes. Maximize balanced continuity,
then skeleton recall. Break ties by proximity to T = 1 and then to
threshold 0.25. Resolve remaining ties in design order. Freeze each
choice before validation. Qual V2 serves only as a validation reference.

### Compare paired results on S1A

Compare all 22 models at T = 1 and threshold 0.25. Also evaluate
each internal candidate with its S5 settings. The eight cubes give
344 comparisons before reuse of identical traces. Check the paired
changes by cube. The trace timer covers ridge extraction and linking.
Network inference, fusion and scoring have separate costs.

At T = 1, check the top 5%, 10% and 20% of each volume. Examine
complementary hits and gaps along human paths at the top 10%.
Compare transverse profiles and parallel fibre separation for the four
checkpoints and the S5 winner from each fusion method. Unmarked voxels
have unknown status. Earlier checkpoint selection used S1A. Keep S3
reserved for independent evaluation.

Inspect `protocol.json`, `calibration.csv` and `selection.json` for the
grid and choices. Read `validation.csv`, `cubes.csv`, `paired.csv`
and `results.json` alongside the summary figures. Each `cubes/<id>/`
directory contains trace files and figures. Repeat the same command
to resume. The command reuses each completed candidate per S5 cube
and each completed S1A cube.
