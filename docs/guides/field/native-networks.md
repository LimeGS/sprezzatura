# Native model worker

`sprezzatura-nn` runs explicitly pinned fibre U-Net checkpoints (including
[Qual V2](#qual-v2)) and WSM v3
without Python. It speaks the stream protocol of the
[fibre stream](native-fibres.md) and the
[winding stream](native-winding.md). It is the default worker for `sprezzatura fibres` and `sprezzatura winding`.

Without `--provider`, both commands use the worker that `SPREZZATURA_PROVIDER` names.
If that variable is empty or unset, the commands first search beside the executable or SDK library.
They then check `../bin/sprezzatura-nn` relative to that directory.
The bundled Python provider and
the published WSM v1 and v2 checkpoints remain retired. Neither Qual V2 nor
WSM v3 has production qualification.

One A100 ran the published Qual V2 and winding-surface v2 checkpoints
through the CUDA backend and compared them with PyTorch. No GPU has run
the first winding-surface network.
Read [the limits](#know-the-limits) before you rely on a speed.

## Build

CMake builds `sprezzatura-nn` with the workflow (`WF_NN`). The CPU
backend needs no GPU library. `-DWF_CUDA=ON` adds the CUDA backend when
CMake finds cuDNN 9 and cuBLAS. If cuDNN is outside the CUDA toolkit, set
`CUDNN_ROOT`.

`-DWF_NN_CUDNN_FRONTEND=<directory>` names the include directory of the
[cudnn-frontend](https://github.com/NVIDIA/cudnn-frontend) headers of NVIDIA.
This option enables cuDNN fused attention for winding-surface networks with `bf16` storage.
Fused attention requires GPU compute capability 8.0 or later.
If the GPU lacks this capability or you omit the option, the backend multiplies the score matrices with cuBLAS.

Name the toolkit if the host has more than one:
`-DCMAKE_CUDA_COMPILER=<toolkit>/bin/nvcc -DCUDAToolkit_ROOT=<toolkit>`.
Set `CMAKE_CUDA_ARCHITECTURES` for a GPU that the compiler does not
target by default, for example `75` for a GTX 1660.

## Check the installed CLI on the CPU

From the full checkout, point the test at the extracted CLI with
`sprezzatura-nn` beside it. The package check runs this test with `WF_NN=ON`.

```sh
cmake --build build/cpp --target native_inference_chain
build/cpp/native_inference_chain /abs/sprezzatura-cli/bin/sprezzatura
```

The C++ test driver creates a small CT ramp and
synthetic checkpoints. It runs both native workers with an empty search
path. The solver consumes the traced pairs and a synthetic surface
tile. The test pauses and resumes the solve, checks the mesh,
and compares the three exported layers with the CT ramp at the TIFXYZ
coordinates. A second solve omits the pairs to check their effect on the
field and the exported pixels.

For the separate archives, pass the reconstruction executable and
`--provider /abs/sprezzatura-nn/bin/sprezzatura-nn`. The package check
compares the hashes of the pairs, field, OBJ and TIFF files from both
installations. Each run also verifies its own workspace receipts on replay.

This checks integration on synthetic data. Comparisons with published
weights and hardware measurements have separate evidence below.

## Run

```sh
SPREZZATURA_NN_CHECKPOINT_SHA256="${FIBRE_PIN:?}" sprezzatura fibres \
  --config fibres.json --checkpoint fibre-unet.pt --device cpu --output run
SPREZZATURA_NN_CHECKPOINT_SHA256="${SURFACE_PIN:?}" sprezzatura winding \
  --config winding.json --checkpoint winding_surface_model_v3.pt --device cpu --output plan
```

The worker checks the SHA-256 before it parses the archive. It checks each
block against the original digest pass before use. Supply the pin from
an independent trusted record. The worker rejects retired digests even
when explicitly pinned.

| Variable | Values | Meaning |
| --- | --- | --- |
| `SPREZZATURA_NN_LAYOUT` | `first`, `last` | Channel order of the activations. |
| `SPREZZATURA_NN_PRECISION` | `fp32`, `bf16` | Winding-surface storage. The default is `bf16` on CUDA and `fp32` on a GPU without a bfloat16 convolution. |
| `SPREZZATURA_NN_SURFACE_INPUT` | `zscore_nonzero`, `scaled`, `raw` | Leave unset for automatic selection. [WSM v3](#winding-surface-v3) requires `zscore_nonzero`. Legacy fixtures default to `scaled` and also accept `raw`. |
| `SPREZZATURA_NN_THREADS` | a count | Threads of the CPU backend. |
| `SPREZZATURA_NN_CPU_CONV` | `direct` | Disable CPU convolution tiling only. Other optimizations stay active. |
| `SPREZZATURA_NN_ALGORITHMS` | `heuristic`, `shared` | The default measures each layer. The heuristic skips measurement. Shared mode reuses measured cuDNN rankings for identical BF16 convolution shapes within one backend. |
| `SPREZZATURA_NN_PROFILE` | `1` | The worker prints the time of each device operation to the standard error stream when it ends. |
| `SPREZZATURA_NN_ATTENTION_MIB` | 1 to 4096 | Size of the attention scores of one chunk of query rows in MiB. The default is 1024. |
| `SPREZZATURA_NN_TF32` | `0` | Disables TF32 in the cuBLAS products. |
| `SPREZZATURA_NN_POINTWISE` | `cudnn` | Runs the 1×1×1 convolutions in cuDNN. By default the CUDA backend runs them as cuBLAS matrix products with float32 sums. |

The worker records the requested `ENGINE` and reports `native` as the effective engine.
It has no Python compile step. See the [winding identity protocol](native-winding.md#recovery-and-publication).

The CUDA profile includes the driver API, runtime, cuBLAS and cuDNN versions.
It records the configured precision. It cannot certify the numerical behavior of each kernel.
If FP16 attention fails, the worker reports the failure and FP32 retry on standard error.
Keep the diagnostics with the run. Before you accept a change of backend, compare the actual outputs.

## Read a checkpoint

The reader opens the stored zip archive of `torch.save`. It reads the
pickle stream as data. It builds containers, numbers, strings and
tensor records. It evaluates no pickled call. A tensor with strides is
gathered in C order.

The reader refuses a compressed archive.
`sprezzatura-nn inspect CHECKPOINT` lists the digest, the tensors and the
scalar leaves.

## The networks

The Qual network is the residual encoder U-Net of the checkpoint. The
worker derives stages, widths and strides from the weights. It
normalizes each window, runs instance normalization with a leaky ReLU
and takes the softmax in float32. The reply holds the pooled bytes, both
maps or the [ridge nodes](native-ridge.md#measure-the-nodes).

The first winding-surface network is `atlas_joint_192_v4`.
It uses a convolutional patch embedding and ten attention blocks with rotary positions and normalized queries and keys.
Its decoder feeds the band, normal, phase and embedding heads.
The worker reduces each window to field nodes on its
device and replies with the uncompressed archive of the window.

### Qual V2

Use [Qualzz20/afv_fiber_9um_v2](https://huggingface.co/Qualzz20/afv_fiber_9um_v2/tree/2a8a26a70754a5d90aeca91f9ef8e7130e6e4f81).
The published checkpoint and model code use the Apache-2.0 license.
Keep the weights outside Git. In a new model directory, run:

```sh
FIBRE_PIN=b8519a4ce4044c93ed98af0c278628fdcdfdd8808275b3c8becd7211f38b7967
curl -fL -O https://huggingface.co/Qualzz20/afv_fiber_9um_v2/resolve/2a8a26a70754a5d90aeca91f9ef8e7130e6e4f81/checkpoint_final.pth
printf '%s  %s\n' "$FIBRE_PIN" checkpoint_final.pth | sha256sum -c -
```

Set `SPREZZATURA_NN_CHECKPOINT_SHA256` to that digest for inference.
The worker accepts either the `fibre_unet` or `network_weights` tensor group
and rejects archives that contain both. It skips `.all_modules.` duplicates
and ignores `auxiliary_weights`. Qual V2 has no production qualification.

### Winding-surface v3

Use [ScrollPrize WSM v3](https://huggingface.co/scrollprize/winding_surface_model_v3/tree/c465422ef757649cbe3e4c9e0c98316129453e71).
Keep the weights outside Git. In a new model directory, run:

```sh
SURFACE_PIN=f4a8747c12cf499ead3cb25ece58ee812b20f88eb102768046b8b601c720e0d9
curl -fL -O https://huggingface.co/scrollprize/winding_surface_model_v3/resolve/c465422ef757649cbe3e4c9e0c98316129453e71/winding_surface_model_v3.pt
printf '%s  %s\n' "$SURFACE_PIN" winding_surface_model_v3.pt | sha256sum -c -
```

Set `SPREZZATURA_NN_CHECKPOINT_SHA256` to that digest for inference.
The worker selects the normalization from the trusted pin during the identity
probe. It checks the file digest, averaged weights and `cfg.ct_norm` on load.
The profile records `surface_input=zscore_nonzero`. Use a new plan for
the new checkpoint. Legacy precision profiles and the offline quantization
benchmark do not support this normalization.

The [model](https://github.com/ScrollPrize/villa/blob/4aedfb25892acd8f2b662b6e6d50cc845df5335c/vesuvius/src/vesuvius/neural_tracing/winding_models/atlas_surface/model.py#L52-L101)
uses [nonzero population statistics](https://github.com/ScrollPrize/villa/blob/4aedfb25892acd8f2b662b6e6d50cc845df5335c/vc_reader/src/cpp/transforms/cpu/normalization.hpp#L87-L163).
For each padded uint8 cube, compute the mean and population standard
deviation over nonzero samples. For each such sample, subtract the mean
and divide by the larger of the deviation and `1e-6`. Zeros stay zero.
Empty and constant cubes give zero normalized input. The phasor head uses
the source CT for the foreground mask.

WSM v3 constructs the [Compass rotary mixing matrix](https://github.com/ScrollPrize/villa/blob/4aedfb25892acd8f2b662b6e6d50cc845df5335c/dinovol/dinovol_2/model/rope.py#L403-L408)
in FP32. It rounds each angle product in FP32.
Before it adds the sine and cosine, it divides them by the square root of the pair count. Legacy
fixtures keep the FP64 matrix. WSM v3 retains the v2 decoder,
orientation channels, phase refinement and archive layout described below.

### Winding-surface v2

The second network is `winding_surface_model_v2` ("Atlas Surface v14").
It has the same patch embedding and attention blocks. Its decoder
resizes with trilinear weights. Its heads give the band, an orientation
tensor and a phase whose integer levels are the sheets.

It has no normal
head and no embedding head. The worker loads the averaged weights
(`ema_model`), as the published inference code does. If the averaged
model is present but incomplete, the worker rejects the checkpoint.
It cannot replace missing tensors with training weights.

The phase has three parts. Coarse heads give it at half resolution in
float32. The worker shifts each cube so that the band-weighted circular
mean of the phase is an integer. The refinement pools phasors of the band, the CT and the decoder features on a lattice of 16 cells per side.
A small network runs on this lattice in float32. The refinement adds a smooth B-spline correction.

The worker then makes the arrays of the first model:

- The normal is the main axis of the orientation tensor, by a closed
  form. The reduction orients it along the phase gradient.
- The probability is the sigmoid of the band.
- The archive has no `embedding` array. The winding import treats the
  array as optional.

The network takes cubes. The worker fills each window with zeros to a
cube. The side is a multiple of 16 and at least 32. The published
inference code fills its border tiles the same way.

The input scale is an open point of the published model. Its training
code gives the network CT values from 0 to 255. Its inference code gives
values from 0 to 1, and then the standardisation only subtracts the mean.
`scaled` follows the inference code and `raw` follows the training code.

On four windows of PHerc. 175A at side 96, `scaled` put more sheet voxels
on integer phase levels (95 to 98 %) than `raw` (88 to 97 %). At side
192 on one window the two were close (97 % and 96 %). No labelled
surface decided between them. See the [paired CT study](winding-input.md)
for PHercParis4, the effect of context and the UV rejection analysis.

One set of kernels serves both backends. The CPU backend runs them in
threads. The CUDA backend runs them as device kernels, convolutions in
cuDNN and attention products in cuBLAS. For a 1×1×1 convolution with unit stride, it uses one cuBLAS matrix product
over the positions. The linear layers of the transformer use this operation.

A normalization that ends a residual
unit adds the skip and applies the activation in the same pass. The
CUDA backend reduces the group statistics of a normalization with one
block per part of a group, so consecutive threads read consecutive
values.

## Check a backend

`sprezzatura-nn selftest DEVICE [fp32|bf16] [first|last]` runs 33
operations on fixed data and compares each with the CPU float32
reference. The limit is 2e-4 of the largest value for `fp32` and 4e-2
for `bf16`. A separate check compares WSM v3 normalization with a
two-pass float64 reference on two padded cubes. Run the self-test on each
new GPU before a stream.

`sprezzatura-nn-fp8 [DEVICE [CHANNELS [WIDTH]]]` asks cuDNN for a 3D
convolution with FP8 E4M3 tensors and prints its time against float32
and bfloat16. It is a probe. The worker has no FP8 mode.

`sprezzatura-nn surface-maps DEVICE CHECKPOINT SIDE` reads uint8 cubes
from standard input. For each cube it writes the band, the orientation
tensor, the phase and the aligned half-resolution phase as float32. Use
it to compare the v2 network with the published implementation.

## Paired BF16 benchmark

**Historical comparison of `9ebe152` with `c13bc9c`.** These commands identify the earlier experiment.
The current quantization benchmark accepts only compatible winding inputs. It rejects WSM v3.
Normal inference has a [separate model policy](#the-networks).
For current timing procedures, see the [benchmark guide](../../migration/benchmarks.md).

```text
export SPREZZATURA_NN_THREADS=4
"$SPREZZATURA_QUANT_OFFLINE" bf16 --baseline "$OLD/sprezzatura-nn-quant" \
  --candidate "$NEW/sprezzatura-nn-quant" --model qual --checkpoint "$QUAL" \
  --side 64 --output "$OUT/qual.json" "$CT"/qual64/*.raw
"$SPREZZATURA_QUANT_OFFLINE" bf16 --baseline "$OLD/sprezzatura-nn-quant" \
  --candidate "$NEW/sprezzatura-nn-quant" --model winding --checkpoint "$WINDING" \
  --side 32 --output "$OUT/winding.json" "$CT"/winding32/*.raw
```

The default two rounds reverse the run order. Each process first repeats
the first window once to warm up. The native timer starts before input
conversion and stops after the device finishes the forward pass. It
excludes checkpoint load, weight packing and output transfer. The report
includes hashes, warmup times, the median and p95 of the timed passes,
and [geometric checks](native-precision.md). The comparison failed if any of these conditions occurred.

- A value was nonfinite.
- An output bit changed, including at the border or during warmup.
- A geometry check failed.
- A map digest differed between rounds.

### CPU measurements

The pilot compared `9ebe152` with `c13bc9c` on an AMD EPYC 9V74 with
four threads, GCC 14.2 and `-O3 -march=native -DNDEBUG`. Both builds
used channel-first storage, the published V2 checkpoints and the CPU
BF16 emulation. Convolution weights and sums stayed in FP32. The three
crops per model came from entries 158, 221 and 222 of the
[PHercParis4 pilot](native-precision.md#cost-ranked-cpu-pilot-on-phercparis4).

Each build ran six timed passes per model with an eight-sample border
for geometry. The Qual 128³ and Winding 64³ checks used entry 221.
They overlap the smaller sample. Winding 96³
used a separate crop from entry 223. Each larger check measured the
first pass per build and used a border of one eighth of the side.

| Model and side | Statistic | Before (ms) | After (ms) | Speedup |
| --- | --- | ---: | ---: | ---: |
| Qual 64³ | Median | 10100.85 | 1160.23 | 8.71× |
| Winding 32³ | Median | 2371.84 | 336.69 | 7.04× |
| Qual 128³ | Single first pass | 71917.00 | 9221.66 | 7.80× |
| Winding 64³ | Single first pass | 11622.30 | 2046.41 | 5.68× |
| Winding 96³ | Single first pass | 38632.20 | 9228.23 | 4.19× |

The portable Release build used `-O2 -fno-fast-math -ffp-contract=off`
on the same host. In a separate first pass on entry 158, Qual 64³ time decreased from 14452.50 to 3097.08 ms (4.67×).
Winding 32³ time decreased from 2985.80 to 894.64 ms (3.34×). Compare timings within a build configuration.

All map bytes matched. Both Qual fibre families had Dice 1 and each
ridge node matched. Winding had zero changed rounded levels. A separate
diagnostic reconstruction at level 4 had 18,514 shared field samples,
zero level changes and raster Dice 1. Mesh and UV topology matched.
The maximum Hausdorff distance was zero for both.

Separate profiles attributed 96.6% of Qual 64³ and 92.1% of the BF16
part of Winding 32³ to convolutions. The CPU backend now tiles spatial
positions and filters. The reduction order stays the same. Threads
persist across operations.

After the convolution change, attention took
48.5% of the BF16 time on Winding 64³. The CPU now converts the right
operand once per product and reuses it across row tiles. The right
operand buffer has a 128 MiB limit. Larger products keep the direct
path. A second instrumented pass on Winding 64³ measured 0.370 s for
attention, down from 1.482 s before the product change. The same 64³
map also matched with `SPREZZATURA_NN_ATTENTION_MIB=1` to force multiple
chunks.

Qual fuses normalization, residual addition and activation with the
original BF16 rounding. Winding normalizes into the destination
without a preliminary copy.

### CUDA checks

The CUDA changes reduce block barriers for normalization and simplify
indexing for contiguous BF16 channels. CUDA 13.5 compiled and linked the
SM 120 test binaries. Both device tests skipped because the host had no
NVIDIA GPU. The study proposed tests on 128³ Qual cubes and 192³ Winding cubes.

The proposed comparison used default algorithms and a separate run with `SPREZZATURA_NN_ALGORITHMS=shared`.
These CPU timings give no estimate of CUDA latency, VRAM or whole-scroll
throughput. The pilot did not measure Winding at side 192.

## Measured agreement

These runs used the CPU backend and small test models with random
weights, on 15 December 2026. The comparison scripts need PyTorch and are
not part of the repository.

| Case | Result |
| --- | --- |
| Qual, `fp32`, both layouts, 3 windows of 64 | At most 1 byte level from PyTorch. Only 0.0013 % of bytes differ. |
| Qual, `bf16` emulation | At most 3 levels. A total of 0.18 % of bytes differ by more than 1. |
| Ridge nodes, 3 synthetic scenes | The node counts agree. The positions agree within 7.6e-6 samples. |
| Winding-surface, `fp32`, full and half resolution heads | Probability within 1e-6, normal 1e-5, phase 2.4e-6, gradient 2.5e-7. |
| Winding-surface, `bf16` emulation | Differences near 1 %. |
| Winding-surface v2, `fp32`, both layouts, cubes of 24, 32 and 48, both input scales | Band, orientation tensor and phase within 1.2e-5 of the published model. |
| Winding-surface v2, `bf16` emulation | Differences near 1 %. |
| Winding-surface v2 stream, 5 windows with zero fill and one air window | Probability within 1e-6, normal 5e-5, phase 1e-5, gradient 4e-7 of the published model with the Python reduction. |
| `sprezzatura fibres` and `sprezzatura winding` with this worker | Both end with their products, also with a v2 test model. |

### The published v2 checkpoint

These runs used `wsm_v2_ckpt_025000.pt` on a host with a GTX 1660, on
15 December 2026. The reference is the published implementation in
PyTorch, float32, on the CPU.

| Case | Result |
| --- | --- |
| CPU `fp32`, cubes of 32 and 64, both input scales | Band within 1.7e-4, orientation tensor 1.3e-5, phase 7.1e-4. The median phase difference was below 3e-6. |
| CUDA `fp32`, the same cubes | Band within 2.2e-4, orientation tensor 1.6e-5, phase 5.6e-4. |
| CUDA `fp32`, 4 windows of PHerc. 175A at side 96 | Phase within 6.8e-4, median below 2e-6. The integer level differs on at most 5.4e-6 of the sheet voxels. Band Dice at least 0.999997. Normal within 0.001 degrees in the median. |
| CPU `bf16` emulation, cube of 64 | Phase within 0.048, median 1.1e-3. The integer level differs on 0.12 % of the sheet voxels. |

One A100 with 80 GB ran the same checkpoint in `bf16` on 15 December
2026 (nvcc 13.0, cuDNN 9.14, build with `WF_NN_CUDNN_FRONTEND`, channel
order `first`). The reference is the published implementation in
PyTorch with bfloat16 autocast on the same GPU, on 4 windows of PHerc.
175A at side 192.

| Case | Result |
| --- | --- |
| Phase, 3 of the 4 windows | Median difference 9.1e-4 to 1.1e-3, largest 0.036. The integer level differs on 2.2e-5 to 1.3e-4 of the sheet voxels. |
| Phase, the fourth window | Median difference 5.6e-3, largest 0.44. The integer level differs on 0.72 % of the sheet voxels. In this window 94 % of the sheet voxels lie on an integer phase in both implementations. |
| Time for one window | 0.32 s here and 0.33 s to 0.36 s in PyTorch. Each number is the difference of two runs and can be off by 0.1 s. |

With the cuBLAS products in place of the fused attention the same
window took 0.64 s. The search of cuDNN for its algorithms takes about
5 s when the worker starts.

The same A100 ran the published Qual V2 checkpoint on 16 windows of
PHerc. 175A of side 128 with a border of 16, batches of 4. The reference
is the PyTorch worker in `fp32` on the same GPU.

| Case | Result |
| --- | --- |
| Probability bytes, `fp32` | No byte differs by more than 1 level. A total of 0.37 % of the bytes differ by 1 level. 0.048 s for a window against 0.063 s in PyTorch. |
| Probability bytes, `bf16` | 1.54 % of the bytes differ by more than 1 level from PyTorch `fp32`. PyTorch `bf16` differs on 1.53 %. 0.038 s for a window against 0.048 s in PyTorch `bf16`. |
| Ridge nodes, `fp32` | 56,432 nodes against 56,693. The median distance to the nearest PyTorch node is 0.0015 samples. A total of 0.32 % of the nodes lie more than 0.5 samples from one. 0.064 s for a window against 0.186 s in PyTorch. |
| Ridge nodes, `bf16` against PyTorch `fp32` | 56,268 nodes. A total of 0.61 % lie more than 0.5 samples from a PyTorch node. |

No run found the cause of the nodes that differ.

## Know the limits

- One GTX 1660 built the CUDA backend with nvcc 13.5 and cuDNN 9.28 on
  15 December 2026. The self-test of 31 operations passed in `fp32` in
  both layouts. That GPU has no bfloat16 convolution in cuDNN, so
  `bf16` ran only on the A100 above. For winding-surface v2, the A100 comparison above
  used a PyTorch `bf16` reference.
- The first winding-surface network did not run on a GPU. Its published
  checkpoint did not run through this worker.
- On the A100 the `fp32` self-test with the channel order `last` needs
  TF32 off: with TF32 its convolutions differ from the reference by
  1e-3. The self-test turns TF32 off in `fp32` unless
  `SPREZZATURA_NN_TF32` is set.
- The only timings on a large GPU are the A100 runs above: 4 and 16
  windows, no whole scroll.
- Without `WF_NN_CUDNN_FRONTEND`, and on a GPU below compute capability
  8.0, attention writes the score matrix and multiplies with cuBLAS. The
  winding-surface networks are then slower here than in PyTorch: about
  twice on the A100 at side 192.
- `bf16` on the CPU is an emulation for tests.
- The v2 worker gives one phase per window. The published pipeline also
  aligns the integer offsets of adjacent tiles. The field uses the
  phase gradient and the signs of the winding stream instead.
- No field was built from v2 windows. No run compared the seams of v2
  windows at side 192.

[Contract C-SDK-025](../../specs/sdk.md#c-sdk-025-native-model-worker)
