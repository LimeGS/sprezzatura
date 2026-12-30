# Compare FP8 and NVFP4 with native BF16

For mixed precision and native deployment, see the [profile guide](native-precision.md).

Historical procedure. The current benchmark accepts only `winding` with
compatible EMA weights and a trusted `SPREZZATURA_NN_CHECKPOINT_SHA256`.
The retired winding weights in the examples are unavailable for current runs.
Normal inference accepts [pinned Qual V2](native-networks.md#qual-v2).

For Winding, pass `--surface-input scaled` (default) or `--surface-input raw`
to compare each precision with BF16 on the same input scale. Use the
[paired CT study](winding-input.md) to compare the scales at fixed precision.

## Run

Use a [native build](native-networks.md) with `WF_NN` enabled.
Build the [offline tools](native-precision.md#build-the-offline-tools). Supply one raw unsigned byte
cube per file in ZYX order with X contiguous. All cubes must have the same side.
Qual accepts multiples of 64. Winding accepts multiples of 16 from 32.

The default device is CPU. Pass `--device cuda:0` for a CUDA build with BF16 support.

```sh
cmake --build build/cpp --target sprezzatura-nn-quant sprezzatura-nn
build/cpp/sprezzatura-nn-quant selftest
"$SPREZZATURA_QUANT_OFFLINE" bench build/cpp/sprezzatura-nn-quant qual \
  checkpoint_final.pth 64 42-64.raw 56-64.raw 70-64.raw \
  --ridge-worker build/cpp/sprezzatura-nn > qual.json
"$SPREZZATURA_QUANT_OFFLINE" bench build/cpp/sprezzatura-nn-quant winding \
  wsm_v2_ckpt_025000.pt 64 42-64.raw 56-64.raw 70-64.raw > winding.json
```

The program stages the input once and uses batch size one. Reserve temporary
space for the input and three sets of float32 maps (25 bytes per voxel for
Qual or 61 for Winding). The report includes input, executable and model
digests. The optional ridge worker counts nodes per family. It uses the same
border as the report (default 8 samples on each face).

## What changes

Each run uses the same native BF16 backend, channel-first layout and CT.
`bf16` runs unchanged. `weights` rounds selected weights before backend
upload. `both` also rounds the input to each selected operation, including
the output of the MLP gate. The benchmark checks the layer count per cube.
Host transfers and conversion costs make these timings unsuitable for speed
or GPU memory estimates.

- Qual uses E4M3FN on the 74 encoder and decoder stage convolutions.
  The scale is the maximum absolute value divided by 448 per output channel
  for weights and per input tensor for activations. The stem, transposed
  convolutions, biases, normalization and segmentation head stay unchanged.
- Winding uses the EMA parameters and scaled CT input. Each of ten blocks
  rounds QKV, FC1 and FC2. The FP32 tensor scale is the absolute maximum
  divided by 2688. Each group of 16 consecutive reduction channels uses the
  E4M3FN rounding of its absolute maximum divided by six times that scale.

    The data use E2M1. Rows are output channels or tokens. Other projections,
    attention, decoder and refinement keep their original precision.

Both formats saturate and use nearest-even rounding. Zero blocks map to zero.
The backend stores the reconstructed operands in its usual format. CPU BF16
keeps convolution weights in float32 and packs activations in BF16. CUDA
can round the reconstructed weights again. The study does not reproduce
the accumulation order of hardware FP4 or FP8 kernels.

## Read the report

Dice compares thresholded maps with BF16 (probability at least 0.5).
Two empty masks give null. The Qual byte metric counts absolute differences
above one level after rounding to 0–255. Winding metrics use the fixed BF16
band mask.

Phase error is in turns. Wrapped error removes the nearest integer
at each voxel. Level changes compare the nearest integers without alignment.

The angle ignores normal sign. Empty bands omit phase and axis statistics.
The report measures agreement with BF16. It cannot establish accuracy against
labels or count sheet changes in reconstructed surfaces.

## CPU pilot on PHercParis4

Use [Scroll1A at 7.91 µm](https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/volumes_zarr_standardized/54keV_7.91um_Scroll1A.zarr/0/).
The three chunk keys in ZYX order are `42/25/26`, `56/30/40` and `70/35/35`.
Decode each 128³ Blosc chunk and take [32,96) along each axis.
Save the contiguous bytes under the names in the example in the same order.
The scan remains subject to the [data terms](https://dl.ash2txt.org/LICENSE.txt).

Linux CPU, GCC with -O3 -march=native, four worker threads, 64³ windows,
48³ cores. The BF16 unpooled Qual bytes and the Winding band and phase maps
matched the native stream and surface-maps references on the first cube.

| Measure | Weights | Weights and inputs |
| --- | ---: | ---: |
| Qual mean Dice over six family masks | 0.9846 | 0.9781 |
| Qual probability MAE | 0.001397 | 0.001999 |
| Qual node count (777 in BF16) | 805 | 795 |
| Winding mean band Dice over three windows | 0.9756 | 0.9609 |
| Winding level changes over 61,483 BF16 band voxels | 3.43% | 8.18% |

| Chunk | Winding level changes with both | Phase MAE in turns | Wrapped MAE | Median axis error |
| --- | ---: | ---: | ---: | ---: |
| 42/25/26 | 17.55% | 0.16786 | 0.08892 | 1.014° |
| 56/30/40 | 2.88% | 0.03501 | 0.03345 | 0.512° |
| 70/35/35 | 0.061% | 0.00573 | 0.00573 | 0.225° |

The median integer offset was zero in each window. These crops are smaller
than the usual inference windows. They do not establish behavior on a full
scroll, CUDA agreement, or a speedup.
