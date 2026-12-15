# Native model worker

`sprezzatura-nn` runs the Qual V2 fibre network and the winding-surface
network without Python. It speaks the stream protocol of the
[fibre stream](native-fibres.md) and the
[winding stream](native-winding.md). Pass its absolute path as
`--provider`. The PyTorch worker `providers/pytorch/sprezzatura-ai`
stays the reference and the default.

No GPU has run the CUDA backend. The CPU backend is the tested part.
Read [the limits](#know-the-limits) before you rely on a speed.

## Build

CMake builds `sprezzatura-nn` with the workflow (`WF_NN`). The CPU
backend needs no GPU library. `-DWF_CUDA=ON` adds the CUDA backend when
CMake finds cuDNN 9 and cuBLAS. Set `CUDNN_ROOT` if cuDNN is outside the
CUDA toolkit.

## Run

```sh
sprezzatura fibres --config fibres.json --provider /abs/sprezzatura-nn \
  --checkpoint checkpoint_final.pth --device cuda:0 --output run
sprezzatura winding --config winding.json --provider /abs/sprezzatura-nn \
  --checkpoint winding-surface.pt --device cuda:0 --output plan
```

The worker reads the PyTorch checkpoint itself. It accepts the pinned
SHA-256 of each published model. `SPREZZATURA_NN_CHECKPOINT_SHA256` names
one more accepted digest, for a test model.

| Variable | Values | Meaning |
| --- | --- | --- |
| `SPREZZATURA_NN_LAYOUT` | `first`, `last` | Channel order of the activations. |
| `SPREZZATURA_NN_PRECISION` | `fp32`, `bf16` | Winding-surface storage. The default is `bf16` on CUDA. |
| `SPREZZATURA_NN_THREADS` | a count | Threads of the CPU backend. |
| `SPREZZATURA_NN_ALGORITHMS` | `heuristic` | cuDNN picks the algorithm without a measurement. |
| `SPREZZATURA_NN_TF32` | `0` | Disables TF32 in the cuBLAS products. |

The worker ignores the `ENGINE` argument of the protocol. It has no
compile step.

## Read a checkpoint

The reader opens the stored zip archive of `torch.save`. It reads the
pickle stream as data. It builds containers, numbers, strings and
tensor records. It evaluates no pickled call. A tensor with strides is
gathered in C order. The reader refuses a compressed archive.
`sprezzatura-nn inspect CHECKPOINT` lists the digest, the tensors and the
scalar leaves.

## The networks

The Qual network is the residual encoder U-Net of the checkpoint. The
worker derives stages, widths and strides from the weights. It
normalises each window, runs instance normalisation with a leaky ReLU
and takes the softmax in float32. The reply holds the pooled bytes, both
maps or the [ridge nodes](native-ridge.md#measure-the-nodes).

The winding-surface network is `atlas_joint_192_v4`: the convolution
patch embedding, ten attention blocks with rotary positions and
normalised queries and keys, the decoder and the band, normal, phase and
embedding heads. The worker reduces each window to field nodes on its
device and replies with the uncompressed archive of the window.
It supports no other winding-surface model.

One set of kernels serves both backends. The CPU backend runs them in
threads. The CUDA backend runs them as device kernels, convolutions in
cuDNN and attention products in cuBLAS.

## Check a backend

`sprezzatura-nn selftest DEVICE [fp32|bf16] [first|last]` runs 22
operations on fixed data and compares each with the CPU float32
reference. The limit is 2e-4 of the largest value for `fp32` and 4e-2
for `bf16`. Run it on each new GPU before a stream.

`sprezzatura-nn-fp8 [DEVICE [CHANNELS [WIDTH]]]` asks cuDNN for a 3D
convolution with FP8 E4M3 tensors and prints its time against float32
and bfloat16. It is a probe. The worker has no FP8 mode.

## Measured agreement

These runs used the CPU backend and small test models with random
weights, on 15 December 2026. The comparison scripts need PyTorch and are
not part of the repository.

| Case | Result |
| --- | --- |
| Qual, `fp32`, both layouts, 3 windows of 64 | At most 1 byte level from PyTorch; 0.0013 % of bytes differ. |
| Qual, `bf16` emulation | At most 3 levels; 0.18 % of bytes differ by more than 1. |
| Ridge nodes, 3 synthetic scenes | Equal node counts; positions within 7.6e-6 samples. |
| Winding-surface, `fp32`, full and half resolution heads | Probability within 1e-6, normal 1e-5, phase 2.4e-6, gradient 2.5e-7. |
| Winding-surface, `bf16` emulation | Differences near 1 %. |
| `sprezzatura fibres` and `sprezzatura winding` with this worker | Both end with their products. |

## Know the limits

- The CUDA backend passed a type check with Clang only. No compiler
  built it for a device and no GPU ran it.
- The published checkpoints did not run through this worker.
- No timing exists. PyTorch already calls cuDNN, so the expected gain
  for Qual is small.
- Attention builds the score matrix in float32 with cuBLAS. PyTorch uses
  a fused attention kernel. The winding-surface network can be slower
  here than in PyTorch.
- `bf16` on the CPU is an emulation for tests.

[Contract C-SDK-022](../../specs/sdk.md#c-sdk-022-native-model-worker)
