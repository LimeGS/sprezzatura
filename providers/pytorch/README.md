# Optional PyTorch inference

Use an isolated Python 3.11 or 3.12 environment with
`winding-field-cli[models]==2.1.1` from [the pinned source](../../components/cli/pyproject.toml).
Activate it before invoking the provider so that its `python3` is first on
`PATH`. The provider verifies the checkpoint against the installed model's
SHA-256 pin before loading and requests offline operation. Use a trusted
provider directory and interpreter. The child inherits the caller's
permissions. A missing checkpoint or digest mismatch stops inference.

Select a calibrated CT recipe on an aligned grid. The example assumes
a native build at `build/sprezzatura`, a local SD2 checkpoint and new
output directories.

```sh
build/sprezzatura infer --config ct.json --model sd2 --device cpu \
  --provider "$PWD/providers/pytorch/sprezzatura-ai" \
  --checkpoint /absolute/path/to/sd2.pt --output predictions
build/sprezzatura run --config predictions/recipe.json --output reconstruction
```

Only the first command needs the provider and model. Each
[`infer`](../../docs/native-infer.md) invocation processes one window.
The provider reads `ct.npy` without pickle. It creates C-order FP32 maps
using exclusive file creation. Probability maps use [0, 1]. Phase uses
turns. The native workflow consumes the following maps.

| Model | Files | Layout |
| --- | --- | --- |
| `sd2` | `presence.npy` | ZYX |
| `qual-v2` | `presence.npy`, `qual.npy` | ZYX, ZYX × 2 (vertical, horizontal) |
| `winding-surface` | `surface_prob.npy`, `normal_xyz.npy`, `phase.npy` | ZYX, ZYX × 3 (XYZ), ZYX |

## Preprocessing and interpretation

The [pinned model adapters](../../components/cli/src/winding_field/models.py)
prepare windows differently. The host supplies CT in ZYX order.

* SD2 requires uint8 CT. It subtracts the FP32 window mean and divides by
  the larger of the population standard deviation and `1e-6`. It repeats
  high edges to multiples of 32, then trims predictions to the input shape.
* Qual V2 requires a 128³ uint8 window. Its
  [normalizer](../../components/cli/src/winding_field/_vendor/qual_model.py)
  subtracts the window mean and floors the standard deviation at 10.
  Presence equals one minus the background softmax probability. The next
  two channels give vertical and horizontal fibre probabilities.
* Winding Surface requires finite 3D CT after FP32 conversion. It repeats
  high edges to multiples of eight and crops the outputs. On CUDA devices
  with BF16 support, the adapter enables BF16 autocasting.

The provider performs inference only. It supplies no training set,
validation split, independent test set, holdout manifest or ground truth.
The host derives masks and constraint rows from predictions. These derived
values cannot independently validate the model that produced them.
Checkpoint hashes establish byte identity. They cannot establish separation
between training and evaluation volumes. The [SDK contracts](../../docs/specs/sdk.md)
record the unresolved accuracy and data leakage criteria.

## Optional CPU smoke test

```sh
python3 -I providers/pytorch/smoke.py -v
```

The test runs the provider entry point in-process with synthetic checkpoints.
It uses a small SD2 configuration, a narrower seven-stage Qual network and
an Atlas model with half-resolution winding heads. The Atlas checkpoint
needs about 255 MiB of temporary space. Only the test process changes the
expected hashes for its generated weights. Separate rejection cases use
the original pins. No public weights or network downloads are needed.
These checks exercise loading, CPU forward passes, cropping, channel order
and file contracts. They do not measure trained model accuracy.

## Batch inference

For a batch, use [infer-tiles](../../docs/native-infer-tiles.md). The
PyTorch worker loads the pinned model once and processes host-selected
CT windows over a private local socket. Winding Surface includes the
FP16 embedding in this mode. The CPU smoke suite verifies session reuse
by removing a synthetic SD2 checkpoint after the first request and
submitting a second request over the same socket.
