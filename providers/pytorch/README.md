# Optional PyTorch inference

Use an isolated Python 3.11 or 3.12 environment with
`winding-field-cli[models]==2.1.1` from [the pinned source](../../components/cli/pyproject.toml).
Activate it before invoking the provider so that its `python3` is first on
`PATH`. The provider verifies the checkpoint against the installed model's
SHA-256 pin before loading and requests offline operation.

```sh
build/sprezzatura infer --config ct.json --model sd2 --device cpu \
  --provider "$PWD/providers/pytorch/sprezzatura-ai" \
  --checkpoint /absolute/path/to/sd2.pt --output predictions
build/sprezzatura run --config predictions/recipe.json --output reconstruction
```

Only the first command needs the provider and model. Supply a calibrated CT
recipe on an aligned grid. Each invocation processes one window. SD2 and
Qual V2 require uint8 intensities. Qual V2 requires a 128³ window.
The provider emits only the prediction maps used by the native workflow.

| Model | Files | Layout |
| --- | --- | --- |
| `sd2` | `presence.npy` | ZYX |
| `qual-v2` | `presence.npy`, `qual.npy` | ZYX, ZYX × 2 (vertical, horizontal) |
| `winding-surface` | `surface_prob.npy`, `normal_xyz.npy`, `phase.npy` | ZYX, ZYX × 3 (XYZ), ZYX |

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

For a batch, use [infer-tiles](../../docs/native-infer-tiles.md). The
PyTorch worker loads the pinned model once and processes host-selected
CT windows over a private local socket. Winding Surface includes the
FP16 embedding in this mode. The CPU smoke suite verifies session reuse
by removing a synthetic SD2 checkpoint after the first request and
submitting a second request over the same socket.
