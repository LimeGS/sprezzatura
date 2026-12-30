# Explicit model provider

The C++ executable runs the scientific workflow using classical CT or
stored predictions. A separate command can create predictions when a
trusted provider and checkpoint are available. The standalone archives
ship without weights. Supply an external batch provider for `infer` and
`infer-tiles`. The [Python adapter is retired](../../../providers/pytorch/README.md).

The native `sprezzatura-nn` worker implements streaming, not batch inference.
Use `sprezzatura` for these examples. The Python entry point is `sprezzatura-sdk`.

## Before inference

1. Use a [native CT recipe](../../tutorials/native-workflow.md) with explicit calibration.
2. Match the selected CT crop to the declared grid shape.
3. Select a new output path outside the CT source.
4. Select a trusted executable through an absolute path.
5. For inference, select `cpu` or an indexed device such as `cuda:0`.

The inference device applies to the provider. This command accepts offline
CPU reconstruction settings. Supply a trusted external batch provider.

```sh
sprezzatura infer --config ct.json --model winding-surface --device cpu \
  --provider /absolute/path/to/batch-provider --checkpoint /absolute/path/to/weights.pt \
  --output frozen
sprezzatura run --config frozen/recipe.json --output reconstruction
sprezzatura verify --output reconstruction --chunk 16
```

The optional `surface` and CPU solver settings carry over to reconstruction.
A surface level retains the cropped CT in the generated recipe for final
sampling. After you remove the provider executable, environment and
checkpoint, you can run the reconstruction. While you use the resulting run, keep the frozen directory in place.

## Executable contract

Only the CLI caller selects the absolute executable path. Recipes and
MCP requests cannot launch a provider. The child inherits the caller's
environment and permissions. Select a trusted executable and environment.
The child runs without sandbox isolation. The host passes four arguments
in order after the program name.

1. Model name
2. Device
3. Absolute checkpoint path
4. Absolute private staging directory

The host writes C-order ZYX `ct.npy` there. For this command, the host
retains uint8 CT and converts other accepted intensities to binary64.
The provider leaves `ct.npy` unchanged. It creates one regular file per
listed output and exits with status zero. The host rejects extra files,
symbolic links and multiply linked files.

| Model | Inputs | Outputs |
| --- | --- | --- |
| `winding-surface` | Numeric CT | `surface_prob.npy`, `phase.npy` and `normal_xyz.npy` with final XYZ dimension |
| `sd2` | uint8 CT | `presence.npy` |

Scalar outputs use the ZYX input shape. Surface probabilities use [0, 1].
Phase uses turns. Normal components use XYZ order. The
[observation adapter](../../ref/native-observations.md) applies the physical spacing
during reconstruction. Each invocation covers one aligned window.

The interface carries the maps needed for native reconstruction. For archived embeddings and AFV cuts
use [winding-tiles-v1](../field/native-winding-import.md). Supply precomputed
[Lasagna products](native-prediction.md) for that route.

## Verify the result

The CLI validates predictions, constraints and file inventory before it
publishes a new output directory. It compares source, provider, staged
CT and checkpoint hashes across inference. The recipe pins its arrays
and `PREDICTION.json` using SHA-256. On reload the engine checks frame,
calibration, spacing, shape, model layout and array digests against the
receipt.

These hashes bind local artifacts. They do not authenticate
provider identity or prove model accuracy. Provider failures stop the
command without a fallback.

The optional `device` in `PREDICTION.json` records the provider selection
(`cpu` or `cuda:N` with a canonical nonnegative ordinal). Reloading the
receipt leaves solver selection to the recipe. A winding manifest may
include `sync`, an object of producer diagnostics. Its members are
extensions. The signed tiles supply the signs used during reconstruction.
