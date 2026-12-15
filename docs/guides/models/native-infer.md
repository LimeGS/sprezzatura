# Explicit model provider

The C++ executable runs the scientific workflow using classical CT or
stored predictions. A separate command can create predictions when a
trusted provider and checkpoint are available. The standalone archives
ship without model runtimes or weights. The full repository includes a
PyTorch provider in `providers/pytorch`. These examples use the native
`sprezzatura` executable. Check which executable the shell resolves when
the Python SDK command shares that name.

## Before inference

1. Use a [native CT recipe](../../tutorials/native-workflow.md) with explicit calibration.
2. Match the selected CT crop to the declared grid shape.
3. Choose a new output path outside the CT source.
4. Select a trusted executable through an absolute path.
5. For inference, choose `cpu` or an indexed device such as `cuda:0`.

The inference device applies to the provider. This command accepts offline
CPU reconstruction settings. Qual V2 requires a solver that accepts fibre
constraints. The command rejects Schwarz for this model.

```sh
sprezzatura infer --config ct.json --model winding-surface --device cpu \
  --provider /absolute/path/to/sprezzatura-ai --checkpoint /absolute/path/to/weights.pt \
  --output frozen
sprezzatura run --config frozen/recipe.json --output reconstruction
sprezzatura verify --output reconstruction --chunk 16
```

The optional `surface` and CPU solver settings carry over to reconstruction.
A surface level retains the cropped CT in the generated recipe for final
sampling. Reconstruction can run after removing the provider executable,
environment and checkpoint. Keep the frozen directory in place while using the resulting run.

## Executable contract

Only the CLI caller selects the absolute executable path. Recipes and
MCP requests cannot launch a provider. The child inherits the caller's
environment and permissions. Choose a trusted executable and environment.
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
| `qual-v2` | uint8 CT, 128³ | `presence.npy` and `qual.npy` with final vertical and horizontal channels |

Scalar outputs use the ZYX input shape. Surface probabilities use [0, 1].
Phase uses turns. Normal components use XYZ order. The
[observation adapter](../../ref/native-observations.md) applies the physical spacing
during reconstruction. Each invocation covers one aligned window.
The interface carries the maps needed for native reconstruction. For archived embeddings and AFV cuts
use [winding-tiles-v1](../field/native-winding-import.md). Supply precomputed
[Lasagna products](native-prediction.md) for that route.

## Verify the result

The CLI validates predictions, constraints and file inventory before
publishing a new output directory. It compares source, provider, staged
CT and checkpoint hashes across inference. The recipe pins its arrays
and `PREDICTION.json` using SHA-256. On reload the engine checks frame,
calibration, spacing, shape, model layout and array digests against the
receipt. These hashes bind local artifacts. They do not authenticate
provider identity or prove model accuracy. Provider failures stop the
command without a fallback.
