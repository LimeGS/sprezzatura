# Explicit model provider

The C++ executable runs the scientific workflow using classical CT or
stored predictions. A separate command can create predictions when a
trusted provider and checkpoint are available. The standalone archives
ship without model runtimes or weights. The full repository includes a
PyTorch provider in `providers/pytorch`.

```sh
sprezzatura infer --config ct.json --model winding-surface --device cpu \
  --provider /absolute/path/to/sprezzatura-ai --checkpoint /absolute/path/to/weights.pt \
  --output frozen
sprezzatura run --config frozen/recipe.json --output reconstruction
sprezzatura verify --output reconstruction --chunk 16
```

Use a [native CT recipe](native-workflow.md) with explicit calibration.
The selected crop and grid shape must agree. The optional `surface` and
CPU solver settings carry over to the reconstruction. A surface level
retains the cropped CT in the generated recipe for final sampling. Use
`cpu` or an explicit device such as `cuda:0` for inference. Reconstruction
can run after removing the executable, environment and checkpoint of the
provider. Keep the frozen directory in place while using the resulting run.

## Executable contract

Only the CLI caller selects the absolute executable path. Recipes and
MCP requests cannot request execution. The child inherits the caller's
environment and permissions. Choose a trusted executable and environment.
The provider process is not a sandbox. Arguments after the program name
are model, device, absolute checkpoint and absolute private staging
directory. The CPU workflow writes a C-order ZYX `ct.npy` there. The
provider writes only these NPY arrays and exits successfully.

| Model | Inputs | Outputs |
| --- | --- | --- |
| `winding-surface` | Numeric CT | `surface_prob.npy`, `phase.npy` and `normal_xyz.npy` with final XYZ dimension |
| `sd2` | uint8 CT | `presence.npy` |
| `qual-v2` | uint8 CT, 128³ | `presence.npy` and `qual.npy` with final vertical and horizontal channels |

Each invocation covers one aligned window. The interface carries the maps
needed for native reconstruction. For archived embeddings and AFV cuts
use [winding-tiles-v1](native-winding-import.md). Supply precomputed
[Lasagna products](native-prediction.md) for that route.

The CLI validates predictions, constraints and file inventory before
publishing a new output directory. It compares source, provider, staged
CT and checkpoint hashes across inference. The recipe pins its arrays
and `PREDICTION.json` using SHA-256. On reload the engine checks frame,
calibration, spacing, shape, model layout and array digests against the
receipt. These hashes bind local artifacts. They do not authenticate
provider identity or prove model accuracy. Provider failures stop the
command without a fallback.
