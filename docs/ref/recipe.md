# Native recipe fields

Use this dictionary for `sprezzatura-native-v1`. Select a different reader for a [command-specific file](commands.md).
Start with [a complete example](../tutorials/native-workflow.md) or the [small plane](../pipeline/README.md#create-the-inputs).
Run `sprezzatura plan --config recipe.json` before you create a workspace.

For older inputs, use the [historical prepared reader](../tutorials/native-workflow.md#read-a-historical-prepared-recipe).
For a prediction archive, examine the [winding manifest](../guides/field/native-winding.md#read-a-winding-manifest).

## Read a path

- A dot means a nested object. For `solver.maxiter`, put `maxiter` inside `solver`.
- Brackets mean one element of an array. Omit both the dots and the brackets from the key names.
- The default applies only when the enclosing object and the selected route permit the key.
- A file descriptor here is a JSON object that identifies an input. Use its path relative to the recipe directory.
- In an inline document, use `sprezzatura-inline-v1` and the [inline option names](commands.md#choose-an-input) without the two leading dashes.

Keep physical XYZ coordinates separate from ZYX array indices.
The field level selects a surface. The pixel pitch controls raster sampling. The layer offsets select positions along a normal.
For an input change, prepare a new workspace and compare the result with the previous one.

See the [reader](../../engine/src/workflow/recipe.cpp), [command parser](../../apps/native/workflow.cpp) and [environment settings](environment.md).
