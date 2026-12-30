# Command catalogue

Each generated page describes one [catalogue entry](../../apps/native/catalogue.json).
Run [the site build](../api.md#build-the-documentation-site) to browse the index below in a local checkout.
The entries describe the standalone workflow executable and its in-process wrappers.
The [prepared solver](native.md), [SDK console](sdk.md) and [MCP server](native-mcp.md) have distinct entry points.

## Choose an input

Use the [recipe dictionary](recipe.md) for a native JSON file.
Use the [environment reference](environment.md) for process settings, model selection and worker policy.
The option tables on the linked command pages describe the standalone executable.

- To use a prepared document, give its path with `--config`. A reader label in the SDK catalogue can differ from a literal JSON schema.
- For inline CT, supply `--source`, `--voxel-um`, `--frame`, `--sheet-step` and `--calibration` together. Omit `--config`.
- To create a mesh from inline CT, add a supported `--level`. First inspect field range and support.
- Use the [staged plane example](../pipeline/README.md#run-one-stage-at-a-time) to check a complete route.

## Read an entry

- The synopsis shows required options and value types. Replace placeholders before use.
- Use the value column for units and choices. The next column gives the default or a requirement. Read the conditions before you combine settings.
- A switch takes no value. Omit the switch to leave it off. For other options, use separate words for the name and value.
- The queue section describes catalogue routing. The active deployment controls permission and availability.
- Examine the [return code](../tutorials/native-workflow.md#interpret-process-results) and the operation result.

## Parser rules

Use `sprezzatura --version` for the catalogue schema. Use `sprezzatura doctor` for the engine identity.
Use `sprezzatura --help` or append `--help` or `-h` to a catalogue command.
The prepared row solver has separate help at `sprezzatura wfrows --help`.

The workflow parser rejects duplicate keys, empty values and values that start with two dashes.
Do not combine a key and value with an equals sign. Quote paths with spaces.
Unless the option specifies a different syntax, use JSON numbers for numeric arguments.

## Coverage limits

At the baseline, the [native parser](../../apps/native/workflow.cpp) also reads
`--surface-cuda` and `--surface-precision` for `reconstruct` and `benchmark`.
The catalogue omits those switches. Do not assume generated Python or queue support.
These forms also need special handling.

| Form | Meaning and selection |
| --- | --- |
| `sprezzatura resources inspect --json` | Use this exact form to read host resources and visible devices before you select workers. |
| `sprezzatura mcp --root DIRECTORY` | Start the [local stdio server](native-mcp.md) at the selected project root. This operation requires the executable. |
| `--native-iterations N` | Alias for `--iterations N` in the workflow parser. Select only one spelling. Prefer the catalogue spelling. |
| `--engine native` | Optional on prepared build, mesh, render and surfaces. The executable rejects this key on prepared resume and verify. The worker assignment parser instead requires it on prepared jobs. |

For a new `scroll run`, use the [volume procedure](../tutorials/native-volume.md).
The catalogue describes an existing output directory. The command also accepts a new destination.
Before you make a workspace or use one again, read the guide.

For `reconstruct --audit`, distinguish [the three audit routes](../guides/field/native-reconstruct.md#coordinate-conventions-and-limits).
A successful file verification alone leaves the physical review open.
