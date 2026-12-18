# Core and CLI import boundary

For a comparison, use [make reference-packages](isolated-products.md).
Install the paired wheels in its generated `reference.txt` within the comparison
environment. The historical Core revision predates these public entry points.
To reproduce the historical cut, pair the original CLI with the original Core.
Retain package hashes because the integrated build still carries upstream version numbers.

The following ten explicit imports were private in the frozen CLI source.
The new public names retain the implementation, accepted arguments,
return values and validation errors of the original functions and classes.

| Module | Historical import | Public name and consumer |
|---|---|---|
| block_solver | _block_order | block_order validates prepared chunk plans |
| block_solver | _observations | validate_observations verifies arrays and named source receipts |
| block_solver | _restore_advice | restore_advice validates the advisory accumulator and returns a copy |
| dataset_config | _path | resolve_path updates the entry in place and checks its optional hash |
| field_runtime | _read_json | read_json reads a bounded JSON object or returns None for a missing file |
| field_solver | _FieldOperator | FieldOperator applies the unanchored Laplacian to validated tensors |
| field_store | _json_bytes | json_bytes produces canonical checkpoint bytes |
| field_store | _json_load | json_load rejects repeated keys and nonfinite numbers |
| field_store | _read_file | read_file opens a regular file and checks the optional exact byte count |
| winding_surface_observations | _assemble_blended_fields | assemble_blended_fields blends signed tiles on the requested grid |

Surface readers also use `field_store.decode_chunk`, `decode_array`,
`validate_integer` and `validate_triple` in place of private attributes.
The mesh resume identity hashes the active decoder code object. Existing
sessions can still reject source hash changes as required by their stage.
Keep the prior pair available when resuming an earlier session.

The diagnostic benchmark instruments `field_constraints.QuadraticOperator`,
`field_solver.FieldOperator` and the live sites returned by
`block_solver.solver_profile_sites()`. The phase labels are for a synchronized,
single-process profile. Preserve the independent uninstrumented timing run.

Run `bash tests/unit/core_boundary_test.sh` in a full Git checkout
at the repository root to check direct imports and module attribute accesses
in the CLI source, tests, tools and examples, including nested imports. The check uses syntax trees.
The check exports the integrated CLI and its test from `d8d9c6e` into a fresh directory.
It cannot establish runtime import resolution or the numerical equivalence of two builds.
See the [installed checks](qualification.md#environments) for candidate identity.
