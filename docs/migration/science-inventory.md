# Find Python functions and possible C++ replacements

Use this index to plan a comparison. Use [qualification](qualification.md) to assess actual results.
A source match alone cannot show numerical equivalence or release readiness.

Run these commands at the repository root with Bash, Git, jq, Make, a C++20
compiler, nlohmann/json, OpenSSL development files and Python 3.12.
The [syntax reader](../../python/sprezzatura/tests/definition_ast.py) uses the Python standard library.
It parses the source without loading a product or running a solver.

```sh
bash tools/repo/science_inventory.sh
bash tools/repo/science_inventory.sh --csv > /tmp/science.csv
bash tools/repo/science_inventory.sh --csv --kind gap
bash tools/repo/science_inventory.sh --csv --kind review
bash tools/repo/science_inventory.sh --csv --kind helper > /tmp/science-helpers.csv
bash tools/repo/science_inventory.sh --csv --role constraints
make -f tools/repo/science_inventory.mk test
```

The [tool](../../tools/repo/science_inventory.sh) reads the pinned Core source
from Git and the SDK from `python/sprezzatura/src/sprezzatura`. Use a full clone.
Core rows retain their historical `components/core/src` paths.
The initial inventory found 3,429 definition sites in 261 files, including five overload signatures.
The summary includes a digest of all source files and a separate digest of the selected rows.
Keep the Git revision with both digests. Neither digest covers native code.

Each row identifies a file, a one-based line and a zero-based byte column.
Rows include methods, nested functions, async functions and lambdas.
Generated methods and re-exports have no separate definition site.
The public filter keeps non-private names outside functions. A name can be absent from the exported API.
The ABI column lists literal strings and attribute names of the form `wf_*_v1` or other numbered versions.
An indirect call can have an empty column. A reference can occur without a call.

## Read the classifications

| Kind | Meaning |
| --- | --- |
| candidate | A named native entry covers the stated use case by inspection. Compare outputs before claiming parity. |
| alternative | A related path changes the algorithm, format or scope. Check the difference in `scope`. |
| gap | The review found no direct entry for this operation. Investigate the stated task. |
| helper | An internal or nested implementation detail with a role and a public comparison target. |
| review | This definition has no classification yet. It can be a private helper or an existing binding. |
| ai, control, reference | Optional AI, orchestration or reference code identified by review. |
| vendor, signature | Vendored code or an overload declaration. |

Definition counts cannot measure feature completion. Several functions can share a kernel.
For command compatibility, see [compatibility.csv](../../records/compatibility.csv) and the [catalog](catalog.md).

## Trace a helper

The [helper map](../../records/inventory/science-helpers.csv) assigns 1,713 previously unclassified sites across 164 modules.
The initial review covered 365 Core sites, 1,144 CLI sites and 204 SDK sites.
Keep the existing direct mappings, module policies, vendor code and overload declarations separate.

1. Find the helper in the CSV by path, qualified name, line and column.
2. Read its primary role. A helper can contribute to several operations.
3. Follow `comparison` to the public name in the [science map](../../records/inventory/science-map.csv).
4. Read `comparison_kind` and `comparison_scope` before selecting a test.
5. Compare outputs and any relevant limits on the target revision.

For example, `core.block_solver:solve_blocks.verify_checkpoint` contributes to verification.
Its enclosing operation is `core.block_solver:solve_blocks`.
The comparison symbol and test apply to that operation. The direct symbol and test columns stay empty for the helper.
The route can omit historical checkpoint behavior. Verify interrupted runs independently.

| Role | Inspect |
| --- | --- |
| numerics, constraints | Arithmetic, solver updates, row construction and gauge handling |
| geometry, sampling | Coordinates, topology, interpolation and support |
| verification, validation | Output checks and bounds, or input and state checks |
| storage, encoding, identity | Persistence, representation and provenance |
| checkpoint, resources | Restart state, leases, cache ownership and budgets |
| dispatch, control | Device or worker selection, scheduling and workflow decisions |
| binding, inference | Foreign interfaces and prediction handling |

Each helper has an explicit name in one row. Group names only when they share a role and comparison.
Use `module:qualified.name` for the public comparison. A nested helper follows the enclosing public function when available.
For a shared helper, select one relevant operation. This selection is a review judgment. The index does not establish runtime reachability.

Use the `site` column to distinguish repeated names. For example, two lambdas can share a line.
Repeated labels have one-based suffixes such as `#1` and `#2` in syntax tree traversal order.
Blank lines leave the keys unchanged. Recheck the assignments after moving or replacing a definition.
The tool rejects stale or duplicate keys, unknown roles, missing public targets and mismatched enclosing operations.
The repository test reports unclassified sites. A zero count records inventory coverage only.
Neither the role nor the comparison target establishes a native implementation or equivalent results.

## Prioritize comparisons

1. Check evaluation splits for disjoint fibre IDs and reproducible selection.
2. Compare topology profiles, chart offsets and constraints across disconnected segments.
3. Check decimation, atlas queries and seam welding on fixtures with holes and overlapping charts.
4. Inspect the helpers associated with each alternative. Check input validation, resource usage and recovery.

Edit [science-map.csv](../../records/inventory/science-map.csv) when you review a function.
Use a dotted module with prefix `core`, `cli` or `sdk`, then space-separated qualified names.
Only AI, control and reference rows can use a module default of `*`.
For each native route, name a header under `engine/include/wf`, a symbol, a comparison test and the scope.
Find Python binding tests in `python/sprezzatura/tests`.
For rows linked to `operation_history.sh`, use the `fibres` comparison with the
absolute path to `engine/tests/workflow_field_inputs_test` in the CPU build.
The tool rejects duplicate mappings, stale names, missing files and symbols without a matching header token followed by an opening parenthesis.
This text check cannot resolve overloads or verify test assertions. Run the linked tests separately.
