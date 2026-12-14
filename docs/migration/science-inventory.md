# Find Python functions and possible C++ replacements

Use this index to plan a comparison. Use [qualification](qualification.md) to assess actual results.
A source match alone cannot show numerical equivalence or release readiness.

Run these commands at the repository root with Python 3.12 or later.
They use only the standard library. They parse the source without loading a product or running a solver.

```sh
python -I tools/science_inventory.py
python -I tools/science_inventory.py --csv > /tmp/science.csv
python -I tools/science_inventory.py --csv --kind gap
python -I tools/science_inventory.py --csv --kind review --public
python -m unittest discover -s tests -p science_inventory_test.py
```

The [tool](../../tools/science_inventory.py) scans all Python source files under
`components/core/src`, `components/cli/src/winding_field` and `python/sprezzatura/src/sprezzatura`.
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
| alternative | A related path changes the algorithm, format or scope. Check the difference in the last column. |
| gap | The review found no direct entry for this operation. Investigate the stated task. |
| review | This definition has no classification yet. It can be a private helper or an existing binding. |
| ai, control, reference | Optional AI, orchestration or reference code identified by review. |
| vendor, signature | Vendored code or an overload declaration. |

Definition counts cannot measure feature completion. Several functions can share a kernel.
For command compatibility, see [compatibility.csv](compatibility.csv) and the [catalog](catalog.md).

## Prioritize comparisons

1. Check evaluation splits for disjoint fibre IDs and reproducible selection.
2. Compare topology profiles, chart offsets and constraints across disconnected segments.
3. Check decimation, atlas queries and seam welding on fixtures with holes and overlapping charts.
4. Review the public names without a classification. Identify which operations need a standalone entry.

Edit [science-map.csv](science-map.csv) when you review a function.
Use a dotted module with prefix `core`, `cli` or `sdk`, then space-separated qualified names.
Only AI, control and reference rows can use a module default of `*`.
For each native route, name a header under `engine/include/wf`, a symbol, a related file under `tests` and the scope.
The tool rejects duplicate mappings, stale names, missing files and symbols without a matching header token followed by an opening parenthesis.
This text check cannot resolve overloads or verify test assertions. Run the linked tests separately.
