# Filter bounded geometry batches on the CPU

Include `wf/predicates.hpp` and link `wf_workflow`. Call
`wf::flow::classify_predicates(mode, rows)` with a contiguous buffer of doubles.
Use 1 to 65,536 rows with 24 columns. Initialize unused positions to zero.
The column ranges below are inclusive and start at zero.

`sz_classify_predicates_v1` uses mode 0 for coverage, 1 for orientation
and 2 for contact. Python `workflow.classify_predicates(mode, rows)` takes
the mode name and a flat sequence. For a saved array of shape `[N,24]`,
use `sprezzatura classify-predicates --config batch.json --output result`
or `commands.classify_predicates(config=..., output=...)`. For example:

```json
{"schema":"predicates-v1","mode":"coverage","rows":"batch.npy"}
```

In Studio, bind `batch.npy` to a revision and start `classify-predicates`.
Read `codes.npy` in input order. Examine the `codes_sha256` digest.

| Mode | Input columns |
| --- | --- |
| `Predicate::coverage` | 0–2 point XYZ, 3–5 origin, 6 coordinate scale. 7–9 box minimum, 10–12 box maximum. 13–14 interval for squared half extent, 15 radius. |
| `Predicate::orientation` | 0–8 triangle XYZ, 9 scale, 10–12 spacing XYZ, 13–20 scalar corner values in ZYX order with X fastest |
| `Predicate::contact` | 0–8 first triangle XYZ, 9–17 second triangle XYZ, 18–20 shared vertex flags in first triangle order |

The vector contains one signed byte per row. For coverage and orientation,
1 means that the condition holds, 0 means that it fails and −1 means unresolved.
The contact filter can rule out a forbidden intersection with 0.
Use an exact predicate for each unresolved result. Do not count −1 as success.
An unsupported floating point environment or invalid batch causes an exception.

This API uses the pinned CPU kernel in the source distribution. CUDA acceleration
and the historical environment manifest are outside this call.
The [native test](../../engine/tests/predicates.cpp) covers all modes, malformed
batches and a change to the rounding mode.
