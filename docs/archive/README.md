# Historical material

Use these records to reproduce a specific revision. Start a new run with the [current instructions](../getting-started/README.md).

| Record | Limit |
| --- | --- |
| [Integration history](../../records/status-history.md) and [December notes](../migration/december-2026.md) | Historical revisions and handoffs |
| [Original delivery](../imports.md) and [decisions](../adr/README.md) | Imported behavior and design context |
| [Studio comparison](../migration/studio.md) and [loopback](../migration/studio-loopback.md) | Earlier CLI image and parser contracts |
| [Precision study](../guides/field/native-precision.md) and [BF16 benchmark](../guides/field/native-quant-bench.md) | Earlier model identities and test hosts |
| [SLIM results](../migration/slim.md) and [direct solver study](../migration/slim-direct.md) | Specific crops, hardware and comparison methods |
| [Paris4 report](../migration/PARIS4_REPORT.md) | Measured campaign boundaries |

Use the [current Studio architecture](../guides/studio/architecture.md) for native operation.
Use the [checkpoint migration guide](../guides/field/checkpoint-migration.md) to evaluate old data.
Keep the source checkpoint intact.

## Experimental records

Use these records to inspect specific measurements and controls. They do not establish physical accuracy for other scans.

| Experiment | Evidence |
| --- | --- |
| Paris4 | [Source inventory](../../benchmarks/paris4/README.md) and [chronological index](../../benchmarks/paris4/FOLLOWUP_INDEX.md) |
| Local solves | [Order comparison](../../benchmarks/paris4/fine34.qSNFZ33t/fine34.md) and [wider crop](../../benchmarks/paris4/fine34w.XmuFIzJW/fine34w.md) |
| Ring controls | [Coarse negative control](../../benchmarks/paris4/ring153.Fc1vdhhv/ring153.md) and [three-plane ring](../../benchmarks/paris4/ring34.LvJwCWtK/ring34.md) |
| Solver variants | [Ribbon Schwarz](../../benchmarks/paris4/ring34hv.pUeyx9RV/ring34hv.md) and [Huber and interpolation trials](../../benchmarks/paris4/ring34rob.R8dzJCN1/ring34rob.md) |
| Ring depth | [17 planes](../../benchmarks/paris4/ring34z17.mkZYvlzW/ring34z17.md) and [33 planes](../../benchmarks/paris4/ring34z33.Ym2tf6G7/ring34z33.md) |
| Fibre tracking | [Curation protocol and controls](../../python/sprezzatura/benchmarks/fibre_curation/README.md) |
