# Engineering manual

Use this manual to change the private integration repository. For an application that calls Sprezzatura, start in the [developer portal](../developers/README.md).

## Locate a change

| Task | Begin here | Preserve |
| --- | --- | --- |
| Trace a request from a client to disk | [Architecture and state](architecture.md) | Process boundaries, data ownership and publication order |
| Add a stage or standalone command | [Extension procedure](extensions.md) | Existing recipes, statuses, refusal behavior and recovery |
| Bind an operation to a new client | [SDK and queue integration](extensions.md#expose-a-command-to-clients) | ABI versions, option types and authorization |
| Add model support | [Provider integration](extensions.md#add-model-support) | Process isolation assumptions, pinned identity and output validation |
| Measure an optimization or hand off a change | [Build and verify](verification.md) | Comparable execution conditions and independent evidence |

## Select the authority

1. Identify the distribution, operation, backend and revision. Read the [component boundaries](../imports.md).
2. Find the [applicable contract](../specification.md) and [decision record](../adr/README.md).
3. Identify the affected implementation and acceptance check. Before you edit the code, record a success case and a failure case.
4. Review source changes against the original baseline. Obey the [contribution rules](../../CONTRIBUTING.md).
5. Keep [qualification evidence](../migration/qualification.md) separate from local development results.

Use the [glossary](../glossary.md) for scientific terminology. The [pipeline map](../pipeline/README.md) explains the operator's view of the computation.
A scientific concept can span several commands. Use the native plan to identify actual stage names for a specific recipe.
