# Preserve deterministic sweep order with independent row sets

The earlier sequential solver remains selectable with one worker. The new
execution plan groups consecutive blocks up to the requested worker count.
A free node belongs to exactly one block. Every reader of a free node shares
a row with that writer, so overlapping row sets require a barrier. Fixed nodes
are never written, including during correction rollback. This rule preserves
serial ordering for every dependency and may leave workers idle. Concurrent
arbitrary blocks would violate the shared-row counterexample in Energy.lean.

Temporary files are an explicit tradeoff for memory. The first implementation
performed two positional reads for each row. The current reader amortizes
those calls with a private window for each traversal. Private windows avoid
shared mutable file positions. They retain at least one full row in memory.
The current approach still needs field-sized vectors and indices. Use one
worker and resident rows if scratch is unavailable, or if measured runtime
or memory for a production case exceeds its allowance.
