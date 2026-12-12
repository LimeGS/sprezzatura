# Ordered Schwarz for prepared CPU problems

The same executable accepts a positive block size to select deterministic,
multiplicative Schwarz. Default solves keep Jacobi PCG. Each block reads the
latest field, including distant couplings. A rounded correction must satisfy
the local energy check and a completed sweep recomputes the global residual.
One writer publishes each complete sweep. Recovery replays any uncommitted
work since the previous publication. The block width is part of the persisted
solver identity.

Independent simultaneous updates can raise joint energy even when each
update lowers it in isolation. Parallel updates require a dependency schedule
and a combined energy test. The current sequential approach sacrifices that
parallelism and still holds all sparse rows and the global state in RAM.
The 65,536-node test constrains memory for a diagonal problem only.

A mismatch with the rational sweep oracle, a restart discrepancy or a
failed energy check blocks promotion. Retain the run for diagnosis. Start
PCG in a separate directory from the same WFROWS1 input. Keep WFSCHWARZ1
directories with their matching executable and partition.
