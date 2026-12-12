# AFV cache replacement then compiled geometry

User approved native implementation, cache first then Numba, same existing run. Preserve exact support/fragments, source integrity, original ROI/solver parameters and preparation/checkpoints. No API/worker restart. One controlled implementation migration after qualification, not separate pauses.

- [x] T1 Cache:2GiB RAM cap within bounded_bytes/4; persistent512MiB stays bounded but zlib compressed v2 cache replaces LRU entries at logical quota/SQLite full. Batch access bookkeeping and32 inserts, preserve corruption/source identity guards; new v2 directory avoids silently rewriting old cache. RED eviction/compression/bounded memory/corruption/reopen tests, then GREEN.
- [x] T2 Geometry: Numba nopython float64 kernels (no fastmath), exact original per-axis grid-crossing arithmetic and corner support semantics; Python only loads support tiles per batch, no per-cell callbacks. Preserve clipping, duplicate crossings, piece merging/endpoint identity and stop responsiveness. Compare exact fragment arrays against baseline randomized/seam/grazing fixtures.
- [x] T3 Local/Linux focused suites and real-block comparisons on several sample regions, cold/hot, plus one independent critical review. Do not infer whole-run speed from kernel-only measurements.
- [ ] T4 Studio stop -> STOPPED and CLI PAUSED/process exit -> exclusive lock -> source/retained hash-bound migration -> guarded deployment -> same-run resume -> verify new checkpoints. Migration retains prior history, no new output or source identity changes. Reuse existing tested transition mechanism and correct Studio stop state.
- [ ] T5 Record evidence and caveats; defer parallel writes/reordering because exact deterministic outputs and pause budget take priority.
