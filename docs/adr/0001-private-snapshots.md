# ADR 1 — Preserve private snapshots

**Status:** Partially superseded by [ADR 13](0013-public-mit-release.md) for public MIT licensing and release of the full repository (including `studio/`).

Import only the reviewed trees at the cut under components/core, components/cli and studio.
Full history would require an additional audit for private data and publication triggers.
Keep the upstream Git IDs, license boundaries, mode and byte hashes. Nested workflows
are inert. Use the two MIT licenses in their respective trees and keep Studio private.
The GitHub connection returned an empty private destination and no branches. Direct
Git transport lacked private credentials. The local main bootstrap has a configured
origin and no remote tracking claim. Studio was materialized as a depth-one checkout
from GitHub Git data and base64 blobs. Reconstructing the signed commit from the
verification payload and the index from the 391 objects reproduced the commit ID
and tree. The other two references are regular Git clones.

Cost: history and blame before the cut require original access. Reconsider a
history-preserving import only after a complete history review. Keep subsequent
packaging and runtime changes separate from the immutable cut.
