# 0008 · Opt-in prepared CPU runs and installation identity

## Scope

Keep the original prepared Python workflow as the default. Select the C++20
solver explicitly with `winding-field prepared ... --engine native`. A
standard-library client can prepare WFROWS1 directly. The separate
`sprezzatura.PreparedRun` adapter reuses the CLI's versioned recipe validator,
scientific array loaders, constraint operator and independent residual check.
It needs the matching Core and CLI wheels. Native checkpoints have a single
writer. A Python BlockStore cannot be resumed as WFPCG1, WFAMG1 or WFSCHWARZ1.

## Mathematical contract

The adapter writes one weighted edge per grid neighbor with physical spacing.
It preserves positive-weight gradient data regardless of observation support.
For a group with total weight W, a pair of rows with weights a and b contributes
a contrast row with weight ab/W. This is the weighted centering identity, with
quadratic cost in group size. Reject inputs beyond the row, term, width and byte
limits before attempting to solve. The mask follows the field separately.
Finite fixed values are exact anchors. When an absolute stencil or a group
contrast fixes the constant mode, leave the origin free. Otherwise pin it to
zero if there are no physical anchors.

The solver tests its own FP64 residual. The adapter then verifies the decoded
field against the original stencils and recipe tolerance. Convergence alone
does not establish physical acceptance. The installed integration test checks
mask support, gauge, identity, resumed bytes, coordinates and mesh extraction.
The [tile comparison](../explanation/tiles.md) exercises independently solved inputs at
the merge boundary. It does not establish equivalence of a global and a
tile-local objective.

## Durability and admission

The workspace binds the recipe bytes, scientific and adapter code digests,
canonical problem, executable and partition. Inputs are hashed at admission
and checked again before publication. Keep source files immutable and store
outputs in a private directory. Snapshot verification and immutable field
names prevent a partial solve from overwriting a complete product. Individual
files are linked and synced. If interrupted between files, reissue a resume at
the same absolute cursor and inspect the resulting receipt. Verification does
not create missing files.

The scientific adapter materializes bounded arrays and a full temporary row
file. Only the standalone paged Schwarz path pages its global vectors. The
Python converter, local block solves and sparse indices still need memory.
The memory experiment limits process address space on Linux. Files in tmpfs
also consume memory outside that measurement.

## Rollback

Keep each previous binary with its SDK and scientific wheels. For a native
run restore the original complete environment and use a copy of the untouched
workspace. To return to Python start a separate output from the original
recipe. Keep a captured Studio image and its snapshot together. Preview
validates the tagged base's payload during the build. Studio still rejects
native prepared arguments before job launch while recovery and production
image behavior remain unqualified.
