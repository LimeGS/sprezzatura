# Assets

Simple view → **Assets**; expert view → **Resources** (`/resources`). Every input a run reads is an asset: CT,
AFV fibres, Lasagna, winding fields, meshes, flattened sheets, renders. Each import creates an immutable
**revision**; runs reference revisions, so a run can always be reproduced.

Tabs: Fibers, Lasagna, CT, Fields, Meshes, Flattened sheets, Renders, Other. Click an asset to see its revisions,
locations, verifications and lineage. Operators can rename, tag, verify and archive assets; viewers can only look.

## Import an asset (Ingest panel)

| Mode | What it does | Fields |
|---|---|---|
| Upload bytes | Uploads a file from your computer, in 8 MiB chunks, SHA-256 verified | File, Name (defaults to the filename) |
| Server path · no copy | Registers a file or folder already on the Studio server, read-only, without copying | absolute path inside an authorized import root |
| Copy existing path | Copies a server path into Studio's managed storage | absolute path inside an import root |
| Remote reference | Registers a remote URL (only if remote imports are enabled and the host is on the allowlist) | Source URL |
| Lasagna URL · stream with vc_reader | Registers a Lasagna source that is streamed, not downloaded | Source URL, Source CT (the exact acquisition and native grid) |
| Prepare AFV + Lasagna asset set | Prepares AFV and Lasagna once for reuse in [[WF Builder]] (*Prepared asset set*) | AFV asset, Lasagna asset, Preparation ROI (Z/Y/X start and end), Prepared field spacing (µm) |

Common optional fields: **Kind hint** (forces the asset kind), **Tags** (comma separated).

**Read-only folder access**: operators can authorize a folder on the dataset disk (*Folder to authorize*) so its
files can be registered with *Server path*. This is off unless the server sets
`STUDIO_IMPORT_AUTHORIZATION_ROOT` ([[Configuration]]).

Asset kinds: CT, image volume, AFV file, AFV descriptor, winding field (`.npy`), field checkpoint, run bundle,
flattened sheet (TIFXYZ), mesh, receipt, bundle manifest, directory bundle. Lasagna is a receipt, bundle manifest or
directory bundle.

Corrupt bundles are quarantined and never published. **Imports in flight** and **Import history** show progress.

API / MCP: `create_import`, `begin_upload` → `append_chunk` → `complete_upload`, `list_resources`,
`get_resource`, `patch_resource`, `verify_revision`, `archive_resource`, `authorize_import_root`
(see [[API and MCP]]).
