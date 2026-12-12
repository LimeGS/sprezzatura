# Import assets already on the server

In **Assets → Import assets**, choose **Server path · no copy**, enter an absolute
file or directory path and select **Register import**. The path belongs to the
machine running Studio, not your browser's computer. Operators and admins can
register local Lasagna v2 manifests, AFV fibres, winding-field `.npy` arrays and
run directories; leave the kind hint empty for automatic detection.

The import records the original location and hashes; it does **not** upload,
copy, move or rewrite the source. Keep that location and its dependencies
readable and unchanged. Studio rejects missing or unsafe registered paths before
use; import a new revision after an intentional change. Archiving the asset only
archives its catalog entry, never the original files. Large trees take time to
hash, and existing byte/file-count limits still apply. Old metadata-only
registrations require a fully verified reimport before execution.
Payload hashes are calculated on import and recalculated **only when explicitly
requesting reverification** (`POST /v1/projects/{project_id}/revisions/{revision_id}/verify`).
Coverage, planning, run creation and worker dispatch do not rehash payloads.
They still enforce project access, authorized paths, symlink/special-file and
availability checks, and scientific metadata validation. Directory safety checks
still enumerate files, but do not read channel contents. Lasagna execution
descriptors must match their registered JSON so changed references cannot redirect
readers. Content changes elsewhere are not automatically detected; an AVAILABLE
asset and its import-time hash do not certify that its current bytes are unchanged.

Local Lasagna group/provenance paths retain their relative layout and must also
be inside authorized roots. Use the existing Lasagna URL streaming mode for
remote channels. A run directory is registered as a bundle; importing one does
not automatically index every file as a separate field/mesh asset. Import the
specific field array or Lasagna manifest when selecting a workflow input.

When `STUDIO_IMPORT_AUTHORIZATION_ROOT` names a dataset disk (for example
`/srv/datasets`), the same person can authorize read-only
access directly in **Assets → Server path → Authorize folder**. Authorize the
dataset folder, not the entire disk. The grant is project-scoped, takes effect
without a restart and does not change Linux permissions. Existing authentication
and project access checks still apply; there is no separate Admin-screen step.

For a local Lasagna manifest without a CT identity, enable **Bind local Lasagna to
a CT**, select the exact acquisition and explicitly confirm the native-grid
association. Studio saves a small managed copy with the CT binding, retaining the
original manifest and channel payloads unchanged at their existing paths. Their
coverage remains checked before use; payload hash reverification is explicit. User-confirmed binding is not a
claim that the producer certified alignment. Wait for all downloads to complete
before importing; the binding does not turn absent chunks into verified coverage.

For other native source locations, configure `STUDIO_IMPORT_ROOTS` as a
comma-separated list of approved directories in the service environment (for
example `/srv/scroll-assets,/mnt/results`) and restarts Studio services. Never
allow the filesystem root just to admit one path. Permissions must allow the
Studio service account to read the sources. Source roots are used read-only;
symlinks are rejected. No filesystem-wide discovery is performed.

For Docker, paths must exist **at the same absolute path on the host, inside every
backend container and inside CLI job containers** (the worker starts CLI jobs as
sibling containers with host paths). Mount the source at its own path and list it
for the worker's job containers, for example in a `compose.override.yaml`:

```yaml
x-server-assets: &server-assets
  environment:
    STUDIO_IMPORT_ROOTS: /srv/scroll-assets
    STUDIO_WORKER_CONTAINER_MOUNTS: /srv/scroll-assets:ro
  volumes:
    - type: bind
      source: /srv/scroll-assets
      target: /srv/scroll-assets
      read_only: true
services:
  api: *server-assets
  scheduler: *server-assets
  worker: *server-assets
  preview: *server-assets
```

Recreate those services through your normal deployment process, then enter the
same path, such as `/srv/scroll-assets/predictions/input.lasagna.json`. Existing
managed-data volumes remain configured by the base Compose file. Registration
does not itself establish scientific geometry/coverage or runtime compatibility;
the existing workflow preflight checks remain required.
