# Studio architecture

Use this page for the native deployment. The [runbook](runbook.md) covers
startup and recovery. The [Studio README](../../../studio/README.md) lists
the installed services and supported MCP tools.

1. The browser and Streamable HTTP MCP use the authenticated project API.
   Python services handle control, scheduling and preview. Across archive,
   import, resource, and storage responses, Studio omits host filesystem paths
   for `viewer` and `operator` roles and includes them only for `admin` roles.
2. The API uses the [Python SDK](../../ref/workflow-sdk.md) to validate the
   assignment, recipe, executable and catalogue identity. A project revision
   binds each input. Keep the data volume private.
3. A single [C++ worker](../../ref/native-worker.md) consumes the `pending`
   queue. The API and worker share a filesystem with atomic renames and
   advisory locks. Readiness requires a live consumer lease.
4. The SDK checks events, results and product hashes. The UI can display
   a mesh or download products. A completed job alone cannot establish
   physical sheet identity.

## Which documentation applies?

| Question | Authority |
| --- | --- |
| What can this deployment run? | Unauthenticated read-only catalog `GET /v1/operations` and authenticated `GET /v1/capabilities` on the selected build |
| How does Compose start services? | [Compose definition](../../../studio/docker-compose.yml) and [worker image](../../migration/image.md) |
| How does the host start the worker? | [Local launcher](../../../studio/tools/local_stack.sh) |
| Which evaluations remain open? | [Native release checklist](../../migration/native-studio.md) |

The imported [architecture](../../../studio/docs/ARCHITECTURE.md) and
[runbook](../../../studio/docs/RUNBOOK.md) describe the earlier CLI image
deployment. Its Docker socket, parser snapshot and CLI image variables are
historical. Do not mount the socket or install that CLI for this stack.
Treat [wiki examples](../../../studio/docs/wiki/Home.md) and
[design plans](../../../studio/docs/superpowers/) as historical sources.
Keep them for reproducing their original revisions.
