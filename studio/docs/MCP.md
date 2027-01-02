# Native Studio MCP

The authenticated Streamable HTTP server at `/mcp` shares the project roles, idempotency keys and audit log of the API. See [the native tools](../README.md#direct-api-and-mcp). An operator submits a recipe with revision IDs. Viewers can read the run and its products. The service constructs the command and confines access to the project workspace. The native binary also has a separate local stdio transport for trusted workspaces.

In native-only mode (`STUDIO_NATIVE_ONLY=1`), the server filters out worker-only routes and 8 archived control-plane endpoints (`recipes`, `recipe_detail`, `validate`, `create_plan`, `create_run`, `run_action`, `create_experiment`, `launch_experiment`), publishing the remaining 92 `/v1` operations plus `/healthz` and `/readyz` as MCP tools. `/mcp` also exposes the `studio://public-scans` JSON resource listing public CT acquisitions.

## Archived adapter reference

The instructions below describe the earlier CLI adapter for interpreting archived requests.

# MCP access

The API also serves **MCP Streamable HTTP at `/mcp`**. Its tool catalog is generated
from every user-facing OpenAPI operation, including admin operations; worker-only
registration, assignment and heartbeat endpoints are deliberately excluded. Tools
use short API handler names such as `list_projects`, `list_resources`, `create_plan`,
`create_run`, `run_action`, `run_monitoring` and `run_logs`. This is not a privileged
backdoor: the same authentication, project roles, audit, idempotency headers,
revision confirmations and scientific validation apply. Creating runs, applying
retention and other mutations still have real effects.

Each tool describes its `path`, `query`, `headers` and JSON `body` arguments.
Authentication comes from the MCP connection, never a tool argument. API responses
retain `status`, selected response headers and `body` in MCP `structuredContent`;
HTTP failures set `isError` and preserve the API error. SSE run events are returned
as finite JSON snapshots, with the existing `after` cursor for continuation.

Upload chunks use `body_base64` and `headers: {"X-Upload-Offset": offset}`, up to
1 MiB decoded per chunk. Complete the upload normally so its size/checksum are
verified. File download tools return `body_base64` and default to
`Range: bytes=0-1048575`. Read `headers["content-range"]` and supply subsequent
byte ranges until complete. Responses are bounded at 4 MiB; use existing pagination,
log limits or smaller ranges instead of requesting an unbounded payload. A mutation
must not be blindly retried after a transport/response-limit error.

From the Studio directory, run
`.venv/bin/python -m pytest tests/integration/test_oidc_mcp.py` to check bearer
verification, project permissions and API availability during a signing-key
fetch. The test serves temporary public keys over loopback HTTP and calls
the application in process with production OIDC settings. Qualify the
deployed HTTPS gateway, issuer and browser session separately.

In deployments, keep `/mcp` behind the same authenticated HTTPS proxy as the API.
`STUDIO_MCP_ALLOWED_HOSTS` and `STUDIO_MCP_ALLOWED_ORIGINS` are comma-separated exact
transport trust lists (Host also supports the SDK's `:*` port wildcard). Hosts default
to loopback only and no browser Origin is allowed; add the deployment's own name, for
example `STUDIO_MCP_ALLOWED_HOSTS=localhost:*,127.0.0.1:*,studio.example:8800` and
`STUDIO_MCP_ALLOWED_ORIGINS=https://studio.example:8800`. Never use `*` origins.
Private host certificates require a trusted private CA; never disable TLS validation.

For OpenCode V2, add a remote MCP named `studio`, using
`https://studio.example:8800/mcp`, `oauth: false` for header authentication,
and `Authorization` supplied through an external protected credential reference,
not a password in repository config. OpenCode watches MCP config; no restart is
needed for config changes alone. Adding a private CA to the OpenCode service's
process environment can require a separate service restart.

For a private CA without restarting a running OpenCode service, a local
`mcp-remote` client adapter can connect directly to the same HTTPS URL with
`--transport http-only`. Give only that adapter `NODE_EXTRA_CA_CERTS` and an
externally referenced authorization header. This uses verified HTTPS to the
backend, not SSH or an unencrypted tunnel, and does not expand the trust store
of unrelated OpenCode connections. Install the adapter in a stable user directory,
not an expendable package cache. Private-host certificates must be renewed before
expiry; trusting this CA in OpenCode does not automatically trust it in a browser.
