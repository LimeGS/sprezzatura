# Studio MCP over HTTPS

User request: expose everything usable in Studio's frontend through MCP, deploy to `https://<studio-host>:8800/mcp`, configure this OpenCode installation and test from it. User rejected SSH transport and asked to finish implementation without further design rounds.

## Design
- Use the official MCP Python SDK, Streamable HTTP, mounted at `/mcp` in the existing API. Generate one discoverable tool per user-facing OpenAPI operation, with the route's short unique function name and its path/query/header/body schema. Include admin functions under existing admin authorization; exclude the five worker-only credential/assignment endpoints, which are not frontend actions.
- Delegate calls through the existing ASGI API, forwarding only the caller's authentication context and declared operation headers. Never inject privileged credentials, access databases directly from a tool, or accept arbitrary URLs/methods. Preserve API errors, audit, idempotency keys, revision checks and scientific validation.
- Support binary upload chunks through base64 and binary responses through bounded base64 content; support larger downloads via explicit byte ranges/continuation rather than silently dropping data. Existing run events have a finite JSON form; use it instead of an unending SSE tool call.
- Use bounded requests/responses, reject invalid path segments and caller-supplied authentication overrides, and validate MCP Origin/Host. Document byte-transfer limits and continuation.
- Reuse gateway authentication. Keep plaintext credentials out of source and tracked configuration. TLS uses a private CA for the private hostname; keep certificate verification enabled. Configure OpenCode with its documented remote MCP settings, preserving unrelated servers. Trust additions must not replace existing trust roots.
- Client integration refinement: the running OpenCode service has no per-remote-server CA option. Use the existing `mcp-remote` adapter in a stable user installation, with private CA and external credentials scoped ONLY to that process; its network transport is direct HTTPS to the backend. This avoids shared-service restart/global trust changes and does not use SSH or weaken TLS verification.
- Deploy versioned code with rollback and no changes to real data, CLI, scientific requests or existing jobs. HTTPS on port 8800 supersedes the current unencrypted frontend URL; preserve API/worker loopback ports.

## Verification
- Catalog parity with every user-facing route, schemas and unique tool names.
- Real MCP initialize/list/call; JSON reads/writes/errors; viewer/operator/admin and cross-project boundaries; auth cannot be overridden; Host/Origin; path/query encoding; binary roundtrip/ranges; event snapshots; idempotency headers.
- Full backend regressions, build/typecheck, independent review. Deploy at idle, verify TLS/auth and configure actual OpenCode connection, then invoke tools from this session using a clearly labeled synthetic bookmark/upload. No real computation or destructive retention tests on production.

## Non-goals
No scientific algorithm changes, permission bypass, automatic real-data runs, UI redesign, SSH transport, or exposure of worker secrets.
