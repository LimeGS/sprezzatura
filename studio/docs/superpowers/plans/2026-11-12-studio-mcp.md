# Studio MCP Implementation Plan

> **For agentic workers:** Use executing-plans inline and test-driven-development. Preserve all existing dirty work and leave changes uncommitted/unpushed.

**Goal:** Fully usable authenticated Studio MCP at `https://<studio-host>:8800/mcp`, configured and tested in this OpenCode installation.
**Architecture:** Official SDK transport plus generated OpenAPI tool catalog and same-app ASGI delegation. Existing REST dependencies remain the authority for authorization and scientific rules.
**Tech Stack:** Existing FastAPI/httpx, official `mcp` 1.x SDK, pytest, Caddy TLS, OpenCode remote MCP.
**Spec:** `docs/superpowers/specs/2026-11-12-studio-mcp-design.md`.

## Global Constraints
- No scientific/data/CLI mutations during validation. Only synthetic reversible test objects.
- No SSH MCP, TLS bypass, worker credentials, privileged internal transport identity, arbitrary-request proxy or plaintext credentials in tracked files.
- Keep current worktree changes and production backups. No commits/push without request.

## Review Focus
1. Authentication leakage or authority changes across concurrent MCP calls.
2. API catalog drift, duplicate names or missing binary upload schema.
3. URL traversal, query/header injection and unbounded bodies.
4. Large file transfers, finite event snapshots and truthful API errors.
5. TLS trust changes and OpenCode service reload must not discard unrelated configuration or active sessions.

## Task 1: API-backed MCP
Files: new `services/api/studio_api/mcp_server.py`, `main.py`, `settings.py`, `pyproject.toml`, new `tests/integration/test_mcp.py`.
- [x] Add RED tests for catalog parity/schema, real MCP read/write/errors/permission isolation, path/header rejection, binary chunks/range responses and finite events.
- [x] Install official SDK; implement `StudioMCP(app)` with lifecycle manager, bounded ASGI transport and delegated REST calls. Mount `/mcp` before optional frontend fallback; integrate its lifecycle into API lifespan.
- [x] Run focused tests GREEN and full backend suite; verify existing API unchanged.

## Task 2: Documentation, review and candidate
Files: README MCP usage/security/binary instructions; operational evidence under `.superpowers/sdd/2026-11-12-studio-mcp/`.
- [x] Document tool discovery, permissions, errors, binary limits, TLS and OpenCode setup without secrets.
- [x] Verify build/typecheck and whitespace; independent fresh-context review of only this delta, fix Important/Critical with RED→GREEN.
- [x] Build matching candidate and isolated dependency environment; smoke-test on self-hosted Linux runner before rollout.

## Task 3: HTTPS and real OpenCode validation
- [x] Back up production config/state, check no active jobs, activate versioned backend with rollback and preserve worker/CLI environments.
- [x] Configure private-host TLS on gateway, preserve auth and internal ports. Verify certificate chain and reject wrong/missing auth.
- [x] Configure OpenCode's `studio` HTTPS connection through its existing client adapter, credentials via external protected storage, process-scoped private CA without disabling validation or replacing existing roots.
- [x] Verify actual OpenCode connection/catalog, read 175A asset metadata and execute reversible synthetic writes; record evidence and remaining limits. Leave real data unchanged.
