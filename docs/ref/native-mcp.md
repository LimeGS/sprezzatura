# Local workflow tools over MCP

Use a trusted client and a private directory. Read the [trust boundary](#trust-boundary)
before starting the native stdio server. The example creates a synthetic
recipe, a CT file and a completed workflow in a fresh directory.

```sh
sprezzatura demo --output local-demo
sprezzatura mcp --root local-demo
```

Set the MCP client's executable to `sprezzatura` and arguments to
`["mcp", "--root", "/absolute/path/to/local-demo"]`. The client communicates
over standard input and output. Use one UTF-8 JSON-RPC 2.0 message per
line. Limit each input line to 1 MiB. For other limits, see
[JSON input](../tutorials/native-workflow.md#json-input).

## Start a session

1. Send `initialize` with a string `protocolVersion`. Use a string or
   signed 64-bit integer request ID.
2. Check the returned version. The server recognizes `2024-11-05`,
   `2025-03-26`, `2025-06-18` and `2025-11-25`. For another version,
   the server replies with `2025-11-25`.
3. If the client supports the returned version, send
   `notifications/initialized` without an ID.
4. Send `tools/list` to inspect argument schemas. Use `tools/call` with
   `name` and an optional `arguments` object. Omitted arguments default
   to an empty object.

The server handles one request at a time. It accepts `ping` before and
after initialization. Notifications cannot execute tools. End the input
stream to close the server. The server does not support batches, progress
events or asynchronous cancellation.

## Tools

| Tool | Required arguments | Purpose |
| --- | --- | --- |
| `doctor` | None | Return executable identity and runtime information |
| `plan` | `config` | Read a local recipe and list its stages |
| `run` | `config`, `output` | Publish a new workflow under an existing parent |
| `resume` | `output` | Continue an existing run |
| `verify` | `output` | Check workflow integrity and numerical results |
| `status` | `output` | Inspect stage history without a numerical recheck |

For `verify` an optional integer `chunk` from 1 to 65536 requests
[windowed residual evaluation](../guides/field/native-stream-verify.md). The server accepts
frozen predictions. It exposes no provider invocation or command selection.

Both `run` and `resume` accept an optional `until` stage from the plan.
For CPU solver sessions, `iterations` sets an absolute budget from 0 to
1,000,000. The first text block of a successful call contains the native
JSON result. Parse that text to distinguish `PAUSED` from `COMPLETE`.
A pause is a successful tool call.

| Failure | Response |
| --- | --- |
| Invalid JSON, duplicate key or oversized line | JSON-RPC error −32700. The server discards the line. |
| Invalid request or tool request before initialization | JSON-RPC error −32600 |
| Unknown method after initialization | JSON-RPC error −32601 |
| Unknown tool or invalid parameter structure with a valid ID | JSON-RPC error −32602 |
| Known tool rejects an argument, path or workflow | A tool result with `isError` true and a text diagnostic |

If a tool fails during a write, check the workspace before retrying.
Use `status` to inspect committed history and `verify` to recheck results.

## Example exchange

A minimal client exchange with the example directory follows. Send each
line after the preceding request has completed. Notifications receive no
reply.

```jsonl
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"local","version":"1"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"plan","arguments":{"config":"recipe.json"}}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"run","arguments":{"config":"recipe.json","output":"second","until":"prepare"}}}
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"resume","arguments":{"output":"second"}}}
{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"verify","arguments":{"output":"second"}}}
```

## Trust boundary

A client can consume CPU time and disk space, inspect local artifacts,
create new workflows and advance existing ones.
Use a dedicated, private root with no secrets. Keep its contents, parent
directories and mount points under your exclusive control while the server
is running. The adapter checks application paths. It cannot isolate the
server from writers that can replace directories or create hard links.

Configuration and output names resolve from the root. Recipe inputs
resolve from the recipe's directory. Absolute paths must stay inside
the root. Use regular local files and directories. Avoid hard links.
The adapter rejects parent traversal, symlinks and special input tree
entries. It only accepts CPU recipes and offers no remote input service.
Before recovery, the adapter rechecks the saved run base, recipe
sources and existing output tree. Keep local inputs available. The server offers no command execution, network staging
or arbitrary file retrieval tools.

Run `bash tests/scripts/native-mcp.sh /path/to/sprezzatura` to exercise the
native workflow and the protocol and path rejection cases offline.
