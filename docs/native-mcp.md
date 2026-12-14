# Local workflow tools over MCP

Start the native stdio server with an explicit, trusted directory. This
example creates a synthetic recipe, a CT file and a completed workflow in
a fresh directory.

```sh
sprezzatura demo --output local-demo
sprezzatura mcp --root local-demo
```

Set the MCP client's executable to `sprezzatura` and arguments to
`["mcp", "--root", "/absolute/path/to/local-demo"]`. The client communicates
over standard input and output using one UTF-8 JSON-RPC 2.0 message per
line. The maximum input line is 1 MiB. Send `initialize` and
`notifications/initialized` before using `tools/list` and `tools/call`.
The server handles one request at a time. It also accepts `ping` and exits
on end of input. Batch requests, progress events and asynchronous
cancellation are unsupported.

| Tool | Required arguments | Purpose |
| --- | --- | --- |
| `doctor` | None | Return executable identity and runtime information |
| `plan` | `config` | Read a local recipe and list its stages |
| `run` | `config`, `output` | Publish a new workflow under an existing parent |
| `resume` | `output` | Continue an existing run |
| `verify` | `output` | Check workflow integrity and numerical results |
| `status` | `output` | Inspect stage history without a numerical recheck |

For `verify` an optional integer `chunk` from 1 to 65536 requests
[windowed residual evaluation](native-stream-verify.md). The server accepts
frozen predictions. It exposes no provider invocation or command selection.

Both `run` and `resume` accept an optional `until` stage. For CPU solver
sessions, `iterations` sets an absolute iteration budget. The first text
block of a successful call contains the native JSON result. A paused run
returns `PAUSED`. Tool failures set `isError` and return a diagnostic.
Protocol failures return a JSON-RPC error.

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

Only connect a trusted client. It can launch CPU and disk intensive work,
inspect local artifacts, create new workflows and advance existing ones.
Use a dedicated, private root with no secrets. Keep its contents, parent
directories and mount points under your exclusive control while the server
is running. The adapter checks paths in the application. Concurrent
directory replacement by another writer is outside its protection.

Configuration and output names resolve from the root. Recipe inputs
resolve from the recipe's directory. Absolute paths must stay inside
the root. Parent traversal, symlinks, special files, external GPU plugins
and remote inputs are rejected. The adapter checks the saved run base,
recipe sources and existing output tree again before recovery. Keep local
inputs available. The server offers no command execution, network staging
or arbitrary file retrieval tools.

Run `bash tests/native-mcp.sh /path/to/sprezzatura` to exercise the
native workflow and the protocol and path rejection cases offline.
