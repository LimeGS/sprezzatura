# Contributing

Sprezzatura Studio is open-source software under the [MIT License](LICENSE). Contributions follow the root [CONTRIBUTING.md](../CONTRIBUTING.md), the [Code of Conduct](../CODE_OF_CONDUCT.md), and the MIT license terms.

## Development setup

Follow [Native installation and development](README.md#native-installation-and-development)
to build the native C++ worker and install Studio's Python and frontend dependencies
in `studio/`:

```bash
make install
make verify
make smoke
```

For host services, `bash tools/local_stack.sh start` runs the native worker, preview,
API, and scheduler on the host (set `STUDIO_WEB_ROOT="$PWD/apps/web/dist"` after
building the frontend to serve the built UI on <http://127.0.0.1:8000>), or run
`npm run dev` in `apps/web` for frontend live reload at <http://127.0.0.1:5173>.
The optional Ubuntu installer (`tools/install.sh`) leaves services stopped.

## Checks

```bash
make contract-check  # native Studio API and contract verification
make client-check    # generated frontend OpenAPI client consistency check
make verify          # lint, contracts, generated client, backend tests, frontend typecheck/unit tests/build
make smoke           # native worker, MCP, and Chromium smoke suite
make e2e             # runs ../tools/ci/native_studio.sh "$(STUDIO_ENGINE_BIN)" --full
```

Tests that install system packages or exercise complete Docker stacks belong in
isolated environments, never a production data directory. Unit installer tests
replace network/package boundaries; they are not proof of a fresh Ubuntu install.

For fixes, add a regression test that fails before the fix and passes afterwards.
Keep interfaces, permissions, cancellation, scientific settings and saved identities
stable. For UI changes, check keyboard interaction, mobile layouts and existing
browser tests. Avoid committing data, credentials, local runtime config or build output.

## Contract and client checks

Do not move scientific algorithms into Studio; the native C++ worker executes
scientific workflows. Keep the API contract, capabilities, and generated frontend
client consistent by running `make contract-check`, `make client-check`,
`make verify`, and `make smoke` after interface changes. Do not hand-edit
generated digests or client output.

Describe your change, tests and remaining limits in the pull request. Do not claim
GPU or production qualification from a CPU smoke test. Review security reporting
guidance before filing sensitive issues.
