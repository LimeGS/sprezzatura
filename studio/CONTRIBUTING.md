# Contributing

Sprezzatura Studio is open-source software under the [MIT License](LICENSE). Contributions follow the root [CONTRIBUTING.md](../CONTRIBUTING.md), the [Code of Conduct](../CODE_OF_CONDUCT.md), and the MIT license terms.

## Development setup

Use the [host-services installation](README.md) (README → 1. Install → Host services) to provision
the CLI separately, then install Studio's development tools in **Studio's** `.venv`:

```bash
uv pip install --python .venv/bin/python -e '.[test,dev]'
cd apps/web && npm ci && cd ../..
make verify
```

If `uv` is not on PATH, use `../winding-field-cli/.venv/bin/uv`. The installer leaves
services stopped. Use `bash tools/local_stack.sh start` for the backend and built
UI, or `npm run dev` in `apps/web` for frontend live reload at <http://127.0.0.1:5173>.
Do not install Studio dependencies into the CLI or Lasagna environment.

## Checks

```bash
make verify        # lint, contracts, generated client, backend tests, frontend build
make e2e           # browser suite; dev tooling may choose Docker if available
```

Tests that install system packages or exercise complete Docker stacks belong in
isolated environments, never a production data directory. Unit installer tests
replace network/package boundaries; they are not proof of a fresh Ubuntu install.

For fixes, add a regression test that fails before the fix and passes afterwards.
Keep interfaces, permissions, cancellation, scientific settings and saved identities
stable. For UI changes, check keyboard interaction, mobile layouts and existing
browser tests. Avoid committing data, credentials, local runtime config or build output.

## CLI contract changes

Studio invokes the CLI as a subprocess; do not move scientific algorithms here.
The parser snapshot, workflow inventory, capabilities and generated client must
stay consistent. Follow the [contract workflow](docs/RUNBOOK.md#contract-drift)
when intentionally changing the supported CLI; do not hand-edit generated digests
or freeze a new contract as part of ordinary installation.

Describe your change, tests and remaining limits in the pull request. Do not claim
GPU or production qualification from a CPU smoke test. Review security reporting
guidance before filing sensitive issues.
