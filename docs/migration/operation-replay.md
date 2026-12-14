# Replay the Studio operation routes on a host

Use this check after you change a CLI parser, a Studio adapter or a client route.
Use the Studio test environment and a separate environment with the installed CLI
wheel. Follow the installed science job in
[migration.yml](../../.github/workflows/migration.yml) to prepare both environments.
Set `SCIENCE_PYTHON` to the Python executable in the CLI environment.

From the repository root, select a new output file.

```sh
studio/.venv/bin/python -I -B tools/operation_replay.py \
  --cli-python "$SCIENCE_PYTHON" --output /tmp/operations.json
```

The check creates a temporary project and SQLite database. It disables access to
the science service. It removes the project and database when it exits.

| Check | Expected result |
| --- | --- |
| CLI and worker | The CLI digest and 59 operations match the [host matrix](compatibility.csv). The installed parsers accept the arguments from the adapters. The worker selects the expected command or Python module. |
| Catalog | REST and MCP return the same operations and 71 recipes. Each recipe exposes the parser parameters. The generated client and the Catalog, Plan and Run screens reference the expected routes. |
| Empty project | REST and MCP reject execution. They return 45 invalid plans, 25 missing input errors and one missing mesh source error. |
| Run actions | The API queues 11 stage requests and one resume request on synthetic runs. An MCP retry returns the original receipt. |
| Invalid requests | Both interfaces reject client output paths and a resume request on a completed run. Each adapter rejects an unknown option. |

The JSON report records the contract digest, the matrix hash and the results for
each operation. `HOST_CHECKS_PASSED` applies only to the checks in this table.
The report keeps `qualified` false. The replay does not launch containers, use
a browser or run the scientific commands. Run the separate browser checks and
the [qualification campaign](qualification.md) for those results.
