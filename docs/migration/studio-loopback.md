# Check the installed CLI and Studio together

The Linux `installed-science` job runs these checks after it builds the CLI.
Use a fresh checkout, Python 3.12, uv, Node 22 and the Chromium system libraries.
Set `SCIENCE_PYTHON` to the absolute path of the Python executable in the
environment that contains the installed CLI and Core wheels.

From the repository root, run these commands.

```sh
(
  cd studio
  uv sync --frozen --extra test --python 3.12
  cd apps/web
  npm ci --no-audit --no-fund
  npm run build
  npx --no-install playwright install chromium --only-shell
)
studio/.venv/bin/python -I -B tools/operation_replay.py \
  --cli-python "$SCIENCE_PYTHON" --output operations.json
studio/.venv/bin/python -I -B tools/studio_loopback.py \
  --cli-python "$SCIENCE_PYTHON"
```

Use a new path for each JSON report. The first check compares the CLI parsers,
worker arguments and Studio routes. See the [contract audit](studio.md) for
the scope of the host comparison.

The second check starts the Studio API on a temporary HTTPS port on
`127.0.0.1`. It checks the operation IDs and digest, rejects an anonymous
worker claim, registers a worker and checks that its queue is empty.
Chromium then checks REST, MCP and the built UI with authenticated and
unauthenticated desktop and mobile sessions. Skipped tests fail this check.

The test generates its own signing key, certificate and session cookie.
A local adapter translates the cookie to a signed token. The API verifies
the token against a temporary local key server. The test uses SQLite.
Do not supply deployment credentials.

To check the historical snapshot, omit `--cli-python` from the second command.
For a candidate snapshot, replace that option and its value with
`--contract /path/to/cli-contract.snapshot.json`. This enables production
contract checks and requires the matching `runtime.lock.json` beside the snapshot.

The tests do not verify a deployed login provider, reverse proxy, production
database, container image or execution of a scientific job on a worker.
Keep the [deployment checks](qualification.md#release-evidence) separate.
