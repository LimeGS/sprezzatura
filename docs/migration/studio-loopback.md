# Check the installed CLI and Studio together

**Historical procedure.** The current stack uses the
[native queue](../guides/studio/runbook.md). The former Python CLI and Core
wheels are no longer built or restored. The following steps require an
archived historical environment.

The Linux `installed-science` job now checks the native worker. Run the historical checks separately.
Use a fresh checkout, Python 3.12, uv, Node 22 and the Chromium system libraries.
Set `SCIENCE_PYTHON` to the absolute path of the Python executable in the
archived environment that contains the former CLI and Core wheels.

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
studio/.venv/bin/python -I -B studio/tools/operation_replay.py \
  --cli-python "$SCIENCE_PYTHON" --output operations.json
studio/.venv/bin/python -I -B studio/tools/studio_loopback.py \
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
The local rehearsal sets `STUDIO_NATIVE_ONLY=0` to expose the historical worker routes.
The `--contract /path/to/cli-contract.snapshot.json` profile retains production
settings and requires the matching `runtime.lock.json` beside the snapshot.
Current production settings require the native worker and exclude the historical
worker routes. This historical rehearsal cannot pass against that configuration.

The tests do not verify a deployed login provider, reverse proxy, production
database, container image or execution of a scientific job on a worker.
Keep the [deployment checks](qualification.md#release-evidence) separate.

## Rehearse PostgreSQL and CPU job publication

Use the installed environments above. Run this check separately from the
SQLite check. The PostgreSQL mode adds a subprocess for the preview service.
It applies the Studio migrations to a disposable database before starting the API.
No deployment URLs, sessions or database credentials are needed.

For a native Linux PostgreSQL installation, put `initdb`, `postgres` and
`pg_isready` on PATH. The server uses loopback TCP and a new SCRAM password.

```sh
studio/.venv/bin/python -I -B studio/tools/studio_loopback.py \
  --cli-python "$SCIENCE_PYTHON" --postgres local
```

On the [private Linux runner](ci-runner.md), select `--postgres docker`.
This mode starts only the database service from the isolated Compose restore
fixture. It uses a private Unix socket and publishes no ports.

By default, two worker clients compete for one CPU demo. The test requires
one assignment and rejects a heartbeat from the other worker. The owner
reports a heartbeat, executes the installed CLI in a test process and submits
the result twice. The second completion must be idempotent. This host test
leaves the production worker launcher unchanged.

To run the production worker process, set `CLI_IMAGE_ID` to the
`local_image_id` from the [verified CPU image build](image.md#build-an-integrated-image)
for the current commit. Use a dedicated local rootless daemon.

```sh
studio/.venv/bin/python -I -B studio/tools/studio_loopback.py \
  --cli-python "$SCIENCE_PYTHON" --postgres docker --worker-image "$CLI_IMAGE_ID"
```

The worker mode checks the image ID and revision label before dispatch.
The worker launches the demo without a network. Container UID 0 maps to
the unprivileged runner account on the rootless daemon. Image errors fail
the test. The worker mode requires the attempt to record its container and image.

Both modes execute a scheduler tick and check one successful attempt.
They compare the field receipt with the run manifest, checkpoint, API
observation and verified PostgreSQL artifact. Physical review remains
`UNVALIDATED`. The local identity adapter, host preview and test database
leave deployment authentication, cross-host mounts and remote workers open.

## Check refusal of a worker without its image

Use an independent Studio environment, the installed science CLI and the
local PostgreSQL programs listed above. Choose a new output file.

```sh
studio/.venv/bin/python -I -B studio/tools/studio_recovery.py \
  --cli-python "$SCIENCE_PYTHON" --output recovery.json
```

This command starts the HTTPS API and the unmodified worker as separate
processes. The worker trusts the temporary server certificate through
`SSL_CERT_FILE`. It keeps certificate and hostname checks active and ignores
environment proxies. A configured CA file takes precedence over `SSL_CERT_DIR`.
The test omits the worker image and requires an explicit launch refusal,
a single attempt, no process identity, no receipts and no published artifacts.
It runs the host CPU oracle as a different job after the worker has stopped.
The report covers disposable local services. The positive container test,
deployed identity provider and remote worker checks remain separate.

Add `pg_dump` and `psql` from the same PostgreSQL installation to PATH.
After the API stops, this check runs the Studio backup and archive verifier.
It stops the source cluster, moves the original data directory aside and
loads the SQL dump into a fresh PostgreSQL cluster. The check compares
every public table by row count and ordered row content. It compares
the restored files by relative path, size and SHA-256. The backup excludes
`cache` and `dev`, as specified by the Studio backup tool.

A new HTTPS API must still report the refused attempt and the successful
CPU job. Each published artifact must match the restored bytes. A report
is written only on success. The disposable archive and its database are
removed at the end of the check. No production backup is read or retained.

The local check reads the artifact list before backup and after restart.
Each ID and canonical relative path occurs once. For each path the check
compares the API size and SHA-256 with the corresponding payload file.
It sorts the identities by path and compares a digest over the path, ID,
kind, byte count, file digest and Boolean verification flag. A different
API response order does not change the digest. The report lists unverified
kinds separately. An unverified field receipt fails the rehearsal.

For the demo, the API MUST publish `meshes/RUN.json`. The local check
MUST reject an unverified entry unless it is this path with kind
`unknown_receipt`. The isolated CLI reader MUST validate the mesh bundle
both before backup and after restoration, even if the API marks the
entry as verified. The reader checks the SQLite digest against the mesh
manifest, compares the database binding with the run record and metadata,
and checks the level summary. The report records all three file digests
under `mesh_binding_sha256` and preserves the original API flags.
This check does not assess the physical accuracy of the mesh.
