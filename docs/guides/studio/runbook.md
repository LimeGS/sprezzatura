# Run Studio with a native worker

**Private local evaluation only.** Read the [architecture](architecture.md) and
[Studio environment variables](../../../studio/docs/ENVIRONMENT.md).
Use a disposable workspace. Keep services on loopback. Select one startup
method per workspace. Do not share a queue between two consumers.

## Linux Compose

From the repository root, select an unused private data directory.

```sh
export STUDIO_HOST_DATA_ROOT="$PWD/studio/studio-data"
sudo install -d -m 0700 -o 10001 -g 10001 "$STUDIO_HOST_DATA_ROOT"
docker compose -f studio/docker-compose.yml up --build -d
docker compose -f studio/docker-compose.yml ps
```

Open `http://127.0.0.1:8080/`. Generate a synthetic scan with the
[CPU tutorial](../../tutorials/quick-start.md). Import `scan/ct.npy`. Select its revision on the engine screen.

Load the example. Submit it. Examine the events. Do the verification checks on the mesh.

When you compare builds, record the
[installed contract](../../migration/image.md#capture-the-studio-contract).

```sh
docker compose -f studio/docker-compose.yml logs api worker
docker compose -f studio/docker-compose.yml down
```

Keep logs private. When you stop services, keep the data and volume backups.

## Host development

Follow the [host prerequisites](../../../studio/README.md#native-installation-and-development)
and build `sprezzatura` and `sprezzatura-mesh` together. From `studio/`,
use `make install`, `make verify` and `make smoke` before you start the stack.
The smoke test needs free ports 8000, 8010 and 5173.
Set `STUDIO_ENGINE_BIN` to the absolute C++ executable path. The launcher
defaults to the sibling `sprezzatura-mesh` for display.

```sh
bash ./tools/local_stack.sh start
bash ./tools/local_stack.sh status
bash ./tools/local_stack.sh logs
bash ./tools/local_stack.sh stop
```

## Troubleshooting

- **API healthy, queue unavailable:** examine the worker log and make sure that
  both services see `pending/runtime.json` and the consumer lease. Check
  ownership and filesystem locks. Do not fabricate a readiness record.
- **Identity mismatch:** compare executable and catalogue digests. Restore
  the matching build or start a new workspace. Keep the original receipts.
- **Rejected input:** examine the rejection reason, correct the request
  and use a new attempt identifier. Keep the earlier result intact.
- **GPU unavailable:** Compose uses CPU by default. Follow the
  [worker profile](../../ref/native-worker.md) for host CUDA. Record missing
  hardware evidence separately.
