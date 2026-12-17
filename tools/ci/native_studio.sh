#!/usr/bin/env bash
# Exercise Studio on loopback with the exact candidate executable and fresh state.
set -euo pipefail
engine=$(realpath -e "${1:?built sprezzatura executable}")
cd "$(dirname "$0")/../../studio"
python="$PWD/.venv/bin/python"
unset PYTHONPATH PYTHONHOME WINDING_FIELD_CLI_BIN WINDING_FIELD_CLI_IMAGE STUDIO_WORKER_CONTAINER_IMAGE STUDIO_ENGINE_SHA256
export STUDIO_CONTRACT_PATH="$PWD/cli-contract.snapshot.json" STUDIO_TEST_ENGINE="$engine"
"$python" -I -c 'import importlib.util as i; assert not i.find_spec("winding_field")'
"$python" tools/generate_client.py --check
"$python" -m pytest -q --tb=short tests/integration/native_queue.py
if [[ ${2-} == --api-only ]]; then exit 0; fi
umask 077
base=$(mktemp -d)
pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait || true
    rm -rf "$base"
}
trap cleanup EXIT
export STUDIO_ENGINE_SHA256=$(sha256sum "$engine" | cut -d' ' -f1)
export STUDIO_DATA_ROOT="$base/data" STUDIO_DATABASE_URL="sqlite:///$base/data/studio.db"
export STUDIO_AUTH_MODE=dev STUDIO_DEV_USER=dev STUDIO_DEV_ADMIN=1 STUDIO_ENV=dev STUDIO_ENGINE_FIXTURE="$base/fixture"
mkdir -p "$STUDIO_DATA_ROOT/engine"
"$engine" demo --output "$STUDIO_ENGINE_FIXTURE"
"$engine" worker --root "$STUDIO_DATA_ROOT/engine" --queue pending --once
"$python" -m alembic upgrade head
"$engine" worker --root "$STUDIO_DATA_ROOT/engine" --queue pending &
pids+=($!)
"$python" -m studio_scheduler.main &
pids+=($!)
"$python" -m uvicorn studio_api.main:app --host 127.0.0.1 --port 8000 &
pids+=($!)
for _ in {1..60}; do
    if curl -fsS http://127.0.0.1:8000/v1/projects -o /dev/null 2>/dev/null; then break; fi
    sleep 0.5
done
for pid in "${pids[@]}"; do kill -0 "$pid"; done
cd apps/web
./node_modules/.bin/playwright test --config=playwright.engine.config.ts --reporter=list
