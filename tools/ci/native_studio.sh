#!/usr/bin/env bash
# Exercise Studio on loopback with the exact candidate executable and fresh state.
set -euo pipefail
engine=$(realpath -e "${1:?built sprezzatura executable}")
cd "$(dirname "$0")/../../studio"
python="$PWD/.venv/bin/python"
unset PYTHONPATH PYTHONHOME WINDING_FIELD_CLI_BIN WINDING_FIELD_CLI_IMAGE STUDIO_WORKER_CONTAINER_IMAGE STUDIO_ENGINE_SHA256
unset STUDIO_NATIVE_ONLY STUDIO_DATA_ROOT STUDIO_DATABASE_URL STUDIO_ENGINE_CUDA_SHA256 WF_CUDA_LIBRARY
export STUDIO_CONTRACT_PATH="$PWD/cli-contract.snapshot.json" STUDIO_TEST_ENGINE="$engine"
export STUDIO_MANAGED_ROOTS="" STUDIO_IMPORT_ROOTS=""
SPREZZATURA_LIBRARY="$(dirname "$engine")/libsprezzatura.so"
if [[ $(uname) == Darwin ]]; then SPREZZATURA_LIBRARY="$(dirname "$engine")/libsprezzatura.dylib"; fi
export SPREZZATURA_LIBRARY
"$python" -I -c 'import importlib.util as i; assert all(i.find_spec(m) is None for m in ("winding_field", "field_store", "block_solver"))'
"$python" tools/generate_client.py --check
umask 077
base=$(mktemp -d)
pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait || true
    rm -rf "$base"
}
trap cleanup EXIT
export STUDIO_PILOT_CASES="$base/cases.json"
STUDIO_NATIVE_ONLY=1 "$python" -m pytest -q --tb=short tests/integration/native_queue.py
if [[ ${2-} == --api-only ]]; then exit 0; fi
if [[ ${2-} == --full ]]; then export STUDIO_NATIVE_ONLY=0; fi
STUDIO_ENGINE_SHA256=$(sha256sum "$engine" | cut -d' ' -f1)
export STUDIO_ENGINE_SHA256
export STUDIO_DATA_ROOT="$base/data" STUDIO_DATABASE_URL="sqlite:///$base/data/studio.db"
export STUDIO_AUTH_MODE=dev STUDIO_DEV_USER=dev STUDIO_DEV_ADMIN=1 STUDIO_ENV=dev STUDIO_ENGINE_FIXTURE="$base/fixture"
mkdir -p "$STUDIO_DATA_ROOT/engine"
"$engine" demo --output "$STUDIO_ENGINE_FIXTURE"
"$engine" worker --root "$STUDIO_DATA_ROOT/engine" --queue pending --once
"$python" -m alembic upgrade head
"$engine" worker --root "$STUDIO_DATA_ROOT/engine" --queue pending &
pids+=($!)
".venv/bin/studio-scheduler" &
pids+=($!)
"$python" -m uvicorn studio_preview.main:app --host 127.0.0.1 --port 8010 &
pids+=($!)
"$python" -m uvicorn studio_api.main:app --host 127.0.0.1 --port 8000 &
pids+=($!)
for _ in {1..60}; do
    if curl -fsS http://127.0.0.1:8000/v1/projects -o /dev/null 2>/dev/null; then break; fi
    sleep 0.5
done
for pid in "${pids[@]}"; do kill -0 "$pid"; done
cd apps/web
if [[ ${2-} == --full ]]; then
    ./node_modules/.bin/playwright test --reporter=list
fi
unset VITE_NATIVE_ENGINE
./node_modules/.bin/playwright test --config=playwright.engine.config.ts --reporter=list
