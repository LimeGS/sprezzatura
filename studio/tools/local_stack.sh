#!/usr/bin/env bash
# Run the native worker and Studio services on this host.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [[ -f "$ROOT/.studio-runtime.sh" ]]; then source "$ROOT/.studio-runtime.sh"; fi
PY="$ROOT/.venv/bin/python"
export STUDIO_DATA_ROOT="${STUDIO_DATA_ROOT:-$ROOT/studio-data}"
DEV="$STUDIO_DATA_ROOT/dev"
mkdir -p "$DEV" "$STUDIO_DATA_ROOT"

export PATH="$ROOT/.venv/bin:$PATH"
export STUDIO_DATABASE_URL="${STUDIO_DATABASE_URL:-sqlite:///$STUDIO_DATA_ROOT/studio.db}"
export STUDIO_AUTH_MODE="${STUDIO_AUTH_MODE:-dev}"
export STUDIO_DEV_USER="${STUDIO_DEV_USER:-dev}"
export STUDIO_DEV_ADMIN="${STUDIO_DEV_ADMIN:-1}"
export STUDIO_WORKER_TOKEN="${STUDIO_WORKER_TOKEN:-dev-worker-token}"
export STUDIO_PREVIEW_TOKEN="${STUDIO_PREVIEW_TOKEN:-dev-preview-token}"
export STUDIO_API_PORT="${STUDIO_API_PORT:-8000}"
export STUDIO_PREVIEW_PORT="${STUDIO_PREVIEW_PORT:-8010}"
export STUDIO_PREVIEW_URL="${STUDIO_PREVIEW_URL:-http://127.0.0.1:$STUDIO_PREVIEW_PORT}"
export STUDIO_ENGINE_BIN="${STUDIO_ENGINE_BIN:-$ROOT/../build/studio/sprezzatura}"
export STUDIO_CONTRACT_PATH="${STUDIO_CONTRACT_PATH:-$ROOT/cli-contract.snapshot.json}"
export STUDIO_NATIVE_ONLY=1
export STUDIO_MESH_ENGINE="${STUDIO_MESH_ENGINE:-$STUDIO_ENGINE_BIN-mesh}"
solver=libwf_solver.so
if [[ $(uname) == Darwin ]]; then solver=libwf_solver.dylib; fi
export WF_SOLVER_LIBRARY="${WF_SOLVER_LIBRARY:-$(dirname "$STUDIO_ENGINE_BIN")/$solver}"
export STUDIO_LOG_LEVEL="${STUDIO_LOG_LEVEL:-INFO}"
export SPREZZATURA_LOG_LEVEL="${SPREZZATURA_LOG_LEVEL:-$STUDIO_LOG_LEVEL}"
if [[ -n "${WF_SURFACE_CUDA_LIBRARY:-}" ]]; then export WF_SURFACE_CUDA_LIBRARY; fi
if [[ -n "${WF_SLIM_LIBRARY:-}" ]]; then export WF_SLIM_LIBRARY; fi
if [[ -n "${WF_SURFACE_PRECISION:-}" ]]; then export WF_SURFACE_PRECISION; fi
if [[ -n "${STUDIO_ENGINE_SURFACE_CUDA_SHA256:-}" ]]; then export STUDIO_ENGINE_SURFACE_CUDA_SHA256; fi
if [[ -n "${STUDIO_ENGINE_CUDSS_SHA256:-}" ]]; then export STUDIO_ENGINE_CUDSS_SHA256; fi
started=()

owned() {
  local pid
  [[ -f "$1" && -f "$1.owner" ]] || return 1
  pid="$(cat "$1")"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  [[ "$(ps -o lstart= -p "$pid")" == "$(cat "$1.owner")" ]] || return 1
  [[ "$(ps -o pgid= -p "$pid" | tr -d ' ')" == "$pid" ]] || return 1
  [[ "$(ps -o stat= -p "$pid")" != *Z* ]]
}

start_one() {
  local name="$1"
  shift
  local pidfile="$DEV/$name.pid"
  if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    if owned "$pidfile"; then
      echo "$name already running (pid $(cat "$pidfile"))"
      return 0
    fi
    echo "Cannot establish ownership of $name; inspect $pidfile before restarting" >&2
    return 1
  fi
  nohup "$PY" -c 'import os,sys; os.setsid(); os.execvp(sys.argv[1],sys.argv[1:])' "$@" >>"$DEV/$name.log" 2>&1 &
  echo $! >"$pidfile"
  started+=("$name")
  ps -o lstart= -p "$(cat "$pidfile")" >"$pidfile.owner"
  echo "started $name (pid $!)"
}

wait_url() {
  local url="$1" label="$2"
  for _ in $(seq 1 60); do
    if "$PY" -c "import urllib.request;urllib.request.urlopen('$url')" 2>/dev/null; then
      echo "$label ready"
      return 0
    fi
    if ! kill -0 "$(cat "$DEV/$label.pid")" 2>/dev/null || [[ "$(ps -o stat= -p "$(cat "$DEV/$label.pid")")" == *Z* ]]; then
      echo "$label exited before becoming ready; see $DEV/$label.log" >&2
      return 1
    fi
    sleep 0.5
  done
  echo "$label did not become ready; see $DEV" >&2
  return 1
}

stop_one() {
      local name="$1" pidfile="$DEV/$1.pid" pid
      if [[ -f "$pidfile" ]]; then
         pid="$(cat "$pidfile")"
         if kill -0 "$pid" 2>/dev/null; then
          if ! owned "$pidfile"; then
            echo "Cannot establish ownership of $name; refusing to signal pid $pid" >&2
            return 1
          fi
          "$PY" - "$pid" <<'STOP'
import os, signal, subprocess, sys, time
pid = int(sys.argv[1])
try:
    os.killpg(pid, signal.SIGTERM)
except ProcessLookupError:
    pass
for _ in range(600):
    rows = subprocess.check_output(['ps', '-eo', 'pgid=,stat='], text=True).splitlines()
    if not any(row.split()[0] == str(pid) and 'Z' not in row.split()[1] for row in rows if row.split()):
        break
    time.sleep(.1)
else:
    os.killpg(pid, signal.SIGKILL)
STOP
          echo "stopped $name (pid $pid)"
        fi
        rm -f "$pidfile" "$pidfile.owner"
      fi
}

cleanup_start() {
  local result=$? index
  if (( result != 0 )); then
    for ((index=${#started[@]}-1; index>=0; index--)); do
      stop_one "${started[index]}" || true
    done
  fi
  return "$result"
}

case "${1:-start}" in
  start)
    if [[ "$STUDIO_ENGINE_BIN" != /* || ! -x "$STUDIO_ENGINE_BIN" || ! -x "$STUDIO_MESH_ENGINE" ]]; then
      echo "Build sprezzatura and sprezzatura-mesh and set STUDIO_ENGINE_BIN to the absolute executable path" >&2
      exit 1
    fi
    digest=$(sha256sum < "$STUDIO_ENGINE_BIN")
    export STUDIO_ENGINE_SHA256="${digest%% *}"
    umask 077
    mkdir -p "$STUDIO_DATA_ROOT/engine"

    trap cleanup_start EXIT
    "$PY" -m alembic upgrade head
    start_one preview studio-preview
    start_one api studio-api
    wait_url "http://127.0.0.1:$STUDIO_API_PORT/healthz" "api"
    wait_url "http://127.0.0.1:$STUDIO_PREVIEW_PORT/healthz" "preview"
    start_one scheduler studio-scheduler
    start_one worker "$STUDIO_ENGINE_BIN" worker --root "$STUDIO_DATA_ROOT/engine" --queue pending
    for _ in {1..80}; do
      if owned "$DEV/worker.pid" && [[ -d "$STUDIO_DATA_ROOT/engine/pending/inbox" ]]; then break; fi
      sleep 0.1
    done
    owned "$DEV/worker.pid" && [[ -d "$STUDIO_DATA_ROOT/engine/pending/inbox" ]] || { echo 'Native worker failed to start' >&2; exit 1; }
    echo "studio: http://127.0.0.1:$STUDIO_API_PORT · logs: $DEV"
    ;;
  stop)
    for name in worker scheduler api preview; do stop_one "$name"; done
    ;;
  status)
    for name in api preview scheduler worker; do
      pidfile="$DEV/$name.pid"
      if owned "$pidfile"; then
        echo "$name running (pid $(cat "$pidfile"))"
      else
        echo "$name stopped"
      fi
    done
    ;;
  logs)
    tail -n 100 "$DEV"/*.log
    ;;
  *)
    echo "usage: $0 {start|stop|status|logs}" >&2
    exit 2
    ;;
esac
