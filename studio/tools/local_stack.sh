#!/usr/bin/env bash
# Host orchestration stack: API, scheduler and worker run here; every scientific
# call runs in containers (CLI jobs via the worker, the science service below).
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
# CLI jobs: the pinned CLI image. Science service: the Studio image built FROM it.
export STUDIO_WORKER_CONTAINER_IMAGE="${STUDIO_WORKER_CONTAINER_IMAGE:-${WINDING_FIELD_CLI_IMAGE:-}}"
export STUDIO_SCIENCE_IMAGE="${STUDIO_SCIENCE_IMAGE:-}"
# Studio always uses CUDA: CLI jobs and the science service get the host GPUs.
export STUDIO_WORKER_CONTAINER_GPUS="${STUDIO_WORKER_CONTAINER_GPUS:-all}"
export STUDIO_SCIENCE_GPUS="${STUDIO_SCIENCE_GPUS:-all}"
SCIENCE_CONTAINER="studio-science-$STUDIO_PREVIEW_PORT"
unset WINDING_FIELD_CLI_BIN WINDING_FIELD_CLI_PYTHON STUDIO_WORKER_ALLOWED_EXECUTABLES
export STUDIO_LOG_LEVEL="${STUDIO_LOG_LEVEL:-INFO}"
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

science_command() {
  # Read-only, same-path view of Studio data and import roots; host network so it
  # listens on 127.0.0.1 and reaches public CT/Lasagna metadata.
  local -a command=(docker run --rm --init --name "$SCIENCE_CONTAINER" --network host
    --user "$(id -u):$(id -g)" --security-opt no-new-privileges
    -e STUDIO_PREVIEW_TOKEN -e STUDIO_PREVIEW_PORT -e STUDIO_PREVIEW_HOST=127.0.0.1
    -e STUDIO_DATA_ROOT -e STUDIO_PREVIEW_ROOTS -e STUDIO_LOG_LEVEL -e STUDIO_CLI_IMAGE="$STUDIO_WORKER_CONTAINER_IMAGE"
    -v "$STUDIO_DATA_ROOT:$STUDIO_DATA_ROOT:ro")
  local item
  IFS=',' read -r -a extra <<<"${STUDIO_IMPORT_ROOTS:-},${STUDIO_SCIENCE_MOUNTS:-},${STUDIO_PREVIEW_ROOTS:-}"
  for item in "${extra[@]}"; do
    [[ -n "$item" && -d "$item" ]] && command+=(-v "$item:$item:ro")
  done
  [[ -n "$STUDIO_SCIENCE_GPUS" ]] && command+=(--gpus "$STUDIO_SCIENCE_GPUS")
  command+=("$STUDIO_SCIENCE_IMAGE" studio-preview)
  printf '%s\0' "${command[@]}"
}

require_images() {
  local missing=0
  if [[ -z "$STUDIO_WORKER_CONTAINER_IMAGE" ]]; then
    echo 'Set WINDING_FIELD_CLI_IMAGE (or STUDIO_WORKER_CONTAINER_IMAGE) to the pinned CLI image; CLI jobs never run on the host.' >&2
    missing=1
  fi
  if [[ -z "$STUDIO_SCIENCE_IMAGE" ]]; then
    echo 'Set STUDIO_SCIENCE_IMAGE to the Studio image built FROM the CLI image (deploy/Dockerfile); science never runs on the host.' >&2
    missing=1
  fi
  return "$missing"
}

cleanup_start() {
  local result=$? index
  if (( result != 0 )); then
    for ((index=${#started[@]}-1; index>=0; index--)); do
      stop_one "${started[index]}" || true
    done
    if [[ " ${started[*]} " == *" preview "* ]]; then docker rm -f "$SCIENCE_CONTAINER" >/dev/null 2>&1 || true; fi
  fi
  return "$result"
}

case "${1:-start}" in
  start)
    require_images
    trap cleanup_start EXIT
    "$PY" -m alembic upgrade head
    mapfile -d '' science < <(science_command)
    start_one preview "${science[@]}"
    start_one api studio-api
    wait_url "http://127.0.0.1:$STUDIO_API_PORT/healthz" "api"
    wait_url "http://127.0.0.1:$STUDIO_PREVIEW_PORT/healthz" "preview"
    start_one scheduler studio-scheduler
    STUDIO_API_URL="http://127.0.0.1:$STUDIO_API_PORT" start_one worker studio-worker
    echo "studio: http://127.0.0.1:$STUDIO_API_PORT · logs: $DEV"
    ;;
  stop)
    for name in worker scheduler api preview; do stop_one "$name"; done
    docker rm -f "$SCIENCE_CONTAINER" >/dev/null 2>&1 || true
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
