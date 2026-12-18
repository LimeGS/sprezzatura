#!/usr/bin/env bash
# Run as Bash, not source: setup never changes the caller's shell.
set -euo pipefail
umask 077
main() {
  local root parent engine os_release remote environment pidfile pid
  root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
  parent="$(dirname "$root")"
  engine="$parent/build/studio/sprezzatura"
  if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo 'Quick install supports Ubuntu 24.04 x86_64; use Docker for other supported Linux hosts.' >&2
    exit 1
  fi
  os_release="$(cat /etc/os-release)"
  if ! grep -Eq '^ID="?ubuntu"?$' <<<"$os_release" || ! grep -Eq '^VERSION_ID="?24\.04"?$' <<<"$os_release"; then
    echo 'Quick install supports Ubuntu 24.04 x86_64.' >&2
    exit 1
  fi
  for dependency in git cmake uv node npm; do
    command -v "$dependency" >/dev/null || { echo "Missing $dependency; install the documented prerequisites first." >&2; exit 1; }
  done
  if [[ "$(node --version)" != v22.* ]]; then
    echo 'Node.js 22 and npm are required to build Studio; your system Node is not changed by this installer.' >&2
    exit 1
  fi
  remote="$(git -C "$root" config --get remote.origin.url || true)"
  case "$remote" in
    https://github.com/LimeGS/sprezzatura.git|git@github.com:LimeGS/sprezzatura.git) ;;
    *) echo "Refusing unrelated Studio checkout: $root" >&2; exit 1 ;;
  esac
  if [[ ! -f "$parent/CMakeLists.txt" || ! -d "$parent/apps/native" || ! -d "$parent/engine" ]]; then
    echo "Refusing incomplete Sprezzatura checkout: $parent" >&2
    exit 1
  fi
  environment="$root/.venv"
  if [[ -e "$environment" || -L "$environment" ]]; then
    if [[ -L "$environment" || ! -f "$environment/pyvenv.cfg" || ! -x "$environment/bin/python" ]] ||
       ! "$environment/bin/python" -c 'import os,sys; raise SystemExit(os.path.realpath(sys.prefix) != os.path.realpath(sys.argv[1]))' "$environment"; then
      echo "Refusing incomplete or unrelated Studio environment: $environment" >&2
      exit 1
    fi
  fi
  if [[ -L "$root/.studio-runtime.sh" ]]; then
    echo 'Refusing a symlinked runtime configuration.' >&2
    exit 1
  fi
  if [[ -f "$root/.studio-runtime.sh" ]]; then
    (
      required=(STUDIO_DATA_ROOT STUDIO_DATABASE_URL STUDIO_WEB_ROOT STUDIO_CONTRACT_PATH STUDIO_ENGINE_BIN STUDIO_WORKER_TOKEN STUDIO_PREVIEW_TOKEN)
      for key in "${required[@]}"; do unset "$key"; done
      source "$root/.studio-runtime.sh"
      for key in "${required[@]}"; do
        if [[ -z "${!key:-}" ]]; then
          echo 'Refusing incomplete runtime configuration; inspect .studio-runtime.sh without deleting data.' >&2
          exit 1
        fi
      done
    )
    source "$root/.studio-runtime.sh"
    for pidfile in "${STUDIO_DATA_ROOT:-$root/studio-data}"/dev/*.pid; do
      [[ -f "$pidfile" ]] || continue
      pid="$(cat "$pidfile")"
      if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
        echo 'Stop the native Studio services before rerunning installation.' >&2
        exit 1
      fi
    done
  fi

  cmake -S "$parent" -B "$parent/build/studio" -DWF_WORKFLOW=ON -DWF_CT=ON -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
  cmake --build "$parent/build/studio" --parallel 3 --target sprezzatura sprezzatura-mesh sprezzatura_sdk wf_solver
  [[ -x "$engine" && -x "$engine-mesh" ]] || { echo 'Missing native worker or mesh extractor.' >&2; exit 1; }
  "$engine" --help >/dev/null
  (cd "$root" && uv sync --frozen --python 3.12)
  (cd "$root/apps/web" && npm ci && VITE_NATIVE_ENGINE=1 npm run build)
  [[ -f "$root/apps/web/dist/index.html" ]] || { echo 'Frontend build did not produce index.html.' >&2; exit 1; }
  "$environment/bin/python" - "$root" "$engine" <<'CONFIG'
import os
from pathlib import Path
import re
import secrets
import shlex
import sys
import tempfile
from dotenv import dotenv_values

root, engine = map(Path, sys.argv[1:])
path = root / '.studio-runtime.sh'
if not path.exists():
    values = {key: value for key, value in dotenv_values(root / '.env').items()
              if re.fullmatch(r'STUDIO_[A-Z0-9_]+', key) and value is not None}
    values.update({key: value for key, value in os.environ.items()
                   if re.fullmatch(r'STUDIO_[A-Z0-9_]+', key)})
    defaults = dict(STUDIO_DATA_ROOT=str(root / 'studio-data'),
                    STUDIO_WEB_ROOT=str(root / 'apps/web/dist'),
                    STUDIO_CONTRACT_PATH=str(root / 'cli-contract.snapshot.json'),
                    STUDIO_ENGINE_BIN=str(engine),
                    STUDIO_BIND_HOST='127.0.0.1', STUDIO_PREVIEW_HOST='127.0.0.1')
    for key, value in defaults.items():
        values.setdefault(key, value)
    for key in ('STUDIO_DATA_ROOT', 'STUDIO_WEB_ROOT', 'STUDIO_CONTRACT_PATH',
                'STUDIO_ENGINE_BIN'):
        value = Path(values[key]).expanduser()
        values[key] = str((value if value.is_absolute() else root / value).resolve())
    values.setdefault('STUDIO_DATABASE_URL', 'sqlite:///' + str(Path(values['STUDIO_DATA_ROOT']) / 'studio.db'))
    for key in ('STUDIO_WORKER_TOKEN', 'STUDIO_PREVIEW_TOKEN'):
        values.setdefault(key, secrets.token_hex(32))
    descriptor, temporary = tempfile.mkstemp(prefix='.studio-runtime.', suffix='.tmp', dir=root)
    try:
        with os.fdopen(descriptor, 'w') as stream:
            for key, value in values.items():
                stream.write(f'export {key}={shlex.quote(value)}\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)
CONFIG
  source "$root/.studio-runtime.sh"
  "$environment/bin/python" -c 'from studio_contracts.snapshot import load_contract; load_contract()'
  printf '\nInstalled Studio (services are not started).\nStart: bash %q start\nOpen: http://127.0.0.1:%s\nStop/status/logs: bash %q {stop|status|logs}\n' \
    "$root/tools/local_stack.sh" "${STUDIO_API_PORT:-8000}" "$root/tools/local_stack.sh"
  echo 'Scientific recipe readiness is checked separately in Studio; installation does not qualify SLIM, protected streaming or GPU execution.'
}

main "$@"
