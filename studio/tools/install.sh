#!/usr/bin/env bash
# Run as Bash, not source: setup never changes the caller's shell.
set -euo pipefail
umask 077
bootstrap=""
trap '[[ -z "$bootstrap" ]] || rm -f "$bootstrap"' EXIT

main() {
  local root parent cli os_release remote environment pidfile pid
  root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
  parent="$(dirname "$root")"
  cli="$parent/winding-field-cli"
  if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo 'Quick install supports Ubuntu 24.04 x86_64; use Docker for other supported Linux hosts.' >&2
    exit 1
  fi
  os_release="$(cat /etc/os-release)"
  if ! grep -Eq '^ID="?ubuntu"?$' <<<"$os_release" || ! grep -Eq '^VERSION_ID="?24\.04"?$' <<<"$os_release"; then
    echo 'Quick install supports Ubuntu 24.04 x86_64.' >&2
    exit 1
  fi
  for dependency in git curl node npm; do
    command -v "$dependency" >/dev/null || { echo "Missing $dependency; install the documented prerequisites first." >&2; exit 1; }
  done
  if [[ "$(node --version)" != v22.* ]]; then
    echo 'Node.js 22 and npm are required to build Studio; your system Node is not changed by this installer.' >&2
    exit 1
  fi
  remote="$(git -C "$root" config --get remote.origin.url || true)"
  case "$remote" in
    https://github.com/LimeGS/winding-field-studio.git|git@github.com:LimeGS/winding-field-studio.git) ;;
    *) echo "Refusing unrelated Studio checkout: $root" >&2; exit 1 ;;
  esac
  if [[ -e "$cli" || -L "$cli" ]]; then
    if [[ ! -e "$cli/.git" ]] || [[ "$(git -C "$cli" config --get remote.origin.url || true)" != https://github.com/LimeGS/winding-field-cli.git ]]; then
      echo "Refusing unrelated CLI checkout: $cli" >&2
      exit 1
    fi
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
      required=(STUDIO_DATA_ROOT STUDIO_DATABASE_URL STUDIO_WEB_ROOT STUDIO_CONTRACT_PATH WINDING_FIELD_CLI_BIN WINDING_FIELD_CLI_PYTHON STUDIO_WORKER_TOKEN STUDIO_PREVIEW_TOKEN)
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

  bootstrap="$(mktemp)"
  echo 'Installing/checking winding-field-cli first (its installer may request sudo).'
  curl -fsSL https://raw.githubusercontent.com/LimeGS/winding-field-cli/main/tools/install.sh -o "$bootstrap"
  bash -n "$bootstrap"
  (cd "$parent" && bash "$bootstrap")
  [[ -x "$cli/.venv/bin/uv" && -x "$cli/.venv/bin/python" && -x "$cli/.venv/bin/winding-field" ]] || {
    echo 'The CLI installer did not provide the expected runtime executables.' >&2; exit 1;
  }
  if [[ ! -e "$environment" ]]; then
    "$cli/.venv/bin/uv" venv --python "$cli/.venv/bin/python" "$environment"
  fi
  "$cli/.venv/bin/uv" pip install --python "$environment/bin/python" "$root"
  (cd "$root/apps/web" && npm ci && npm run build)
  [[ -f "$root/apps/web/dist/index.html" ]] || { echo 'Frontend build did not produce index.html.' >&2; exit 1; }
  "$environment/bin/python" - "$root" "$cli" <<'CONFIG'
import os
from pathlib import Path
import re
import secrets
import shlex
import sys
import tempfile
from dotenv import dotenv_values

root, cli = map(Path, sys.argv[1:])
path = root / '.studio-runtime.sh'
if not path.exists():
    values = {key: value for key, value in dotenv_values(root / '.env').items()
              if re.fullmatch(r'(STUDIO_|WINDING_FIELD_)[A-Z0-9_]+', key) and value is not None}
    values.update({key: value for key, value in os.environ.items()
                   if re.fullmatch(r'(STUDIO_|WINDING_FIELD_)[A-Z0-9_]+', key)})
    defaults = dict(STUDIO_DATA_ROOT=str(root / 'studio-data'),
                    STUDIO_WEB_ROOT=str(root / 'apps/web/dist'),
                    STUDIO_CONTRACT_PATH=str(root / 'deploy/candidate/cli-contract.snapshot.json'),
                    WINDING_FIELD_CLI_PYTHON=str(cli / '.venv/bin/python'),
                    WINDING_FIELD_CLI_BIN=str(cli / '.venv/bin/winding-field'),
                    STUDIO_BIND_HOST='127.0.0.1', STUDIO_PREVIEW_HOST='127.0.0.1')
    for key, value in defaults.items():
        values.setdefault(key, value)
    for key in ('STUDIO_DATA_ROOT', 'STUDIO_WEB_ROOT', 'STUDIO_CONTRACT_PATH',
                'WINDING_FIELD_CLI_PYTHON', 'WINDING_FIELD_CLI_BIN'):
        value = Path(values[key]).expanduser()
        values[key] = str((value if value.is_absolute() else root / value).resolve())
    values.setdefault('STUDIO_DATABASE_URL', 'sqlite:///' + str(Path(values['STUDIO_DATA_ROOT']) / 'studio.db'))
    for key in ('STUDIO_WORKER_TOKEN', 'STUDIO_PREVIEW_TOKEN'):
        values.setdefault(key, secrets.token_hex(32))
    values['STUDIO_WORKER_ALLOWED_EXECUTABLES'] = values['WINDING_FIELD_CLI_BIN'] + ',' + values['WINDING_FIELD_CLI_PYTHON']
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
  (cd "$parent" && "$cli/.venv/bin/winding-field" doctor)
  printf '\nInstalled Studio (services are not started).\nStart: bash %q start\nOpen: http://127.0.0.1:%s\nStop/status/logs: bash %q {stop|status|logs}\n' \
    "$root/tools/local_stack.sh" "${STUDIO_API_PORT:-8000}" "$root/tools/local_stack.sh"
  echo 'Scientific recipe readiness is checked separately in Studio; installation does not qualify SLIM, protected streaming or GPU execution.'
}

main "$@"
