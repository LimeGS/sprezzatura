#!/usr/bin/env bash
set -euo pipefail
runner=tools/qualification/operation_history.sh
revision=b2fd36dc8a1ecc0592647b7349c203a0ff1da8dd
export PYTHON="${1:-python3.12}"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export TMPDIR="$tmp"

for module in operation_science operation_research; do
    git --no-replace-objects cat-file blob "$revision:tools/qualification/$module.py" > "$tmp/expected"
    bash "$runner" source "$module" | cmp "$tmp/expected" -
done
if bash "$runner" source ../repo/sources; then exit 1; fi
if bash "$runner" science relative.json 2>"$tmp/error"; then exit 1; fi
grep -q 'absolute output' "$tmp/error"

# A new checkout of the runner with no archive objects must fail closed.
git init -q --template= "$tmp/empty"
mkdir -p "$tmp/empty/tools/qualification"
cp "$runner" "$tmp/empty/$runner"
if bash "$tmp/empty/$runner" unit 2>"$tmp/error"; then exit 1; fi
grep -q "$revision" "$tmp/error"

# The selected Git object must also match the independent SHA-256 pin.
git rev-parse --path-format=absolute --git-path objects > "$tmp/empty/.git/objects/info/alternates"
sed 's/^382cbaaa/00000000/' "$runner" > "$tmp/empty/$runner"
if bash "$tmp/empty/$runner" source operation_science >"$tmp/error" 2>&1; then exit 1; fi
grep -q 'operation_science.py' "$tmp/error"

# Exercise the CLI and Core restoration without importing either wheel.
SCIENCE_PYTHON=$(command -v "$PYTHON") bash "$runner" science "$tmp/report.json" --help > "$tmp/help"
grep -q -- '--isolate-groups' "$tmp/help"
[[ ! -e $tmp/report.json ]]
bash "$runner" unit 2>&1 | tee "$tmp/result"
grep -q '^Ran 23 tests in ' "$tmp/result"
grep -qx 'OK' "$tmp/result"
if compgen -G "$tmp/operation-history.*"; then exit 1; fi
