#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
work=$(mktemp -d "${TMPDIR:-/tmp}/oracle-test.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
replay=(bash "$here/replay.sh")
"${replay[@]}" oracle >"$work/reference"
"$1" >"$work/native"
"$2" "$work/reference" "$work/native"

reject() {
    if "$@" >"$work/out" 2>"$work/err"; then
        echo "unexpected historical pass: $*" >&2
        exit 1
    fi
}
sed 's/"PASS"/"FAIL"/' "$work/native" >"$work/changed"
reject "$2" "$work/reference" "$work/changed"
git init --quiet --bare --template= "$work/empty.git"
reject env ORACLE_HISTORY="$work/empty.git" "${replay[@]}" oracle
[[ ! -s "$work/out" ]]
reject "${replay[@]}" ../oracle
reject "${replay[@]}" oracle --case ramp --core "$work/empty.git"
grep -q '"status": "FAIL"' "$work/out"
reject "${replay[@]}" export "$work"
