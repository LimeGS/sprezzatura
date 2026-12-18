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
for filter in '[0,0,0]' '.[1]=.[0]' 'del(.[0].manifest_sha256)'; do
    jq "$filter" "$work/native" >"$work/changed"
    reject "$2" "$work/changed" "$work/changed"
done
git init --quiet --bare --template= "$work/empty.git"
reject env ORACLE_HISTORY="$work/empty.git" "${replay[@]}" oracle
[[ ! -s "$work/out" ]]
reject "${replay[@]}" ../oracle
reject "${replay[@]}" oracle --case ramp --core "$work/empty.git"
grep -q '"status": "FAIL"' "$work/out"
reject "${replay[@]}" export "$work"

jq '{input_sha256:.prepared_sha256,field:(.exact_field|map(tonumber))}' \
    "$here/../../tests/fixtures/oracle/constant.json" > "$work/field"
"$1" --compare constant < "$work/field" | jq -e '.status == "PASS"' >/dev/null
jq '.field[1]=1' "$work/field" | reject "$1" --compare constant
jq '.input_sha256=""' "$work/field" | reject "$1" --compare constant
