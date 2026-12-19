#!/usr/bin/env bash
set -euo pipefail
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
verify=tools/qualification/release_inputs.sh
metadata() {
    printf 'Name: demo\r\nVersion: 1\r\nRequires-Dist:%s\r\n\r\nRequires-Dist: winding-field\n' "$1" |
        awk -v dist=demo -v version=1 -f tools/packaging/metadata.awk
}
metadata $'\r\n numpy'
for requirement in ' winding-field' $'\n winding-field>=2' $'\r\n\tWinding_Field.CLI[extra]'; do
    if metadata "$requirement"; then exit 1; fi
done
mkdir -p "$work"/{sdk,studio,core}
for name in sdk studio core; do
    printf '%s' "$name" > "$work/$name/test.whl"
done
index() {
    for name in "$@"; do
        sha=$(sha256sum < "$work/$name/test.whl")
        printf '{"%s":{"artifacts":{"test.whl":{"sha256":"%s"}}}}\n' "$name" "${sha%% *}"
    done | jq -s add > "$work/packages.json"
}
index sdk studio
bash "$verify" "$work"
[[ ! -e $work/reference.txt && $(wc -l < "$work/science.txt") == 1 && $(wc -l < "$work/control.txt") == 2 ]]
if grep -q core "$work"/{science,control}.txt; then exit 1; fi
cp "$work/packages.json" "$work/index"
cat "$work/index" >> "$work/packages.json"
if bash "$verify" "$work" 2>"$work/error"; then exit 1; fi
grep -q 'expected one package index' "$work/error"
rm -rf "$work/studio-reference-B"
index sdk studio core
if bash "$verify" "$work" 2>"$work/error"; then exit 1; fi
grep -Fxq 'unexpected Core distribution' "$work/error"
[[ ! -e $work/reference.txt ]]
