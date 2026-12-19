#!/usr/bin/env bash
# Verify all wheels before publishing any requirements file.
set -euo pipefail
shopt -s nullglob
export LC_ALL=C
root=$(cd "$(dirname "$0")/../.." && pwd -P)
cd -- "${1:?expected distribution directory}"
declare -A pins=()
names=(studio sdk)
index=$(jq -ces 'if length == 1 and (.[0] | type == "object") then .[0]
                else error("expected one package index") end' packages.json)
if jq -e 'has("core")' <<< "$index" >/dev/null; then
    printf '%s\n' 'unexpected Core distribution' >&2; exit 1
fi
for name in "${names[@]}"; do
    wheels=("$name"/*.whl)
    [[ ${#wheels[@]} == 1 && -f ${wheels[0]} && ! -L ${wheels[0]} ]] ||
        { echo "expected one regular $name wheel" >&2; exit 1; }
    wheel=${wheels[0]}
    [[ ${wheel##*/} =~ ^[a-zA-Z0-9_.+-]+\.whl$ ]]
    digest=$(sha256sum < "$wheel")
    digest=${digest%% *}
    jq -e --arg name "$name" --arg file "${wheel##*/}" --arg sha "$digest" \
        '.[$name].artifacts[$file].sha256 == $sha' <<< "$index" >/dev/null ||
        { echo "$name wheel hash mismatch" >&2; exit 1; }
    pins[$name]="./$wheel --hash=sha256:$digest"
done
set -C
printf '%s\n' "${pins[sdk]}" > science.txt
printf '%s\n' "${pins[sdk]}" "${pins[studio]}" > control.txt

# Historical Studio B assets stay separate from runtime packages.
mkdir studio-reference-B
dest=$PWD/studio-reference-B
cd "$root/studio"
files=(alembic.ini cli-contract.snapshot.json runtime-capabilities.json workflow-inventory.json
       coverage-matrix.csv uv.lock pyproject.toml)
find migrations -type f ! -path '*/__pycache__/*' -print0 | sort -z > "$dest/list"
mapfile -d '' -t migrations < "$dest/list"
rm "$dest/list"
files+=("${migrations[@]}")
cp --parents -- "${files[@]}" "$dest/"
sha256sum -- "${files[@]}" > "$dest/SHA256SUMS"
(cd "$dest" && sha256sum --check --strict --quiet SHA256SUMS)
printf '{"check":"wheel integrity","studio_runtime":"UNQUALIFIED","reference_files":%d}\n' "${#files[@]}"
