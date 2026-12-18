#!/usr/bin/env bash
# Run against a complete local default or reference build. Never edit its wheels.
set -euo pipefail
unset ZIPOPT UNZIP UNZIPOPT
folder=$(realpath -e -- "${1:?expected distribution directory}")
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
work=$(realpath -e -- "$work")
py=$(command -v "${PYTHON:-python3.12}")
verify=tools/qualification/isolated_products.sh
identity=tools/qualification/installed_identity.sh

reject() {
    local message=$1
    shift
    if "$@" > "$work/out" 2> "$work/error"; then
        echo "Expected rejection: $message" >&2
        exit 1
    fi
    grep -Fq "$message" "$work/error" || { cat "$work/error" >&2; exit 1; }
    [[ ! -s $work/out ]]
}

reject 'components/core/pyproject.toml' bash "$identity" --root "$work"
mkdir "$work"/{sdk,studio}
cp "$folder/sdk/"*.whl "$work/sdk/"
cp "$folder/studio/"*.whl "$work/studio/"
jq 'del(.core) | .sdk.source_tree = "stale"' "$folder/packages.json" > "$work/packages.json"
reject 'sdk: unreviewed source tree' bash "$verify" "$work"
jq 'del(.core)' "$folder/packages.json" > "$work/packages.json"
reject 'unexpected distribution set' bash "$verify" "$work" --with-reference
# Freeze the shell wall clock. Both intervals must still use the monotonic clock.
bash -c 'unset EPOCHREALTIME; EPOCHREALTIME=1; source "$0" "$@"' "$verify" "$work" > "$work/default"
jq -e '.status == "PASS" and [.components[].name] == ["sprezzatura","winding-field-studio"]
       and all(.components[]; .installed_bytes > 0 and .metadata_peak_rss_bytes > 0
           and .install_s > 0 and .metadata_startup_s > 0 and .dependencies.mode == "no-deps"
           and .dependencies.installed_direct == [] and .dependencies.installed_transitive == [])' \
    "$work/default" >/dev/null

# Change only the digest returned by the isolated interpreter.
cat > "$work/env" <<'EOF'
#!/bin/bash
set -euo pipefail
if [[ ${*: -2:1} == */metadata_startup.py && ${!#} != --clock ]]; then
    /usr/bin/env "$@" | jq -c '.payload_sha256=("0"*64)'
else
    exec /usr/bin/env "$@"
fi
EOF
chmod +x "$work/env"
reject 'sprezzatura: invalid installed receipt' env PATH="$work:$PATH" bash "$verify" "$work"

if jq -e 'has("core")' "$folder/packages.json" >/dev/null; then
    reject 'unexpected distribution set' bash "$verify" "$folder"
    bash "$verify" --with-reference "$folder" > "$work/reference"
    jq -e '[.components[].name] == ["winding-field","sprezzatura","winding-field-studio"]' \
        "$work/reference" >/dev/null
    "$py" -I -B -m venv --without-pip "$work/science"
    science=$work/science/bin/python
    PIP_CONFIG_FILE=/dev/null "$py" -I -B -m pip --isolated --python "$science" install \
        --disable-pip-version-check --no-cache-dir --no-index --no-deps --no-compile \
        "$folder/core/"*.whl "$folder/sdk/"*.whl >&2
    PYTHON=$science bash "$identity" --root "$PWD" > "$work/installed"
    jq -e --slurpfile ref "$work/reference" '.status == "PASS" and
        [.components[].name] == ["winding-field","sprezzatura"] and
        .components[1].payload_sha256 == $ref[0].components[1].payload_sha256' "$work/installed" >/dev/null
    cat > "$work/mock" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if [[ $4 != --installed ]]; then exec "$science" "$@"; fi
if [[ $mode == empty ]]; then exit 0; fi
"$science" "$@" | jq -c "$mode"
EOF
    chmod +x "$work/mock"
    for mode in empty '., .' 'if .name=="sprezzatura" then .name="winding-field" else . end' \
        '.version="0"' '.files=0' 'del(.payload_sha256)' '.payload_sha256="invalid"' \
        '.payload_sha256=("0"*64)'; do
        reject 'invalid installed receipt' env PYTHON="$work/mock" science="$science" mode="$mode" \
            bash "$identity" --root "$PWD"
    done
    printf '\n# changed\n' >> "$work"/science/lib/python*/site-packages/sprezzatura/cli.py
    reject 'payload mismatch for sprezzatura/cli.py' env PYTHON="$science" bash "$identity" --root "$PWD"
fi

set -- "$work"/sdk/*.whl
wheel=$1
rehash() {
    local sha
    sha=$(sha256sum < "$wheel")
    jq --arg file "${wheel##*/}" --arg sha "${sha%% *}" --argjson bytes "$(stat -c%s "$wheel")" \
        '.sdk.artifacts[$file] = {sha256:$sha,bytes:$bytes}' "$work/packages.json" > "$work/new"
    mv "$work/new" "$work/packages.json"
}
mkdir "$work/sprezzatura"
printf 'raise RuntimeError("must not import")\n' > "$work/sprezzatura/cli.py"
(cd "$work" && zip -q "$wheel" sprezzatura/cli.py)
reject 'wheel receipt mismatch' bash "$verify" "$work"
rehash
reject 'payload mismatch for sprezzatura/cli.py' bash "$verify" "$work"
touch "$work/extra.pth"
(cd "$work" && zip -q "$wheel" extra.pth)
rehash
reject 'wheel inventory mismatch' bash "$verify" "$work"
echo "Isolated product checks passed"
