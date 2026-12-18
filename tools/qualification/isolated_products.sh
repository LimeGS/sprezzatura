#!/usr/bin/env bash
# Verify the local wheels in independent, empty Python environments.
set -euo pipefail
source "$(dirname "$0")/installed_identity.sh"
shopt -s nullglob dotglob
unset UNZIP UNZIPOPT ZIPINFO ZIPINFOOPT
names=(sdk studio)
if [[ $# == 2 && ( $1 == --with-reference || $2 == --with-reference ) ]]; then
    names=(core sdk studio)
    if [[ $1 == --with-reference ]]; then shift; else set -- "$1"; fi
fi
[[ $# == 1 && $1 != -* ]] || fail "Usage: bash $0 [--with-reference] DISTRIBUTIONS"
folder=$(realpath -e -- "$1")
cd -P -- "$(dirname "$0")/../.."
root=$PWD
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
work=$(realpath -e -- "$work")
[[ $work != "$root/"* ]] || fail "select a temporary directory outside the checkout"
candidate=$(git rev-parse HEAD)
jq -es --args 'if length == 1 and (.[0] | keys) == $ARGS.positional then .[0]
               else error("unexpected distribution set; check --with-reference") end' \
    "${names[@]}" < "$folder/packages.json" > "$work/index"

check_wheel() {
    local name=$1 stem=${dist//-/_}-$version path
    local wheels=("$folder/$name"/*.whl)
    [[ ${#wheels[@]} == 1 && -f ${wheels[0]} && ! -L ${wheels[0]} ]] ||
        fail "$name: expected one regular wheel"
    local file=${wheels[0]##*/}
    [[ $file =~ ^[a-zA-Z0-9_.+-]+\.whl$ ]] || fail "invalid wheel filename"
    wheel=$work/$file
    cp -- "${wheels[0]}" "$wheel"
    digest=$(sha256sum < "$wheel")
    digest=${digest%% *}
    bytes=$(stat -c%s "$wheel")
    jq -e --arg name "$name" --arg tree "$tree" '.[$name].source_tree == $tree' \
        "$work/index" >/dev/null || fail "$name: unreviewed source tree"
    jq -e --arg name "$name" --arg file "$file" --arg sha "$digest" --argjson bytes "$bytes" \
        '.[$name].artifacts[$file] == {sha256:$sha,bytes:$bytes}' \
        "$work/index" >/dev/null || fail "$name: wheel receipt mismatch"

    # Reject duplicates and unexpected installable paths (including .pth) before pip.
    unzip -Z1 "$wheel" > "$work/members"
    sort "$work/members" | uniq -d > "$work/duplicates"
    [[ ! -s $work/duplicates ]] || fail "$name: duplicate wheel entry"
    while IFS= read -r path; do
        [[ $path =~ ^[a-zA-Z0-9_.+-]+(/[a-zA-Z0-9_.+-]+)*$ &&
            /$path/ != *'/../'* && /$path/ != *'/./'* ]] || fail "unsafe wheel path: $path"
        if [[ $path != "$stem.dist-info/"* ]]; then printf '%s\n' "$path"; fi
    done < "$work/members" | sort > "$work/actual"
    cut -f1 "$work/files" > "$work/expected"
    jq -r --arg stem "$stem" '.data | keys[] | $stem + ".data/data/" + .' "$project" >> "$work/expected"
    sort "$work/expected" | cmp -s - "$work/actual" || fail "$name: wheel inventory mismatch"
}

stamp() {
    echo >&"${CLOCK[1]}"
    read -r -u "${CLOCK[0]}" "$1"
}

verify() (
    local name=$1 target=$work/$1/env started installed launch finished rel src
    inventory "$name" wheel
    check_wheel "$name"
    mkdir "$work/$name"
    cd "$work/$name"
    local clean=(env -i PATH=/bin:/usr/bin HOME="$PWD" TMPDIR="$PWD" PIP_CONFIG_FILE=/dev/null)
    if [[ -v LD_LIBRARY_PATH ]]; then clean+=(LD_LIBRARY_PATH="$LD_LIBRARY_PATH"); fi
    "${clean[@]}" "$py" -I -B -m venv --without-pip --symlinks "$target"
    coproc CLOCK { exec "${clean[@]}" "$py" -I -B "$probes/metadata_startup.py" --clock; }
    local clock_input=${CLOCK[1]} clock_pid=$CLOCK_PID
    stamp started
    "${clean[@]}" "$py" -I -B -m pip --isolated --python "$target/bin/python" install \
        --disable-pip-version-check --no-cache-dir --no-index --no-deps --no-compile "$wheel" >&2
    stamp installed
    jq -r '.data | to_entries[] | [.key, .value] | @tsv' "$project" > data
    while IFS=$'\t' read -r rel src; do
        [[ ! -L $target/$rel ]] && cmp -s "$target/$rel" "$root/$prefix/$src" ||
            fail "$name: data mismatch for $rel"
    done < data
    stamp launch
    "${clean[@]}" "$target/bin/python" -I -B "$probes/metadata_startup.py" "$dist" \
        < "$work/request" > receipt
    stamp finished
    exec {clock_input}>&-
    wait "$clock_pid"
    jq -es --arg tree "$tree" --arg sha "$digest" --argjson bytes "$bytes" \
        --argjson started "$started" --argjson installed "$installed" \
        --argjson launch "$launch" --argjson finished "$finished" \
        --slurpfile project "$project" '
        if length != 1 then error("expected one installed receipt") else .[0] end
        | if $started < $installed and $installed <= $launch and
             $launch < .metadata_ready_ns and .metadata_ready_ns <= $finished
          then . else error("invalid timing") end
        | . + {wheel_bytes:$bytes, wheel_sha256:$sha, source_tree:$tree,
             data_files:($project[0].data | length), install_s:(($installed - $started) / 1e9),
             metadata_startup_s:((.metadata_ready_ns - $launch) / 1e9)}
        | del(.metadata_ready_ns)' receipt
)

for name in "${names[@]}"; do verify "$name"; done > "$work/components"
[[ $(git rev-parse HEAD) == "$candidate" ]] || fail "candidate changed during verification"
"$py" -I -B "$probes/installed_identity.py" --host |
    jq --arg candidate "$candidate" --slurpfile components "$work/components" \
        '. + {status:"PASS", scope:"isolated-wheel-no-deps", candidate:$candidate, components:$components}'
