#!/bin/bash
# Keep the Ubuntu x86-64 scratch image alive while the SDK checks each command.
set -euo pipefail
loader=/lib64/ld-linux-x86-64.so.2

fail() {
    echo "bare_runtime: $*" >&2
    exit 1
}

stage_libraries() {
    local entry name source
    local -A files=()
    while read -r entry || [[ -n $entry ]]; do
        entry=${entry%% \(*}
        # Ubuntu 26.04 can report an anonymous mapping with only its address.
        if [[ $entry =~ ^\(0x[0-9a-fA-F]+\)$ ]]; then continue; fi
        name=${entry%% => *}
        source=${entry#* => }
        case $name in
            linux-vdso.so.1|"$loader") continue ;;
            libcrypto.so.3|libstdc++.so.6|libgcc_s.so.1|libm.so.6|libc.so.6|libz.so.1|libzstd.so.1)
                [[ $source == /* && ! -v files[$name] ]] ||
                    fail "unexpected CPU runtime dependency: $entry"
                files[$name]=$source ;;
            *) fail "unexpected CPU runtime dependency: $entry" ;;
        esac
    done
    for name in libcrypto.so.3 libc.so.6 libstdc++.so.6; do
        [[ -v files[$name] ]] || fail "incomplete CPU runtime dependency list"
    done
    for name in "${!files[@]}"; do
        /usr/bin/cp -L -- "${files[$name]}" "$1/$name"
    done
}

cleanup() {
    local status=$?
    if [[ -n $owner ]]; then
        docker rm --volumes "$owner" >&2 || status=$?
    fi
    if [[ -n $image ]]; then
        docker image rm "$image" >&2 || status=$?
    fi
    /usr/bin/rm -rf -- "$context" || status=$?
    exit "$status"
}

if [[ ${BASH_SOURCE[0]} != "$0" ]]; then return; fi
[[ $# == 2 ]] || fail "expected binary and workspace"
# Only Docker comes from the restricted PATH supplied by the SDK.
binary=$(/usr/bin/realpath -e -- "$1")
root=$(/usr/bin/realpath -e -- "$2")
problem=$root/problem.rows
output=$root/output
[[ -f $problem && ! -L $problem && -d $output && ! -L $output ]] ||
    fail "expected problem.rows and a fresh output directory"
contents=$(/usr/bin/find "$output" -mindepth 1 -print -quit)
[[ -z $contents ]] || fail "expected a fresh output directory"

owner=
image=
context=$(/usr/bin/mktemp -d "${TMPDIR:-/tmp}/scratch.XXXXXXXX")
trap cleanup EXIT
libs=$context/root/lib/x86_64-linux-gnu
/usr/bin/mkdir -p "$libs" "$context/root/lib64"
/usr/bin/env -i LC_ALL=C "$loader" --list "$binary" | stage_libraries "$libs"
/usr/bin/cp -L -- "$loader" "$context/root/lib64/"
/usr/bin/cp -- "$binary" "$context/root/sprezzatura-native"
printf '%s\n' 'FROM scratch' 'COPY root/ /' 'ENTRYPOINT ["/sprezzatura-native"]' > "$context/Dockerfile"

# Container UID zero maps to the unprivileged daemon owner in rootless mode.
group=$(/usr/bin/id -rg)
user=$(docker info --format '{{json .SecurityOptions}}' </dev/null |
    /usr/bin/jq -ser --arg host "$UID:$group" '
        if length != 1 or (.[0] | type) != "array" then error("invalid Docker security options")
        elif .[0] | index("name=rootless") then "0:0" else $host end')
if [[ $user == 0:0 ]]; then
    fixture=${BASH_SOURCE[0]%/*}/../../tests/fixtures/oracle/coupled.rows
    /usr/bin/cmp -s -- "$problem" "$fixture" || fail "expected the coupled CPU parity fixture"
    /usr/bin/cp -- "$fixture" "$context/root/problem.rows"
fi
read -r uuid < /proc/sys/kernel/random/uuid
tag=sprezzatura-native:pilot-${uuid//-/}
(cd "$context" && docker build --network=none --tag "$tag" . </dev/null >&2)
image=$tag
if [[ $user == 0:0 ]]; then
    owner=$(docker create --network=none --volume /output "$tag" </dev/null)
    [[ -n $owner ]] || fail "missing checkpoint volume owner"
    mounts=("--volumes-from=$owner:rw")
else
    mounts=("--mount=type=bind,src=$problem,dst=/problem.rows,readonly"
            "--mount=type=bind,src=$output,dst=/output")
fi

# Send argv as JSON. EOF means the SDK rejected a response: discard the volume.
/usr/bin/jq -nc --args '$ARGS.positional' -- docker run --rm --pull=never \
    --network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges \
    "--user=$user" --tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777 \
    "${mounts[@]}" "$tag"
read -r verdict
[[ $verdict == PASS ]] || fail "standalone CPU comparison failed"
if [[ -n $owner ]]; then
    docker cp "$owner:/output/." "$output" >&2
fi
