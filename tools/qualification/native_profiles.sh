#!/usr/bin/env bash
# Measure shared objects initialized by extracted Linux/glibc CPU profiles.
set -euo pipefail

initialized() {
    # Count constructors, including late loads. Ignore unsuccessful searches.
    jq -Rsc --arg binary "$1" --arg profile "$2" '
        [scan("transferring control: (.+)") | .[0]] as $targets |
        [scan("calling init: (.+)") | .[0] | split("/")[-1]] | unique |
        if $targets != [$binary] or index("libc.so.6") == null then
            error("missing or unexpected dynamic loader trace")
        else
            # A worker built with cuDNN can link GPU libraries at startup.
            map(select(test("^lib(python|torch|c10|cupy|onnxruntime)"; "i") or
                ($profile != "nn" and test("^lib(cuda|cudnn|cublas|cudss|nvrtc|cusparse)"; "i"))))
            as $rejected |
            if $rejected == [] then .
            else error("unexpected dependency of \($binary): \($rejected[0])") end
        end'
}

fail() {
    echo "native_profiles: $*" >&2
    exit 1
}

run() {
    local trace="$PWD/trace-$1" objects
    # On a GPU host a heartbeat can load libcuda through NVML during a CPU run.
    env -i PATH=/nonexistent LC_ALL=C SPREZZATURA_NVML= LD_DEBUG=files LD_DEBUG_OUTPUT="$trace" \
        "$binary" "$@" > "$1.out"
    local logs=("$trace".*)
    [[ ${#logs[@]} == 1 && -f ${logs[0]} ]] || fail "expected one loader log for $1"
    objects=$(initialized "$binary" "$profile" < "${logs[0]}")
    printf '{"%s":%s}\n' "$1" "$objects" >> objects.jsonl
}

measure() (
    local profile=$1 directory="$root/sprezzatura-$1"
    local binary="$directory/bin/$2" digest after bytes payload
    digest=$(sha256sum < "$binary")
    mkdir "$profile"
    cd "./$profile"
    case $profile in
        solver)
            run solve "$rows" field 80
            run verify "$rows" field
            jq -ne --slurpfile solved solve.out --slurpfile verified verify.out '
                ($solved | length) == 1 and $solved[0].converged == true and $solved == $verified
            ' >/dev/null || fail "could not reopen the converged field"
            ;;
        reconstruction)
            run demo --output scan
            run verify --output scan/run
            run verify-tifxyz --source scan/run/render/data/tifxyz
            jq -ne --slurpfile demo demo.out --slurpfile verified verify.out \
                --slurpfile product verify-tifxyz.out '
                [$demo[].status] == ["COMPLETE"] and [$verified[].status] == ["COMPLETE"]
                and [$product[].status] == ["PASS"]
            ' >/dev/null || fail "could not verify the reconstruction"
            ;;
        nn)
            run selftest cpu fp32 first
            jq -Rse 'contains("PASS winding nodes") and (contains("FAIL") | not)' \
                selftest.out >/dev/null || fail "incomplete CPU model self-test"
            ;;
        *) fail "unknown native profile" ;;
    esac
    after=$(sha256sum < "$binary")
    [[ $digest == "$after" ]] || fail "binary changed: $binary"
    bytes=$(stat -Lc %s -- "$binary")
    payload=$(find -H "$directory" -xtype f -exec stat -Lc %s -- {} + | jq -s 'add')
    jq -s --arg profile "$profile" --arg binary_sha256 "${digest%% *}" \
        --argjson binary_bytes "$bytes" --argjson payload_bytes "$payload" '
        add as $initialized |
        {($profile): {$binary_sha256, $binary_bytes, $payload_bytes, $initialized,
            unique_objects: ([$initialized[][]] | unique | length)}}
    ' objects.jsonl
)

if [[ ${BASH_SOURCE[0]} != "$0" ]]; then return; fi
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo "Usage: bash tools/qualification/native_profiles.sh EXTRACTED_ROOT"
    exit 0
fi
[[ $# == 1 ]] || fail "expected the parent of the extracted packages"
root=$(realpath -e -- "$1")
rows=$(realpath -e -- "$(dirname -- "${BASH_SOURCE[0]}")/../../tests/fixtures/oracle/coupled.rows")
loader=$(getconf GNU_LIBC_VERSION)
machine=$(uname -m)
tmp=$(realpath -e -- "${TMPDIR:-/tmp}")
work=$(mktemp -d "$tmp/native-profiles.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
cd "$work"
measure solver sprezzatura-native > profiles.jsonl
measure reconstruction sprezzatura >> profiles.jsonl
if [[ -e $root/sprezzatura-nn ]]; then
    measure nn sprezzatura-nn >> profiles.jsonl
fi
jq -sS --arg machine "$machine" --arg loader "$loader" '
    {scope: "Installed CPU probes only. Includes the loader and transitive objects.",
     $machine, $loader, profiles: add}
' profiles.jsonl
