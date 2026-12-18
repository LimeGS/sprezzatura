#!/usr/bin/env bash
# Run from an SSH client with an already trusted alias and a private test host.
set -euo pipefail
usage() {
    echo 'Usage: bash PROBAR-SSH.sh HOST [--probe | --pilot ZIP | --golden ZIP REFERENCE_PYTHON CLI_CHECKOUT]' >&2
    exit 64
}
(( $# > 0 )) || usage
host=$1
shift
[[ $host =~ ^[a-zA-Z0-9_][a-zA-Z0-9_@.-]*$ ]] || usage
mode=${1:---probe}
client=(ssh -T -a -x -o ClearAllForwardings=yes -o BatchMode=yes -o StrictHostKeyChecking=yes -- "$host")
case "$mode" in
    --probe) (( $# <= 1 )) || usage ;;
    --pilot) (( $# == 2 )) || usage ;;
    --golden)
        (( $# == 4 )) || usage
        for path in "$3" "$4"; do
            [[ $path =~ ^/[a-zA-Z0-9_./+-]+$ ]] || usage
        done ;;
    *) usage ;;
esac
if [[ $mode == --probe ]]; then
    "${client[@]}" 'bash -s' <<'PROBE'
set -eu
uname -sm
python3 --version
for exe in git unzip sha256sum make flock bash; do command -v "$exe"; done
df -h "${TMPDIR:-/tmp}"
if [[ -r /sys/fs/cgroup/memory.max && -r /sys/fs/cgroup/memory.current ]]; then
    echo "Visible cgroup v2 root"
elif [[ -r /sys/fs/cgroup/cgroup.controllers ]] && grep -qw memory /sys/fs/cgroup/cgroup.controllers; then
    echo "Visible cgroup v2 memory controller. Process limits may be in a child cgroup."
elif [[ -r /sys/fs/cgroup/memory/memory.limit_in_bytes && -r /sys/fs/cgroup/memory/memory.usage_in_bytes ]]; then
    echo "Visible cgroup v1 memory root"
else
    echo "No readable memory controller at the standard mounts" >&2
    exit 2
fi
echo "Preflight only. Actual process headroom and product checks still required."
PROBE
    exit 0
fi
archive=$2
[[ -f "$archive" && -r "$archive" ]] || usage
if command -v sha256sum >/dev/null; then
    sum=$(sha256sum < "$archive")
else
    sum=$(shasum -a 256 < "$archive")
fi
digest=${sum%% *}
[[ $digest =~ ^[a-f0-9]{64}$ ]] || exit 1
# Only a hex digest, fixed action and validated absolute paths enter the
# remote command. The archive travels on stdin. Do not forward credentials.
runner=$(cat <<'RUNNER'
set -euo pipefail
umask 077
[[ ${TMPDIR:-/tmp} == /* ]] || exit 64
folder=$(mktemp -d "${TMPDIR:-/tmp}/sprezzatura.XXXXXXXXXX")
cleanup() { rm -rf -- "$folder"; }
trap cleanup EXIT
cd "$folder"
cat > delivery.zip
echo "$1  delivery.zip" | sha256sum -c -
unzip -q delivery.zip -d package
cd package
case "$2" in
    --pilot)
        bash CHECK.sh ;;
    --golden)
        sha256sum --quiet -c SHA256SUMS
        git clone -q -b migration/p05-recovery Sprezzatura.bundle "$folder/src"
        cd "$folder/src"
        export WINDING_FLATBOI_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
        rc=0
        if [[ -f tools/qualification/verify_cli_import.sh ]]; then
            verifier=(bash tools/qualification/verify_cli_import.sh)
        else
            # Original migration/p05-recovery bundles predate the Bash verifier.
            verifier=("$3" tools/qualification/verify_cli_import.py)
        fi
        REFERENCE_PYTHON="$3" "${verifier[@]}" --reference "$4" --output "$folder/results" --steps review,flags,golden,e2e-demo,cross-version || rc=$?
        for item in source receipt assessment; do
            if [[ -s "$folder/results/$item.json" ]]; then cat "$folder/results/$item.json"; echo; else rc=1; fi
        done
        exit "$rc" ;;
    *) exit 64 ;;
esac
RUNNER
)
[[ $runner != *"'"* ]] || exit 1
"${client[@]}" "bash -c '$runner' remote $digest $mode ${3:-} ${4:-}" < "$archive"
