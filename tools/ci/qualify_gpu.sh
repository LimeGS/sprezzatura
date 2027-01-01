#!/usr/bin/env bash
# Run in a trusted, preprovisioned environment. Never install software here.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
campaigns=(test-cuda test-multigpu)
devices=2
if [[ $# == 2 && $2 == --single ]]; then
    campaigns=(test-cuda)
    devices=1
    echo "Single-device run only. Multi-GPU remains unverified." >&2
    set -- "$1"
fi
if [[ $# != 1 || ! $1 =~ ^[0-9a-f]{40}$ || $1 != "$(git rev-parse HEAD)" ||
      -n "$(git status --porcelain)" ]]; then
    echo "Require a clean checkout at the full reviewed SHA" >&2
    exit 1
fi
if [[ ! ${SCIENCE_PYTHON:-} =~ ^/[a-zA-Z0-9_./+-]+$ || ! -x $SCIENCE_PYTHON ||
      ! ${OUT:-} =~ ^/[a-zA-Z0-9_./+-]+$ || -e /opt/vc3d/AppRun ]]; then
    echo "Require absolute SCIENCE_PYTHON and OUT paths and no historical launcher" >&2
    exit 1
fi
unset PYTHONPATH PYTHONHOME WINDING_SLIM_BACKEND MAKEFLAGS GNUMAKEFLAGS MAKEFILES PLAN
export PYTHON="$SCIENCE_PYTHON"
PATH="$(dirname "$SCIENCE_PYTHON"):$PATH"
export PATH

# Parse the final revision check before starting long operations.
run_campaigns() {
    bash tools/qualification/installed_identity.sh --root "$PWD"
    archs=$(bash tools/ci/gpu_environment.sh "$SCIENCE_PYTHON" "$OUT" --devices "$devices")
    export CUDAARCHS="${CUDAARCHS:-$archs}"
    echo "Target CUDA architectures: $CUDAARCHS" >&2
    mkdir "$OUT"
    mkdir "$OUT/receipts"
    status=0
    for action in "${campaigns[@]}"; do
        output="$OUT/$action"
        failed=0
        make "$action" OUT="$output" || failed=1
        if [[ -f "$output/result.json" ]]; then
            (cd "$output" && sha256sum --check --strict SHA256)
            destination="$OUT/receipts/$action"
            mkdir "$destination"
            cp "$output"/{result.json,SHA256} "$destination/"
            if [[ -f "$output/multigpu.json" ]]; then
                cp "$output/multigpu.json" "$destination/"
            fi
            if [[ $failed == 0 ]]; then
                job=gpu-single
                [[ $action == test-multigpu ]] && job=gpu-multi
                if [[ -f "$output/$job.log" ]]; then
                    cp "$output/$job.log" "$destination/"
                fi
                if [[ -d "$output/$job/receipts" ]]; then
                    cp -R "$output/$job/receipts" "$destination/receipts"
                fi
            fi
        else
            failed=1
        fi
        if [[ $failed == 1 ]]; then
            status=1
        fi
    done
    if [[ $1 != "$(git rev-parse HEAD)" || -n "$(git status --porcelain)" ]]; then
        echo "Checkout changed during qualification" >&2
        exit 1
    fi
    exit "$status"
}
run_campaigns "$1"
