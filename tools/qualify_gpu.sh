#!/usr/bin/env bash
# Run in a trusted, preprovisioned environment. Never install software here.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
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
export PYTHON="$SCIENCE_PYTHON" CORE_PYTHON="$SCIENCE_PYTHON"
export PATH="$(dirname "$SCIENCE_PYTHON"):$PATH"
"$SCIENCE_PYTHON" -I tools/gpu_environment.py "$OUT"
"$SCIENCE_PYTHON" -I tools/installed_identity.py --root "$PWD"
mkdir "$OUT"
mkdir "$OUT/receipts"
status=0
for action in test-cuda test-multigpu; do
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
            for log in installed-identity cuda-slim cuda-cudss-direct cuda-field cuda-field-multi cuda-eager cuda-fused multigpu; do
                if [[ -f "$output/$log.log" ]]; then
                    cp "$output/$log.log" "$destination/"
                fi
            done
        fi
    else
        failed=1
    fi
    if [[ $failed == 1 ]]; then
        status=1
    fi
done
exit "$status"
