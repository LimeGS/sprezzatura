#!/usr/bin/env bash
# Require the requested SLIM implementation through the installed CLI alone.
set -euo pipefail
export LC_ALL=C
umask 077
if [[ $# != 3 ]]; then
    echo 'Usage: bash tests/scripts/native-slim-volume.sh CLI {--cpu-only|TRUSTED_LIBWF_CUDSS} NEW_DIR' >&2
    exit 2
fi
cli=$(realpath "$1")
unset WF_SLIM_LIBRARY WF_CUDA_LIBRARY
if [[ $2 == --cpu-only ]]; then
    projection=slim
    backend=cpu
    plugin=
else
    projection=cuda-slim
    backend=cudss
    WF_SLIM_LIBRARY=$(realpath "$2")
    export WF_SLIM_LIBRARY
    digest=$(sha256sum <"$WF_SLIM_LIBRARY")
    plugin=",\"cudss\":\"${digest%% *}\""
fi
mkdir -- "$3"
out=$(realpath "$3")
mkdir "$out/empty"
invoke() { PATH="$out/empty" "$cli" "$@"; }
invoke demo --output "$out/scan" >"$out/demo.json"
cat >"$out/source.json" <<'JSON'
{"schema":"sprezzatura-native-v1","frame":"synthetic/planar",
 "calibration":"two bright and two dark samples","sheet_step":1,
 "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75],"shape_zyx":[6,8,32]},
 "ct":"scan/ct.npy","solver":{"chunk":32,"rtol":1e-8,"local_rtol":1e-12,"maxiter":2}}
JSON
cat >"$out/volume.json" <<JSON
{"schema":"sprezzatura-volume-v1","source":"source.json",
 "surface":{"slab_cells":2,"levels":[2.15,3.15],"pitch_um":1,"offsets_um":[-1.5,0,1.5],
            "seed":"mvc","flattening":"$projection"$plugin}}
JSON
volume=(scroll run --config "$out/volume.json" --output "$out/run")
invoke "${volume[@]}" --sweeps 0 >"$out/paused.json"
grep -q '"status":"PAUSED"' "$out/paused.json"
invoke "${volume[@]}" >"$out/complete.json"
grep -Fq '"status":"COMPLETE"' "$out/complete.json"
grep -q '"global_converged":true' "$out/complete.json"
invoke "${volume[@]}" >"$out/verified.json"
cmp "$out/complete.json" "$out/verified.json"
# An independent solve must reproduce the resumed payloads. Receipt parent
# hashes include run identity, so compare the actual data trees.
invoke scroll run --config "$out/volume.json" --output "$out/fresh" >"$out/fresh.json"
grep -Fq '"status":"COMPLETE"' "$out/fresh.json"
grep -Fq '"global_converged":true' "$out/fresh.json"
for sheet in sheet-0000 sheet-0001; do
    product="$out/run/products/$sheet"
    fresh="$out/fresh/products/$sheet"
    for stage in flatten render; do
        diff -qr "$product/$stage/data" "$fresh/$stage/data"
    done
    receipt="$product/flatten/receipt.json"
    grep -Fq "\"slim_backend\":\"$backend\"" "$receipt"
    grep -Fq "\"slim_backend\":\"$backend\"" "$fresh/flatten/receipt.json"
    grep -Fq '"metric_pass":true' "$receipt"
    if [[ $backend == cudss ]]; then
        grep -Fq "\"cudss_sha256\":\"${digest%% *}\"" "$receipt"
        grep -Fq "\"cudss_sha256\":\"${digest%% *}\"" "$fresh/flatten/receipt.json"
    elif grep -Fq '"cudss_sha256"' "$receipt"; then
        exit 1
    fi
    grep -Fq "\"projection\":\"$projection\"" "$product/flatten/receipt.json"
    grep -q '"converged":true' "$product/flatten/receipt.json"
    # On this planar fixture the MVC seed is distorted. A no-op would leave
    # the initial energy unchanged even if the output grid were valid.
    awk -F '[,:}]' '{
        for (i=1; i<NF; ++i) {
            if ($i == "\"energy\"") final = $(i+1) + 0
            if ($i == "\"initial_energy\"") initial = $(i+1) + 0
        }
    } END { exit !(final > 0 && final < initial) }' "$receipt"
    invoke verify-tifxyz --source "$product/render/data/tifxyz" >"$out/$sheet.json"
    grep -q '"PASS"' "$out/$sheet.json"
done
