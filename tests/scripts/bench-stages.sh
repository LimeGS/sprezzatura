#!/bin/bash
set -eu
bin=$(realpath "$1")
work=$(mktemp -d "$(dirname "$bin")/bench-stages-XXXXXX")
trap 'rm -rf "$work"' EXIT
cat >"$work/fixture" <<'SH'
#!/bin/bash
set -eu
out=${!#}
case "$1" in
    doctor) echo '{"version":"fixture"}' ;;
    fibres)
        if [ "${FAIL_FIBRES:-}" = 1 ]; then echo 'bad weights' >&2; exit 1; fi
        /bin/mkdir "$out"
        echo '{"timing":{"wall_seconds":2,"read_seconds":1,"worker_seconds":2,"trace_thread_seconds":3},"windows":{"total":8,"predicted":6},"tracers":2,"trace_blocks":1,"trace_block":64,"model_load_seconds":1,"peak_resident_bytes":23}' >"$out/fibres.json" ;;
    winding)
        echo '{"timing":{"model_load_seconds":1,"inference_seconds":3,"read_seconds":1,"write_seconds":1,"sync_seconds":1},"windows_inferred":1,"air_windows":0}' ;;
    field)
        echo '{"event":"stage.start","stage":"field","elapsed_s":0.0}' >"$out.events.jsonl"
        if [ "${PAUSE:-}" = 1 ]; then
            echo '{"event":"stage.end","stage":"field","elapsed_s":1.0,"status":"paused"}' >>"$out.events.jsonl"
            printf '{"status":"PAUSED","reason":"iteration_limit","result":{"mode":"session","method":"%s","device":"%s","dtype":"%s","iterations":2,"converged":false,"max_anchor_error":0,"residual":1,"scale":2,"verification_rtol":1e-12,"generation_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}\n' \
                "${BENCH_METHOD:-pcg}" "${BENCH_DEVICE:-cpu}" "${BENCH_DTYPE:-float64}"
            exit 0
        fi
        echo '{"event":"stage.end","stage":"field","elapsed_s":1.0,"status":"failed"}' >>"$out.events.jsonl"
        if [ "${REASON:-}" = bare ]; then echo '{"iterations":2}'; exit 1; fi
        echo "sprezzatura: failure error: field failed convergence or independent verification: {\"mode\":\"resident\",\"method\":\"pcg\",\"device\":\"cpu\",\"dtype\":\"float32\",\"iterations\":2,\"converged\":false,\"reason\":\"${REASON:-iteration_limit}\",\"max_anchor_error\":${ANCHOR:-0},\"residual\":1,\"scale\":2,\"verification_rtol\":1e-30}" >&2
        exit 1 ;;
    *) exit 1 ;;
esac
SH
chmod +x "$work/fixture"
PATH="$work" "$bin" --exe "$work/fixture" --output "$work/run" --scroll-shape 192,192,192 \
    --provider fixture --winding-checkpoint winding --fibres-checkpoint fibres --winding-windows 1 \
    --fibres-crop 192 --coarse-nodes 8 --coarse-device cpu --coarse-iterations 2 --occupied 0.5 --keep
jq -e '.schema=="sprezzatura-bench-v1" and .stages.fibres.windows_per_second==3 and
    .stages.fibres.scroll_windows.mean==4 and .stages.fibres.scroll_seconds_trace_floor.mean==6 and
    .stages.winding.windows_per_second==0.5 and .stages.winding.scroll_seconds.mean==1 and
    .stages.coarse.iterations==2 and .stages.coarse.node_iterations_per_second==1024' "$work/run/bench.json"
test "$(openssl dgst -sha256 -r < "$work/run/synthetic-ct.npy" | cut -c1-64)" = 1f2297568fdcd7928ae0f1e40855c445e53a9e7393bc764cecf3780659509298
if PATH="$work" "$bin" --exe "$work/fixture" --output "$work/run" --stages coarse; then exit 1; fi
jq '.solver.mode="session" | .solver.dtype="float64" | del(.solver.rtol)' "$work/run/coarse/recipe.json" >"$work/run/coarse/session.json"
PAUSE=1 PATH="$work" "$bin" --mode real --exe "$work/fixture" --output "$work/real" --stages coarse \
    --coarse-recipe "$work/run/coarse/session.json" --coarse-iterations 2 --ct "$work/run/synthetic-ct.npy" \
    --air-level "$work/run/synthetic-ct.npy" --air 255
jq -e '.scan.occupied.source=="--air-level" and .scan.occupied.mean==0 and
    .stages.coarse.input=="real recipe" and .stages.coarse.scroll_nodes==512' "$work/real/bench.json"
test -f "$work/run/coarse/ct.npy"
for fault in method device dtype; do
    method=pcg device=cpu dtype=float64
    case $fault in
        method) method=multiplicative-schwarz ;;
        device) device=cuda:0 ;;
        dtype) dtype=float32 ;;
    esac
    if PAUSE=1 BENCH_METHOD=$method BENCH_DEVICE=$device BENCH_DTYPE=$dtype PATH="$work" "$bin" \
        --mode real --exe "$work/fixture" --output "$work/$fault" --stages coarse \
        --coarse-recipe "$work/run/coarse/session.json" --coarse-iterations 2; then exit 1; fi
    jq -e '.stages.coarse == {"error":"field solver identity mismatch"}' "$work/$fault/bench.json"
done
for fault in bare early early-anchor early-verification anchor verification; do
    budget=2 anchor=0 reason=iteration_limit
    case $fault in
        bare) budget=500 reason=bare ;;
        early) budget=500 ;;
        early-anchor) budget=500 anchor=1 ;;
        early-verification) budget=500 reason=verification_failed ;;
        anchor) anchor=1 ;;
        verification) reason=verification_failed ;;
    esac
    if ANCHOR=$anchor REASON=$reason PATH="$work" "$bin" --exe "$work/fixture" --output "$work/$fault" \
        --stages coarse --coarse-nodes 8 --coarse-device cpu --coarse-iterations "$budget"; then
        echo "accepted $fault" >&2
        exit 1
    fi
    jq -e '.stages.coarse | has("error") and (has("node_iterations_per_second") | not)' "$work/$fault/bench.json"
done
if FAIL_FIBRES=1 PATH="$work" "$bin" --mode real --exe "$work/fixture" --output "$work/partial" \
    --ct "$work/run/synthetic-ct.npy" --stages fibres,winding --winding-windows 1 --provider fixture \
    --winding-checkpoint winding --fibres-checkpoint fibres; then exit 1; fi
jq -e '(.stages.fibres.error | contains("bad weights")) and .stages.winding.windows_per_second==0.5' \
    "$work/partial/bench.json"
