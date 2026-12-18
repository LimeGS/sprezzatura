#!/usr/bin/env bash
set -euo pipefail
source tools/qualification/verify_cli_import.sh
source_id='{"temporary_cli_commit":"new","baseline":"base","reference_core_tree":"A","candidate_core_tree":"C"}'
receipt='{"head":"new","baseline":{"sha":"base"},"dirty":false,"core":{"matches_pin":true},
    "reference_core_tree":"A","candidate_core_tree":"C","status":"PASS","steps":{
    "golden":{"status":"PASS","identical":["native.pipeline.default.charts"]},
    "e2e-native":{"status":"WARN","solver":"libigl-lscm"}}}'
check() {
    jq -c "$1" <<< "$receipt" | assess "$required" "$source_id" | jq -e "$2" >/dev/null ||
        fail "unexpected assessment: $1, expected $2"
}
reject() {
    if jq -c "$1" <<< "$receipt" | assess "$required" "$source_id" 2>/dev/null; then
        fail "accepted invalid receipt: $1"
    fi
}
for invalid in '' foo historical-slim golden,golden golden, ,flags; do
    if requested_steps "$invalid" false 2>/dev/null; then fail "accepted $invalid"; fi
done
required=$(requested_steps golden,e2e-native false)
check . '.status == "INCONCLUSIVE" and (.outstanding | contains(
    ["CPU golden products","historical native SLIM golden","resident GPU SLIM execution"]))'
for invalid in '.head="other"' '.dirty=0' '.core.matches_pin=false' '.reference_core_tree="X"' \
    '.candidate_core_tree="X"' '.baseline.sha="X"' '.steps.flags={status:"PASS"}' \
    '.status="WARN"' '.,.'; do reject "$invalid"; done
required=$(requested_steps golden,e2e-native,flags false)
reject .

required=$(requested_steps review,flags,golden,e2e-demo,cross-version false)
receipt=$(jq -c --argjson names "$required" --slurpfile ref records/evidence/20261212-cpu.json '
    .steps = (reduce $names[] as $k ({}; .[$k] = {status:"PASS"})) |
    $ref[0].golden.baseline as $base |
    .steps.golden += {identical:($base|keys),baseline:$base,candidate:$base}' <<< "$receipt")
check . '.status == "PASS" and .cpu == "PASS" and .historical_slim == "NOT_RUN" and
    .cuda == "NOT_RUN" and .full_comparison == "INCONCLUSIVE"'
check '.steps.flags.approved_removals=["removed"]' '.cpu == "INCONCLUSIVE"'
check '.steps.golden.resource_failures={candidate:["denied"]}' '.cpu == "INCONCLUSIVE"'
for key in $(jq -r '.steps.golden.identical[]' <<< "$receipt"); do
    check "del(.steps.golden.candidate[\"$key\"])" '.cpu == "INCONCLUSIVE"'
done
receipt=$(jq -c '.steps["e2e-native"] = {status:"PASS",method:"slim",solver:"cuda-slim",
    recipe:"cuda-resident-fp64-v1",backend:"cuda-resident",gpu:"fixture",
    source_sha256:("d"*64),runtime_sha256:("c"*64)}' <<< "$receipt")
required=$checks
check . '.cpu == "PASS" and .cuda == "PASS" and .candidate_comparison == "PASS" and
    .full_comparison == "INCONCLUSIVE" and .outstanding == ["historical native SLIM golden"]'
for key in method solver recipe backend gpu source_sha256 runtime_sha256; do
    check "del(.steps[\"e2e-native\"].$key)" '.cuda == "INCONCLUSIVE"'
done
required=$(requested_steps "$(jq -r 'join(",")' <<< "$checks")" true)
receipt=$(jq -c '{"native.pipeline.slim.charts":("b"*64)} as $control |
    .steps["historical-slim"] = {status:"PASS",identical:($control|keys),
        baseline:$control,candidate:$control}' <<< "$receipt")
check . '.full_comparison == "PASS"'
check '.steps["historical-slim"].candidate={}' '.historical_slim == "INCONCLUSIVE"'
check '.steps["historical-slim"].status="FAIL"' '.status == "FAIL"'
check '.steps.golden.candidate["field.solve.chunks"]=("b"*64)' \
    '.cpu == "INCONCLUSIVE" and .full_comparison == "INCONCLUSIVE" and .historical_slim == "PASS"'
check '.steps.golden.status="FAIL" | .steps["e2e-native"].solver="flatboi-slim"' \
    '.cpu == "FAIL" and .cuda == "INCONCLUSIVE" and .full_comparison == "FAIL"'
