#!/usr/bin/env bash
set -euo pipefail
source tools/qualification/golden_cpu.sh
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
info=$work/cpuinfo
replay_profile "$info" | jq -e '.openblas_coretype == null and (.missing_skylakex_flags|length) == 8' >/dev/null
complete=$'model name : A\nflags : avx avx2 fma avx512f avx512cd avx512bw avx512dq avx512vl'
printf '%s\n' "$complete" > "$info"
replay_profile "$info" | jq -e '.openblas_coretype == "SkylakeX" and .missing_skylakex_flags == []' >/dev/null
for other in '' 'flags : avx avx2 fma' 'flags : avx512f'; do
    printf '%s\n\nmodel name : B\n%s\n' "$complete" "$other" > "$info"
    replay_profile "$info" | jq -e '.openblas_coretype == null and
        (.missing_skylakex_flags | index("avx512vl") != null) and .cpu_models == ["A","B"]' >/dev/null
done
runner=tools/qualification/golden_cpu.sh
if bash "$runner" --portable --recorded --output "$work/new" 2>"$work/error"; then exit 1; fi
grep -q 'select one comparison' "$work/error"
if bash "$runner" --output . 2>"$work/error"; then exit 1; fi
grep -q 'outside the checkout' "$work/error"
[[ ! -e $work/new ]]

printf '{}\n' > "$work/dependencies.json"
graph=$(sha256sum < "$work/dependencies.json")
baseline=$(jq --arg archive "$archive" --arg graph "${graph%% *}" '
    .golden | .source.monorepo=$archive | .shared_runtime.dependency_graph.sha256=$graph' \
    records/evidence/20261212-cpu.json)
expect() {
    jq "$3" <<< "$run" > "$work/receipt.json"
    if (check_cpu_receipt "$work" "$1") 2>"$work/error"; then
        [[ $2 == PASS ]] || fail "accepted $1: $3"
    else
        [[ $2 == FAIL ]] || { cat "$work/error" >&2; fail "rejected $1: $3"; }
    fi
}
run=$baseline
expect '' PASS .
recorded=$(sha256sum < records/evidence/20261212-cpu.json)
run=$(jq --arg pin "${recorded%% *}" '.recorded_receipt_sha256=$pin' <<< "$baseline")
expect --recorded PASS .
expect --recorded FAIL 'del(.recorded_receipt_sha256)'
expect --recorded FAIL '.recorded_receipt_sha256=null'
expect --recorded FAIL '.recorded_receipt_sha256=("0"*64)'
expect --recorded FAIL '.shared_runtime.dependency_graph.sha256="other"'
expect --recorded FAIL '.candidate.extra=("a"*64)'
expect '' FAIL '.resource_failures.current=["denied"]'
expect --recorded FAIL '(.current,.baseline,.candidate)["field.solve.chunks"]=("a"*64)'
run=$(jq '.shared_runtime.recorded_profile.openblas_coretype="SkylakeX" |
    .measurements = (reduce ["current","baseline","candidate"][] as $side
        ({}; .[$side].openblas_cores=["SkylakeX"]))' <<< "$baseline")
expect --ci PASS .
expect --ci FAIL '.measurements.current.openblas_cores += ["Haswell"]'
expect --ci FAIL '.measurements.baseline.openblas_cores = []'
run=$(jq '.shared_runtime.recorded_profile.openblas_coretype=null | .scope="ci-haswell-cpu" |
    .measurements[].openblas_cores=["Haswell","Haswell"] |
    (.baseline,.current,.candidate) += {
        "legacy.parameterize":"4186388e32f3e0a61c5af996fe117ec5cc61b855e8f84c0091e2d0718861892f",
        "matrix.lscm.patches":"e4091a8a45ed2334f82fa370c95be374d4d73d201701975e097ceea2852ad598",
        "native_sheet.mean_value_map":"056305f5f6de05dca180ba4d7de025fb79d4d9dd5bd9f2df7d57025f604799d8"
    }' <<< "$run")
expect --ci PASS .
expect --recorded FAIL .
run=$(jq --slurpfile fixtures tests/fixtures/oracle/uv-2.1.1.json '
    .scope="portable-cpu" | .failed=[] | .uv_atol=1e-8 | .baseline as $base |
    .uv=($fixtures[0] | with_entries(.value={sha256:$base[.key],with_reference_uv:$base[.key],
        max_abs:0,nonpositive_faces:0})) |
    .candidate["legacy.parameterize"]=("a"*64) |
    .uv["legacy.parameterize"] += {sha256:("a"*64),max_abs:1e-8}' <<< "$baseline")
expect --portable PASS .
expect --portable FAIL '.resource_failures={"legacy.parameterize":"denied"}'
expect --portable FAIL '.uv["legacy.parameterize"].max_abs=1.0000000000000002e-8'
expect --portable FAIL '.uv["matrix.lscm.patches"].with_reference_uv=("a"*64)'
expect --portable FAIL '.uv["matrix.lscm.sheet"].nonpositive_faces=1'
expect --portable FAIL '.candidate["native._lscm"]=("a"*64)'
expect --portable FAIL 'del(.uv["legacy.parameterize"])'

# Verify both exports without importing the science wheel or starting a GPU.
for suite in portable dependencies; do
    repo=$work/$suite
    git init -q --template= "$repo"
    git rev-parse --path-format=absolute --git-path objects > "$repo/.git/objects/info/alternates"
    export_tests "--test-$suite"
    if [[ $suite == portable ]]; then
        test_path=tests/integration/portable_cpu.py
        digest=$(sha256sum < "$repo/components/cli/tools/verify.py")
        [[ ${digest%% *} == "$verifier_sha256" && ! -e $repo/tools/ci ]]
    else
        test_path=tests/integration/installed_dependencies.py
        git -C "$repo" diff --exit-code b2fd36dc8a1ecc0592647b7349c203a0ff1da8dd -- tools/ci/check_slim_cuda.py
        files=("$repo"/components/cli/src/winding_field/flattening/*)
        [[ ${#files[@]} == 5 && ! -e $repo/components/cli/tools ]]
        git -C "$repo" diff --exit-code "$archive" -- components/cli/src/winding_field/flattening/{native_charts.py,native_global.py,slim_cuda.py,slim_cuda.cu,_cudss.py}
    fi
    git -C "$repo" diff --exit-code b2fd36dc8a1ecc0592647b7349c203a0ff1da8dd -- \
        "$test_path" tools/qualification/{golden_cpu,portable_cpu,verify_cli_import}.py tools/repo/sources.py
done

# Run the exact historical probe, dispatch, resource and shared-drift regressions.
SCIENCE_PYTHON=${1:-${PYTHON:-python3.12}} bash "$runner" --historical-unit-tests
