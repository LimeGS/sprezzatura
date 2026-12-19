#!/usr/bin/env bash
# All campaign children in the unit suite are local fixtures.
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
tmp=$(cd "$tmp" && pwd -P)
export QUALIFICATION_BUILD=${QUALIFICATION_BUILD:-"$PWD/build/qualification"}
make -s -j1 -f tools/qualification/qualification.mk BUILD="$QUALIFICATION_BUILD" test
export PYTHON="$tmp/interpreter" SCIENCE_PYTHON="$tmp/science python"
export QUALIFICATION_EVIDENCE="$tmp/evidence"
cat > "$PYTHON" <<'SH'
#!/usr/bin/env bash
set -eu
[[ $# == 2 && $1 == -I && -f $2 ]]
printf '%s\n' "$2" >> "$LOG"
[[ $2 != "$FAIL" ]]
SH
chmod +x "$PYTHON"
run=(bash tools/qualification/qualification.sh)
ct="ct-configure ct-build ct-native"
sampling="$ct ridge-contact installed-identity ct-sampling ct-zarr grid-reference"
fields="sdk-rollback field-reference field-preconditioners field-restrict field-schwarz field-plan field-relations"
fields+=" field-coarse field-energy field-exact"
cpu="native pcg schwarz $sampling $fields amg-native profiles"
lean="packages proofs native-certificate axioms"
studio="isolated-products worker-image studio-install studio web-install web-build"
verify="fast $cpu packages sdk-without-core proofs native-certificate axioms $studio chromium browser"
for action in test-cpu test-ct test-cuda test-multigpu test-resume verify-lean runtime-check contract-check \
              test-studio e2e verify qualify; do
    "${run[@]}" "$action" --plan --output "$tmp/no output" > "$tmp/$action"
    case $action in
        test-cpu) expected=$cpu ;;
        test-ct) expected=$sampling ;;
        test-cuda) expected=gpu-single ;;
        test-multigpu) expected=gpu-multi ;;
        test-resume) expected="native $ct" ;;
        verify-lean) expected="native $lean" ;;
        runtime-check|contract-check|test-studio) expected="$ct packages $studio mcp" ;;
        e2e) expected="$ct packages $studio chromium browser" ;;
        verify) expected=$verify ;;
        qualify) expected="$verify gpu-single gpu-multi matrix" ;;
    esac
    jq -e --arg action "$action" --arg out "$tmp/no output" --arg expected "$expected" '
        .action == $action and .status == "NOT_RUN" and .output == $out and
        (.plan | map(.name) == ($expected | split(" ")) and
            length == (unique_by(.name) | length) and
            length == (unique_by([.cwd,.argv]) | length) and
            all(.[]; ([.cwd] + .argv | all(.[]; test("components/cli|winding-field-cli|components/core/(src|tests|benchmarks|examples|tools)|--historical-slim|--with-reference|--prepare-core|--check-core") | not))) and
            (reduce .[] as $j ([]; if ($j.requires - .) == [] then . + [$j.name] else error("order") end) | length > 0))
    ' "$tmp/$action" >/dev/null
    [[ ! -e "$tmp/no output" ]]
done
"${run[@]}" --plan test-resume --output= | jq -e --arg root "$PWD" '.status == "NOT_RUN" and .output == $root' >/dev/null
jq -e --arg head "$(git rev-parse HEAD)" --arg out "$tmp/no output" --arg root "$PWD" '
    (.plan | map({key:.name,value:.}) | from_entries) as $jobs |
    ([.plan[].missing[]] | unique == []) and
    $jobs.fast.argv == ["make","check-fast",("PYTHON=" + env.PYTHON)] and
    $jobs.pcg.argv == ["bash","tools/oracles/run.sh","oracle","--native",($out + "/native/sprezzatura-native")] and
    $jobs.schwarz.argv == ["bash","tools/oracles/run.sh","schwarz_oracle",($out + "/native/sprezzatura-native")] and
    $jobs["amg-native"].argv == ["bash","tools/oracles/run.sh","amg_oracle",($out + "/native/sprezzatura-native")] and
    $jobs["installed-identity"].argv == ["env",("PYTHON=" + env.SCIENCE_PYTHON),"bash",
        "tools/qualification/installed_identity.sh","--root",$root] and
    $jobs["isolated-products"].argv == ["env",("PYTHON=" + env.PYTHON),"bash",
        "tools/qualification/isolated_products.sh",($out + "/distributions")] and
    $jobs["sdk-without-core"].requires == ["packages","ct-native","installed-identity"] and
    ($jobs["sdk-without-core"].argv | index("tools/qualification/sdk_without_core.sh") != null) and
    $jobs.packages.argv == ["env",("PYTHON=" + env.PYTHON),"bash",
        "tools/packaging/packages.sh",($out + "/distributions")] and
    $jobs.axioms.argv == ["bash","tools/qualification/check_axioms.sh"] and
    $jobs["axioms"].requires == ["proofs"] and
    $jobs.profiles.argv == [env.PYTHON,"python/sprezzatura/tests/sdk_profile.py","--output",
        ($out + "/profiles"),"--bare-runtime"] and
    $jobs.matrix.argv == ["bash","tools/qualification/check_matrix.sh",env.QUALIFICATION_EVIDENCE] and
    ($jobs["ct-configure"].argv | index("-DWF_WORKFLOW=ON") != null) and
    ($jobs["ct-native"].argv | index("-R") == null and index("--no-tests=error") != null and index("--output-junit") != null) and
    (["ct-build","chromium"] - $jobs.browser.requires == []) and
    $jobs.browser.argv[-1] == ($out + "/ct/sprezzatura") and
    ($jobs.studio.argv | index("STUDIO_TEST_ENGINE=" + $jobs.browser.argv[-1]) != null) and
    ($jobs["ct-sampling"].argv | index("python/sprezzatura/tests/native_ct.py") != null) and
    $jobs["ct-zarr"].argv == ["env",$jobs["ct-sampling"].argv[1],env.SCIENCE_PYTHON,"-I",
        "python/sprezzatura/tests/native_zarr.py",($out + "/ct/engine/tests/workflow_arrays_test")] and
    ($jobs["grid-reference"].argv | index("python/sprezzatura/tests/native_grid.py") != null) and
    all(["gpu-single","gpu-multi"][]; . as $name | $jobs[$name] |
        .backend == "cuda" and (.argv | index("GPU_PROFILE=extended") != null) and
        .argv[-2:] == [$head,($name == "gpu-multi" | tostring)])
' "$tmp/qualify" >/dev/null
jq -e 'all(.plan[]; (.argv | index("--with-reference") == null)) and
    any(.plan[]; .name == "studio" and (.argv | join(" ") | contains("components/core") | not))' \
    "$tmp/test-studio" >/dev/null
[[ -f tools/ci/native_studio.sh ]]
grep -Fq '$build/native_inference_chain' tests/scripts/check-cpp-package.sh

printf '%s\n' python/sprezzatura/tests/{sdk_rollback,native_{field,preconditioners,restrict,schwarz,plan,relations,coarse,energy,exact}}.py > "$tmp/suites"
jq -er '.plan[] | select(.name | test("^(field-|sdk-rollback$)")) |
    if .requires != ["ct-native","installed-identity"] then error(.name)
    elif .argv == [env.SCIENCE_PYTHON,"-I",.argv[2]]
    then .argv[2] else error(.name) end' "$tmp/qualify" | diff -u "$tmp/suites" -
while IFS= read -r suite; do
    [[ -f $suite ]]
    if grep -Eq 'from winding_field[ .]' "$suite"; then exit 1; fi
done < "$tmp/suites"
for failure in '' python/sprezzatura/tests/native_field.py; do
    export LOG="$tmp/log" FAIL="$failure"
    : > "$LOG"
    code=0
    "${run[@]}" field-sdk > "$tmp/scripts" || code=$?
    if [[ -z $failure ]]; then [[ $code == 0 ]]; else [[ $code == 1 ]]; fi
    diff -u "$tmp/suites" "$tmp/scripts"
    diff -u "$tmp/suites" "$LOG"
done
