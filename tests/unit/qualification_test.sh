#!/usr/bin/env bash
# All campaign children in the unit suite are local fixtures.
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
tmp=$(cd "$tmp" && pwd -P)
export QUALIFICATION_BUILD=${QUALIFICATION_BUILD:-"$PWD/build/qualification"}
make -s -j1 -f tools/qualification/qualification.mk BUILD="$QUALIFICATION_BUILD" test
unset CORE
export PYTHON="$tmp/interpreter" CORE_PYTHON="$tmp/core python" SCIENCE_PYTHON="$tmp/science python"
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
for action in test-cpu test-ct test-cuda test-multigpu test-resume verify-lean runtime-check contract-check \
              test-studio e2e verify qualify; do
    "${run[@]}" "$action" --plan --output "$tmp/no output" > "$tmp/$action"
    jq -e --arg action "$action" --arg out "$tmp/no output" '
        .action == $action and .status == "NOT_RUN" and .output == $out and
        (.plan | length > 0 and
            length == (unique_by(.name) | length) and
            length == (unique_by([.cwd,.argv]) | length) and
            all(.[]; ([.cwd] + .argv | all(.[]; test("components/cli|winding-field-cli|--historical-slim") | not))) and
            (reduce .[] as $j ([]; if ($j.requires - .) == [] then . + [$j.name] else error("order") end) | length > 0))
    ' "$tmp/$action" >/dev/null
    [[ ! -e "$tmp/no output" ]]
done
"${run[@]}" --plan test-resume --output= | jq -e --arg root "$PWD" '.status == "NOT_RUN" and .output == $root' >/dev/null
CORE="$tmp/reference core" "${run[@]}" verify --plan > "$tmp/reference"
jq -e 'all(.plan[]; .missing == []) and
    ([.plan[] | select(.name == "pcg" or .name == "schwarz") | .argv[-2:]] ==
     [["--core",$core],["--core",$core]])' --arg core "$tmp/reference core" "$tmp/reference" >/dev/null
jq -e --slurpfile local "$tmp/verify" --arg head "$(git rev-parse HEAD)" --arg out "$tmp/no output" '
    ($local[0].plan | map(.name)) as $names |
    (.plan | map(.name)) as $release |
    (.plan | map({key:.name,value:.}) | from_entries) as $jobs |
    (["packages","native","precision","core-cpu","ct-native","ridge-contact","fibre-adapter","ct-zarr",
      "grid-reference","amg","amg-native","installed-identity","profiles","bridges","lean-wheel","lean-sdist",
      "browser","studio","isolated-products","web-build"] - $names == []) and
    ($names - $release == []) and ($release - $names == ["gpu-single","gpu-multi","matrix"]) and
    ([.plan[].missing[]] | unique == ["CORE"]) and
    $jobs.fast.argv == ["bash","tools/repo/check.sh","check-fast"] and
    $jobs.matrix.argv == ["bash","tools/qualification/check_matrix.sh",env.QUALIFICATION_EVIDENCE] and
    ($jobs["ct-configure"].argv | index("-DWF_WORKFLOW=ON") != null) and
    ($jobs["ct-native"].argv | index("-R") == null and index("--no-tests=error") != null and index("--output-junit") != null) and
    (["ct-build","chromium"] - $jobs.browser.requires == []) and
    $jobs.browser.argv[-1] == ($out + "/ct/sprezzatura") and
    ($jobs.studio.argv | index("STUDIO_TEST_ENGINE=" + $jobs.browser.argv[-1]) != null) and
    ($jobs["ct-sampling"].argv | index("python/sprezzatura/tests/native_ct.py") != null) and
    ($jobs["grid-reference"].argv | index("python/sprezzatura/tests/native_grid.py") != null) and
    $jobs["slim-host"].argv[2] == "tests/integration/cudss_direct.py" and
    $jobs["field-buffers"].argv[2] == "python/sprezzatura/tests/native_buffers.py" and
    all(["gpu-single","gpu-multi"][]; . as $name | $jobs[$name] |
        .backend == "cuda" and (.argv | index("GPU_PROFILE=extended") != null) and
        .argv[-2:] == [$head,($name == "gpu-multi" | tostring)])
' "$tmp/qualify" >/dev/null
jq -e 'any(.plan[]; .name == "core-resume" and .cwd == "components/core" and
    .argv == [env.CORE_PYTHON,"-m","pytest","-q","tests/test_schwarz_restart_contract.py",
              "tests/test_block_coarse.py","tests/test_field_store.py","--junitxml",(.argv[-1])] and
    (.argv[-1] | endswith("/core-resume.xml")))' "$tmp/test-resume" >/dev/null
jq -e 'all(.plan[]; (.argv | index("--with-reference") == null)) and
    any(.plan[]; .name == "studio" and (.argv | join(" ") | contains("components/core") | not))' \
    "$tmp/test-studio" >/dev/null
jq -e 'any(.plan[]; .name == "packages" and (.argv | index("--with-reference") != null))' "$tmp/verify-lean" >/dev/null
[[ -f tools/ci/native_studio.sh ]]
grep -Fq '$build/native_inference_chain' tests/scripts/check-cpp-package.sh

jq -er '.plan[] | select(.name | test("^(field-|sdk-rollback$|slim-host$)")) |
    if .requires == ["ct-native","installed-identity"] and .argv == [env.SCIENCE_PYTHON,"-I",.argv[2]]
    then .argv[2] else error(.name) end' "$tmp/qualify" > "$tmp/suites"
[[ $(wc -l < "$tmp/suites") == 12 ]]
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
