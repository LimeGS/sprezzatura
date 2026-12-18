#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ ! -e components/cli ]]
mkdir -p build
tmp=$(mktemp -d "$PWD/build/plan.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
mkdir -p "$tmp/repo/tools/repo"
cp tools/repo/check.sh "$tmp/repo/tools/repo/"
cd "$tmp/repo"
check=(bash tools/repo/check.sh)

for group in check-fast verify-pilot; do
    "${check[@]}" "$group" --commands | jq -e '
        .["docs-audit-test"] == ["make","docs-audit-test"] and
        .["cli-import"] == ["bash","tests/unit/cli_import_test.sh"] and
        .["golden-cpu"][0:2] == ["bash","tests/unit/golden_cpu_test.sh"] and
        .["plan-test"] == ["bash","tests/unit/plan_test.sh"]' >/dev/null
done
"${check[@]}" --commands | jq -e '
    .oracle[0:4] == ["bash","tools/oracles/run.sh","oracle","--native"] and
    .schwarz[0:3] == ["bash","tools/oracles/run.sh","schwarz_oracle"]' >/dev/null
"${check[@]}" commands --binary "a solver" --core "old core" --case coupled | jq -e '
    .native[-1] == "a solver" and
    .oracle == ["bash","tools/oracles/run.sh","oracle","--native","a solver","--core","old core","--case","coupled"] and
    .schwarz == ["bash","tools/oracles/run.sh","schwarz_oracle","a solver","--core","old core"]' >/dev/null

# Exercise Git discovery and campaign publication without changing the checkout.
unset $(git rev-parse --local-env-vars)
git init -q
mkdir -p docs/guides/operations tests/scripts tools/oracles
echo build/ >.gitignore
touch docs/guides/operations/native-events.md
cat >tests/scripts/native.sh <<'EOF'
set -eu
[[ $PYTHONDONTWRITEBYTECODE == 1 && $1 == build/pilot && $2 == "a solver" ]]
printf 'first\nsecond\n'
EOF
cat >tools/oracles/run.sh <<'EOF'
if [[ ${2-} == --core ]]; then
    [[ $ORACLE_PYTHON == */python && $# == 5 && $1 == oracle && $3 == "old core" && $4 == --case && $5 == ramp ]]
    exit
fi
if [[ $1 == oracle ]]; then
    echo 'oracle error' >&2
    exit 7
fi
EOF
git add .
git -c user.name=Test -c user.email=test@example.invalid -c commit.gpgsign=false \
    -c core.hooksPath=/dev/null commit -qm base

reject() {
    local status=0
    "${check[@]}" "$@" >"$tmp/out" 2>"$tmp/err" || status=$?
    [[ $status != 0 ]]
}
reject baseline --campaign "$tmp/missing-core"
reject baseline --core old
reject parity --case unknown
reject parity --campaign build/inside
ln -s "$PWD" "$tmp/alias"
reject parity --campaign "$tmp/alias/inside"
[[ ! -e inside && ! -e build/inside && ! -e $tmp/missing-core ]]
reject parity --binary "a solver" --case constant --campaign "$tmp/campaign"
cmp "$tmp/out" "$tmp/campaign/result.json"
jq -e --arg head "$(git rev-parse HEAD)" '
    .scope == "pilot only" and .candidate == $head and .dirty == false and
    .reference == "exact only" and .status == "FAIL" and
    [.results[].check] == ["native","oracle"] and .results[0].status == "PASS" and
    .results[0].output == "first\nsecond\n" and .results[1].errors == "oracle error\n" and
    .results[1].command[-2:] == ["--case","constant"] and .results[1].exit == 7
' "$tmp/out" >/dev/null
reject parity --campaign "$tmp/campaign"
[[ ! -s $tmp/out ]]
(cd "$tmp/campaign" && sha256sum -c SHA256)

# A failed parallel check must survive successful siblings and keep its own output.
mkdir "$tmp/bin"
cat >"$tmp/bin/bash" <<'EOF'
#!/bin/bash
case $1 in
    tests/unit/plan_test.sh) touch build/plan-ran ;;
    tools/repo/sources.sh) [[ -e build/plan-ran ]] || exit 8 ;;
    tests/unit/qualification_test.sh) echo "$PPID" >build/qualification-writer ;;
    tests/unit/paths_test.sh) [[ $(<build/qualification-writer) == "$PPID" ]] || exit 8 ;;
esac
if [[ $1 == tests/scripts/native.sh ]]; then touch build/native-ran; fi
if [[ $1 == tests/unit/image_test.sh && ! -f build/allow-image ]]; then
    echo 'image error' >&2
    exit 9
fi
echo "$1"
EOF
chmod +x "$tmp/bin/bash"
ln -s bash "$tmp/bin/make"
(
    export PATH="$tmp/bin:$PATH" PYTHON="$tmp/bin/bash" SPREZZATURA_PARALLEL_CHECKS=1
    check=(/bin/bash tools/repo/check.sh)
    reject verify-pilot --binary "a solver"
    jq -e '
        .status == "FAIL" and .results[0].output == "tools/repo/sources.sh\n" and
        .results[-1].check == "image" and .results[-1].exit == 9 and
        .results[-1].errors == "image error\n"
    ' "$tmp/out" >/dev/null
    [[ -f build/native-ran ]]
    touch build/allow-image
    "${check[@]}" verify-pilot --binary "a solver" >"$tmp/out"
    "${check[@]}" verify-pilot --binary "a solver" --commands >"$tmp/commands"
    jq -e --slurpfile commands "$tmp/commands" '
        .status == "PASS" and [.results[].check] == ($commands[0] | keys_unsorted) and
        all(.results[]; .command == $commands[0][.check] and .status == "PASS")
    ' "$tmp/out" >/dev/null
)

# Record a successful historical dispatch without a dependency on Core.
cat >"$tmp/python" <<'EOF'
#!/usr/bin/env bash
if [[ $1 == --version ]]; then echo "Python 3.12"; exit; fi
exit 1
EOF
chmod +x "$tmp/python"
PYTHON="$tmp/python" "${check[@]}" baseline --core "old core" --case=ramp \
    --campaign "$tmp/baseline" >"$tmp/out"
cmp "$tmp/out" "$tmp/baseline/result.json"
jq -e --arg verifier "$(sha256sum <tools/repo/check.sh)" '
    .status == "PASS" and .reference == "old core" and .verifier == ($verifier | split(" ")[0]) and
    .platform.capability_only and [.results[].check] == ["reference"] and
    .results[0].duration >= 0 and .results[0].exit == 0
' "$tmp/out" >/dev/null

affected() {
    "${check[@]}" affected --base HEAD | jq -e ".release_checks == \"NOT_RUN\" and ($1)" >/dev/null
}
echo change >>docs/guides/operations/native-events.md
affected '.paths == ["docs/guides/operations/native-events.md"] and (.pilot_checks | index("native") == null)'
mkdir -p engine/src/solvers studio tests/fixtures/oracle components/core
touch engine/src/a.cpp
affected '.suites == []'
touch engine/src/solvers/amg.cpp
affected '.suites == ["lean"]'
touch studio/client
affected '.suites == ["lean","studio"] and (.pilot_checks |
    length == (unique | length) and index("native") and index("oracle") and index("history") and index("catalog"))'
rm engine/src/a.cpp engine/src/solvers/amg.cpp
touch components/core/test.py
affected '.suites == ["core","lean","studio"]'
rm studio/client
for path in components/core/test.py tests/fixtures/oracle/coupled.rows; do
    touch "$path"
    affected '.pilot_checks | index("native") != null and index("oracle") != null'
    rm "$path"
done
touch $'unexpected\npath'
affected '(.paths | index("unexpected\npath") != null) and (.pilot_checks | index("oracle") != null)'
reject affected --base invalid-commit
[[ ! -s $tmp/out ]]
