#!/usr/bin/env bash
# Check command templates and ordered permissions without starting OpenCode.
set -eu
cd "$(dirname "$0")/../.."
source tests/unit/ci_test_helpers.sh

fail() { echo "$file: $*" >&2; exit 1; }

front_matter() {
    file=$1
    text=$(<"$file")
    [[ $text == $'---\n'*$'\n---\n'* ]] || fail 'missing front matter'
    header=${text#$'---\n'}
    body=${header#*$'\n---\n'}
    header=${header%%$'\n---\n'*}
}

while read -r name agent template; do
    front_matter ".opencode/commands/$name.md"
    grep -Fxq "agent: $agent" <<< "$header" || fail "expected agent: $agent"
    [[ $body == *'$ARGUMENTS'* ]] || fail 'missing $ARGUMENTS'
    [[ $text != *'!`'* ]] || fail 'Shell expansion bypasses tool permissions'
    case $agent in
        scientific-reviewer|scientist|qualification|architect)
            grep -Fxq 'subagent: true' <<< "$header" || fail 'missing subagent: true' ;;
    esac
    case $name in
        implement|regression)
            [[ $body == *scientific-reviewer* ]] || fail 'missing scientific-reviewer' ;;
        benchmark)
            [[ $text == *build/benchmarks/paired* && $text == *build/benchmarks/bench* ]] ||
                fail 'missing native benchmark commands' ;;
        handoff)
            for rule in 'Missing, stale or INCOMPLETE review: report PENDING' \
                'BLOCKED review: report BLOCKED' \
                'Only a current PASS permits a successful review status'; do
                [[ $text == *"$rule"* ]] || fail "missing $rule"
            done ;;
    esac
    if [[ -n $template ]]; then
        path=.opencode/templates/$template.md
        [[ -f $path && $text == *"$path"* ]] || fail "missing $path"
    fi
done <<'COMMANDS'
context plan
investigate architect
experiment scientist experiment
commit-message architect commit
implement build
scientific-review scientific-reviewer
regression build
benchmark scientist experiment
verify-change qualification
docs-audit qualification
handoff build handoff
COMMANDS

jq -e '
    def specialist($name; $git; $paths; $approvals):
        .agents[$name] as $a |
        ([
            ["*", "*", "deny"], ["read", "*", "allow"], ["read", "*.env*", "deny"],
            ["glob", "*", "allow"], ["grep", "*", "allow"],
            ["hindsight_list_pages", "*", "allow"], ["hindsight_search_pages", "*", "allow"],
            ["hindsight_read_page", "*", "allow"]
        ] + [$git[] | ["shell", ., "allow"]] + [$paths[] | ["edit", ., "allow"]] +
        (if $approvals == [] then [] else
            [["external_directory", "*", "ask"]] + [$approvals[] | ["shell", ., "ask"]]
        end)) as $expected |
        if $a.mode == "subagent" and ($a.permissions | type == "array") and
            ([$a.permissions[] | [.action, .resource, .effect]] == $expected)
        then true else error("\($name): unexpected mode or permissions") end;
    ["git rev-parse HEAD", "git status --short"] as $git |
    ["git diff --no-ext-diff --no-textconv HEAD"] as $diff |
    specialist("architect"; ($git | reverse) + $diff + ["git diff --cached --no-ext-diff --no-textconv"]; []; []) and
    specialist("native-engineer"; $git; ["engine/src/*", "engine/tests/*", "apps/native/*"]; []) and
    specialist("sdk-engineer"; $git; ["python/sprezzatura/*", "engine/include/wf/*.h"]; []) and
    specialist("scientist"; $git; []; [
        "build/benchmarks/paired freeze *",
        "build/benchmarks/paired run *",
        "build/benchmarks/paired report *",
        "build/benchmarks/bench *"
    ]) and
    specialist("qualification"; $git + $diff; []; [
        "make check-fast PYTHON=python3.12",
        "make verify-pilot PYTHON=python3.12",
        "make test-packages PYTHON=*/bin/python OUT=/*",
        "make qualify PLAN=1 PYTHON=python3.12",
        "make docs-check",
        "make docs-audit PYTHON=python3.12"
    ])
' .opencode/opencode.json >/dev/null

front_matter .opencode/agents/scientific-reviewer.md
[[ $header == 'description: '*$'\n'* ]] || fail 'missing description'
printf '%s\n' "${header#*$'\n'}" > "$work/policy"
rules=(
    '"*"' '*' deny
    read '*' allow
    read '**/.env*' deny
    glob '*' allow
    grep '*' allow
    hindsight_search_pages '*' allow
    hindsight_list_pages '*' allow
    hindsight_read_page '*' allow
    shell 'git status --short' allow
    shell 'git diff --no-ext-diff --no-textconv HEAD' allow
)
reviewer_policy() {
    printf 'mode: subagent\npermissions:\n'
    printf '  - action: %s\n    resource: "%s"\n    effect: %s\n' "$@"
}
reviewer_policy "${rules[@]}" > "$work/expected"
diff -u "$work/expected" "$work/policy"

reject() {
    reviewer_policy "$@" > "$work/changed"
    expect 1 '' diff -u "$work/expected" "$work/changed"
}
for action in edit subagent shell; do
    reject "${rules[@]}" "$action" '*' allow
done
# Drop each Git rule separately, then move the default denial to the end.
reject "${rules[@]:0:${#rules[@]}-3}"
reject "${rules[@]:0:${#rules[@]}-6}" "${rules[@]: -3}"
reject "${rules[@]:3}" "${rules[@]:0:3}"
