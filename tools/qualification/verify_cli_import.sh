#!/usr/bin/env bash
# Run the pinned historical CLI verifier in a disposable clone of its upstream.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/cli_archive.sh"
checks='["review","flags","golden","e2e-demo","e2e-native","cross-version"]'

requested_steps() {
    jq -cen --argjson checks "$checks" --arg steps "$1" --argjson historical "$2" '
        ($steps | split(",")) as $names |
        if $names == [] or ($names - $checks) != [] or ($names|length) != ($names|unique|length)
        then error("unknown, empty or duplicate CLI check")
        elif $historical then $names + ["historical-slim"] else $names end'
}

assess() {
    jq -es --argjson checks "$checks" --argjson required "$1" --argjson source "$2" \
        -f "$root/tools/qualification/cli_import.jq"
}

if [[ ${BASH_SOURCE[0]} != "$0" ]]; then return; fi
steps=$(jq -r 'join(",")' <<< "$checks")
historical=false
reference=
output=
while (($#)); do
    case $1 in
        --reference) reference=${2:?missing reference}; shift ;;
        --output) output=${2:?missing output}; shift ;;
        --steps) steps=${2:?missing steps}; shift ;;
        --historical-slim) historical=true ;;
        -h|--help)
            echo 'Usage: verify_cli_import.sh --reference LOCAL_CLI --output NEW_DIRECTORY [--steps LIST] [--historical-slim]'
            exit ;;
        *) fail "unknown argument: $1" ;;
    esac
    shift
done
required=$(requested_steps "$steps" "$historical")
if [[ $historical == false && ${WINDING_REQUIRE_FLATBOI:-} == 1 ]]; then
    fail "the historical comparison requires explicit --historical-slim"
fi
reference=$(realpath -e -- "${reference:?missing --reference}")
external_output "$output"
[[ $output/ != "$reference/"* ]] || fail "output must be outside the CLI reference"
umask 077
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
head=$(git -C "$root" rev-parse HEAD)
check_archive "$head"
lock=$root/provenance/sources.lock.json
baseline=$(jq -er '.sources.cli.commit' "$lock")
reference_core=$(jq -er '.sources.cli_core.tree' "$lock")
[[ $(git -C "$reference" rev-parse "$baseline^{tree}") == "$(jq -er '.sources.cli.tree' "$lock")" ]] ||
    fail "CLI reference tree mismatch"
mkdir -p -- "$(dirname "$output")"
mkdir -- "$output"
repo=$tmp/candidate
git clone -q --local --shared --no-checkout -- "$reference" "$repo"
GIT_ALTERNATE_OBJECT_DIRECTORIES=$(git -C "$root" rev-parse --path-format=absolute --git-path objects)
GIT_AUTHOR_DATE=$(git -C "$root" show -s --format=%aI "$head")
GIT_COMMITTER_DATE=$(git -C "$root" show -s --format=%cI "$head")
export GIT_ALTERNATE_OBJECT_DIRECTORIES GIT_AUTHOR_DATE GIT_COMMITTER_DATE
export GIT_AUTHOR_NAME="Sprezzatura validation" GIT_COMMITTER_NAME="Sprezzatura validation"
export GIT_AUTHOR_EMAIL=validation@localhost GIT_COMMITTER_EMAIL=validation@localhost
export PYTHONDONTWRITEBYTECODE=1
exported=$(git -C "$repo" commit-tree "$cli_tree" -p "$baseline" -m "CLI tree from Sprezzatura $head")
git -C "$repo" checkout -q --detach "$exported"
[[ $(git -C "$repo" rev-parse 'HEAD^{tree}') == "$cli_tree" ]] || fail "temporary CLI tree mismatch"
digest=$(sha256sum < "$repo/tools/verify.py")
[[ ${digest%% *} == "$verifier_sha256" ]] || fail "historical verifier drift"
identity=$(jq -n --arg head "$head" --arg cli "$cli_tree" --arg core "$core_tree" \
    --arg ref "$reference_core" --arg exported "$exported" --arg base "$baseline" \
    --arg digest "$verifier_sha256" --arg archive "$archive" \
    '{monorepo:$head, archive:$archive, candidate_tree:$cli, candidate_core_tree:$core,
      reference_core_tree:$ref, temporary_cli_commit:$exported, baseline:$base, verifier_sha256:$digest}')
printf '%s\n' "$identity" > "$output/source.json"
args=(--reference-core-tree "$reference_core" --candidate-core-tree "$core_tree"
    --baseline "$baseline" --receipt "$output/receipt.json" --steps "$steps")
if [[ $historical == true ]]; then args+=(--historical-slim); fi
rc=0
(cd "$repo" && "${REFERENCE_PYTHON:-${PYTHON:-python3.12}}" tools/verify.py "${args[@]}") || rc=$?
unset GIT_ALTERNATE_OBJECT_DIRECTORIES
[[ $(git -C "$root" rev-parse HEAD) == "$head" ]] || fail "checkout changed during comparison"
check_archive "$head"
if [[ ! -f $output/receipt.json ]]; then
    if ((rc)); then exit "$rc"; fi
    fail "missing verification receipt"
fi
result=$(assess "$required" "$identity" < "$output/receipt.json")
printf '%s\n' "$result" | tee "$output/assessment.json"
if ((rc)); then exit "$rc"; fi
case $(jq -er .status <<< "$result") in
    PASS) exit 0 ;;
    INCONCLUSIVE) exit 2 ;;
    *) exit 1 ;;
esac
