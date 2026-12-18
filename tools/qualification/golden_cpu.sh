#!/usr/bin/env bash
# CPU preflight is native. Only explicit historical comparisons need the retired Python CLI.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/cli_archive.sh"

replay_profile() {
    local info=$1
    [[ -r $info ]] || info=/dev/null
    jq -Rs '
        ["avx","avx2","avx512bw","avx512cd","avx512dq","avx512f","avx512vl","fma"] as $required |
        [splits("\n\n") | select(test("\\S")) |
            [split("\n")[] | capture("^\\s*(?<key>model name|flags)\\s*:\\s*(?<value>.*?)\\s*$")] |
            from_entries] as $cpus |
        (if $cpus == [] then $required else
            [$cpus[] | $required - ((.flags // "") | [scan("\\S+")]) | .[]] | unique
         end) as $missing |
        {cpu_models: ([$cpus[] | .["model name"] // "unknown"] | unique),
         missing_skylakex_flags: $missing,
         openblas_coretype: (if $missing == [] then "SkylakeX" else null end)}
    ' < "$info"
}

check_cpu_receipt() {
    local graph
    graph=$(sha256sum < "$1/dependencies.json")
    jq -es --arg mode "$2" --arg archive "$archive" --arg graph "${graph%% *}" \
        --slurpfile recorded "$root/records/evidence/20261212-cpu.json" \
        --slurpfile fixture "$root/tests/fixtures/oracle/uv-2.1.1.json" \
        -f "$root/tools/qualification/golden_cpu.jq" "$1/receipt.json" >/dev/null ||
        fail "invalid historical CPU comparison"
}

if [[ ${BASH_SOURCE[0]} != "$0" ]]; then return; fi
case ${1:-} in
    --profile) [[ $# == 1 ]] || exit 64; replay_profile /proc/cpuinfo; exit ;;
    -h|--help)
        echo 'Usage: golden_cpu.sh --profile | --historical-unit-tests | --test-portable | --test-dependencies | [--portable|--recorded|--ci] --output NEW_DIRECTORY'
        exit ;;
esac
mode=()
output=
while (($#)); do
    case $1 in
        --output) output=${2:?missing output}; shift ;;
        --portable|--recorded|--ci|--historical-unit-tests|--test-portable|--test-dependencies)
            ((${#mode[@]} == 0)) || fail "select one comparison mode"
            mode=("$1") ;;
        *) fail "unknown argument: $1" ;;
    esac
    shift
done
case ${mode[0]:-} in
    --historical-unit-tests|--test-*) [[ -z $output ]] || fail "tests take no output directory" ;;
    *) external_output "$output" ;;
esac

umask 077
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
head=$(git -C "$root" rev-parse HEAD)
if [[ ${mode[0]:-} != --historical-unit-tests ]]; then check_archive "$head"; fi

# The original harness needs HEAD, an index and local P02 objects to reconstruct
# A1. Keep all generated trees in a private object store, including on failure.
repo=$tmp/reference
git init -q --template= "$repo"
git -C "$root" rev-parse --path-format=absolute --git-path objects > "$repo/.git/objects/info/alternates"
git -C "$repo" update-ref --no-deref HEAD "$archive"
git -C "$repo" read-tree "$archive"
paths=(components/{cli,core} provenance tools/{,ci/,qualification/,repo/}__init__.py
    tools/qualification/{golden_cpu,portable_cpu,verify_cli_import}.py
    tools/repo/sources.py tools/ci/check_slim_cuda.py
    records/evidence/20261212-cpu.json tests/fixtures/oracle/uv-2.1.1.json
    tests/unit/{cli_import,golden_cpu}_test.py tests/integration/{portable_cpu,installed_dependencies}.py)
git -C "$repo" archive "$archive" "${paths[@]}" | tar -xf - -C "$repo"
git -C "$repo" diff --quiet "$archive" -- "${paths[@]}" || fail "historical archive drift"
echo "Historical Python CLI and CPU controls: $archive" >&2
py=${SCIENCE_PYTHON:-${PYTHON:-python3.12}}
case ${mode[0]:-} in
    --historical-unit-tests)
        (cd "$repo" && "$py" -E -s -B -m unittest discover -v -s tests/unit -p '*_test.py') ;;
    --test-portable) "$py" -I -B "$repo/tests/integration/portable_cpu.py" ;;
    --test-dependencies) "$py" -I -B "$repo/tests/integration/installed_dependencies.py" ;;
    *)
        "$py" -I -B "$repo/tools/qualification/golden_cpu.py" "${mode[@]}" --output "$output"
        [[ $(git -C "$root" rev-parse HEAD) == "$head" ]] || fail "checkout changed during comparison"
        check_archive "$head"
        check_cpu_receipt "$output" "${mode[0]:-}" ;;
esac
