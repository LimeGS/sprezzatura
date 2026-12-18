#!/usr/bin/env bash
# CPU preflight is native. Only explicit historical comparisons need the retired Python CLI.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/cli_archive.sh"
probe_archive=b2fd36dc8a1ecc0592647b7349c203a0ff1da8dd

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

export_files() {
    local revision=$1
    shift
    git -C "$repo" restore --staged --source="$revision" -- "$@"
    git -C "$repo" archive "$revision" -- "$@" | tar -xf - -C "$repo"
    git -C "$repo" diff --quiet -- "$@" || fail "historical archive drift: $revision"
}

export_tests() {
    local -a inputs=(provenance/{active.lock,import,sources.lock}.json
        tools/{,qualification/,repo/}__init__.py tools/repo/sources.py
        tools/qualification/{golden_cpu,portable_cpu,verify_cli_import}.py
        records/evidence/20261212-cpu.json tests/fixtures/oracle/uv-2.1.1.json)
    case $1 in
        --historical-unit-tests) inputs+=(tests/unit/{cli_import,golden_cpu}_test.py) ;;
        --test-portable)
            inputs+=(tests/integration/portable_cpu.py)
            export_files "$archive" components/cli/tools/verify.py ;;
        --test-dependencies)
            inputs+=(tests/integration/installed_dependencies.py tools/ci/{__init__,check_slim_cuda}.py)
            # Keep the five comparison files off sys.path. The installed wheel must supply the adapter.
            export_files "$archive" components/cli/src/winding_field/flattening/{native_charts.py,native_global.py,slim_cuda.py,slim_cuda.cu,_cudss.py} ;;
        *) fail "unknown historical test" ;;
    esac
    export_files "$probe_archive" "${inputs[@]}"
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
py=${SCIENCE_PYTHON:-${PYTHON:-python3.12}}
case ${mode[0]:-} in
    --historical-unit-tests|--test-*)
        echo "Historical Python tests: $probe_archive; retired CLI reference: $archive" >&2
        export_tests "${mode[0]}" ;;
    *)
        echo "Historical Python CLI and CPU comparison: $archive" >&2
        export_files "$archive" components/{cli,core} provenance tools/{,qualification/,repo/}__init__.py \
            tools/qualification/{golden_cpu,portable_cpu,verify_cli_import}.py tools/repo/sources.py \
            records/evidence/20261212-cpu.json tests/fixtures/oracle/uv-2.1.1.json ;;
esac
case ${mode[0]:-} in
    --historical-unit-tests)
        (cd "$repo" && "$py" -E -s -B -m unittest discover -v -s tests/unit -p '*_test.py') ;;
    --test-portable) "$py" -I -B "$repo/tests/integration/portable_cpu.py" -v ;;
    --test-dependencies) "$py" -I -B "$repo/tests/integration/installed_dependencies.py" -v ;;
    *)
        "$py" -I -B "$repo/tools/qualification/golden_cpu.py" "${mode[@]}" --output "$output"
        [[ $(git -C "$root" rev-parse HEAD) == "$head" ]] || fail "checkout changed during comparison"
        check_archive "$head"
        check_cpu_receipt "$output" "${mode[0]:-}" ;;
esac
