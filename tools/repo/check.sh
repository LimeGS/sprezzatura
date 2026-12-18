#!/usr/bin/env bash
# Plan and run isolated migration checks. A pilot pass has no release meaning.
set -euo pipefail
script=$(realpath -- "$0")
root=${script%/tools/repo/check.sh}
FAST=(
    sources source-tests source-counts oracle-unit oracle-history plan-test certificate sdk-unit package-unit cpu-package image
    notebooks native-profiles native-routes science-inventory ci-runner gpu-environment gpu-launcher
    cli-import golden-cpu matrix qualification catalog-test slim-replay slim-unit fibre-history
    studio-unit history sheet-replay docs-audit-test evidence remote-cpu opencode paths core-boundary operation-science
)
PARITY=(native oracle schwarz)

usage() {
    cat <<'EOF'
Usage: bash tools/repo/check.sh ACTION [OPTIONS]
Actions: doctor, affected, check-fast, parity, verify-pilot, baseline, commands
  --base REVISION                Compare tracked paths to REVISION (default HEAD)
  --binary PATH                  Use a prebuilt native solver
  --case ramp|coupled|constant   Select one exact case
  --core PATH                    Use a clean, independent frozen reference checkout
  --campaign PATH                Create a new directory outside this checkout
  --commands                     Print the command map without running checks
EOF
}

fail() {
    echo "check.sh: $*" >&2
    exit 2
}

affected() {
    local plan
    plan=$({
        git diff --name-only -z --end-of-options "$base" -- || exit
        git ls-files --others --exclude-standard -z
    } | jq -Rsc --args '
        def impact:
            if startswith("docs/") and (startswith("docs/migration/") | not) then empty
            elif startswith("components/core/") then "catalog","native","oracle"
            elif startswith("studio/") then "catalog","history","native"
            elif startswith("engine/") or startswith("apps/native/") then "native","oracle","schwarz"
            elif startswith("tests/fixtures/") then "native","oracle"
            else "catalog","history","native","oracle","schwarz" end;
        def suites:
            if startswith("components/core/") then "core","lean"
            elif startswith("studio/") then "studio"
            elif startswith("apps/native/worker") then "studio","lean"
            elif startswith("engine/include/") or startswith("engine/src/solvers/")
                or startswith("apps/native/") or startswith("tools/qualification/native_certificate")
                or startswith("tests/unit/native_certificate_test.cpp")
                or startswith(".github/workflows/lean-pilot.yml") then "lean"
            else empty end;
        split("\u0000") | map(select(length > 0)) | unique |
        {paths: ., suites: ([.[] | suites] | unique), release_checks: "NOT_RUN",
         pilot_checks: (reduce (.[] | impact) as $job ($ARGS.positional;
             if index($job) then . else . + [$job] end))}
    ' -- "${FAST[@]}")
    printf '%s\n' "$plan"
}

doctor() {
    local tools=() name version libc system
    for name in cmake c++ git uv node npm lake docker nvidia-smi nvcc; do
        tools+=("$name" "$(type -P "$name" || :)")
    done
    version=$("$py" --version 2>/dev/null || :)
    system="$(uname -s)-$(uname -r)-$(uname -m)"
    libc=$(getconf GNU_LIBC_VERSION 2>/dev/null || :)
    if [[ -n $libc ]]; then system+="-with-${libc// /}"; fi
    jq -nc --arg platform "$system" --arg machine "$(uname -m)" --arg python "${version#Python }" \
        --argjson cpu_count "$(getconf _NPROCESSORS_ONLN)" \
        --argjson disk_free "$(df -Pk . | awk 'END {print $4}')" --args '
        $ARGS.positional as $t |
        {$platform, $machine, python: (if $python == "" then null else $python end),
         tools: (reduce range(0; $t|length; 2) as $i ({};
             .[$t[$i]] = (if $t[$i+1] == "" then null else $t[$i+1] end))),
         $cpu_count, disk_free: ($disk_free * 1024), capability_only: true}
    ' -- "${tools[@]}"
}

# Both the command map and the runner use these exact argument vectors.
command_for() {
    local solver=${binary:-"$root/build/pilot/sprezzatura-native"}
    case $1 in
        sources) cmd=(env "PYTHON=$py" bash tools/repo/sources.sh) ;;
        source-tests) cmd=(env "PYTHON=$py" bash tests/unit/sources_test.sh) ;;
        source-counts) cmd=(env "PYTHON=$py" bash tests/unit/source_counts_test.sh) ;;
        oracle-unit) cmd=(bash tools/oracles/run.sh oracle_test) ;;
        oracle-history) cmd=(bash tools/oracles/replay_test.sh build/oracles/oracle build/oracles/oracle_test) ;;
        plan-test) cmd=(bash tests/unit/plan_test.sh) ;;
        evidence) cmd=(make -f tools/qualification/evidence.mk test) ;;
        remote-cpu) cmd=(bash tests/unit/remote_cpu_test.sh) ;;
        opencode) cmd=(bash tests/unit/opencode_test.sh) ;;
        paths) cmd=(bash tests/unit/paths_test.sh "$py") ;;
        core-boundary) cmd=(bash tests/unit/core_boundary_test.sh "$py") ;;
        operation-science) cmd=(bash tests/unit/operation_science_test.sh "$py") ;;
        cli-import) cmd=(bash tests/unit/cli_import_test.sh) ;;
        golden-cpu) cmd=(bash tests/unit/golden_cpu_test.sh "$py") ;;
        matrix) cmd=(make -f tools/qualification/matrix.mk test "PYTHON=$py") ;;
        qualification) cmd=(env "PYTHON=$py" bash tests/unit/qualification_test.sh) ;;
        catalog-test) cmd=(bash tests/unit/catalog_test.sh "$py") ;;
        slim-replay) cmd=(bash tests/unit/slim_replay_test.sh) ;;
        slim-unit) cmd=(bash tools/ci/replay_slim.sh unit "$py") ;;
        fibre-history) cmd=(bash tests/unit/fibre_history_test.sh) ;;
        science-inventory) cmd=(make -f tools/repo/science_inventory.mk test "PYTHON=$py") ;;
        certificate) cmd=(make -f tools/qualification/native_certificate.mk test) ;;
        sdk-unit) cmd=("$py" -m unittest discover -s python/sprezzatura/tests -p '*_test.py') ;;
        package-unit) cmd=(bash tests/unit/package_test.sh) ;;
        cpu-package) cmd=(bash tests/unit/cpu_package_test.sh) ;;
        image) cmd=(bash tests/unit/image_test.sh) ;;
        notebooks) cmd=(bash tests/unit/notebooks_test.sh) ;;
        native-profiles) cmd=(bash tests/unit/native_profiles_test.sh) ;;
        native-routes) cmd=(make -f tools/qualification/native_routes.mk test) ;;
        ci-runner) cmd=(bash tests/unit/ci_runner_test.sh "$py") ;;
        gpu-environment) cmd=(bash tests/unit/gpu_environment_test.sh "$py") ;;
        gpu-launcher) cmd=(bash tests/unit/gpu_launcher_test.sh "$py") ;;
        studio-unit) cmd=("$py" -m unittest discover -s studio/tests/standalone) ;;
        history) cmd=("$py" studio/tools/studio_matrix.py) ;;
        host) cmd=("$py" studio/tools/studio_matrix.py --host) ;;
        sheet-replay) cmd=(make --no-print-directory test-sheet-replay) ;;
        docs-audit-test) cmd=(make docs-audit-test) ;;
        catalog) cmd=(env "PYTHON=$py" bash tools/repo/catalog.sh --check) ;;
        native) cmd=(bash tests/scripts/native.sh build/pilot ${binary:+"$binary"}) ;;
        schwarz)
            if [[ -n $core ]]; then
                cmd=(bash tools/oracles/run.sh schwarz_oracle "$solver" --core "$core")
            else
                cmd=(bash tools/oracles/run.sh schwarz_oracle "$solver")
            fi ;;
        oracle|reference)
            if [[ $1 == reference ]]; then
                cmd=(bash tools/oracles/run.sh oracle --core "$core")
            elif [[ -n $core ]]; then
                cmd=(bash tools/oracles/run.sh oracle --native "$solver" --core "$core")
            else
                cmd=(bash tools/oracles/run.sh oracle --native "$solver")
            fi
            if [[ -n $selection ]]; then cmd+=(--case "$selection"); fi ;;
        *) fail "unknown job: $1" ;;
    esac
}

action= base=HEAD binary= core= selection= campaign= show_commands=false
while (($#)); do
    case $1 in
        -h|--help) usage; exit ;;
        --commands) show_commands=true ;;
        --base|--binary|--core|--case|--campaign|--base=*|--binary=*|--core=*|--case=*|--campaign=*)
            option=${1%%=*}
            if [[ $1 == *=* ]]; then
                value=${1#*=}
            else
                shift
                [[ $# -gt 0 && $1 != -* ]] || fail "$option requires an argument"
                value=$1
            fi
            [[ -n $value ]] || fail "$option requires an argument"
            case $option in
                --base) base=$value ;;
                --binary) binary=$value ;;
                --core) core=$value ;;
                --campaign) campaign=$value ;;
                --case)
                    case $value in
                        ramp|coupled|constant) selection=$value ;;
                        *) fail "invalid case: $value" ;;
                    esac ;;
            esac ;;
        *)
            [[ -z $action ]] || fail "unexpected argument: $1"
            action=$1 ;;
    esac
    shift
done
if [[ -z $action && $show_commands == true ]]; then action=commands; fi
py=${PYTHON:-python3.12}
py=$(type -P "$py" || printf '%s' "$py")
if [[ $py == */* && $py != /* ]]; then py=$PWD/$py; fi
export ORACLE_PYTHON="$py"
case $action in
    doctor) cd "$root"; doctor; exit ;;
    affected) cd "$root"; affected; exit ;;
    check-fast) jobs=("${FAST[@]}") ;;
    parity) jobs=("${PARITY[@]}") ;;
    verify-pilot) jobs=("${FAST[@]}" catalog "${PARITY[@]}") ;;
    baseline)
        [[ -n $core && ( -n $campaign || $show_commands == true ) ]] ||
            fail "baseline requires --core and a new --campaign"
        jobs=(reference) ;;
    commands)
        show_commands=true
        jobs=("${FAST[@]}" host catalog "${PARITY[@]}")
        if [[ -n $core ]]; then jobs+=(reference); fi ;;
    *) usage >&2; exit 2 ;;
esac
if [[ $show_commands == true ]]; then
    for job in "${jobs[@]}"; do
        command_for "$job"
        jq -nc --arg job "$job" --args '{($job): $ARGS.positional}' -- "${cmd[@]}"
    done | jq -sc add
    exit
fi

if [[ -n $campaign ]]; then
    campaign=$(realpath -m -- "$campaign")
    [[ $campaign != "$root" && $campaign != "$root/"* ]] || fail "campaign must be outside checkout"
    mkdir -- "$campaign"
fi
cd "$root"
head=$(git rev-parse HEAD)
mkdir -p build
work=$(mktemp -d "$root/build/check.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
TIMEFORMAT=%R
run_check() {
    local job=$1 file=$work/$1
    command_for "$job"
    code=0
    { time PYTHONDONTWRITEBYTECODE=1 "${cmd[@]}" >"$file.out" 2>"$file.err"; } \
        2>"$file.time" || code=$?
    elapsed=$(<"$file.time")
    # Bash prints a signal diagnostic before the timing and encodes the signal as 128+N.
    if [[ $elapsed == *$'\n'* && $code -gt 128 ]]; then code=$((128 - code)); fi
    elapsed=${elapsed##*$'\n'}
    jq -nc --arg check "$job" --argjson duration "${elapsed/,/.}" --argjson exit "$code" \
        --rawfile output "$file.out" --rawfile errors "$file.err" --args '
        {$check, command: $ARGS.positional, $duration, $exit,
         status: (if $exit == 0 then "PASS" else "FAIL" end), $output, $errors}
    ' -- "${cmd[@]}" >"$file.json"
}

run_group() {
    local job group
    for job in "${jobs[@]}"; do
        # paths uses both the source checker and the qualification build.
        case $job in
            plan-test) group=fixture ;;
            sources|source-tests|source-counts|science-inventory|qualification|paths|core-boundary|catalog) group=1 ;;
            package-unit|cpu-package|image|notebooks|ci-runner|gpu-environment|gpu-launcher) group=2 ;;
            matrix|catalog-test|docs-audit-test|evidence) group=3 ;;
            *) group=4 ;;
        esac
        if [[ $1 != all && $1 != "$group" ]]; then continue; fi
        if [[ $1 != all ]]; then echo "Checking $job" >&2; fi
        run_check "$job"
        if ((code)); then break; fi
    done
}

if [[ ${SPREZZATURA_PARALLEL_CHECKS:-} == 1 && ($action == check-fast || $action == verify-pilot) ]]; then
    # The plan fixture runs its own four mock groups.
    run_group fixture
    pids=()
    for group in 1 2 3 4; do
        run_group "$group" &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    ((failed == 0)) || exit 1
else
    run_group all
fi
# Preserve the serial receipt order and stop at the first failed check.
for job in "${jobs[@]}"; do
    cat "$work/$job.json" >>"$work/rows"
    code=$(jq -er '.exit' "$work/$job.json")
    if ((code)); then break; fi
done
status=$(git status --porcelain)
platform=$(doctor)
verifier=$(sha256sum <"$script")
jq -csS --arg candidate "$head" --arg dirty "${status:+true}" --argjson platform "$platform" \
    --arg reference "${core:-exact only}" --arg verifier "${verifier%% *}" '
    {scope:"pilot only", status: .[-1].status, $candidate, dirty: ($dirty == "true"),
     $platform, $reference, $verifier, results: .}
' "$work/rows" >"$work/result.json"
if [[ -n $campaign ]]; then
    (
        cd "$campaign"
        set -C
        [[ ! -e result.json && ! -L result.json && ! -e SHA256 && ! -L SHA256 ]] ||
            fail "campaign receipt already exists"
        cat "$work/result.json" >result.json
        sha256sum result.json >SHA256
    )
fi
cat "$work/result.json"
exit "$((code != 0))"
