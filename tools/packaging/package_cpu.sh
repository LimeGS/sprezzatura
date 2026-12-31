#!/usr/bin/env bash
# Assemble an isolated Linux CPU pilot from a tested bare CPU profile.
set -euo pipefail
shopt -s inherit_errexit nullglob
unset TAR_OPTIONS GZIP
export LC_ALL=C
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
sha() { sha256sum < "$1" | cut -d' ' -f1; }
fail() { echo "$*" >&2; exit 1; }

generation() {
    local name
    name=$(<"$1/CURRENT")
    [[ $name =~ ^[0-9a-f]{64}$ && $(stat -c%s "$1/CURRENT") == 64 ]] ||
        fail 'invalid CPU checkpoint pointer'
    [[ $(sha "$1/$name") == "$name" ]] || fail 'CPU checkpoint checksum mismatch'
    printf '%s\n' "$name"
}

assemble() {
    local tree version expected name wheel wheels
    [[ $output != "$root" && $output != "$root/"* ]] || fail 'choose output outside checkout'
    git status --porcelain -- CMakeLists.txt engine apps/native python/sprezzatura > "$work/status"
    [[ ! -s $work/status ]] || fail 'native and SDK build inputs must be clean'
    head=$(git rev-parse HEAD)
    [[ ${GITHUB_SHA-$head} == "$head" ]] || fail 'unexpected checkout'
    tree=$(git rev-parse "$head:python/sprezzatura")
    version=$(git show "$tree:pyproject.toml" | sed -n 's/^version = "\([^"]*\)"$/\1/p')
    cp -- "$profile/summary.json" "$work/summary.json"
    git show "$head:tests/fixtures/oracle/coupled.rows" > "$work/coupled.rows"
    # Require jq with decimal literal preservation: 66.0 is not an integer receipt.
    [[ $(jq -n '66.0') == 66.0 ]] || fail 'jq 1.7 with decimal support is required'
    jq -es --arg head "$head" --arg tree "$tree" --arg version "$version" \
        --arg fixture "$(sha "$work/coupled.rows")" '
        def digest: type=="string" and test("^[a-f0-9]{64}\\z");
        length == 1 and (.[0] |
          .candidate==$head and .status=="PASS" and .profile=="sdk-cpu" and
          .version==$version and .source_tree==$tree and
          .native_sha256==.bare_runtime.binary_sha256 and
          (.bare_runtime |
            .oracle.status=="PASS" and .case=="coupled" and .input_sha256==$fixture and
            .blocks==3 and .paused_at==2 and .target==128 and
            (.iterations | type=="number" and .>2 and .<=128 and (tostring|test("^[0-9]+$"))) and
            (.problem_sha256|digest) and (.generation_sha256|digest)))' \
        "$work/summary.json" >/dev/null || fail 'require a passing standalone CPU profile for HEAD'
    wheels=("$profile"/dist/*.whl)
    [[ ${#wheels[@]} == 1 ]] || fail 'expected one SDK wheel'
    wheel=${wheels[0]##*/}
    expected=$(jq -er --arg file "$wheel" '.artifacts[$file].sha256' "$work/summary.json")
    bash tools/packaging/wheel_record.sh sdk "${wheels[0]}" "$tree" "$expected" "$version" "$work/payload" >/dev/null
    mv "$work/"{summary.json,coupled.rows} "$work/payload/"
    cd "$work/payload"
    for name in sprezzatura-native libwf_solver.so libwf_ct.so; do
        case $name in
            sprezzatura-native) expected=$(jq -er .native_sha256 summary.json) ;;
            libwf_solver.so) expected=$(jq -er .solver_library_sha256 summary.json) ;;
            libwf_ct.so) expected=$ct ;;
        esac
        cp -- "$build/$name" "$name"
        [[ -s $name && $(sha "$name") == "$expected" ]] || fail "$name differs from the tested build"
    done
    local files=(summary.json coupled.rows "$wheel" sprezzatura-native libwf_solver.so libwf_ct.so)
    sha256sum -- "${files[@]}" > SHA256SUMS
    chmod 644 "${files[@]}" SHA256SUMS
    chmod 755 sprezzatura-native
    [[ $(git -C "$root" rev-parse HEAD) == "$head" ]] || fail 'changed revision'
    mkdir -p -- "$(dirname "$output")"
    mkdir -- "$output"
    archive=$output/sprezzatura-cpu-pilot-$head.tar
    tar --format=ustar --mtime=@0 --owner=0 --group=0 -cf "$archive" "${files[@]}" SHA256SUMS
}

check_plans() {
    jq -en --slurpfile doctor doctor.json --slurpfile sdk sdk.json \
        --slurpfile native plan.json --slurpfile profile summary.json '
        all([$doctor,$sdk,$native,$profile][]; length==1 and (.[0]|type=="object"))
        and $doctor[0].binary_sha256==$profile[0].native_sha256 and $doctor[0].shared_solver=="PASS"
        and $sdk==$native and $sdk[0].problem_sha256==$profile[0].bare_runtime.problem_sha256' >/dev/null
}

recovery_receipt() {
    local wheel_digest report_digest archive_digest
    wheel_digest=$(sha "$2") || return 1
    report_digest=$(sha resumed.json) || return 1
    archive_digest=$(sha "$archive") || return 1
    # Match the SDK's one-ULP allowance for the rounded binary64 ratio.
    jq -en --slurpfile result resumed.json --slurpfile profile summary.json \
        --arg stopped "$1" --arg wheel "$wheel_digest" \
        --arg report "$report_digest" --arg archive "$archive_digest" '
        $profile[0] as $p | $result[0] |
        if ($profile|length)==1 and ($result|length)==1 and .converged==true
           and .iterations==$p.bare_runtime.iterations and .problem_sha256==$p.bare_runtime.problem_sha256
           and .physical_review=="unassessed" and .rtol==1e-12
           and (.relative_residual|type=="number" and isfinite and .>=0 and .<=1.0000000000000002e-12)
        then {status:"PASS",candidate:$p.candidate,binary_sha256:$p.native_sha256,
              wheel_sha256:$wheel,problem_sha256,paused_at:2,paused_generation_sha256:$stopped,
              iterations,generation_sha256:$p.bare_runtime.generation_sha256,report_sha256:$report,
              relative_residual,physical_review,archive_sha256:$archive}
        else error("CPU recovery differs from tested profile") end'
}

recover() {
    local stopped final
    local -a wheel
    mkdir "$work/unpacked"
    cd "$work/unpacked"
    tar -xf "$archive"
    sha256sum --check --strict SHA256SUMS >&2
    jq -e --arg head "$(git -C "$root" rev-parse HEAD)" '.candidate==$head' summary.json >/dev/null
    "$py" -I -m venv env
    local -a clean=(env -i HOME="$PWD" PATH="$PWD:/usr/bin:/bin" PIP_CONFIG_FILE=/dev/null)
    local -a sdk=("${clean[@]}" env/bin/sprezzatura-sdk --executable "$PWD/sprezzatura-native")
    wheel=( *.whl )
    "${clean[@]}" env/bin/python -I -m pip install --no-index --no-deps --no-cache-dir "${wheel[0]}" >&2
    "${sdk[@]}" doctor --library "$PWD/libwf_solver.so" > doctor.json
    "${sdk[@]}" --block-size 4 plan coupled.rows > sdk.json
    native() { "${clean[@]}" ./sprezzatura-native --block-size 4 "$1" coupled.rows "${@:2}"; }
    native plan > plan.json
    check_plans
    native solve stopped 2 > paused.json
    stopped=$(generation stopped)
    cp -R stopped restored
    jq -es 'length==1 and .[0].iterations==2 and .[0].converged==false' paused.json >/dev/null
    check_paused() {
        local code=0
        [[ $(generation "$1") == "$stopped" ]]
        native verify "$1" > verify.json || code=$?
        [[ $code == 2 ]]
        cmp paused.json verify.json
    }
    check_paused restored
    native resume-to restored 128 > resumed.json
    native verify restored | cmp - resumed.json
    native solve continuous 128 | cmp - resumed.json
    final=$(jq -er '.bare_runtime.generation_sha256' summary.json)
    [[ $(generation restored) == "$final" && $(generation continuous) == "$final" ]]
    check_paused stopped
    recovery_receipt "$stopped" "${wheel[0]}" > "$work/recovery.json"
    (set -C; cat "$work/recovery.json" > "$output/recovery.json")
    cat "$output/recovery.json"
    sha256sum "$archive"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    while (( $# )); do
        case $1 in
            --build) build=$(realpath -e -- "$2") ;;
            --profile) profile=$(realpath -e -- "$2") ;;
            --ct-sha256) ct=$2 ;;
            --output) [[ ! -L $2 ]]; output=$(realpath -m -- "$2") ;;
            *) fail 'expected --build DIR --profile DIR --ct-sha256 HASH --output NEW_DIR' ;;
        esac
        shift 2
    done
    : "${build:?}" "${profile:?}" "${ct:?}" "${output:?}"
    py=$(command -v "${PYTHON:-python3.12}")
    if [[ $py != /* ]]; then py=$PWD/$py; fi
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    cd "$root"
    assemble
    recover
fi
