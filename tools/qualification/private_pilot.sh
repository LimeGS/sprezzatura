#!/usr/bin/env bash
# Collect private Linux CPU evidence. Only the Studio HTTPS check receives the tokens.
set -euo pipefail
set -C
umask 077
owner=${STUDIO_SMOKE_BEARER_TOKEN-}
other=${PILOT_OTHER_TOKEN-}
export -n owner other
unset "${!STUDIO_@}" PILOT_OTHER_TOKEN
export CUDA_VISIBLE_DEVICES='' SPREZZATURA_NVML=''
python=${PYTHON:-python3.12}
build=$(realpath -m -- "${2:-build/release}")
out=$(realpath -m -- "${1:-${TMPDIR:-/tmp}}")
cd -P "$(dirname "$0")/../.."
if [[ $out == "$PWD" || $out == "$PWD/"* ]]; then
    echo 'choose a fresh OUT outside the checkout' >&2
    exit 1
fi
if [[ -n ${1:-} ]]; then
    mkdir -- "$out"
else
    out=$(mktemp -d "$out/private-pilot-XXXXXXXX")
fi
head=$(git rev-parse HEAD)
report=$(jq -cn --arg head "$head" '{candidate:$head,scope:"private Linux CPU",checks:{},status:"NO-GO"}')
reason='pilot failed'
finish() {
    local code=1
    case $(jq -r .status <<< "$report") in
        GO) code=0 ;;
        BLOCKED) code=2 ;;
    esac
    jq --arg reason "$reason" 'if .status=="GO" then . else .reason=$reason end' <<< "$report" > "$out/result.json"
    jq -r --arg path "$out/result.json" '.status+" "+$path' <<< "$report"
    exit "$code"
}
trap finish EXIT
sha() { sha256sum < "$1" | cut -d' ' -f1; }
record() { report=$(jq -ce "$@" <<< "$report"); }
clean() {
    local current changes
    current=$(git rev-parse HEAD)
    changes=$(git status --porcelain)
    [[ $current == "$head" && -z $changes ]]
}
run() {
    local name=$1 log=$out/$1.log code=0 hash
    shift
    reason=$name
    "$@" > "$log" 2>&1 || code=$?
    hash=$(sha "$log")
    record --arg name "$name" --arg hash "$hash" --argjson code "$code" \
        '.checks[$name]={exit:$code,sha256:$hash}'
    ((code == 0))
}

reason='requires clean Linux checkout'
[[ $(uname -sm) == 'Linux x86_64' ]]
clean
reason='configure a Release CPU build from this checkout'
for setting in "CMAKE_HOME_DIRECTORY:INTERNAL=$PWD" CMAKE_BUILD_TYPE:STRING=Release \
    WF_CUDA:BOOL=OFF WF_CT:BOOL=ON WF_WORKFLOW:BOOL=ON; do
    grep -Fxq "$setting" "$build/CMakeCache.txt"
done
engine=$build/sprezzatura
sdk=$build/libsprezzatura.so
run build cmake --build "$build" --parallel 3 --target sprezzatura sprezzatura-mesh sprezzatura_sdk
binary=$(sha "$engine")
library=$(sha "$sdk")
record --arg engine "$binary" --arg sdk "$library" '.engine=$engine | .sdk=$sdk'
run queue "$python" python/sprezzatura/tests/sdk_commands_test.py
cd studio
run oidc .venv/bin/python -m pytest -q tests/integration/test_oidc_mcp.py tests/unit/test_settings.py tests/unit/test_oidc_roles.py
cd ..
export STUDIO_PILOT_POSTGRES=1
run web bash tools/ci/native_studio.sh "$engine"
run crop bash tests/scripts/native-real-crop.sh "$build" "$out/crop" 0
run restore "$python" -I studio/tools/check_docker_backup.py
for role in worker control preview; do
    run "$role" docker build --network=host --secret id=ca,src=/etc/ssl/certs/ca-certificates.crt \
        --build-context engine_src=. -f studio/deploy/Dockerfile --target "$role" --iidfile "$out/$role.id" studio
    image=$(< "$out/$role.id")
    [[ -n $image ]]
    record --arg role "$role" --arg image "$image" '.images[$role]=$image'
    if [[ $role == control ]]; then control=$image; fi
    probe='test "$(id -u)" = 10001; cat /app/engine.sha256'
    if [[ $role == worker ]]; then
        probe='test "$(id -u)" = 10001; cat /usr/share/doc/sprezzatura/engine.sha256; sha256sum /usr/local/bin/sprezzatura'
    fi
    run "$role-identity" docker run --rm --network=none --read-only --entrypoint /bin/sh "$image" -ec "$probe"
    mapfile -t lines < "$out/$role-identity.log"
    reason='inconsistent image identity'
    [[ ${lines[0]-} =~ ^[a-f0-9]{64}$ ]]
    if [[ $role == worker ]]; then
        container=${lines[0]}
        reason='worker executable digest mismatch'
        [[ ${#lines[@]} == 2 && ${lines[1]} == "$container  /usr/local/bin/sprezzatura" ]]
        record --arg pin "$container" '.container_engine=$pin'
    fi
    [[ ${lines[0]} == "$container" ]]
done
run contract docker run --rm --network=none --read-only "$control" python -I -c \
    'import json; from studio_api.routers.projects import native_catalog; print(json.dumps(native_catalog()))'
contract=$(jq -ers 'select(length==1) | .[0].contract_digest | select(type=="string" and length>0)' "$out/contract.log")
record --arg digest "$contract" '.contract=$digest'
reason='runtime changed'
[[ $(sha "$engine") == "$binary" && $(sha "$sdk") == "$library" ]]
reason='checkout changed'
clean
record '.local="PASS"'
if [[ -z ${PILOT_BACKUP:-} || -z ${PILOT_ORIGIN:-} || -z ${PILOT_PROJECT:-} ||
      -z ${PILOT_MANIFEST_SHA256:-} || -z $owner || -z $other ]]; then
    reason='private HTTPS, OIDC or backup unavailable'
    record '.status="BLOCKED"'
    exit 2
fi

reason='untrusted backup manifest'
archive=$(realpath -e -- "$PILOT_BACKUP")
manifest=$archive/manifest.json
[[ $(sha "$manifest") == "$PILOT_MANIFEST_SHA256" ]]
reason='deployed images differ'
jq -es --argjson candidate "$report" 'length==1 and (.[0].images |
    .api==$candidate.images.control and .scheduler==$candidate.images.control and
    .worker==$candidate.images.worker and .preview==$candidate.images.preview)' "$manifest" >/dev/null
run private-restore "$python" -I studio/tools/docker_backup.py restore-test "$archive"
reason='backup manifest changed'
[[ $(sha "$manifest") == "$PILOT_MANIFEST_SHA256" ]]
record --arg pin "$PILOT_MANIFEST_SHA256" '.manifest=$pin'
reason='deployment checks failed'
instance=$(STUDIO_SMOKE_BEARER_TOKEN="$owner" PILOT_OTHER_TOKEN="$other" \
    "$python" -I studio/tools/private_pilot.py "$manifest" "$out/contract.log" "$container")
[[ $instance =~ ^[a-f0-9]{64}$ ]]
reason='checkout changed during deployment checks'
clean
record --arg instance "$instance" --arg origin "$PILOT_ORIGIN" '.instance=$instance | .origin=$origin | .status="GO"'
