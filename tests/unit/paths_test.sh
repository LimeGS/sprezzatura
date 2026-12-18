#!/usr/bin/env bash
# Verify guide links, build inputs, workflow paths and the scripts in both plans.
set -eu
cd "$(dirname "$0")/../.."
source tests/unit/ci_test_helpers.sh
export LC_ALL=C
shopt -s globstar nullglob dotglob

fail() { echo "$*" >&2; exit 1; }

if [[ -f tools/repo/check.sh ]]; then
    bash tools/repo/check.sh commands | jq -er '
        to_entries[] | .key as $key | .value[] |
        select(test("^(tools|tests|engine)/")) | [$key, .] | @tsv
    ' > "$work/commands"
else
    # The previous checker has no command-list CLI. Read its literal script arguments.
    awk -F'"' '
        /^def commands\(/ { active=1; next }
        active && /^    }/ { exit }
        active && /^        "[^"]+":/ { job=$2 }
        active { for (i=2; i<=NF; i+=2)
            if ($i ~ /^(tools|tests|engine)\//) print job "\t" $i }
    ' tools/repo/check.py > "$work/commands"
fi
[[ -s $work/commands ]] || fail 'empty checker command list'
while IFS=$'\t' read -r key arg; do
    [[ -e $arg ]] || fail "check.commands()[$key]: missing $arg"
done < "$work/commands"

if [[ -f tools/qualification/qualification.sh ]]; then
    qualification=(bash tools/qualification/qualification.sh)
else
    qualification=("$python" -B tools/qualification/qualification.py)
fi
"${qualification[@]}" qualify --plan > "$work/plan"
jq -er '.plan[] | select(.name | test("^(sdk-rollback|field-.+|slim-host)$")) |
    [.name, .argv[-1]] | @tsv' "$work/plan" > "$work/suites"
while IFS=$'\t' read -r key script; do
    [[ -f $script ]] || fail "FIELD_SUITES[$key]: missing $script"
done < "$work/suites"

if [[ -f tools/repo/sources.sh ]]; then
    bash tools/repo/sources.sh --core-files > "$work/core"
else
    pin=$(jq -er '.active_trees.core' provenance/import.json)
    [[ $(git rev-parse 2a158bd47a8ef9ac188b89c1467e47cd8d433306:components/core) == "$pin" ]]
    git ls-tree -r "$pin" | grep -v '\.py$' > "$work/retained"
    git ls-tree -r HEAD:components/core > "$work/live"
    diff -u "$work/retained" "$work/live"
    git ls-tree -r --name-only "$pin" | grep '\.py$' > "$work/core"
fi
declare -A archived=() tracked=() dirs=()
while IFS= read -r path; do
    path=components/core/${path#components/core/}
    archived[$path]=1
    archived[${path%/*}]=1
done < "$work/core"
[[ ${archived[components/core/src/field_store.py]:-} ]] || fail 'missing field_store.py'
git ls-files -z > "$work/tracked"
while IFS= read -r -d '' path; do
    tracked[$path]=1
    while [[ $path == */* ]]; do
        path=${path%/*}
        [[ ! ${dirs[$path]:-} ]] || break
        dirs[$path]=1
    done
done < "$work/tracked"

missing=()
guide='///[[:space:]]*Guide:[[:space:]]*([^[:space:]]+)'
for header in engine/include/wf/*.hpp; do
    number=0
    while IFS= read -r line || [[ -n $line ]]; do
        ((++number))
        if [[ $line =~ $guide && ! -f ${BASH_REMATCH[1]} ]]; then
            missing+=("$header:$number: ${BASH_REMATCH[1]}")
        fi
    done < "$header"
done

prefix='engine|apps|python|providers|components|lean-verification|studio|tests|tools|docs|records|benchmarks|deploy|fixtures|schemas|notebooks|provenance|\.github'
anchor='\$\{PROJECT_SOURCE_DIR\}/|\$\{CMAKE_SOURCE_DIR\}/|\$GITHUB_WORKSPACE/|\$\{GITHUB_WORKSPACE\}/|\$\{\{ github\.workspace \}\}/'
boundary="^|[[:space:]\"'\`(=,:;@]|$anchor"
reference="($boundary)((\.\./)*($prefix)/[A-Za-z0-9_.+-]+(/[A-Za-z0-9_.+-]+)*)"
cd_pattern='(^|[^[:alnum:]_])cd[[:space:]]+([A-Za-z0-9_./+-]+)'

# Resolve relative references lexically, including paths to archived files.
resolve() {
    local IFS=/ part
    local -a parts stack=()
    read -ra parts <<< "${1:+$1/}$2"
    for part in "${parts[@]}"; do
        case $part in
            ''|.) continue ;;
            ..)
                if (( ${#stack[@]} )) && [[ ${stack[-1]} != .. ]]; then
                    unset 'stack[-1]'
                    continue
                fi ;;
        esac
        stack+=("$part")
    done
    resolved=${stack[*]:-.}
}

scan() {
    local file=$1 workflow=0 prepared=0 job='' step='' subshell='' steps=0 run=-1
    local line stripped indent number=0 base cd_path rest match before cand resolved
    if [[ $file == .github/workflows/* ]]; then workflow=1; fi
    while IFS= read -r line || [[ -n $line ]]; do
        ((++number))
        stripped=${line#"${line%%[![:space:]]*}"}
        [[ $stripped && $stripped != '#'* ]] || continue
        cd_path=''
        base=''
        if (( workflow )); then
            indent=$((${#line} - ${#stripped}))
            if [[ $indent == 2 && $stripped =~ ^[[:alnum:]_-]+:$ ]]; then
                job='' step='' subshell='' steps=0 run=-1 prepared=0
            elif [[ $indent == 4 && $stripped == steps: ]]; then
                steps=1
            elif [[ $steps == 1 && $indent == 6 && $stripped == '- '* ]]; then
                step='' subshell='' run=-1
            fi
            if [[ $stripped =~ ^working-directory:[[:space:]]*([^[:space:]]+) ]]; then
                if (( steps )); then step=${BASH_REMATCH[1]}; else job=${BASH_REMATCH[1]}; fi
            fi
            if (( indent <= run )) && [[ $stripped != '|'* && $stripped != '>'* ]]; then
                run=-1 subshell=''
            fi
            if [[ $stripped =~ ^(-[[:space:]]+)?run: ]]; then run=$indent subshell=''; fi
            if [[ $stripped =~ $cd_pattern ]]; then
                cd_path=${BASH_REMATCH[2]}
                if (( run >= 0 )) && [[ $stripped == *'('* ]]; then subshell=$cd_path; fi
            fi
            base=${subshell:-${step:-$job}}
            if [[ $stripped == *')'* ]]; then subshell=''; fi
            case $stripped in
                'make core-reference'|'make core-reference '*|\
                'python -I ../../tools/repo/sources.py --prepare-core'|\
                'bash ../../tools/repo/sources.sh --prepare-core') prepared=1 ;;
            esac
        fi
        if [[ $file == */Dockerfile && $stripped != 'COPY '* && $stripped != 'ADD '* ]]; then continue; fi
        rest=$line
        while [[ $rest =~ $reference ]]; do
            match=${BASH_REMATCH[0]} before=${BASH_REMATCH[1]} cand=${BASH_REMATCH[2]}
            rest=${rest#*"$match"}
            if [[ $file == */Dockerfile && $rest =~ ^[[:space:]]*$ ]]; then break; fi
            while [[ $cand == *. ]]; do cand=${cand%.}; done
            resolved=$cand
            if [[ $cand == ../* || ( $base && $before != */ && $stripped != working-directory:* && $cand != "$cd_path" ) ]]; then
                resolve "$base" "$cand"
            fi
            case $resolved in
                build/docs|build/site|docs/reference|*/.venv/*|*/dist/*|*/node_modules/*|studio/deploy/candidate/*) continue ;;
            esac
            if [[ $workflow == 1 && ${archived[$resolved]:-} && ! ${dirs[$resolved]:-} ]]; then
                if (( ! prepared )); then echo "$file:$number: prepare Core first" >&2; return 1; fi
            elif [[ ! ${tracked[$resolved]:-} && ! ${dirs[$resolved]:-} && ! -e $resolved ]]; then
                missing+=("$file:$number: $cand -> $resolved")
            fi
        done
    done < "${2:-$file}"
}

# Move the actual axiom audit before recovery without modifying the workflow.
lean=.github/workflows/lean-pilot.yml
awk '/scripts\/check_axioms\.py/ { audit=$0; next }
     /--prepare-core|make core-reference/ && !prepare { prepare=NR }
     { lines[NR]=$0 }
     END {
         if (!audit || !prepare) exit 1
         for (i=1; i<=NR; i++) {
             if (i==prepare) print audit
             if (i in lines) print lines[i]
         }
     }' "$lean" > "$work/reordered"
expect 1 'prepare Core first' scan "$lean" "$work/reordered"
grep -Eq 'lean-pilot.yml:[0-9]+: prepare Core first' "$work/stderr"

for file in Makefile CMakeLists.txt apps/native/Dockerfile .github/actions/runner-guard/action.yml \
    .github/workflows/*.y*ml {engine,apps}/**/CMakeLists.txt {engine,apps}/**/*.cmake; do
    [[ -f $file ]] || continue
    scan "$file"
done
if (( ${#missing[@]} )); then
    printf '%s\n' "${missing[@]}" >&2
    exit 1
fi
