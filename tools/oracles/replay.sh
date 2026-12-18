#!/usr/bin/env bash
# Explicit offline recovery. Never source this script from the native launchers.
set -euo pipefail
readonly pin=666a4cb7ee12f948e6507d7556e330d719bf91f1
readonly core=2a158bd47a8ef9ac188b89c1467e47cd8d433306
readonly cli=d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2
root=$(cd "$(dirname "$0")/../.." && pwd -P)
repo=${ORACLE_HISTORY-"$root"}
mode=${1-}
case "$mode" in
    oracle|schwarz_oracle|amg_oracle|tiles_oracle) ;;
    unit|tiles_readers) [[ $# == 1 ]] || exit 2 ;;
    export) [[ $# == 2 ]] || exit 2 ;;
    *) echo "usage: replay.sh oracle|schwarz_oracle|amg_oracle|tiles_oracle [args] | unit | tiles_readers | export NEW_DIRECTORY" >&2; exit 2 ;;
esac
shift
unset GIT_DIR GIT_WORK_TREE GIT_COMMON_DIR GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES
export GIT_NO_REPLACE_OBJECTS=1 GIT_NO_LAZY_FETCH=1 GIT_ALLOW_PROTOCOL= CUDA_VISIBLE_DEVICES=
[[ -n "$repo" && -d "$repo" ]] || exit 1
history_git() { git -C "$repo" "$@"; }
prefix=$(history_git rev-parse --show-prefix)
[[ -z "$prefix" ]] || { echo "ORACLE_HISTORY must name a repository root" >&2; exit 1; }
history_git cat-file -e "$pin^{commit}"
work=$(mktemp -d "${TMPDIR:-/tmp}/oracle-history.XXXXXXXX")
work=$(cd "$work" && pwd -P)
trap 'rm -rf -- "$work"' EXIT
restore() {
    local revision=$1 file oid actual
    shift
    for file do
        mkdir -p "$work/${file%/*}"
        oid=$(history_git rev-parse --verify "$revision:$file")
        history_git cat-file blob "$oid" >"$work/$file"
        actual=$(history_git hash-object --no-filters "$work/$file")
        [[ "$actual" == "$oid" ]] || { echo "corrupt historical object: $file" >&2; exit 1; }
    done
}
restore "$pin" tools/__init__.py tools/oracles/{__init__,oracle,schwarz_oracle,amg_oracle,tiles_oracle}.py \
    tests/fixtures/oracle/{constant,ramp,coupled}.{json,rows}
if [[ "$mode" == amg_oracle || "$mode" == export ]]; then
    restore "$pin" tools/repo/sources.py components/core/pyproject.toml \
        provenance/{sources.lock,active.lock,import}.json
fi
if [[ "$mode" == tiles_oracle || "$mode" == export ]]; then
    restore "$pin" provenance/sources.lock.json
    restore "$core" components/core/src/{field_store,winding_surface_observations}.py
    restore "$cli" components/cli/src/winding_field/{scroll,field_prior,surface_sources}.py
fi
if [[ "$mode" == unit || "$mode" == export ]]; then
    restore "$pin" tests/unit/{oracle,tiles_oracle}_test.py tools/oracles/{CMakeLists.txt,run.sh} \
        tools/oracles/{common,exact,tile_phase}.hpp \
        tools/oracles/{common,exact,oracle,oracle_test,schwarz_oracle,amg_oracle,tiles_oracle,tile_probe}.cpp
fi
if [[ "$mode" == tiles_readers || "$mode" == export ]]; then
    restore "$pin" tests/integration/tiles_readers.py
fi
python=${ORACLE_PYTHON:-python3.12}
case "$mode" in
    export)
        restore "$pin" benchmarks/{__init__,coarse,paired,ramp,tiles_e2}.py
        mkdir -- "$1"
        cp -R "$work/." "$1/" ;;
    unit|tiles_readers)
        tests=unit
        pattern='*oracle_test.py'
        if [[ "$mode" == tiles_readers ]]; then tests=integration; pattern=tiles_readers.py; fi
        (cd "$work" && "$python" -E -s -B -m unittest discover -s "tests/$tests" -p "$pattern") ;;
    amg_oracle)
        # sources.py checks HEAD:components/core as well as the archived tree.
        git init --quiet --template= "$work"
        history_git rev-parse --path-format=absolute --git-path objects >"$work/.git/objects/info/alternates"
        printf '%s\n' "$pin" >"$work/.git/HEAD"
        "$python" -I -B "$work/tools/oracles/amg_oracle.py" "$@" ;;
    *) "$python" -I -B "$work/tools/oracles/$mode.py" "$@" ;;
esac
