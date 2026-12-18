#!/usr/bin/env bash
# Compare the audit and historical export against Git, in an isolated working tree and index.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
mkdir -p build
tmp=$(mktemp -d "$PWD/build/sources-test.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
export TMPDIR=$tmp PYTHON=${PYTHON:-python3.12} GIT_ALLOW_PROTOCOL=none
unset SOURCE_DATE_EPOCH
pin=$(jq -er .active_trees.core provenance/import.json)
[[ $(bash tools/repo/sources.sh --core-tree) == "$pin" ]]
git init -q "$tmp"
git rev-parse --path-format=absolute --git-path objects >"$tmp/.git/objects/info/alternates"
git -C "$tmp" update-ref HEAD "$(git rev-parse HEAD)"
mkdir -p "$tmp"/{tools/repo,build/repo,bin}
cp tools/repo/sources.{cpp,sh} "$tmp/tools/repo"
cp "build/repo/sources-$(git hash-object --no-filters tools/repo/sources.cpp)" "$tmp/build/repo/"
cd "$tmp"
git read-tree HEAD
git restore --worktree -- .gitignore components/core studio provenance records/inventory/files.csv
audit() { bash tools/repo/sources.sh "$@"; }
reject() {
    local reason=$1
    shift
    if audit "$@" >out 2>err; then echo "expected rejection: $reason" >&2; exit 1; fi
    grep -Fq -- "$reason" err || { cat err >&2; exit 1; }
}
alter() {
    jq "$2" "$root/provenance/$1.json" >"provenance/$1.json"
}

sha256sum .git/index >before
find .git/objects -type f | sort >objects
alter import '.snapshot="0000000000000000000000000000000000000000"'
audit >report
jq -e '.scope=="snapshot" and .status=="PASS" and .files=={core:202,cli:527,studio:391}
    and .sha256=="14837a9036d4b5ec6e68d27fe3154e4f4c0f7134cc5f93cbca3f00e1f4e7276d"
    and .historical_sources.probe=={
        cli:{tree:"06c8ca0189d50b3fc59bade4642fa33c5c1c11ab",files:522},
        core:{tree:"7dac45104629b46d10a4dc090cc602085c077363",files:201}}' report >/dev/null
sha256sum -c before >/dev/null
find .git/objects -type f | sort | cmp objects -
alter import '.snapshot_tree="HEAD"'
reject 'unreviewed delta'
alter import '.active_trees.core="incorrect"'
reject 'archived Core tree drift' --core-tree
alter import .
alter active.lock '.delta[1].before="incorrect"'
reject 'historical mismatch'
alter active.lock '.delta[2].after="incorrect"'
reject 'upstream file drift'
alter active.lock '.sources.cli.tree="incorrect"'
reject 'upstream tree drift'
alter active.lock '.upstream_hash_only |= .[1:]'
reject 'unexpected reference exclusion'
alter active.lock .
reject 'requires --sources' --create-map
reject 'Usage:' --check-core --prepare-core
reject 'retained Core tree drift' --core-tree 2a158bd
[[ $(audit --core-tree HEAD) == "$pin" ]]
git ls-tree -r --name-only "$pin" | grep '\.py$' >files
audit --core-files | cmp files -
[[ $(wc -l <files) == 145 && $(grep -c '^src/' files) == 39 ]]

core=$tmp/components/core
reject 'missing Core reference' --check-core
reject 'missing Core reference' --verify-core missing
[[ ! -e missing ]]
sha256sum "$core/LICENSE" >license
for dir in tests tests/extra; do
    cache=$core/$dir/__pycache__
    mkdir -p "$cache"
    touch "$cache/leftover.pyc"
    reject 'stale Core cache' --prepare-core
    [[ ! -d $core/src ]]
    rm -r "$cache"
done
ln -s "$core" "$core/tests/link"
reject 'symlink' --prepare-core
rm "$core/tests/link"
mv "$core/lean-verification" lean
ln -s "$core" "$core/lean-verification"
reject 'symlink' --prepare-core
rm "$core/lean-verification"
mv lean "$core/lean-verification"
mkdir "$core/tools/verify.py"
reject 'obstructed' --prepare-core
rmdir "$core/tools/verify.py"
printf 'local file' >"$core/lean-verification/scripts"
reject 'obstructed' --prepare-core
mv "$core/lean-verification/scripts" "$core/tests/nested"
[[ ! -d $core/src ]]

# Corrupt only the final batch response so rollback runs after the preceding writes.
export real_git
real_git=$(command -v git)
cat >bin/git <<'SH'
#!/usr/bin/env bash
set -euo pipefail
case "${fault-}:$*" in
    absent:*"rev-parse"*) exit 1 ;;
    missing:*"cat-file --batch") "$real_git" "$@" | head -c -1 ;;
    extra:*"cat-file --batch") "$real_git" "$@"; printf 'extra' ;;
    edited:*"ls-tree -r -l -z "*|chmod:*"ls-tree -r -l -z "*)
        file=components/core/tools/verify.py
        if [[ -f $file ]]; then
            stat -c '%i %s' "$file" >identity
            if [[ $fault == edited ]]; then
                printf 'local edit' | dd of="$file" conv=notrunc status=none
            else
                chmod 644 "$file"
            fi
            cp "$file" edited
        fi
        exec "$real_git" "$@" ;;
    replaced:*"ls-tree -r -l -z "*)
        if [[ -f components/core/tools/verify.py ]]; then
            mv components/core/tools/verify.py moved
            printf 'local replacement' >components/core/tools/verify.py
        fi
        exec "$real_git" "$@" ;;
    traversal:*"ls-tree -r -l -z "*) printf '100644 blob abc 2\t../x\0' ;;
    link:*"ls-tree -r -l -z "*) printf '160000 commit abc -\tsub\0' ;;
    *) exec "$real_git" "$@" ;;
esac
SH
chmod +x bin/git
PATH="$tmp/bin:$PATH" fault=absent reject 'missing Core reference' --verify-core absent
PATH="$tmp/bin:$PATH" fault=absent reject 'missing Core archive' --core-tree
PATH="$tmp/bin:$PATH" fault=traversal reject 'unsafe path' --core-files
PATH="$tmp/bin:$PATH" fault=link reject 'unsupported entry' --core-files
PATH="$tmp/bin:$PATH" fault=missing reject 'truncated blob tools/verify.py' --prepare-core
PATH="$tmp/bin:$PATH" fault=extra reject 'unexpected Core data' --export-core temporary
[[ ! -e temporary && ! -d $core/src && -z $(find "$core" -name '*.py') ]]
[[ $(cat "$core/tests/nested") == 'local file' ]]
sha256sum -c license >/dev/null
rm "$core/tests/nested"
PATH="$tmp/bin:$PATH" fault=replaced reject 'mode ' --prepare-core
[[ $(cat "$core/tools/verify.py") == 'local replacement' && ! -d $core/src ]]
rm "$core/tools/verify.py" moved
PATH="$tmp/bin:$PATH" fault=edited reject 'content tools/verify.py' --prepare-core
cmp edited "$core/tools/verify.py"
stat -c '%i %s' "$core/tools/verify.py" | cmp identity -
[[ $(find "$core" -name '*.py') == "$core/tools/verify.py" ]]
rm "$core/tools/verify.py"
PATH="$tmp/bin:$PATH" fault=chmod reject 'mode ' --prepare-core
[[ $(stat -c %a "$core/tools/verify.py") == 644 ]]
rm "$core/tools/verify.py"

audit --prepare-core
audit --check-core
audit --export-core 'other copy'
audit --verify-core 'other copy'
reject 'destination exists' --export-core 'other copy'
ln -s "$core" alias
reject 'symlink' --verify-core alias
reject 'symlink' --export-core alias/new
[[ ! -e $core/new ]]
while IFS= read -r name; do
    cmp "$core/$name" "other copy/$name"
done <files
[[ $(find "$core" -name '*.py' | wc -l) == 145 ]]
[[ -x $core/tools/verify.py ]]
mkdir "$core/src/winding_field.egg-info"
audit --prepare-core
for mode in 644 655 4755; do
    chmod "$mode" "$core/tools/verify.py"
    reject 'mode ' --prepare-core
    reject 'mode ' --check-core
    [[ $(stat -c %a "$core/tools/verify.py") == "$mode" ]]
done
chmod 755 "$core/tools/verify.py"
module=$core/src/field_solver.py
chmod 600 "$module"
reject 'mode ' --check-core
chmod 644 "$module"
for extra in src/extra.py tests/extra/test_unreviewed.py tests/extra/untracked.so tests/extra/untracked.pyc; do
    touch "$core/$extra"
    reject "$extra" --prepare-core
    rm "$core/$extra"
done
for name in src/field_solver.py tests/test_block_coarse.py; do
    source=$core/$name
    "$PYTHON" -I -m py_compile "$source"
    SOURCE_DATE_EPOCH=1 audit --check-core
    printf 'marker = True\n' >"$source"
    reject 'content ' --prepare-core
    [[ $(cat "$source") == 'marker = True' ]]
    "$PYTHON" -I -m compileall -q -f --invalidation-mode unchecked-hash "$source"
    cp "other copy/$name" "$source"
    reject 'unverified bytecode' --check-core
    reject 'unverified bytecode' --prepare-core
    rm -r "${source%/*}/__pycache__"
done
audit --check-core
for name in src/field_solver.py tests/conftest.py; do
    rm "$core/$name"
    reject 'partial Core reference' --prepare-core
    [[ ! -e $core/$name ]]
    cp "other copy/$name" "$core/$name"
done
sha256sum -c before license >/dev/null
