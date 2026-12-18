#!/usr/bin/env bash
# Exercise --sources and --create-map on local Git repositories with two selected trees.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p build
tmp=$(mktemp -d "$PWD/build/source-counts.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
export TMPDIR=$tmp GIT_ALLOW_PROTOCOL=none
export GIT_AUTHOR_NAME=Test GIT_AUTHOR_EMAIL=test@example.invalid
export GIT_COMMITTER_NAME=$GIT_AUTHOR_NAME GIT_COMMITTER_EMAIL=$GIT_AUTHOR_EMAIL
mkdir -p "$tmp"/{records/inventory,provenance,tools/repo,build/repo,origins}
cp tools/repo/sources.{sh,cpp} "$tmp/tools/repo"
cp provenance/import.json "$tmp/provenance"
bash tools/repo/sources.sh --help >/dev/null
cp "build/repo/sources-$(git hash-object --no-filters tools/repo/sources.cpp)" "$tmp/build/repo/"
cd "$tmp"
audit() { bash tools/repo/sources.sh --sources origins "$@"; }
reject() {
    if audit >out 2>err; then echo "expected rejection: $1" >&2; exit 1; fi
    grep -Fq -- "$1" err || { cat err >&2; exit 1; }
}
commit() {
    git -C "$1" add -A
    git -C "$1" commit -qm fixture
}
lock=provenance/sources.lock.json
pin() {
    local name=$1 repo=$2 ref=$3 count=$4 prefix=$5
    jq --arg name "$name" --arg repo "${repo##*/}" --arg prefix "$prefix" --argjson count "$count" \
        --arg commit "$(git -C "$repo" rev-parse "$ref")" --arg tree "$(git -C "$repo" rev-parse "$ref^{tree}")" \
        '.sources[$name]={repository:("Test/"+$repo),commit:$commit,tree:$tree,files:$count,prefix:$prefix,version:"1.0"}' \
        "$lock" >next
    mv next "$lock"
}
core=origins/core
for repo in "$core" origins/cli origins/studio; do
    git init -q "$repo"
    git -C "$repo" remote add origin "https://github.com/Test/${repo##*/}.git"
    printf '[project]\nversion = "1.0"\n' >"$repo/pyproject.toml"
    if [[ $repo == origins/cli ]]; then
        mkdir "$repo/provenance"
        jq -n --arg revision "$(git -C "$core" rev-parse HEAD)" '{revision:$revision}' >"$repo/provenance/core.json"
    fi
    commit "$repo"
done
printf '{}\n' >"$lock"
pin core "$core" HEAD 1 components/core
pin cli origins/cli HEAD 2 components/cli
pin studio origins/studio HEAD 1 studio
pin cli_core "$core" HEAD 1 ''
pin studio_cli origins/cli HEAD 2 ''
pin studio_core "$core" HEAD 1 ''
map=records/inventory/files.csv
audit --create-map >out
jq -e '.files.core==1 and .files.cli_core==1 and .scope=="origins" and .historical_sources==null' out >/dev/null
rm "$map"
odd=$'a b\tline\n,".py'
printf 'data\0here' >"$core/$odd"
chmod 755 "$core/$odd"
commit "$core"
reject 'source revision core'
pin core "$core" HEAD 2 components/core
sha256sum "$core/.git/index" >before
audit --create-map >out
jq -e '.files=={core:2,cli:2,studio:1,cli_core:1,studio_cli:2,studio_core:1}' out >/dev/null
grep -Fq ',"".py",100755,blob,' "$map"
sha256sum "$map" >>before
if audit --create-map >out 2>err; then exit 1; fi
sha256sum -c before >/dev/null
pin core "$core" HEAD 1 components/core
reject 'count '
pin core "$core" HEAD 2 components/core
audit >out
git -C "$core" config core.filemode false
chmod 655 "$core/$odd"
reject 'mode '
chmod 644 "$core/$odd"
reject 'mode '
chmod 744 "$core/$odd"
audit >out
chmod 755 "$core/$odd"
chmod 645 "$core/pyproject.toml"
reject 'mode '
chmod 644 "$core/pyproject.toml"
printf x >>"$map"
reject 'migration map mismatch'
git -C "$core" update-index --assume-unchanged -- "$odd"
printf 'version https://git-lfs.github.com/spec/v1\n' >"$core/$odd"
reject 'LFS pointer'
printf 'test\0here' >"$core/$odd"
reject 'content '
git -C "$core" update-index --no-assume-unchanged -- "$odd"
reject 'dirty '
ln -s pyproject.toml "$core/link"
commit "$core"
pin core "$core" HEAD 3 components/core
reject 'unsupported entry'
git -C "$core" remote set-url origin https://github.com/Test/other.git
reject 'remote core'
