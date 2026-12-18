#!/usr/bin/env bash
# Verify one indexed wheel against a committed source tree. Publish only the checked copy.
set -euo pipefail
export LC_ALL=C
unset TAR_OPTIONS UNZIP UNZIPOPT ZIPINFO ZIPINFOOPT
shopt -s nullglob dotglob
fail() { echo "$*" >&2; exit 1; }
[[ $# == 6 && $3 =~ ^[0-9a-f]{40}$ && $4 =~ ^[0-9a-f]{64}$ && $5 =~ ^[a-zA-Z0-9.+_-]+$ ]] ||
    fail 'Usage: wheel_record.sh sdk|core WHEEL SOURCE_TREE SHA256 VERSION NEW_DIRECTORY'
name=$1 tree=$3 digest=$4 version=$5
folder=$(realpath -e -- "$(dirname -- "$2")")
output=$(realpath -m -- "$6")
[[ ! -L $6 ]] || fail "invalid wheel destination"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$(dirname "$0")/../.."
paths=(src)
case $name in
    sdk) distribution=sprezzatura ;;
    core) distribution=winding-field; paths+=(lean-verification) ;;
    *) fail "unknown wheel: $name" ;;
esac
prefix=${distribution//-/_}-$version
wheel=$prefix-py3-none-any.whl
wheels=("$folder"/*.whl)
[[ ${2##*/} == "$wheel" && ${#wheels[@]} == 1 && ${wheels[0]} == "$folder/$wheel" &&
    -f $folder/$wheel && ! -L $folder/$wheel ]] || fail "unexpected $name wheel name"
cp -- "$folder/$wheel" "$work/$wheel"
actual=$(sha256sum < "$work/$wheel")
[[ ${actual%% *} == "$digest" ]] || fail "$name wheel hash mismatch"

git ls-tree -r "$tree" -- "${paths[@]}" | awk '$1 !~ /^100(644|755)$/ || $2!="blob" {exit 1}'
git archive "$tree" "${paths[@]}" | tar -xf - -C "$work"
if [[ $name == core ]]; then
    mv "$work/lean-verification" "$work/src/winding_field_verification"
fi
# Never extract an untrusted member. Reject pattern characters before using unzip -p.
unzip -Z1 "$work/$wheel" > "$work/members"
sort "$work/members" | uniq -d > "$work/duplicates"
[[ ! -s $work/duplicates ]] || fail 'duplicate wheel member'
while IFS= read -r path; do
    [[ $path =~ ^[a-zA-Z0-9_.+][a-zA-Z0-9_.+/-]*$ &&
        /$path/ != */../* && /$path/ != */./* && $path != *//* ]] ||
        fail "invalid wheel member: $path"
    if [[ $path == */ || $path == "$prefix.dist-info/RECORD" ]]; then continue; fi
    sha=$(unzip -p "$work/$wheel" "$path" </dev/null | sha256sum)
    printf '%s %s\n' "$path" "${sha%% *}"
    case $path in
        "$prefix.dist-info/"*|"$prefix.data/"*) continue ;;
    esac
    tracked=$work/src/$path
    [[ -f $tracked ]] && [[ $(sha256sum < "$tracked") == "$sha" ]] ||
        fail "$name wheel differs from tracked file: $path"
done < "$work/members" > "$work/files"
(cd "$work/src" && find . -type f -printf '%P\n') | sort > "$work/tracked"
cut -d' ' -f1 "$work/files" | sort > "$work/included"
comm -23 "$work/tracked" "$work/included" | sed '/^winding_field_verification\//d' > "$work/missing"
[[ ! -s $work/missing ]] || fail "missing $name source: $(head -1 "$work/missing")"
unzip -p "$work/$wheel" "$prefix.dist-info/METADATA" </dev/null |
    awk -v dist="$distribution" -v version="$version" '
        {sub(/\r$/, "")}
        !NF {body=1}
        body {next}
        /^[ \t]/ {if (identity || !header) exit 1; next}
        !/^[[:alnum:]-]+:/ {exit 1}
        {header=1}
        {identity = 0}
        tolower($0) ~ /^name:/ {if ($0 != "Name: " dist) exit 1; names++; identity=1}
        tolower($0) ~ /^version:/ {if ($0 != "Version: " version) exit 1; versions++; identity=1}
        END {if (names != 1 || versions != 1) exit 1}
    ' || fail "invalid $name metadata"
mkdir -- "$output"
mv -- "$work/$wheel" "$output/"
jq -Rn --arg distribution "$distribution" --arg version "$version" --arg source_tree "$tree" \
    --arg wheel "$wheel" --arg sha256 "$digest" \
    '{$distribution,$version,$source_tree,$wheel,$sha256,
      files: (reduce inputs as $line ({}; ($line | split(" ")) as $pair | .[$pair[0]] = $pair[1]))}' \
    "$work/files"
