#!/usr/bin/env bash
# Host checks only. Build wheels from Git objects; never contact a Docker daemon.
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export test_root=$work
packages=$work/'package set'
dest=$work/context
image=tools/packaging/build_image.sh
head=$(git rev-parse HEAD)
mkdir -p "$packages"/{core,sdk} "$work/bin"
sha() { sha256sum < "$1" | cut -d' ' -f1; }
reject() {
    local reason=$1
    shift
    if "$@" > "$work/out" 2>"$work/error"; then
        echo "expected rejection: $reason" >&2
        exit 1
    fi
    grep -Fq "$reason" "$work/error" || { cat "$work/error" >&2; exit 1; }
}

cat > "$work/bin/docker" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
echo "$1" >> "$test_root/docker.log"
case $1 in
    buildx)
        [[ $* == "buildx build --load --tag $tag --target worker --build-context engine_src=. --file studio/deploy/Dockerfile ." ]]
        [[ -f apps/native/worker.cpp && ! -e candidate && ! -e .git && ! -e python ]] ;;
    image)
        [[ $* == "image inspect --format {{.Id}} $tag" ]]
        echo "$id" ;;
    run)
        [[ ${*:1:6} == "run --rm --network none --read-only --entrypoint" && $8 == "$id" ]]
        case $7 in
            cat)
                [[ ${*:9} == /usr/share/doc/sprezzatura/engine.sha256 ]]
                if [[ $receipt == nul ]]; then printf '%s\0\n' "$measured"; else echo "$receipt"; fi ;;
            /bin/sh)
                [[ $9 == -c && ${*:11} == 'verify_native.sh worker /usr/local /usr/share/doc/sprezzatura' ]]
                printf '%s' "${10}" | cmp - "$test_root/verifier"
                echo "$measured  /usr/local/bin/sprezzatura" ;;
            /usr/local/bin/sprezzatura) [[ ${*:9} == --help ]] ;;
            *) exit 1 ;;
        esac ;;
    *) exit 1 ;;
esac
EOF
cat > "$work/bin/git" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
case ${git_case:-}:$* in
    no_history:*2a158bd*|no_history:*components/core*|no_history:*provenance/*)
        touch "$test_root/history"
        exit 1 ;;
    stale_lock:*:provenance/active.lock.json)
        "$real_git" "$@" | jq '.sources.core.version = "0.0.0"' ;;
    *) exec "$real_git" "$@" ;;
esac
EOF
chmod +x "$work/bin/"*
real_git=$(command -v git)
export real_git PATH="$work/bin:$PATH"
git show HEAD:deploy/native/verify_native.sh > "$work/verifier"
export tag=sprezzatura-worker:cpu-$head id=sha256:$(printf 'b%.0s' {1..64})
export measured=$(printf 'c%.0s' {1..64})
export receipt=$measured

sdk=$(git rev-parse HEAD:python/sprezzatura)
core=$(jq -er '.active_trees.core' provenance/import.json)
sdk_version=0.0.1.dev0
core_version=$(jq -er '.sources.core.version' provenance/active.lock.json)
make_wheel() {
    local name=$1 tree=$2 dist=$3 version=$4
    shift 4
    local prefix=${dist//-/_}-$version
    local wheel=$prefix-py3-none-any.whl
    printf 'Name: %s\nVersion: %s\n' "$dist" "${metadata_version:-$version}" > "$work/METADATA"
    if [[ -n ${requires:-} ]]; then printf 'Requires-Dist:%s\n' "$requires" >> "$work/METADATA"; fi
    git archive --format=zip --prefix="$prefix.dist-info/" --add-file="$work/METADATA" \
        --prefix= "$@" > "$packages/$name/$wheel"
    local digest
    digest=$(sha "$packages/$name/$wheel")
    printf './%s/%s --hash=sha256:%s\n' "$name" "$wheel" "$digest" > "$work/$name.pin"
    jq -n --arg name "$name" --arg tree "$tree" --arg file "$wheel" --arg sha "$digest" \
        '{($name):{source_tree:$tree,artifacts:{($file):{sha256:$sha}}}}' > "$work/$name.json"
}
sdk_wheel() { make_wheel sdk "$sdk" sprezzatura "$sdk_version" "$@"; }
core_wheel() { make_wheel core "$core" winding-field "$core_version" "$@"; }
sdk_wheel "$sdk:src"
core_wheel "$core:src"
index=$packages/packages.json
jq -s add "$work"/{core,sdk}.json > "$work/index"
cp "$work/index" "$index"
cat "$work"/{core,sdk}.pin > "$packages/reference.txt"
cp "$work/sdk.pin" "$packages/science.txt"
touch "$packages/unexpected.secret"
stage=(bash "$image" "$packages" --stage-only)
"${stage[@]}" "$dest" > "$work/result"
candidate=$dest/candidate
jq -e --arg head "$head" --arg sdk "$sdk" --slurpfile manifest "$candidate/science.json" '
    .image == {build:"NOT_RUN"} and .context == $manifest[0] and
    (.context | .variant == "cpu" and .revision == $head and (has("core")|not) and
     .sdk.source_tree == $sdk and (.sdk.files|has("sprezzatura/prepared.py")))' "$work/result" >/dev/null
[[ ! -e $dest/unexpected.secret && ! -e $candidate/core && ! -e $dest/src/.git &&
   ! -e $dest/src/components && -f $dest/src/apps/native/worker.cpp ]]
cmp "$packages/science.txt" "$candidate/science.txt"
cmp "$packages"/sdk/*.whl "$candidate"/sdk/*.whl
git show HEAD:python/sprezzatura/src/sprezzatura/prepared.py > "$work/prepared.py"
[[ $(jq -r '.sdk.files["sprezzatura/prepared.py"]' "$candidate/science.json") == "$(sha "$work/prepared.py")" ]]
for source in deploy/native/verify_native.sh python/sprezzatura/verify_runtime.py; do
    name=${source##*/}
    git show "HEAD:$source" | cmp - "$candidate/$name"
    [[ ! -e $dest/src/$name && $(jq -r --arg name "$name" '.verifiers[$name]' "$candidate/science.json") == "$(sha "$candidate/$name")" ]]
done
reject 'File exists' "${stage[@]}" "$dest"
reject 'CPU only' "${stage[@]}" "$work/bad" --variant cuda
refuse_stage() {
    rm -rf -- "$work/bad"
    reject "$1" "${stage[@]}" "$work/bad"
}
git_case=stale_lock refuse_stage 'core version differs from active lock'
for name in core sdk; do
    jq --arg name "$name" '.[$name].source_tree = "stale"' "$work/index" > "$index"
    refuse_stage "stale $name source tree"
    cp "$work/index" "$index"
    cp "$packages/$name/"*.whl "$work/wheel"
    printf tampered >> "$packages/$name/"*.whl
    refuse_stage "$name wheel hash mismatch"
    cp "$work/wheel" "$packages/$name/"*.whl
done
jq '.cli={}' "$work/index" > "$index"
refuse_stage 'retired CLI'
cp "$work/core.json" "$index"
cp "$work/core.pin" "$packages/science.txt"
refuse_stage 'incomplete science package index'
cp "$work/index" "$index"
cp "$packages/reference.txt" "$packages/science.txt"
refuse_stage 'science wheel pins'
cp "$work/sdk.pin" "$packages/science.txt"
cp "$work/sdk.pin" "$packages/reference.txt"
refuse_stage 'reference wheel pins'
cp "$work/sdk.json" "$index"
refuse_stage 'unindexed reference artifacts'
rm "$packages/reference.txt"
refuse_stage 'unindexed reference artifacts'
mv "$packages/core" "$work/core"
printf '%s\n' '-r malicious.txt' > "$packages/science.txt"
refuse_stage 'science wheel pins'
cp "$work/sdk.pin" "$packages/science.txt"
git_case=no_history "${stage[@]}" "$work/worker" > "$work/worker.json"
[[ ! -e $work/history && ! -e $work/docker.log ]]
cmp "$work/result" "$work/worker.json"
diff -qr "$dest" "$work/worker"

# A new index digest cannot authorize different Git bytes or unsafe ZIP paths.
refuse_wheel() {
    local name=$1 version=$2 tree=$3 reason=$4
    local wheel=("$packages/$name/"*.whl)
    reject "$reason" bash tools/packaging/wheel_record.sh "$name" "${wheel[0]}" "$tree" \
        "$(sha "${wheel[0]}")" "$version" "$work/invalid"
    [[ ! -e $work/invalid ]]
}
mv "$work/core" "$packages/core"
printf changed > "$work/field_runtime.py"
core_wheel --add-file="$work/field_runtime.py" "$core:src" ':!field_runtime.py'
refuse_wheel core "$core_version" "$core" 'wheel differs from tracked file'
core_wheel "$core:src" ':!field_runtime.py'
refuse_wheel core "$core_version" "$core" 'missing core source'
rm "$packages"/core/*.whl
rmdir "$packages/core"
sdk_wheel --prefix=../ --add-file="$work/prepared.py" --prefix= "$sdk:src"
refuse_wheel sdk "$sdk_version" "$sdk" 'invalid wheel member'
sdk_wheel --prefix=sprezzatura/ --add-file="$work/prepared.py" --prefix= "$sdk:src"
refuse_wheel sdk "$sdk_version" "$sdk" 'duplicate wheel member'
metadata_version=wrong sdk_wheel "$sdk:src"
refuse_wheel sdk "$sdk_version" "$sdk" 'invalid sdk metadata'
reject_indexed() {
    cp "$work/sdk.json" "$index"
    cp "$work/sdk.pin" "$packages/science.txt"
    refuse_wheel sdk "$sdk_version" "$sdk" "$1"
    refuse_stage "$1"
}
printf 'import sprezzatura\n' > "$work/early.pth"
sdk_wheel --prefix="sprezzatura-$sdk_version.data/purelib/" --add-file="$work/early.pth" --prefix= "$sdk:src"
reject_indexed 'wheel differs from tracked file'
for requirement in ' winding-field' $'\n winding-field>=2' $'\r\n\tWinding_Field.CLI[extra]' \
    $' numpy\nSummary: x\rRequires-Dist: winding-field'; do
    requires=$requirement sdk_wheel "$sdk:src"
    reject_indexed 'invalid sdk metadata'
done
requires=$'\r\n numpy; extra == "test"' sdk_wheel "$sdk:src"
cp "$work/sdk.json" "$index"
cp "$work/sdk.pin" "$packages/science.txt"
"${stage[@]}" "$work/extra" > "$work/extra.json"

invoke=(bash -c 'source "$1"; shift; build "$@"' _ "$image" "$dest" "$head" "$(sha "$work/verifier")")
echo 'exit 0' > "$candidate/verify_native.sh"
reject 'staged native verifier' "${invoke[@]}"
[[ ! -e $work/docker.log ]]
cp "$work/verifier" "$candidate/verify_native.sh"
id=wrong reject 'local Docker image ID' "${invoke[@]}"
for invalid in "$(printf 'a%.0s' {1..64})" '' malformed nul; do
    receipt=$invalid reject 'native runtime identity' "${invoke[@]}"
done
: > "$work/docker.log"
bash "$image" --variant cpu "$packages" > "$work/built"
jq -e '.image == {tag:env.tag,local_image_id:env.id,binary_sha256:env.measured}' "$work/built" >/dev/null
printf 'buildx\nimage\nrun\nrun\nrun\n' | cmp - "$work/docker.log"

# Verify native loader paths, file identities and the independent worker receipt.
prefix=$work/env
mkdir -p "$prefix"/{bin,lib}
binary=$prefix/bin/sprezzatura-native
files=("$binary" "$prefix"/lib/libwf_{solver,ct,cuda}.so)
for path in "${files[@]}"; do
    printf '%s' "${path##*/}" > "$path"
    name=${path##*/}
    sha256sum "$path" > "$work/${name%.so}.sha256"
done
chmod +x "$binary"
native() {
    env -i PATH="$prefix/bin:/usr/bin:/bin" WF_SOLVER_LIBRARY="${files[1]}" WF_CUDA_LIBRARY="${files[3]}" \
        /bin/sh "$work/verifier" "$1" "$prefix" "$work"
}
for variant in cpu cuda; do
    result=$(native "$variant")
    [[ ${result%%$'\n'*} == "$(sha "$binary")" ]]
done
reject 'runtime variant' native unknown
for path in "${files[@]}"; do
    mv "$path" "$path.orig"
    printf tampered > "$path"
    chmod +x "$path"
    reject 'native digest' native cuda
    ln -sf "$path.orig" "$path"
    reject 'native file' native cuda
    mv -f "$path.orig" "$path"
done
rm "${files[3]}"
native cpu >/dev/null
reject 'native file' native cuda
worker=$prefix/bin/sprezzatura
mv "$binary" "$worker"
sha "$worker" > "$work/engine.sha256"
native worker | cmp - <(sha256sum "$worker")
printf '0%.0s' {1..64} > "$work/engine.sha256"
reject 'worker digest' native worker
