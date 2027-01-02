#!/usr/bin/env bash
# Use a Git-built wheel and synthetic bytes. No host venv or Docker required.
set -euo pipefail
source tools/packaging/package_cpu.sh
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export build=$tmp/build profile=$tmp/profile output=$tmp/output
mkdir -p "$profile/dist" "$build" "$tmp/pointer"
for file in sprezzatura-native libwf_ct.so libwf_solver.so extra; do
    printf %s "$file" > "$build/$file"
done
ct=$(sha "$build/libwf_ct.so")
export ct
head=$(git rev-parse HEAD)
tree=$(git rev-parse HEAD:python/sprezzatura)
version=$(git show "$tree:pyproject.toml" | sed -n 's/^version = "\([^"]*\)"$/\1/p')
prefix=sprezzatura-$version
wheel_name=$prefix-py3-none-any.whl
printf 'Name: sprezzatura\nVersion: %s\n' "$version" > "$tmp/METADATA"
git archive --format=zip --prefix="$prefix.dist-info/" --add-file="$tmp/METADATA" \
    --prefix= "$tree:src" > "$profile/dist/$wheel_name"
jq -n --arg head "$head" --arg tree "$tree" --arg version "$version" \
    --arg native "$(sha "$build/sprezzatura-native")" --arg library "$(sha "$build/libwf_solver.so")" \
    --arg fixture "$(sha tests/fixtures/oracle/coupled.rows)" --arg file "$wheel_name" \
    --arg digest "$(sha "$profile/dist/$wheel_name")" '
    {candidate:$head,status:"PASS",profile:"sdk-cpu",version:$version,source_tree:$tree,
     native_sha256:$native,solver_library_sha256:$library,artifacts:{($file):{sha256:$digest}},
     bare_runtime:{case:"coupled",paused_at:2,iterations:66,target:128,blocks:3,
       problem_sha256:$fixture,generation_sha256:$fixture,input_sha256:$fixture,
       binary_sha256:$native,oracle:{status:"PASS"}}}' > "$tmp/base"
package() {
    export work
    work=$(mktemp -d "$tmp/stage.XXXXXXXX")
    bash -c 'source tools/packaging/package_cpu.sh; assemble'
}
reject() {
    if package 2>"$tmp/error"; then echo "accepted $1" >&2; exit 1; fi
    grep -Fq "$1" "$tmp/error" || { cat "$tmp/error"; exit 1; }
    [[ ! -e $output ]]
}
for change in '.candidate="stale"' '.status="FAIL"' '.bare_runtime=null' \
    '.bare_runtime.oracle.status="FAIL"' '.bare_runtime.binary_sha256="other"' \
    '.bare_runtime.input_sha256="other"' '.bare_runtime.case="other"' \
    '.bare_runtime.generation_sha256=null' '.bare_runtime.problem_sha256="bad"' \
    '.bare_runtime.blocks=1' '.bare_runtime.paused_at=0' '.bare_runtime.target=2' \
    '.bare_runtime.iterations=2' '.bare_runtime.iterations=129' '.bare_runtime.iterations=66.0'; do
    jq "$change" "$tmp/base" > "$profile/summary.json"
    reject 'standalone CPU profile'
done
cp "$tmp/base" "$profile/summary.json"
GITHUB_SHA=stale reject 'unexpected checkout'
mkdir "$tmp/bin"
printf '#!/bin/bash\necho " M apps/native/main.cpp"\n' > "$tmp/bin/git"
chmod +x "$tmp/bin/git"
PATH="$tmp/bin:$PATH" reject 'build inputs must be clean'
for file in "$profile/dist/$wheel_name" "$build"/{lib*.so,sprezzatura-native}; do
    cp "$file" "$tmp/saved"
    printf changed > "$file"
    if [[ $file == *.whl ]]; then reject 'wheel hash mismatch'; else reject 'tested build'; fi
    mv "$tmp/saved" "$file"
done
package
if package 2>"$tmp/error"; then exit 1; fi
tar -xf "$output/sprezzatura-cpu-pilot-$head.tar" -C "$output"
[[ -x $output/sprezzatura-native ]]
diff -u <(printf '%s\n' summary.json coupled.rows "$wheel_name" sprezzatura-native \
    libwf_solver.so libwf_ct.so SHA256SUMS) <(tar -tf "$output/"*.tar)
(cd "$output" && sha256sum --check --strict SHA256SUMS)
[[ $(wc -l < "$output/SHA256SUMS") == 6 ]]
dir=$tmp/pointer
digest=$(sha "$tmp/base")
printf %s "$digest" > "$dir/CURRENT"
cp "$tmp/base" "$dir/$digest"
[[ $(generation "$dir") == "$digest" ]]
printf damaged > "$dir/$digest"
if (generation "$dir") 2>"$tmp/error"; then exit 1; fi
grep -q 'checksum mismatch' "$tmp/error"
echo >> "$dir/CURRENT"
if (generation "$dir") 2>"$tmp/error"; then exit 1; fi
grep -q 'pointer' "$tmp/error"
cd "$output"
archive=sprezzatura-cpu-pilot-$head.tar
jq '{binary_sha256:.native_sha256,shared_solver:"PASS"}' summary.json > doctor.json
jq '.bare_runtime | {problem_sha256}' summary.json > plan.json
cp plan.json sdk.json
check_plans
cat sdk.json >> doctor.json
: > sdk.json
if check_plans; then exit 1; fi
jq '.bare_runtime | {iterations,problem_sha256,converged:true,rtol:1e-12,relative_residual:1.0000000000000002e-12,
    physical_review:"unassessed"}' summary.json > good.json
cp good.json resumed.json
recovery_receipt "$digest" "$wheel_name" | jq -e '.status=="PASS"' >/dev/null
if recovery_receipt "$digest" missing.whl > "$tmp/missing" 2>"$tmp/error"; then exit 1; fi
[[ ! -s $tmp/missing ]]
for change in 'del(.relative_residual)' 'del(.physical_review)' '.rtol=1' \
    '.relative_residual=1' '.relative_residual=1.0000000000000004e-12'; do
    jq "$change" good.json > resumed.json
    if recovery_receipt "$digest" "$wheel_name" 2>"$tmp/error"; then exit 1; fi
    grep -Fq 'CPU recovery differs' "$tmp/error"
done
