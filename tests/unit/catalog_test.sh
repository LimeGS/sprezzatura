#!/usr/bin/env bash
# Use private source repositories and records for both write and comparison modes.
set -eu
source tests/unit/ci_test_helpers.sh
source tools/repo/catalog.sh
export PYTHON=$python GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE
build_catalog "$PWD" "$work/catalog"
repo=$work/repo
sources="$work/read only"
core=$sources/winding-field
studio=$sources/winding-field-studio
records=$repo/records/inventory
mkdir -p "$repo/studio/tools" "$core/lean-verification" "$studio/apps/web" "$studio/provenance"
cp studio/tools/catalog_ast.py "$repo/studio/tools/"
for dir in "$core" "$studio"; do
    git -C "$dir" init -q
    cat > "$dir/pyproject.toml" <<'TOML'
[build-system]
requires = ["wheel"]
[project]
name = "demo"
version = "1.0"
dependencies = ["torch>=1,<3", "PyYAML"]
[project.optional-dependencies]
test = ["pytest"]
TOML
done
echo lean4 > "$core/lean-verification/lean-toolchain"
echo 'theorem example : True := trivial' > "$core/test.lean"
echo '{"revision":"test"}' > "$studio/provenance/example.json"
printf 'data' > "$studio/example.png"
printf 'FROM scratch\nRUN echo ignored\n' > "$studio/Dockerfile"
cat > "$studio/uv.lock" <<'TOML'
[[package]]
name = "demo"
version = "0.1"
[[package]]
name = "PyYAML"
version = "6.0"
TOML
cat > "$studio/apps/web/package.json" <<'JSON'
{"name":"web","version":"1","scripts":{},"dependencies":{"@a/b":"1"},"devDependencies":{}}
JSON
cat > "$studio/apps/web/package-lock.json" <<'JSON'
{"packages":{"":{"name":"web","version":"2","dependencies":{"@a/b":"1"},"devDependencies":{}},
             "node_modules/@a/b":{"version":"1","license":"MIT"}}}
JSON
cat > "$studio/apps/web/widget.tsx" <<'JS'
import { Slot } from "radix-ui"
export function Widget() {}
export const Índice = 1
test("widget test", () => import("@a/b"))
JS
cat > "$studio/demo.py" <<'PY'
import torch as t
from .foo import bar
async def test_case():
 import yaml
 subprocess.run(['demo'])
 importlib.import_module('lazy')
raise RuntimeError("must not execute")
PY
git -C "$core" add .
git -C "$studio" add .
echo 'def bad' > "$studio/untracked.py"
run=(bash -c 'source tools/repo/catalog.sh; catalog "$@"' test "$repo" "$work/catalog" "$work")
external=("${run[@]}" --sources "$sources")
snapshot() {
    find "$sources" -type f -print0 | sort -z | xargs -0 sha256sum
}
snapshot > "$work/before"
expect 1 '' "${external[@]}" --check
[[ ! -e $records ]]
expect 0 '' "${external[@]}"
cp "$work/stdout" "$work/summary.expected"
# Canonical JSON and CSV from the original CPython 3.12 implementation (08fc66ad).
jq -e '.status == "PASS" and
    .catalog_sha256 == "5b1e618d63da8e5f9dc59f9e2975f87c52c6f00e9ab4c233c2ffd818dcf712e3" and
    .dependencies_sha256 == "844fd53cb4a864395c1a4a69f5d6659b5ef7f75a6650e120c7d7febf6a31fe17" and
    .components.studio == {
    python_files:1, test_definitions:1, drift:["uv.lock 0.1 != manifest 1.0", "npm root mismatch: version"]
}' "$work/stdout" > /dev/null
gzip -dc "$records/catalog.json.gz" | jq -e '
    .studio.python["demo.py"] == {
        imports:[[1,"torch","","module"],[2,".foo","bar","module"],[4,"yaml","","nested"]],
        calls:[[5,"subprocess.run","[\u0027demo\u0027]"],[6,"importlib.import_module","\u0027lazy\u0027"]],
        tests:[[3,"test_case"]], public:[[3,"test_case","AsyncFunctionDef"]]
    } and .studio.web["apps/web/widget.tsx"] == {
        imports:["@a/b","radix-ui"],exports:["Widget","Índice"],tests:["widget test"]
    } and .core.lean["test.lean"] == ["example"] and
    .studio.provenance["provenance/example.json"].revision == "test" and
    .studio.automation.Dockerfile == ["FROM scratch"] and
    .studio.assets["example.png"] == {
        bytes:4,sha256:"3a6eb0790f39ac87c94f3856b2dd2c5d110e6811602261a9a923d3bb23adc8b7"
    }
' > /dev/null
grep -Fq 'torch,"torch>=1,<3",unknown,unknown,1,demo.py,module,' "$records/dependencies.csv"
grep -Fq 'PyYAML,6.0,unknown,unknown,1,demo.py,nested,' "$records/dependencies.csv"
grep -Fq '@a/b,1,MIT,unknown,1,apps/web/widget.tsx,web,' "$records/dependencies.csv"
expect 0 '' "${run[@]}" --check --sources="$sources"
cmp "$work/summary.expected" "$work/stdout"
sha256sum "$records"/* > "$work/digests"
expect 0 '' "${external[@]}"
sha256sum --check --status "$work/digests"
snapshot > "$work/after"
cmp "$work/before" "$work/after"

# Python accepts nonbreaking spaces as separators, preserves them inside matches and rejects U+200B.
LC_ALL=C.UTF-8 printf 'import\u00a0"pkg"\nimport\u200b"ignored"\nexport\u202fconst Name = 1\n' >> "$studio/apps/web/widget.tsx"
LC_ALL=C.UTF-8 printf 'def\u2007foo\u00a0:= 1\n' >> "$core/test.lean"
LC_ALL=C.UTF-8 printf 'npm\u00a0test\u0085npm\u0085ignored\n' >> "$studio/Dockerfile"
expect 1 '' "${external[@]}" --check
jq -e '.studio.web["apps/web/widget.tsx"].imports == ["@a/b","pkg","radix-ui"] and
    .studio.web["apps/web/widget.tsx"].exports == ["Widget","Índice","Name"] and
    .core.lean["test.lean"] == ["example","foo"] and
    .studio.automation.Dockerfile == ["FROM scratch","npm\u00a0test"]' "$work/catalog.json" > /dev/null
git -C "$studio" checkout -- apps/web/widget.tsx Dockerfile
git -C "$core" checkout -- test.lean

echo 'import PIL' >> "$studio/demo.py"
expect 1 '' "${external[@]}" --check
jq -e '.status == "FAIL"' "$work/stdout" > /dev/null
sha256sum --check --status "$work/digests"
echo 'def bad' > "$studio/demo.py"
expect 1 SyntaxError "${external[@]}" --check
rm "$studio/demo.py"
ln -s untracked.py "$studio/demo.py"
expect 1 'Unexpected symlink' "${external[@]}" --check
rm "$studio/demo.py"
git -C "$studio" checkout -- demo.py
printf '\xff' >> "$studio/apps/web/widget.tsx"
expect 1 '' "${external[@]}" --check
[[ ! -s $work/stdout ]]
git -C "$studio" checkout -- apps/web/widget.tsx
printf '\n[[package]]\nname = "demo"\nversion = "1.0"\n' >> "$studio/uv.lock"
expect 1 'Expected one Studio package' "${external[@]}" --check
git -C "$studio" checkout -- uv.lock
echo changed > "$records/dependencies.csv"
expect 1 '' "${external[@]}" --check
diff -u <(echo changed) "$records/dependencies.csv"
expect 0 '' "${external[@]}"
printf '{}' | gzip -n > "$records/catalog.json.gz"
expect 1 '' "${external[@]}" --check
[[ $(gzip -dc "$records/catalog.json.gz") == '{}' ]]
git -C "$studio" rm -q --cached pyproject.toml
expect 1 'Missing tracked project manifest' "${external[@]}" --check

# A correct historical tree alone cannot authorize a changed candidate.
mkdir -p "$repo/provenance" "$repo/components/core"
cp "$core/pyproject.toml" "$repo/components/core/"
git -C "$repo" init -q
git -C "$repo" add components/core
git -C "$repo" -c user.name=Test -c user.email=test@example.invalid commit -qm candidate
export GIT_ALTERNATE_OBJECT_DIRECTORIES
GIT_ALTERNATE_OBJECT_DIRECTORIES=$(git rev-parse --path-format=absolute --git-path objects)
echo '{"active_trees":{"core":"incorrect"}}' > "$repo/provenance/import.json"
expect 1 'archived Core tree drift' "${run[@]}" --check
cp provenance/import.json "$repo/provenance/"
expect 1 'retained Core tree drift' "${run[@]}" --check
