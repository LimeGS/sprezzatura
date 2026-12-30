#!/usr/bin/env bash
set -euo pipefail

tmp=$(mktemp -d build/repo/docs-site-test.XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT
stage=$PWD/build/repo/docs-site
revision=$(git rev-parse HEAD)
repo=https://github.com/LimeGS/sprezzatura
archive=migration/status-history.md
comparison=$repo/blob/96e138a5f56aa31302bd81628b1c676ce1371262/docs

"$stage" "$tmp/actual" "$revision"
for target in migration/{catalog,golden-cpu,operation-replay,science-inventory,validation}.md \
              guides/operations/remote-cpu.md migration/golden-cpu.md#private-linux-ci \
              migration/golden-cpu.md#portable-numerical-comparison \
              migration/isolated-products.md#hosted-cpu-dependency-cache; do
    grep -Fq "]($comparison/$target)" "$tmp/actual/$archive"
done
cmp docs/specification.lock.json "$tmp/actual/specification.lock.json"
grep -Fq '](status-history.md)' "$tmp/actual/migration/STATUS.md"
grep -Fq '](STATUS.md)' "$tmp/actual/$archive"
grep -Fq '](adr/README.md)' "$tmp/actual/specification.md"
grep -Fq "$repo/tree/$revision/engine/include/wf" "$tmp/actual/api.md"
grep -Fq "$repo/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/docs/NATIVE_QUAL.md" "$tmp/actual/$archive"
for file in tests/unit/{ci_runner_test,gpu_launcher_test}.py tests/integration/ci_workflows.py \
            tools/qualification/compare_sheet_exports.py notebooks/prepared_mesh.ipynb; do
    grep -Fq "$repo/blob/c5ec3d119280508e00774d982c7fabbbadad0b45/$file)" "$tmp/actual/$archive"
done

(
    cd "$tmp"
    mkdir docs records
    printf 'old_path,new_path,phase\r\nold,"a, b",1\r\n' > records/path-moves.csv
    printf '[moved](../../old#here)\n' > records/status-history.md
    touch 'a, b'
    cat > docs/README.md <<'EOF'
[file](../a%2C%20b?raw=1#frag "title") ![img](<../a, b>)
[`name`](#here) [other](guide.md) [web](https://example.org/a) [cdn](//example.org) [mail](mailto:a@example.org)
`[code](../absent)` ``[more `code`](../absent)``

    [code](../missing)

~~~~md
[code](../missing)
~~~
[code](../missing)
~~~~
EOF
    "$stage" output "$revision"
    url=$repo/blob/$revision/a%2C%20b
    printf '[file](%s?raw=1#frag "title") ![img](<%s>)\n' "$url" "$url" > expected
    tail -n+2 docs/README.md >> expected
    diff -u expected output/README.md
    grep -Fxq "[moved]($url#here)" "output/$archive"

    mkdir -p build/repo
    ln -s "$stage" build/repo/docs-site
    mkdir -p tools/docs-ui
    cp "$OLDPWD/tools/docs-ui/navigation.yml" tools/docs-ui/
    if PYTHON=false bash "$OLDPWD/tools/repo/docs_site.sh"; then exit 1; fi
    if compgen -G 'build/repo/docs-site.*' >/dev/null; then exit 1; fi

    for bad in ../missing ../../outside ../a%00; do
        printf '[bad](%s)\n' "$bad" > docs/README.md
        if "$stage" invalid "$revision" 2>error; then exit 1; fi
        grep -Eq 'missing repository path|outside repository|NUL in site URL' error
        rm -r invalid
    done
)
