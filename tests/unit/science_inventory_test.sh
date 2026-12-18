#!/usr/bin/env bash
set -euo pipefail
build=$(cd "${BUILD:-build/inventory}" && pwd)
exe=$build/science_inventory
parser=$PWD/python/sprezzatura/tests/definition_ast.py
tmp=$(mktemp -d "$build/inventory-test.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT

# Keep the live coverage assertions independent of specific file and row counts.
bash tools/repo/science_inventory.sh --csv > "$tmp/repository.csv"
sed -E 's/"([^"]|"")*"/quoted/g' "$tmp/repository.csv" | awk -F, '
    NR == 1 { next }
    $8 == "review" || seen[$13]++ { print "Review site: " $13; bad = 1 }
    $1 ~ /\/field_solver.py$/ && $4 == "solve_field" && $5 != "overload" {
        ++solver
        if ($10 != "wf_field_solve_v1") bad = 1
    }
    END { exit bad || solver != 1 }'

cd "$tmp"
mkdir -p core engine/include/wf tests records/inventory
cat > core/module.py <<'PY'
raise RuntimeError("never import this file")
class Public:
    @typing.overload
    def solve(self): ...
    async def solve(self):
        def inner():
            return lib.wf_outer_v2(), "\ud800"
        return lambda: "wf_nested_v1"
class _Private:
    def method(self): return lib.wf_secret_v1()
PY
header=engine/include/wf/example.hpp
echo 'void solve();' > "$header"
touch tests/example.cpp
link='core.module,Public.solve,candidate,example.hpp,solve,tests/example.cpp,one case'
operation=core.module:Public.solve
links() {
    printf '%s\r\n' 'module,definitions,kind,header,symbol,test,scope' "$@" > records/inventory/science-map.csv
}
helpers() {
    printf '%s\r\n' 'module,role,comparison,definitions' "$@" > records/inventory/science-helpers.csv
}
parse() {
    "${PYTHON:-python3.12}" -I -B "$parser" core/module.py > ast
}
scan() {
    "$exe" core "$@" < ast
}
reject() {
    local reason=$1
    shift
    if scan "$@" > out 2> err; then echo "expected $reason" >&2; exit 1; fi
    [[ ! -s out ]]
    grep -Fq "$reason" err || { cat err >&2; exit 1; }
}
links "$link"
helpers
parse
scan > first
scan > second
cmp first second
# Digests from the independent Python reader at 34269c9.
jq -e '.source_sha256 == "7eeb9ae050f1ed69c10f81bc231257e88e1982fa4d404cb8a3f8f07aba45bc1a" and
       .entries_sha256 == "de256adb102bb24f4705157c1ee1d36362a007b3f2415e7be492ab0a29043147" and
       .unclassified.core == {"definitions":3,"public_names":0}' first >/dev/null
scan --csv | cut -d, -f4-8 > actual
diff -u - actual <<'CSV'
definition,form,visibility,abi_references,kind
Public.solve,overload,public-name,,signature
Public.solve,async,public-name,,candidate
Public.solve.inner,def,nested,wf_outer_v2,review
Public.solve.<lambda>,lambda,internal,wf_nested_v1,review
_Private.method,def,internal,wf_secret_v1,review
CSV
helpers "core.module,binding,$operation,Public.solve.inner _Private.method" \
        "core.module,numerics,$operation,Public.solve.<lambda>"
scan | jq -e '.entries_sha256 == "cf682bfb4c4506a8c63aacd182469f86300abd5321c6de3c1fd4316ebfc381aa" and
              .helpers == {"roles":{"binding":2,"numerics":1},"comparisons":{"candidate":3}} and
              .kinds == {"candidate":1,"signature":1,"helper":3} and
              .public_names == {"candidate":1,"signature":1}' >/dev/null
scan --public | jq -e '.definitions == 2' >/dev/null
scan --kind helper --role=binding --csv | grep -Fx \
    "components/core/src/module.py,6,8,Public.solve.inner,def,nested,wf_outer_v2,helper,,,,,$operation.inner,binding,$operation,candidate,example.hpp,solve,tests/example.cpp,one case" >/dev/null
reject 'invalid choice' --role candidate
reject 'invalid choice' --kind signature

echo 'def other(): pass' >> core/module.py
parse
links "$link" 'core.module,other,control,,,,other'
valid="core.module,control,$operation,Public.solve.inner"
for change in "unknown,control,$operation,Public.solve.inner" \
              "core.module,control,$operation,*" "core.module,control,$operation,Public.solve" \
              "core.module,control,$operation,missing"; do
    helpers "$change"
    reject 'stale or ineligible helper'
done
helpers "core.module,candidate,$operation,Public.solve.inner"
reject 'invalid role'
helpers "core.module,control,$operation,"
reject 'invalid role'
helpers 'core.module,control,core.module:other,Public.solve.inner'
reject "expected $operation"
for name in missing _Private.method; do
    helpers "core.module,control,core.module:$name,Public.solve.inner"
    reject 'missing public comparison'
done
helpers "$valid" "$valid"
reject 'duplicate helper'

printf 'class Public:\n    def solve(self): return (lambda: 1), (lambda: 2)\n' > core/module.py
parse
links "$link"
first="core.module,sampling,$operation,Public.solve.<lambda>#1"
helpers "core.module,geometry,$operation,Public.solve.<lambda>#2" "$first"
scan --kind helper --csv | awk -F, '
    NR == 2 { line = $2; col = $3; first = $14 == "sampling" }
    NR == 3 { second = $2 == line && $3 > col && $14 == "geometry" }
    END { exit !(NR == 3 && first && second) }'
helpers "$first"
scan --kind review --csv | grep -Fq 'Public.solve.<lambda>#2'
printf 'class Public:\n    def solve(self): return lambda: 1\n' > core/module.py
parse
reject 'stale'
helpers
links "${link/Public.solve/Public.unknown}"
reject 'stale science mappings'
links "${link/Public.solve/*}"
reject 'blanket scientific match'
links "$link" "$link"
reject 'duplicate mapping'
links "$link"
rm tests/example.cpp
reject 'missing test'
echo '// void solve();' > "$header"
reject 'missing declaration'
echo 'science inventory: PASS'
