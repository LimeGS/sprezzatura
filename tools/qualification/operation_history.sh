#!/usr/bin/env bash
# Explicit replay of the retired CLI. The installed wheels supply all implementations.
set -euo pipefail
revision=b2fd36dc8a1ecc0592647b7349c203a0ff1da8dd
cli=7f490220a1b0afb495482d8ac4fd537898c063e7
root=$(cd "$(dirname "$0")/../.." && pwd -P)
export GIT_NO_REPLACE_OBJECTS=1 GIT_NO_LAZY_FETCH=1 GIT_ALLOW_PROTOCOL=file
unset GIT_DIR GIT_INDEX_FILE GIT_WORK_TREE GIT_COMMON_DIR

case ${1:-} in
    unit|tiles) [[ $# == 1 ]] || exit 2 ;;
    science) [[ ${2:-} == /* ]] || { echo 'Supply an absolute output file' >&2; exit 2; } ;;
    source)
        [[ $# == 2 ]] || exit 2
        case $2 in
            operation_research|operation_science) script=tools/qualification/$2.py ;;
            chart_reference|correction_reference|geometry_reference|native_fibres) script=tests/integration/$2.py ;;
            *) exit 2 ;;
        esac ;;
    chart|correction|geometry|fibres)
        [[ ${2:-} == /* && -f $2 && -x $2 ]] || { echo 'Supply an absolute candidate executable' >&2; exit 2; }
        if (( $# > 2 )); then
            case $1 in
                correction) [[ $# == 3 && $3 == --axial ]] || exit 2 ;;
                geometry|chart)
                    for selector in "${@:3}"; do
                        [[ $selector =~ ^(Geometry|ChartProducts)\.(test_[a-z_]+|probe_symmetric_folds)$ ]] || exit 2
                    done ;;
                *) exit 2 ;;
            esac
        fi
        if [[ $1 == fibres ]]; then
            [[ $2 == */engine/tests/workflow_field_inputs_test ]] || exit 2
            build=${2%/engine/tests/workflow_field_inputs_test}
            export WF_SOLVER_LIBRARY="$build/libwf_solver.so"
            if [[ $(uname -s) == Darwin ]]; then export WF_SOLVER_LIBRARY="$build/libwf_solver.dylib"; fi
            [[ -f $WF_SOLVER_LIBRARY ]] || { echo 'Missing matching solver library' >&2; exit 2; }
        fi ;;
    *) echo "Usage: $0 unit | tiles | science /new/report.json [options] | source MODULE | {chart,correction,geometry,fibres} /candidate [options]" >&2; exit 2 ;;
esac

base=$(cd "${TMPDIR:-/tmp}" && pwd -P)
work=$(mktemp -d "$base/operation-history.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
git -C "$root" archive "$revision" tools/__init__.py tools/qualification/__init__.py \
    tools/qualification/installed_identity.py \
    tools/qualification/operation_{research,science}.py tests/unit/operation_science_test.py \
    tests/integration/{chart_reference,correction_reference,geometry_reference,native_fibres}.py \
    tests/integration/scroll_tile_product.py records/compatibility{,-59}.csv records/operation-checks.json \
    tools/repo/sources.py provenance/{active.lock,sources.lock,import}.json | tar -xf - -C "$work"
(
    cd "$work"
    sha256sum --check --quiet <<'HASHES'
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  tools/__init__.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  tools/qualification/__init__.py
525b95f713c5e73e5f5c088036396254f393110662eb262199914527807b78fa  tools/qualification/installed_identity.py
030fd605f9088b70b2497cac8185f55e7f95595b55cf3c0f2cd87dadeb6cd174  tools/qualification/operation_research.py
382cbaaa2af2e4958418f0535838ea42cb763720da92341f03eff5ebaad99e32  tools/qualification/operation_science.py
a617fc24a1cdfdf72497d14ad0ba0a2f961c6a6e38771e869c70cadce8e8668f  tests/unit/operation_science_test.py
dd7fbbf234bb118b01c92d17307f268d605dacba8abc4fd358d3d8de4a47b55e  tests/integration/scroll_tile_product.py
9cbf7b633eb475bd7c6ddc87570c388ca1364c805760b7ef3e732a3cd6377170  tests/integration/chart_reference.py
378dcf36ace8bf4ac9fb2a392734f9d93bc0f6817d6b20926accee93380055dc  tests/integration/correction_reference.py
eed7f203f3203f7d654d6ed46d16dad790210920478e567af27157d212bf75d8  tests/integration/geometry_reference.py
90be869070fd7e3f6c19f5bfcf78d483c6f256f12a73c04f489bb82d665dfe00  tests/integration/native_fibres.py
fdab3b526bc74b0ae0f474ea18de45bf2c5b4d1bc1627d59896f2fdb97e00a92  records/compatibility-59.csv
f0f39bea372ebfe76f2cc6bbc7a3aad2951df101dd1f5debb1706c3ce1f3108d  records/compatibility.csv
2d9bea89a722de6a8bd4d5a20530e120572a4107a981feac499e60221bd5c6bf  records/operation-checks.json
ea7e8a4fa2363d176272f5e7bb0622b6c4b37cf02669bc6d1234e1e901d927c8  tools/repo/sources.py
c59f82a7e0c136322ed9a361049faf495867f2676ecae8e161f6b7214fc18f70  provenance/active.lock.json
60e7dff7a2bc26b189efef83512173d7c8e4d091691e44404ef388f13db1f0c8  provenance/sources.lock.json
a2f959baeeb85637d752d205ff78f1a2fd32df3dcd2abd52d3fc4b8f76753766  provenance/import.json
HASHES
)
checks=records/operation-checks.json
if [[ ! -f $root/$checks || -L $root/$checks ]] || ! cmp -s "$root/$checks" "$work/$checks"; then
    echo "Active $checks differs from $revision" >&2
    exit 1
fi
case $1 in
    source) cat "$work/$script"; exit ;;
    unit)
        # Only the fresh Git export and the standard library are on the import path.
        cd "$work"
        "${PYTHON:-python3.12}" -ESB -m unittest discover -s tests/unit -p operation_science_test.py
        exit ;;
esac

[[ ${SCIENCE_PYTHON:-} == /* ]] || { echo 'Set an absolute SCIENCE_PYTHON' >&2; exit 2; }
# The pinned source checker needs HEAD and the Core archive. Keep its writes private.
git init -q --template= "$work"
git -C "$root" rev-parse --path-format=absolute --git-path objects > "$work/.git/objects/info/alternates"
git -C "$work" update-ref --no-deref HEAD "$revision"
[[ $(git -C "$work" rev-parse "$cli:components/cli") == "$(jq -er .active_trees.cli "$work/provenance/import.json")" ]]
git -C "$work" restore --source="$cli" --staged --worktree -- components/cli
git -C "$work" diff --quiet "$cli" -- components/cli
git -C "$work" restore --source="$revision" --staged --worktree -- components/core
export CUDA_VISIBLE_DEVICES='' WINDING_FLATBOI_OFFLINE=1
cd "$work"
"$SCIENCE_PYTHON" -I -B tools/repo/sources.py --prepare-core
# Invoke the archived wheel auditor for the two historical projects only.
"$SCIENCE_PYTHON" -I -B -c '
import importlib.util, json, runpy, sys, sysconfig, tomllib
from pathlib import Path
from importlib.metadata import distribution
audit = runpy.run_path("tools/qualification/installed_identity.py")
site = Path(sysconfig.get_path("purelib")).resolve()
for project, module in (("components/cli", "winding_field"), ("components/core", "field_store")):
    spec = importlib.util.find_spec(module)
    if not spec or not spec.origin:
        raise SystemExit(f"Missing reference import: {module}")
    origin = Path(spec.origin).resolve(strict=True)
    if origin.is_relative_to(sys.argv[1]) or origin.is_relative_to(Path.cwd()):
        raise SystemExit(f"Unexpected source import: {module}")
    meta = tomllib.loads((Path(project) / "pyproject.toml").read_text())["project"]
    dist = distribution(meta["name"])
    installed = Path(dist.locate_file("")).resolve(strict=True)
    if installed != site:
        # A private overlay may reference an external venv via a path-only .pth.
        prefix = installed.parent.parent.parent
        expected = Path(sysconfig.get_path("purelib", vars={"base": str(prefix)}))
        if installed != expected or not (prefix / "pyvenv.cfg").is_file():
            raise SystemExit(f"Unexpected wheel directory: {module}")
    if not origin.is_relative_to(installed):
        raise SystemExit(f"Unexpected source import: {module}")
    url = json.loads(dist.read_text("direct_url.json") or "{}")
    if url.get("dir_info", {}).get("editable"):
        raise SystemExit(f"Editable install: {module}")
    print(json.dumps(audit["check"](meta, audit["payload"](Path.cwd(), project, Path("audit")))))
' "$root" >&2
case $1 in
    tiles) "$SCIENCE_PYTHON" -I -B tests/integration/scroll_tile_product.py ;;
    science) "$SCIENCE_PYTHON" -I -B tools/qualification/operation_science.py "${@:3}" --output "$2" ;;
    *)
        sha256sum "$2" > candidate.sha256
        cat candidate.sha256 >&2
        if [[ $1 == fibres ]]; then
            "$SCIENCE_PYTHON" -I -B tests/integration/native_fibres.py
        else
            "$SCIENCE_PYTHON" -I -B "tests/integration/${1}_reference.py" "${@:2}"
        fi
        sha256sum --check --quiet candidate.sha256 ;;
esac
