#!/usr/bin/env bash
# Exercise the real dispatcher with local substitutes for Git, pip, Core and Torch.
set -euo pipefail
tmp=${1:?isolated test directory}
export root=$tmp/checkout TMPDIR=$tmp
runner=$(realpath -e "$QUALIFICATION_BUILD/qualification")
interpreter=$(command -v "${PYTHON:-python3.12}")
if [[ $interpreter != /* ]]; then interpreter=$PWD/$interpreter; fi
export runner interpreter
mkdir -p "$tmp/bin" "$root"/{tools/{qualification,repo},provenance,components/core/{src,tools},python/sprezzatura/tests}
cp tools/qualification/{qualification,installed_proof}.sh "$root/tools/qualification/"
cp python/sprezzatura/tests/compare_gpus.py "$root/python/sprezzatura/tests/"
cd "$root"
run=(bash tools/qualification/qualification.sh)
export PATH="$tmp/bin:$PATH"
echo '{}' > provenance/active.lock.json
echo '{}' > provenance/sources.lock.json
echo aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa > head
cat > "$tmp/bin/git" <<'SH'
#!/usr/bin/env bash
set -eu
if [[ $1 == -C ]]; then shift 2; fi
case "$*" in
    'rev-parse HEAD') cat "$root/head" ;;
    'status --porcelain') echo "${DIRTY:-}" ;;
    *) exit 1 ;;
esac
SH
cat > "$tmp/bin/make" <<'SH'
#!/usr/bin/env bash
set -eu
for arg; do
    if [[ $arg == BUILD=* ]]; then
        dir=${arg#BUILD=}
        mkdir -p "$dir"
        cp "$runner" "$dir/qualification"
        exit
    fi
done
exit 1
SH
chmod +x "$tmp/bin/"{make,git}
for layout in same child executable; do
    out="$tmp/proposed output"
    case $layout in
        same) build=$out ;;
        child) build=$out/subdir ;;
        executable) build=$tmp/build; out=$build/qualification ;;
    esac
    for form in separate joined; do
        args=(--output "$out")
        if [[ $form == joined ]]; then args=("--output=$out"); fi
        QUALIFICATION_BUILD="$build" "${run[@]}" test-ct "${args[@]}" --plan |
            jq -e --arg out "$out" '.output == $out and .status == "NOT_RUN"' >/dev/null
        [[ ! -e $out ]]
    done
done
export QUALIFICATION_BUILD=$tmp/compiled
cat > tools/repo/sources.sh <<'SH'
set -eu
echo "$*" >> "$TMPDIR/sources"
case $1 in
    --core-tree) [[ $2 == "$(<"$root/head")" ]]; echo pinned ;;
    --prepare-core) touch "$root/components/core/tools/smoke_installed_certification.py" ;;
    --check-core) [[ ! -e $root/tampered ]] ;;
    *) exit 1 ;;
esac
SH

reject() {
    if "${run[@]}" "$@" > "$tmp/rejected" 2>&1; then
        echo "unexpected success: $*" >&2
        exit 1
    fi
}

dist="$tmp/distribution set"
export PYTHON="$tmp/bin/create-env" binary="$tmp/bin/native"
mkdir -p "$dist/core"
cat > "$PYTHON" <<'SH'
#!/usr/bin/env bash
set -eu
[[ $# == 5 && $1 == -I && $2 == -B && $3 == -m && $4 == venv && $5 == "$PWD/env" && $PWD != "$root" ]]
mkdir -p "$5/bin"
cp "$TMPDIR/bin/probe" "$5/bin/python"
echo venv >> "$TMPDIR/proof"
SH
cat > "$tmp/bin/probe" <<'SH'
#!/usr/bin/env bash
set -eu
[[ $1 == -I && $0 == "$PWD/env/bin/python" ]]
if [[ $2 == -m ]]; then
    [[ $# == 6 && $3 == pip && $4 == install && $5 == --no-cache-dir && $6 == "$PWD/$artifact" ]]
    [[ $(<"$6") == reference ]]
    echo pip >> "$TMPDIR/proof"
else
    [[ $# == 3 && $2 == -B && $3 == "$root/components/core/tools/smoke_installed_certification.py" && -f $3 ]]
    echo smoke >> "$TMPDIR/proof"
fi
SH
cat > "$tmp/bin/native_certificate" <<'SH'
#!/usr/bin/env bash
set -eu
[[ $# == 3 && $1 == "$binary" && $2 == --historical-core && $3 == "$PWD/env" ]]
echo certificate >> "$TMPDIR/proof"
[[ ! -v FAIL_CHECKER ]]
SH
touch "$binary"
chmod +x "$tmp/bin/"*
for kind in wheel sdist; do
    export artifact=core.whl
    if [[ $kind == sdist ]]; then artifact=core.tar.gz; fi
    proof=(installed-proof "$kind" "$dist" "$binary")
    echo reference > "$dist/core/$artifact"
    sha=$(sha256sum < "$dist/core/$artifact")
    jq -n --arg name "$artifact" --arg sha "${sha%% *}" \
        '{core:{source_tree:"pinned",artifacts:{($name):{sha256:$sha}}}}' > "$dist/packages.json"
    : > "$tmp/proof"
    "${run[@]}" "${proof[@]}"
    diff -u <(printf '%s\n' venv pip smoke certificate) "$tmp/proof"
    FAIL_CHECKER=1 reject "${proof[@]}"
    : > "$tmp/proof"
    cp "$dist/packages.json" "$tmp/valid"
    sed 's/"sha256":/"sha256":"incorrect","sha256":/' "$tmp/valid" > "$dist/packages.json"
    reject "${proof[@]}"
    [[ ! -s $tmp/proof ]]
    mv "$tmp/valid" "$dist/packages.json"
    ln -s "$artifact" "$dist/core/other-$artifact"
    reject "${proof[@]}"
    rm "$dist/core/other-$artifact"
    echo changed > "$dist/core/$artifact"
    reject "${proof[@]}"
    echo reference > "$dist/core/$artifact"
    sed -i s/pinned/stale/ "$dist/packages.json"
    reject "${proof[@]}"
    [[ ! -s $tmp/proof ]]
done

# Exclude site-packages even if the runner has a real CUDA installation.
cat > "$PYTHON" <<'SH'
#!/usr/bin/env bash
set -eu
[[ $1 == -I && $2 == -B && $3 == python/sprezzatura/tests/compare_gpus.py ]]
exec "$interpreter" -S "$@"
SH
cat > "$tmp/bin/nvidia-smi" <<'SH'
#!/usr/bin/env bash
[[ $* == '--query-gpu=uuid --format=csv,noheader' ]] || exit 1
printf 'GPU-00000000-0000-0000-0000-%012d\n' 1 2
SH
chmod +x "$tmp/bin/nvidia-smi"
cat > components/core/src/torch.py <<'PY'
import os
from types import SimpleNamespace
__version__ = "stub"
float64 = "FP64"
version = SimpleNamespace(cuda="stub")
cuda = SimpleNamespace(
    device_count=lambda: 2,
    get_device_properties=lambda i: SimpleNamespace(
        uuid="00000000-0000-0000-0000-00000000000" + (os.getenv("SECOND", "2") if i else "1"),
        name="test"),
    synchronize=lambda dev: None,
    reset_peak_memory_stats=lambda dev: None,
    max_memory_allocated=lambda dev: 1024,
)
PY
cat > components/core/src/block_solver.py <<'PY'
from types import SimpleNamespace
def solve_field(device):
    return SimpleNamespace(device=device, dtype="FP64"), {}
PY
cat > components/core/src/numpy.py <<'PY'
from types import SimpleNamespace
float64 = "FP64"
def isfinite(field):
    return SimpleNamespace(all=lambda: True)
PY
cat > components/core/src/test_block_coarse.py <<'PY'
import block_solver, hashlib, os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from pathlib import Path
COLOURED = {"colour": True}
def problem(root, shape, pairs):
    assert shape == (20, 16, 16) and not pairs
    return root
def run(folder, base, chunk, *, sweeps, resume, on_sweep, device, local_workers, local_devices, colour):
    assert chunk == 8 and colour and sweeps == 3 and device == "cuda:0"
    checkpoint = folder / "CHECKPOINT.json"
    if resume:
        assert checkpoint.read_text() == "1"
    else:
        folder.mkdir()
    first = int(resume)
    with ThreadPoolExecutor(local_workers) as pool:
        for sweep in range(first, sweeps + 1):
            if sweep > first:
                list(pool.map(lambda dev: block_solver.solve_field(device=dev), local_devices * (12 // local_workers)))
            checkpoint.write_text(str(sweep))
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            if on_sweep(SimpleNamespace(sweep=sweep, snapshot=SimpleNamespace(checkpoint_sha256=digest))):
                break
    if resume and os.getenv("CHANGE_HEAD"):
        Path("head").write_text("changed")
    return dict(completed_sweeps=list(range(sweep)), local_solves_converged=True,
                status="CHECKPOINTED_STOP" if sweep == 1 else "SWEEP_BUDGET_REACHED")
def field(folder):
    last = int((folder / "CHECKPOINT.json").read_text())
    payload = b"different" if folder.name == "split" and os.getenv("MISMATCH") else b"field"
    return SimpleNamespace(shape=(20, 16, 16), dtype="FP64", tobytes=lambda: payload), {
        "progress":{"completed_sweeps":list(range(last))}}
PY
: > "$tmp/sources"
"$interpreter" -I -S -B -c '
import runpy, sys
sys.path.insert(0, "components/core/src")
sys.argv = ["python/sprezzatura/tests/compare_gpus.py", "--inventory"]
runpy.run_path(sys.argv[0], run_name="__main__")
'
"${run[@]}" compare-gpus | jq -e --arg head "$(<head)" '
    .candidate == $head and (.devices | length == 2) and
    [.trials[].sweeps] == [[0,1,2,3],[0,1,2,3],[0,1],[1,2,3]] and
    .trials[2].end_checkpoint == .trials[3].start_checkpoint' >/dev/null
diff -u <(printf '%s\n' --prepare-core --check-core) "$tmp/sources"
SECOND=1 reject compare-gpus
SECOND=3 reject compare-gpus
MISMATCH=1 reject compare-gpus
DIRTY=1 reject compare-gpus
touch tampered
reject compare-gpus
rm tampered
CHANGE_HEAD=1 reject compare-gpus
