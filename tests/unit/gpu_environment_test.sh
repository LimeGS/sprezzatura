#!/usr/bin/env bash
# Exercise the real preflight with synthetic installed packages and device facts.
set -eu
source tests/unit/ci_test_helpers.sh
ci=$work/checkout/tools/ci
guard=$ci/gpu_environment.sh
locks=$ci/locks
mkdir -p "$locks"
cp tools/ci/gpu_environment.sh "$guard"
cp tools/ci/locks/*cu12* "$locks/"
ln -s "$PWD/python" "$work/checkout/python"
"$python" -I -m venv --without-pip "$work/science"
py=$work/science/bin/python
site=$work/science/lib/python3.12/site-packages
check=(bash "$guard" "$py")
pins=(bash -c 'source "$1"; gpu_pins "$2" "$3"' test "$guard" "$py")

install_pin() {
    local dist=$site/${1//-/_}-1.dist-info
    mkdir -p "$dist"
    printf 'Name: %s\nVersion: %s\n' "$1" "$2" > "$dist/METADATA"
}

install_profile() {
    local pin
    while read -r pin; do
        install_pin "${pin%%==*}" "${pin#*==}"
    done < "$1"
}

for cuda in 12.8 12.9; do
    expect 1 PackageNotFoundError "${check[@]}" --verify "$cuda"
done
for cuda in None 13.5; do
    expect 1 Unsupported "${check[@]}" --verify "$cuda"
done
"${pins[@]}" 12.9 > "$work/extra"
grep -Fxq nvidia-cublas-cu12==12.9.2.10 "$work/extra"
install_profile "$work/extra"
expect 0 '' "${check[@]}" --verify 12.9
install_pin nvidia-cublas-cu12 12.8.4.1
expect 1 nvidia-cublas-cu12 "${check[@]}" --verify 12.9

# Derive the installer inventory independently of gpu_pins.
awk '/^[^ #]+==/ {print $1}' "$locks"/{cli,slim}-cu128.txt > "$work/installer"
grep -Fxq torch==2.10.0+cu128 "$work/installer"
grep -Fxq nvidia-cublas-cu12==12.8.4.1 "$work/installer"
grep -Fxq nvidia-cuda-nvcc-cu12==12.8.93 "$work/installer"
install_profile "$work/installer"
expect 0 '' "${check[@]}" --verify 12.8
"${pins[@]}" 12.8 > "$work/profile"
grep -E '^(torch|triton|cuda-|nvidia-|cupy-|fastrlock)' "$work/installer" > "$work/expected"
diff -u "$work/expected" "$work/profile"
while read -r pin; do
    name=${pin%%==*}
    install_pin "$name" wrong
    expect 1 "$name" "${check[@]}" --verify 12.8
    install_pin "$name" "${pin#*==}"
done < "$work/profile"

cat > "$site/torch.py" <<'PY'
import os
from types import SimpleNamespace
version = SimpleNamespace(cuda="12.8")
caps = [(8, 9), (8, int(os.getenv("MINOR", "0")))]
cuda = SimpleNamespace(
    is_available=lambda: os.getenv("AVAILABLE", "yes") == "yes",
    device_count=lambda: int(os.getenv("COUNT", "2")),
    get_device_capability=lambda i: caps[i],
    get_device_properties=lambda i: SimpleNamespace(name="gpu", uuid=os.environ[f"ID{i}"]),
)
PY
cgroup=$work/cgroup
mkdir -p "$cgroup" "$work/limit"
printf 'max\n' > "$cgroup/memory.max"
printf '1\n' > "$cgroup/memory.current"
printf '100\n' > "$work/limit/memory.max"
printf '100\n' > "$work/limit/memory.current"
export SPREZZATURA_CGROUP_ROOT="$cgroup"
mock nvcc <<'SH'
exit 92
SH
mock nvidia-smi <<'SH'
[[ $* == '--query-gpu=uuid --format=csv,noheader' ]]
echo called >> "$TMPDIR/called"
echo GPU-00000000-0000-0000-0000-000000000001
echo GPU-00000000-0000-0000-0000-000000000002
SH
export ID0=00000000-0000-0000-0000-000000000001 ID1=00000000-0000-0000-0000-000000000002
export CUDACXX=nvcc CXX=c++
unset AVAILABLE COUNT MINOR
probe=("${check[@]}" "$work/out" --devices)
expect 0 '' "${probe[@]}" 1
diff -u <(echo 89) "$work/stdout"
[[ ! -e $work/called ]]
expect 0 '' "${probe[@]}" 2
diff -u <(echo '80;89') "$work/stdout"
[[ -s $work/called ]]
expect 0 '' env MINOR=9 "${probe[@]}" 2
diff -u <(echo 89) "$work/stdout"
expect 1 distinct env ID1="$ID0" "${probe[@]}" 2
expect 1 'cannot confirm physical' env ID1="${ID1%2}3" "${probe[@]}" 2
expect 1 '2 usable' env COUNT=1 "${probe[@]}" 2
expect 1 '1 usable' env AVAILABLE=no "${probe[@]}" 1
expect 1 headroom env SPREZZATURA_CGROUP_ROOT="$work/limit" "${probe[@]}" 1
expect 1 'outside the checkout' "${check[@]}" "$ci"
expect 1 'Usage:' "${probe[@]}" 3

slim=$locks/slim-cu128.txt
original=tools/ci/locks/slim-cu128.txt
: > "$slim"
expect 1 'Incomplete CUDA 12.8' "${pins[@]}" 12.8
cat "$original" "$original" > "$slim"
expect 1 'Invalid CUDA 12.8' "${pins[@]}" 12.8
sed 's/nvidia-cudss-cu12==/nvidia-cudss-cu12>=/' "$original" > "$slim"
expect 1 'Invalid CUDA 12.8' "${pins[@]}" 12.8
cp "$original" "$slim"
sed '/^nvidia-cudnn-cu12==/d' tools/ci/locks/cli-cu128.txt > "$locks/cli-cu128.txt"
expect 1 nvidia-cudnn-cu12 "${pins[@]}" 12.8
sed 's/cuda-slim = \[/cuda-slim = ["cupy-cuda12x==1.2.3",/' \
    tools/ci/locks/slim-cu129.toml > "$locks/slim-cu129.toml"
expect 1 cupy-cuda12x "${pins[@]}" 12.9
