#!/usr/bin/env bash
# Check the exact test sources and invocation without importing a CUDA package.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p build
tmp=$(mktemp -d "$PWD/build/slim-hook.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
export log=$tmp/commands
cat > "$tmp/probe" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if [[ $1 == profile ]]; then
    echo "$*" >> "$log"
    exit "${native_status:-0}"
fi
[[ $1 == -I && $2 == -B ]]
shift 2
work=$TMPDIR
[[ $work == "$PWD"/build/slim-replay.* && -d $work ]]
echo "$work" >> "$log.roots"
base=b2fd36dc8a1ecc0592647b7349c203a0ff1da8dd
for file in "${1#"$work/"}" tools/ci/check_slim_cuda.py; do
    git --no-replace-objects cat-file blob "$base:$file" | cmp - "$work/$file"
done
case $1 in
    */cudss_direct.py|*/check_cudss_direct.py)
        [[ $work/engine -ef $PWD/engine ]]
        git --no-replace-objects cat-file blob "$base:tools/ci/direct_slim.py" | cmp - "$work/tools/ci/direct_slim.py" ;;
esac
case $1 in
    */cudss_direct.py) [[ $work/tests/integration/cudss_host.cpp -ef $PWD/tests/integration/cudss_host.cpp ]] ;;
    */bench_slim_direct.py) [[ ! -e $work/components ]] ;;
    *)
        for name in native_charts.py native_global.py slim_cuda.py slim_cuda.cu _cudss.py; do
            file=components/cli/src/winding_field/flattening/$name
            git --no-replace-objects cat-file blob "d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2:$file" | cmp - "$work/$file"
        done ;;
esac
echo "${1##*/} ${*:2}" >> "$log"
exit "${replay_status:-0}"
EOF
chmod +x "$tmp/probe"
for mode in host installed cuda direct; do
    bash tools/ci/replay_slim.sh "$mode" "$tmp/probe"
done
grep -Fxq 'installed_dependencies.py InstalledCudaAdapter' "$log"
profiles=(bash tools/ci/slim_profiles.sh "$tmp/probe" "$tmp/probe" --candidate /absolute --candidate-sha256 hash)
"${profiles[@]}"
grep -Fxq 'profile --candidate /absolute --candidate-sha256 hash' "$log"
grep -Fxq 'bench_slim_direct.py --candidate /absolute --candidate-sha256 hash' "$log"
if native_status=7 "${profiles[@]}"; then exit 1; else [[ $? == 7 ]]; fi
if replay_status=8 "${profiles[@]}"; then exit 1; else [[ $? == 8 ]]; fi
[[ $(grep -Fc 'bench_slim_direct.py --candidate' "$log") == 3 ]]
while IFS= read -r work; do [[ ! -e $work ]]; done < "$log.roots"
echo "SLIM replay hooks passed; no GPU checks ran"
