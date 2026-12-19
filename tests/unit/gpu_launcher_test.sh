#!/usr/bin/env bash
# Stop at the mocked compiler or campaign. No device or package installation is needed.
set -eu
source tests/unit/ci_test_helpers.sh
[[ $OSTYPE == linux* ]] || exit 0
mkdir -p "$work/repo/tools/ci"
cp tools/ci/{prepare_gpu,qualify_gpu,ci_gpu}.sh "$work/repo/tools/ci/"
cd "$work/repo"
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE CUDAARCHS GPU_PROFILE
export SCIENCE_PYTHON=$work/bin/science CUDA_VISIBLE_DEVICES=''
export FIRST=GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa SECOND=GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb
export BUSY_ONE=2761 BUSY_ZERO='' UTILIZATION=0 QUERY_EXIT=0 CAP_ZERO=8.9 CAP_ONE=9.0
export CHANGE_CHECKOUT='' INJECT_FAILURE=''
mock gpu_environment.sh <<'SH'
[[ $# == 4 && $1 == "$SCIENCE_PYTHON" && $2 == "$OUT" && $3 == --devices ]]
echo "$4" > "$OUT-devices"
echo 89
SH
mv "$work/bin/gpu_environment.sh" tools/ci/
mkdir tools/qualification
mock installed_identity.sh <<'SH'
[[ $PYTHON == "$SCIENCE_PYTHON" && $* == "--root $PWD" ]]
SH
mv "$work/bin/installed_identity.sh" tools/qualification/
git init -q
git add tools
git -c user.name=Test -c user.email=test@example.invalid commit -qm fixture
sha=$(git rev-parse HEAD)
mock science <<'SH'
exit 93
SH
mock make <<'SH'
[[ $CUDAARCHS == 89 && $2 == "OUT=$OUT/$1" ]]
if [[ -n $CHANGE_CHECKOUT ]]; then echo changed > tools/ci/qualify_gpu.sh; fi
echo "$1" >> "$OUT-campaigns"
mkdir -p "$OUT/$1"
cd "$OUT/$1"
echo '{}' > result.json
sha256sum result.json > SHA256
job=gpu-single
[[ $1 == test-multigpu ]] && job=gpu-multi
echo "$job" > "$job.log"
mkdir -p "$job/receipts"
printf 'slim\n' > "$job/receipts/slim.log"
printf 'profile\n' > "$job/receipts/slim-profile.log"
printf 'oracle\n' > "$job/receipts/oracle-0.log"
if [[ $1 == test-cuda && $INJECT_FAILURE == 1 ]]; then exit 1; fi
SH
mock nvidia-smi <<'SH'
case "$1 $2" in
    "--id=0 --query-gpu=uuid,utilization.gpu") echo "$FIRST, $UTILIZATION" ;;
    "--id=1 --query-gpu=uuid,utilization.gpu") echo "$SECOND, 0" ;;
    "--id=$FIRST --query-compute-apps=pid") echo "$BUSY_ZERO"; exit "$QUERY_EXIT" ;;
    "--id=$SECOND --query-compute-apps=pid") echo "$BUSY_ONE" ;;
    "--id=$FIRST --query-gpu=compute_cap") echo "$CAP_ZERO" ;;
    "--id=$SECOND --query-gpu=compute_cap") echo "$CAP_ONE" ;;
    *) exit 93 ;;
esac
SH
mock uv <<'SH'
exit 94
SH
mock cmake <<'SH'
exit 0
SH
mock compiler <<'SH'
echo "$0" > "$OUT/compiler-path"
echo "$CUDA_VISIBLE_DEVICES" > "$OUT-visible"
exit 17
SH
ln -s compiler "$work/bin/nvcc"
for target in "$work" "$PWD/work" "$work/repo/../other"; do
    expect 1 'outside the checkout' bash tools/ci/prepare_gpu.sh "$sha" "$target"
done
[[ ! -e $PWD/work && ! -e $work/other ]]

dispatch=(bash tools/ci/ci_gpu.sh "$sha")
export OUT=$work/rejected
expect 1 'Select multi_gpu' "${dispatch[@]}" ''
expect 1 'identity or utilization' env FIRST=N/A "${dispatch[@]}" false
expect 1 'compute clients' env BUSY_ZERO=555 "${dispatch[@]}" false
expect 1 'active' env UTILIZATION=100 "${dispatch[@]}" false
expect 1 'utilization' env UTILIZATION=N/A "${dispatch[@]}" false
expect 1 '' env QUERY_EXIT=1 "${dispatch[@]}" false
expect 1 'GPU 1 has compute clients' "${dispatch[@]}" true
expect 1 'duplicates' env SECOND="$FIRST" BUSY_ONE='' "${dispatch[@]}" true
expect 1 'Unknown GPU profile' env GPU_PROFILE=other "${dispatch[@]}" false
[[ ! -e $OUT ]]

export OUT=$work/single
expect 17 '' "${dispatch[@]}" false
diff -u <(echo "$FIRST") "$OUT-visible"
diff -u <(echo "$sha") "$OUT/receipts/revision"
export OUT=$work/dual
expect 17 '' env BUSY_ONE='' "${dispatch[@]}" true
diff -u <(echo "$FIRST,$SECOND") "$OUT-visible"
diff -u <(echo "$sha") "$OUT/receipts/revision"
export OUT=$work/resolved GPU_PROFILE=native
expect 17 '' "${dispatch[@]}" false
diff -u <(echo "$work/bin/compiler") "$OUT/compiler-path"

rm "$work/bin/nvcc"
mock nvcc <<'SH'
case "$1" in
    --version) exit 0 ;;
    --list-gpu-code) printf 'sm_89\nsm_90\n' ;;
    *) printf '%s\n' "$@" > "$OUT/flags"; exit 18 ;;
esac
SH
export OUT=$work/unsupported
expect 1 'does not support sm_120' env CAP_ZERO=12.0 "${dispatch[@]}" false
[[ ! -e $OUT/flags ]]
export OUT=$work/architectures
expect 18 '' env BUSY_ONE='' "${dispatch[@]}" true
grep '^-gencode' "$OUT/flags" > "$work/gencode"
diff -u - "$work/gencode" <<'FLAGS'
-gencode=arch=compute_89,code=sm_89
-gencode=arch=compute_90,code=sm_90
FLAGS
diff -u <(printf '%s,8.9\n%s,9.0\n' "$FIRST" "$SECOND") "$OUT/receipts/architectures.csv"

launch=(bash tools/ci/qualify_gpu.sh "$sha")
export OUT=$work/opt-in
expect 1 'clean checkout' "${launch[@]}" --unknown
[[ ! -e $OUT ]]
expect 0 unverified "${launch[@]}" --single
diff -u <(echo 1) "$OUT-devices"
diff -u <(echo test-cuda) "$OUT-campaigns"
[[ -s $OUT/receipts/test-cuda/result.json && ! -e $OUT/receipts/test-multigpu ]]
for failure in 0 1; do
    export OUT=$work/default-$failure
    expect "$failure" '' env INJECT_FAILURE="$failure" "${launch[@]}"
    diff -u <(echo 2) "$OUT-devices"
    diff -u <(printf 'test-cuda\ntest-multigpu\n') "$OUT-campaigns"
done
for action in test-cuda test-multigpu; do
    job=gpu-single
    [[ $action == test-multigpu ]] && job=gpu-multi
    diff -u <(printf '%s\n' "$job") "$work/default-0/receipts/$action/$job.log"
    diff -u <(printf 'slim\n') "$work/default-0/receipts/$action/receipts/slim.log"
    diff -u <(printf 'profile\n') "$work/default-0/receipts/$action/receipts/slim-profile.log"
    diff -u <(printf 'oracle\n') "$work/default-0/receipts/$action/receipts/oracle-0.log"
done
[[ ! -e "$work/default-1/receipts/test-cuda/gpu-single.log" ]]
diff -u <(printf 'gpu-multi\n') "$work/default-1/receipts/test-multigpu/gpu-multi.log"
export OUT=$work/changed
expect 1 'changed during qualification' env CHANGE_CHECKOUT=yes "${launch[@]}" --single
