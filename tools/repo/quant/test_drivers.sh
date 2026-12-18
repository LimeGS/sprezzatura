#!/usr/bin/env bash
set -euo pipefail
q=$1
fixture=$2
work=$(mktemp -d "$PWD/quant tests;XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cd "$work"
export TMPDIR=$work OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
unset SPREZZATURA_NN_CHECKPOINT_SHA256
export SPREZZATURA_NN_PRECISION_PROFILE=ambient SPREZZATURA_NN_SURFACE_INPUT=raw
sha() { sha256sum "$1" | cut -d' ' -f1; }
check() { jq -e "$2" "$1" >/dev/null; }
reject() {
    local message=$1
    shift
    if "$@" >stdout 2>stderr; then
        echo "unexpected success: $*" >&2
        exit 1
    else
        local rc=$?
        if [[ $1 == replay && $rc != 1 ]]; then
            echo "expected replay error 1, got $rc: $*" >&2
            exit 1
        fi
    fi
    grep -Fq "$message" stderr || { cat stderr >&2; exit 1; }
    echo "rejected: $message"
}
edit() {
    jq -c "$2" "$1" >edited
    mv edited "$1"
}
cube() { head -c 32768 /dev/zero | tr '\000' "$2" >"$1"; }
cube calibration '\001'
cube search '\002'
cube validation '\003'
printf stable >ck
pin=$(sha ck)
cat >manifest <<EOF
{"schema":"sprezzatura-ct-v1","side":32,"windows":[
{"source":"test","volume":"test","origin_zyx":[0,0,0],"path":"calibration","split":"calibration","sha256":"$(sha calibration)"},
{"source":"test","volume":"test","origin_zyx":[32,0,0],"path":"search","split":"search","sha256":"$(sha search)"},
{"source":"test","volume":"test","origin_zyx":[64,0,0],"path":"validation","split":"validation","sha256":"$(sha validation)"}]}
EOF
"$q" dataset manifest --verify
cat >profile <<EOF
{"schema":"sprezzatura-precision-v1","model":"winding","device":"cpu","checkpoint_sha256":"$pin",
"layers":{"a":{}},"status":"validated","side":64,"border":8,"settings":{"SPREZZATURA_NN_SURFACE_INPUT":"raw"}}
EOF
cat >plan <<EOF
{"checkpoint":"ck","ct":"search","stream":{"spacing_xyz":[1,1,1]},"winding_plan":"PLAN.json",
"recipe":{"sheet_step":2,"surface":{"level":0.5}}}
EOF
jq -nc '[range(2048)]' >windows-0.json
echo '[2048]' >windows-1.json
echo 'stale' >windows-2.json
echo "{\"schema\":\"winding-surface-scroll-paged-v1\",\"count\":2049,\"pages\":[\"$(sha windows-0.json)\",\"$(sha windows-1.json)\"]}" >PLAN.json
replay() {
    "$q" replay --binary "$fixture" --worker "$fixture" --profile profile --plan plan --output "$1" >report
}
failed() {
    local rc=0
    replay "$1" || rc=$?
    [[ $rc == 2 && ! -e $1/deployment-profile.json ]]
    check "$1/comparison.json" ".passed==false and (.violations|index(\"$2\")!=null)"
    echo "blocked deployment: $2"
}
replay legacy
check report ".passed and .sha256.offline==\"$(sha "$q")\" and .surface_input==\"scaled\" and .metrics.field.isolevel_turns==0.25 and .metrics.uv.reference_relative_area_error_p95==0"
cmp profile legacy/deployment-profile.json
check legacy/comparison.json '.passed'
edit plan '.recipe.fixture="block-profile"'
reject 'deployment-profile.json' replay blocked-profile
[[ $(<blocked-profile/deployment-profile.json) == existing && ! -e blocked-profile/comparison.json ]]
edit plan '.recipe.fixture="block-report"'
reject 'comparison.json' replay blocked-report
[[ $(<blocked-report/comparison.json) == existing && ! -e blocked-report/deployment-profile.json ]]
edit plan 'del(.recipe.fixture)'
for arm in bf16 profile; do
    dir=legacy/$arm/stream/winding-surface
    cmp windows-1.json "$dir/windows-1.json"
    [[ ! -e $dir/windows-2.json ]]
done
reject 'fresh directory' replay legacy
edit profile '.code={"quant-offline":"wrong"}'
reject 'comparator mismatch' replay mismatch
edit profile 'del(.code)'
echo '[]' >windows-1.json
reject 'invalid winding page checksum' replay corrupt
[[ ! -e corrupt/deployment-profile.json ]]
echo '[2048]' >windows-1.json
edit plan '.stream.fixture="page"'
reject 'changed during replay' replay changed
[[ ! -e changed/deployment-profile.json ]]
for mode in missing wrong; do
    edit plan ".stream.fixture=\"$mode\""
    reject 'surface input' replay "$mode"
done
edit plan '.stream.fixture="receipt"'
reject 'precision or checkpoint' replay receipt
edit plan 'del(.stream.fixture)'
edit profile '.status="candidate"'
reject 'validated' replay candidate
edit profile '.status="validated"|.surface_input="raw"'
reject 'surface input' replay schema
edit profile '.schema="sprezzatura-precision-v2"|.output_adapter={}'
reject 'adapter surface input' replay adapter
edit profile 'del(.output_adapter)'
edit profile '.settings.SPREZZATURA_NN_SURFACE_INPUT="scaled"'
reject 'inconsistent profile surface input' replay settings
edit profile '.settings.SPREZZATURA_NN_SURFACE_INPUT="raw"'
edit plan '.surface_input="scaled"'
reject 'surface input' replay conflict
edit plan 'del(.surface_input)'
replay raw
check report '.runs.bf16.surface_input=="raw" and .runs.profile.surface_input=="raw"'
echo '{"schema":"winding-surface-scroll-v1","windows":[]}' >PLAN.json
edit profile '.overlap_power=2'
failed overlap 'unverified non-air overlap'
edit profile '.reference_border=4'
failed protected 'protected BF16 pass count'
edit plan '.stream.fixture="protected"'
replay coupled
check report '.passed and .runs.profile.stream_audit.protected_passes==2 and .runs.profile.stream_audit.overlap_edges==1'
edit profile 'del(.reference_border,.overlap_power)|.adaptive={}|.max_retry=1'
edit plan '.stream.fixture="retry"'
failed retry 'no candidate window used'
edit profile '.max_retry=0.25'
failed limited 'adaptive BF16 retry budget'
edit profile 'del(.adaptive,.surface_input,.settings)|.schema="sprezzatura-precision-v1"|.model="qual"'
failed unexpected 'unexpected BF16 retry'
edit profile '.adaptive={"threshold":0.6}|.max_retry=0.25'
edit plan '.stream.predicted=4'
replay quarter
check report '.passed and .runs.profile.stream_audit.fallback_fraction==0.25'
edit profile '.max_retry=0.2'
failed over 'adaptive BF16 retry budget'
edit profile 'del(.adaptive)'
edit plan 'del(.stream.predicted)|.stream.fixture="drift"'
failed drift 'family 0 length_loss_fraction'
edit plan 'del(.stream.fixture)'
replay constrained
check report '.passed and (.metrics|length)==5 and .runs.profile.pairs_sha256!=null'
edit plan '.recipe.fixture="field"'
failed field 'field exceeds half a turn'
check field/comparison.json '.metrics.field.isolevel_side_changes==27'
edit plan '.recipe.fixture="flip"'
failed flip 'uv negative_orientation_faces'
cp "$q" offline
edit plan ".recipe.fixture=\"replace\"|.recipe.replace=\"$PWD/offline\""
q_original=$q
q=$PWD/offline
reject 'inputs changed' replay swapped
[[ ! -e swapped/deployment-profile.json ]]
q=$q_original
edit plan 'del(.recipe)'
replay traces
check report '.passed and (.metrics|keys)==["fibres"]'
[[ ! -e traces/deployment-profile.json ]]
echo "paired replay controls passed"

printf surface >ck
cat >plan <<EOF
{"tile_sign":-1,"recipe":{"frame":"fixture","grid":{"shape_zyx":[4,4,4],"spacing_xyz":[2,2,2]},
"sheet_step":1,"surface":{"level":0.25,"flattening":"slim"}}}
EOF
surface() {
    "$q" surface --binary "$fixture" --checkpoint ck --cube search --output "$1" --side 32 --center-side 4 \
        --spacing-um 2 --plan plan --coordinator "$fixture" --uv-probe "$fixture" --ablate --split-phase
}
surface diagnostic
check diagnostic/comparison.json '.comparison.median_spacing_um=={"scaled":4,"raw":8} and
    .comparison.spacing_samples==8 and .ct_std==0 and (.reconstructions|length)==8 and
    (.phase_ablations|length)==12 and (.phase_ablations|all(.status=="verified" and .uv_probe.slim and .above_level==27))'
"$fixture" check-arms diagnostic
check diagnostic/comparison.json ".center_sha256==\"$(head -c 64 search | sha256sum | cut -d' ' -f1)\""
[[ ! -e diagnostic/profile.json ]]
edit plan '.recipe.surface.turn=1'
reject 'direct surface level' surface wrong-level
edit plan 'del(.recipe.surface.turn)|.recipe.surface.iterations=199'
reject 'UV probe' surface wrong-probe
for mode in legacy duplicate wrong; do
    printf %s "$mode" >ck
    reject 'surface input' surface "bad-$mode"
done
echo "surface controls passed"

study() {
    local dir=$1 stage=$2
    shift 2
    "$q" pipeline "$stage" --binary "$fixture" --checkpoint ck --model winding --dataset manifest --output "$dir" \
        --sensitivity-budget 1 --budget 2 "$@"
}
printf stable >ck
study base run --adaptive
check base/profile.json ".status==\"validated\" and .surface_input==\"scaled\" and .code[\"quant-offline\"]==\"$(sha "$q")\""
check base/validation.json '.adaptive_audit.false_negatives==0 and .adaptive_audit.accepted_count==1'
cp base/profile.json initial
study base validate
cmp initial base/profile.json
printf changed >ck
reject 'inputs changed' study base validate
printf stable >ck
reject 'study inputs changed' study base validate --surface-input raw
reject 'only available for Winding' study qual run --model qual --surface-input raw
reject 'two full forwards' study dual run --protect-phase
reject 'original overlap' study power run --adaptive --overlap-power 2
reject 'trusted checkpoint' env SPREZZATURA_NN_CHECKPOINT_SHA256=wrong "$q" pipeline calibrate --binary "$fixture" \
    --checkpoint ck --dataset manifest --model winding --output bad-pin
export SPREZZATURA_NN_CHECKPOINT_SHA256=$pin
study raw-study run --surface-input raw --distill
study raw-study validate --surface-input raw --distill
unset SPREZZATURA_NN_CHECKPOINT_SHA256
check raw-study/profile.json '.schema=="sprezzatura-precision-v2" and .settings.SPREZZATURA_NN_SURFACE_INPUT=="raw" and .output_adapter.surface_input=="raw"'
for name in study calibration search-baseline candidate validation-baseline validation profile; do
    check "raw-study/$name.json" '.surface_input=="raw"'
done
for name in search-baseline calibration sensitivity; do
    file=base/$name.json
    cp "$file" backup
    if [[ $name == sensitivity ]]; then
        edit "$file" '.[0].result.surface_input="raw"'
    else
        edit "$file" '.surface_input="raw"'
    fi
    reject 'surface input' study base optimize --adaptive
    mv backup "$file"
done
file=base/search-scores/$(jq -r .search_score base/candidate.json).json
cp "$file" backup
edit "$file" '.surface_input="raw"'
reject 'cached score surface input' study base validate
cp backup "$file"
edit "$file" '.windows[0].sha256="bad"'
reject 'corrupt score cache' study base validate
mv backup "$file"
study sweep sensitivity
cp sweep/sensitivity.json probes
for change in 'passed=false' 'penalty=12'; do
    jq ".[0].result.$change" probes >sweep/sensitivity.json
    reject 'sensitivity digest' study sweep optimize
    [[ ! -e sweep/candidate.json && ! -e sweep/selection.json && ! -e sweep/search.json ]]
done
mv probes sweep/sensitivity.json
mv sweep/sensitivity-digest.json pin-backup
reject 'sensitivity digest' study sweep optimize
mv pin-backup sweep/sensitivity-digest.json
study sweep optimize
check sweep/candidate.json '.status=="candidate"'
study selection optimize
edit selection/candidate.json '.output_adapter={}'
reject 'changed candidate' study selection validate
[[ ! -e selection/holdout.json ]]
study cost run --objective speed-quality --formats fp8
check cost/frontier.json '.speed_source=="modeled" and .frontier[0].layers==2 and .lowest_error_at_speed["1.8"]==null'
check cost/validation.json '.accepted and (.speed.modeled_speedup - 1.5/0.9|fabs)<1e-12'
cp cost/validation.json backup
study cost validate --objective speed-quality --formats fp8
cmp backup cost/validation.json
mv cost/search-baseline.json timing
reject 'missing BF16 reference' study cost optimize --objective speed-quality --formats fp8
cp timing cost/search-baseline.json
edit cost/search-baseline.json '.forward_ms=[17]'
reject 'corrupt score cache' study cost validate --objective speed-quality --formats fp8
mv timing cost/search-baseline.json
printf broken >cost/search-bf16.bin
reject 'changed BF16 reference' study cost validate --objective speed-quality --formats fp8
# The fixture interprets this device string only to emit synthetic dispatch counters.
study packed run --objective speed-quality --formats fp8 --accelerate --device cuda:0
check packed/search.json '.[1].result.unsupported and .[1].cost.measured_speedup==null'
check packed/validation.json '.speed.measured_speedup==0.75 and .raw_passed and (.accepted|not)'
printf legacy >ck
study legacy-study run
reject 'surface input' study legacy-raw run --surface-input raw
printf missing >ck
reject 'surface input' study no-marker run --surface-input raw
printf teacher >ck
study distilled run --objective quality --distill --reference-border 8
check distilled/profile.json '.output_adapter.windows==1 and .output_adapter.surface_input=="scaled"'
printf changed >distilled/calibration.bin
reject 'changed teacher' study distilled validate --objective quality --distill --reference-border 8
printf rim >ck
study corrected run --objective quality --protect-phase --reference-border 2
check corrected/validation.json '.timing.reference_pass_required and .accepted and .windows[0].metrics.full.phase_mae_turns==0'
printf control >ck
reject 'SmoothQuant identity control failed' study identity run --objective quality
check identity/search-control.json '.bitwise_equal==false'
[[ ! -e identity/profile.json ]]
printf stable >ck
edit plan '.recipe.grid.shape_zyx=[32,32,32]|.recipe.fixture="fail"'
jq --arg key "$(sha calibration)" '{($key):.}' plan >plans
reject 'search or validation crops' study leakage run --coordinator "$fixture" --reconstruction-plan plans
jq --arg key "$(sha validation)" '{($key):.}' plan >plans
study reconstruct run --coordinator "$fixture" --reconstruction-plan plans
check reconstruct/validation.json '.status=="rejected" and .windows[0].violations[0]=="reconstruction: candidate reconstruction failed in run"'
edit plans '.[].recipe.fail_reference=true'
reject 'reference reconstruction failed' study reference run --coordinator "$fixture" --reconstruction-plan plans
[[ ! -e reference/profile.json ]]
cube validation '\004'
edit manifest ".windows[2].sha256=\"$(sha validation)\""
study holdout run --adaptive
check holdout/validation.json '.status=="rejected" and .adaptive_audit.false_negatives==1'
reject 'holdout locked' study holdout optimize --adaptive --max-retry 0.5
file=holdout/validation-scores/$(jq -r .search_score holdout/candidate.json).json
check "$file" '.windows[0] | .passed==false and .metrics.phase_mae_turns==1 and (.violations|length)>0'
cp holdout/profile.json rejected-profile
cp holdout/validation.json rejected-validation
edit holdout/validation.json '.windows[0].passed=true'
reject 'changed validation report' study holdout validate --adaptive
cmp rejected-profile holdout/profile.json
cp rejected-validation holdout/validation.json
cp "$file" original-score
edit "$file" '.windows[0].passed=true'
reject 'corrupt score cache' study holdout validate --adaptive
cp original-score "$file"
edit "$file" '.windows[0].metrics.phase_mae_turns=0'
reject 'corrupt score cache' study holdout validate --adaptive
cmp rejected-profile holdout/profile.json
cmp rejected-validation holdout/validation.json
printf mutate >ck
reject 'inputs changed' study mutation run
[[ ! -e mutation/profile.json ]]
printf comparator >ck
cp "$q" offline
export FIXTURE_COMPARATOR=$PWD/offline
q=$FIXTURE_COMPARATOR
reject 'inputs changed' study changed-comparator run
[[ ! -e changed-comparator/profile.json ]]
echo "pipeline controls passed"
