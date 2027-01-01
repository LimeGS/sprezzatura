#!/usr/bin/env bash
# Explicit, local, single-GPU smoke test. Never provision a device or retry on CPU.
set -euo pipefail
export LC_ALL=C
umask 077
usage() {
    echo 'Usage: tests/scripts/native-gpu.sh --build DIR --output NEW_DIR [--recipe CT.json] [--cpu-only | [--cuda-library FILE] [--cudss]]'
}
fail() { echo "$*" >&2; exit 1; }

build='' output='' recipe='' cuda=''
cpu_only=0
cudss=false
while (($#)); do
    case $1 in
        --build) build=${2:?expected build directory}; shift 2 ;;
        --output) output=${2:?expected new output directory}; shift 2 ;;
        --recipe) recipe=${2:?expected CT recipe}; shift 2 ;;
        --cuda-library) cuda=${2:?expected CUDA library}; shift 2 ;;
        --cpu-only) cpu_only=1; shift ;;
        --cudss) cudss=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
[[ -n $build && -n $output ]] || { usage >&2; exit 2; }
if ((cpu_only)) && [[ -n $cuda || $cudss == true ]]; then
    fail '--cpu-only cannot be combined with GPU options'
fi
root=$(realpath -e -- "$(dirname -- "$0")/../..")
build=$(realpath -e -- "$build")
mkdir -- "$output"
out=$(realpath -e -- "$output")
stage=preflight
# shellcheck disable=SC2154
trap 'rc=$?; if ((rc)); then echo "Failed during $stage (exit $rc)" | tee "$out/FAILED" >&2; fi' EXIT
exec 2> >(tee "$out/stderr.log" >&2)
unset WF_CUDA_LIBRARY WF_SLIM_LIBRARY STUDIO_ENGINE_CUDA_SHA256
cli=$build/sprezzatura
sdk=$build/engine/src/workflow
[[ -x $cli ]] || fail "Missing native executable $cli"
tools=("$root/tests/scripts/native-gpu.sh" "$cli" "$sdk/libwf_workflow.a" "$build/libwf_cpu.a")
if ((!cpu_only)); then
    WF_CUDA_LIBRARY=$(realpath -e -- "${cuda:-$build/libwf_cuda.so}")
    export WF_CUDA_LIBRARY
    tools+=("$WF_CUDA_LIBRARY")
    printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES-<unset>}" > "$out/environment.txt"
    if command -v nvidia-smi >/dev/null; then
        nvidia-smi -L > "$out/devices.txt" || echo 'Device inventory unavailable' >&2
    fi
    if [[ $cudss == true ]]; then
        slim=$build/engine/tests/workflow_slim_cpu_test
        [[ -x $slim ]] || fail "Missing test executable $slim"
        lib=$(realpath -e -- "$build/libwf_cudss.so")
        tools+=("$slim" "$lib" "$root/tests/scripts/native-slim-volume.sh")
    fi
fi
sha256sum -- "${tools[@]}" > "$out/tools.sha256"

# Use the matching SDK's strict JSON and NPY readers. Compile only this probe.
stage=probe
"${CXX:-c++}" -std=c++20 -pthread -I"$root/engine/include" -x c++ - -x none \
    "$sdk/libwf_workflow.a" "$build/libwf_cpu.a" -lcrypto -lz -ldl -o "$out/probe" <<'CPP'
#include "wf/arrays.hpp"
#include "wf/json.hpp"
#include "wf/pipeline.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
using namespace wf::flow;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
int main(int argc, char** argv) try {
    check(argc == 4, "probe expects operation and two arguments");
    const std::string op = argv[1], option = argv[3];
    const Path path = argv[2];
    if (op == "local" || op == "retarget") {
        auto job = read_json(path).object();
        if (op == "local") {
            for (const auto& [key, value] : job)
                check(key == "schema" || key == "ct" || key == "frame" || key == "calibration" ||
                      key == "sheet_step" || key == "grid" || key == "threshold" || key == "surface",
                      "use a CT-only template without solver settings");
        }
        const auto& ct = job.at("ct");
        auto source = ct.is_string() ? Json::Object{{"path",ct}} : ct.object();
        const auto& name = source.at("path").str();
        check(!name.empty() && name.find('\0') == std::string::npos, "invalid CT path");
        const Path absolute = std::filesystem::canonical(path.parent_path() / name);
        source["path"] = Json(absolute.string());
        if (!source.contains("sha256")) source["sha256"] = Json(artifact_hash(absolute));
        job["ct"] = Json(std::move(source));
        auto solver = parse_json(R"({"mode":"resident","dtype":"float64","preconditioner":"jacobi",
                                     "rtol":1e-10,"maxiter":4000})").object();
        solver["device"] = Json(option);
        job["solver"] = Json(std::move(solver));
        std::cout << Json(std::move(job)).dump() << '\n';
    } else if (op == "receipt") {
        const auto r = read_json(path / "field/receipt.json").at("result");
        check(r.at("converged").boolean() && r.at("device").str() == option &&
              r.at("dtype").str() == "float64" && r.at("method").str() == "pcg" &&
              r.at("mode").str() == "resident" && r.at("preconditioner").str() == "jacobi" &&
              r.at("iterations").size_value() > 0, "missing or trivial resident field solve");
    } else {
        check(op == "compare", "unknown operation");
        auto a = load_array(path), b = load_array(option);
        check(a.shape == b.shape && !a.data.empty(), "field shape mismatch");
        double peak = 0, scaled = 0;
        for (std::size_t i = 0; i < a.data.size(); ++i) {
            const double delta = std::abs(a.data[i] - b.data[i]);
            check(std::isfinite(delta), "non-finite field difference");
            peak = std::max(peak,delta);
            scaled = std::max(scaled,delta / std::max(1.0,std::abs(a.data[i])));
        }
        std::cout << std::setprecision(17) << R"({"nodes":)" << a.data.size()
                  << R"(,"max_abs":)" << peak << R"(,"max_scaled":)" << scaled
                  << R"(,"limit":1e-6})" << '\n';
        check(scaled <= 1e-6, "CPU/CUDA field difference exceeds tolerance");
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
CPP

stage=recipe
if [[ -z $recipe ]]; then
    "$cli" demo --output "$out/demo" > "$out/demo.json"
    "$out/probe" retarget "$out/demo/recipe.json" cpu > "$out/cpu.json"
else
    "$out/probe" local "$recipe" cpu > "$out/cpu.json"
fi
run_case() {
    local name=$1 device=$2
    stage=$name-run
    "$cli" run --config "$out/$name.json" --output "$out/$name" > "$out/$name-run.json"
    stage=$name-verify
    "$cli" verify --output "$out/$name" > "$out/$name-verify.json"
    "$out/probe" receipt "$out/$name" "$device"
    if [[ -d $out/$name/render ]]; then
        "$cli" verify-tifxyz --source "$out/$name/render/data/tifxyz" > "$out/$name-tifxyz.json"
    fi
}
# The standard demo is small enough to repeat through the same confined
# worker assignment Studio publishes. Do not copy arbitrary private crops.
worker_case() {
    local name=$1 device=$2 workspace="$out/worker-$1" pin='' config binary
    [[ -z $recipe ]] || return 0
    stage=$name-worker
    mkdir -p "$workspace/job"
    cp "$out/demo/ct.npy" "$out/demo/recipe.json" "$workspace/job/"
    "$out/probe" retarget "$workspace/job/recipe.json" "$device" > "$workspace/job/request.json"
    config=$(sha256sum < "$workspace/job/request.json")
    binary=$(sha256sum < "$cli")
    if [[ $device != cpu ]]; then
        STUDIO_ENGINE_CUDA_SHA256=$(sha256sum < "$WF_CUDA_LIBRARY")
        export STUDIO_ENGINE_CUDA_SHA256=${STUDIO_ENGINE_CUDA_SHA256%% *}
        pin='"cuda_sha256":"'"$STUDIO_ENGINE_CUDA_SHA256"'",'
    fi
    cat > "$workspace/assignment.json" <<EOF
{"schema":"sprezzatura-attempt-v1","attempt_id":"probe-$name",
 "workspace":"job","workspace_only":true,"output_path":"product",
 "config_sha256":"${config%% *}","binary_sha256":"${binary%% *}",$pin
 "argv":["sprezzatura","run","--output","product","--config","request.json"]}
EOF
    "$cli" worker --root "$workspace" --assignment assignment.json > "$workspace/completion.json"
    "$out/probe" receipt "$workspace/job/product" "$device"
    "$out/probe" compare "$out/$name/field/data/field.npy" "$workspace/job/product/field/data/field.npy" \
        > "$workspace/comparison.json"
}
run_case cpu cpu
worker_case cpu cpu
status=CPU_ONLY
if ((!cpu_only)); then
    stage='cuda-recipe'
    "$out/probe" retarget "$out/cpu.json" cuda:0 > "$out/cuda.json"
    run_case cuda cuda:0
    worker_case cuda cuda:0
    stage=compare
    for file in prepare/data/{target,weights,observed}.npy field/data/observed.npy; do
        cmp "$out/cpu/$file" "$out/cuda/$file"
    done
    "$out/probe" compare "$out/cpu/field/data/field.npy" "$out/cuda/field/data/field.npy" > "$out/comparison.json"
    if [[ $cudss == true ]]; then
        stage=cudss
        "$slim" --cudss "$lib" > "$out/cudss.log" 2>&1
        stage='cudss-volume'
        bash "$root/tests/scripts/native-slim-volume.sh" "$cli" "$lib" "$out/cudss-volume"
    fi
    status=GPU_SMOKE_PASS
fi
stage=finalize
sha256sum --check --status "$out/tools.sha256"
rm -- "$out/probe"
printf '{"status":"%s","cudss_tested":%s,"physical_review":"unassessed"}\n' "$status" "$cudss" > "$out/summary.tmp"
mv -- "$out/summary.tmp" "$out/summary.json"
trap - EXIT
cat "$out/summary.json"
