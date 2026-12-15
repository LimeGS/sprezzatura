#!/usr/bin/env bash
# Opt-in private numerical test. Do not commit or upload the CT or its products.
set -euo pipefail
umask 077
export LC_ALL=C
if [[ $# != 3 || ! $3 =~ ^[012]$ ]]; then
    echo 'usage: bash tests/scripts/native-real-crop.sh BUILD_DIR NEW_DIR 0|1|2' >&2
    exit 2
fi
root=$(realpath -e -- "$(dirname "$0")/../..")
build=$(realpath -e -- "$1")
cli="$build/sprezzatura"
devices=$3
test -x "$cli"
if ((devices)); then
    WF_CUDA_LIBRARY=$(realpath -e -- "${WF_CUDA_LIBRARY:-$build/libwf_cuda.so}")
    export WF_CUDA_LIBRARY
fi

mkdir -- "$2"
out=$(realpath -e -- "$2")
revision=2546c088cca73607fcbfd2a657177c39524183cf
archive=2bd2ef9bfbdd620f1250cda59cf83f2f679cb4a8be9feffefd3e3de32ee503ea
ct=f6c08598ba8cc0b1da02d3ab05f6d5b7776305550dcce7cf40d1567e5fd01baa
if [[ -n ${WF_CT_FIXTURE:-} ]]; then
    cp -- "$WF_CT_FIXTURE" "$out/roi.npz"
else
    curl -q --fail --silent --show-error --proto '=https' --retry 2 --max-time 60 \
        --max-filesize 100000 --output "$out/roi.npz" \
        "https://raw.githubusercontent.com/ScrollPrize/villa/$revision/vesuvius/tests/ink_detection/fixtures/ink_roi_case.npz"
fi
cd "$out"
printf '%s  roi.npz\n' "$archive" | sha256sum --check --status
unzip -p roi.npz ct.npy > ct.npy
printf '%s  ct.npy\n' "$ct" | sha256sum --check --status
printf '{"fixture":"PHerc0139-w035-rectified","source_revision":"%s","archive_sha256":"%s","ct_sha256":"%s","gpu_count":%s}\n' \
    "$revision" "$archive" "$ct" "$devices"

# Compare geometry and coverage using the SDK from the executable build.
"${CXX:-c++}" -std=c++20 -O2 -pthread -I"$root/engine/include" -x c++ - -x none \
    "$build/engine/src/workflow/libwf_workflow.a" "$build/libwf_cpu.a" -lcrypto -lz -ldl -o check <<'CPP'
#include "wf/arrays.hpp"
#include "wf/json.hpp"
#include "wf/render.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
using namespace wf::flow;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main(int argc,char** argv) try {
    check(argc==3,"expected test mode and directory");
    const bool full=std::string(argv[1])=="full";
    const Path dir=argv[2];
    const bool gpu=dir.string().starts_with("gpu");
    const auto dual=dir=="gpu2";
    const auto ref=Path(full?"cpu":"cpu-split");
    const auto rel=Path(full?"solve/sweep-1":"sweep-2");
    const auto report=read_json(dir/rel/"receipt.json");
    check(report.at("observed_nodes").size_value()==64085 &&
          report.at("windows").size_value()==(full?1:9) &&
          report.at("sweeps").size_value()==(full?1:2),"unexpected coverage or sweep count");
    if (gpu) {
        check(report.at("lanes").dump()==(dual?R"(["cuda:0","cuda:1"])":R"(["cuda:0"])"),
              "wrong devices");
        check(report.at("schedule").str()==(dual?"wavefront":"zyx"),"wrong window schedule");
    }
    const auto field=load_array(dir/rel/"field.npy");
    const auto expected=load_array(ref/rel/"field.npy");
    check(field.shape==std::vector<std::size_t>{17,80,80} && field.shape==expected.shape,"wrong field shape");
    double peak=0;
    for (std::size_t i=0;i<field.data.size();++i) {
        const auto error=std::abs(field.data[i]-expected.data[i]);
        check(error<=1e-6,"field differs from CPU");
        peak=std::max(peak,error);
    }
    std::cout<<std::setprecision(17)<<R"({"case":)"<<quote_json(dir.string())
             <<R"(,"field_sha256":)"<<report.at("field_sha256").dump()
             <<R"(,"max_abs_cpu":)"<<peak<<R"(,"relative":)"<<report.at("relative").number()
             <<R"(,"global_converged":)"<<report.at("global_converged").dump();
    if (full) {
        check(report.at("global_converged").boolean() && report.at("relative").number()<=1e-8 &&
              read_json(dir/"complete/receipt.json").at("status").str()=="COMPLETE","incomplete pipeline");
        const auto mesh=read_json(dir/"products/mesh/receipt.json").at("result");
        const auto product=Path("products/render/data/tifxyz");
        const auto meta=read_json(dir/product/"meta.json");
        check(mesh.at("vertices").size_value()==21845 && mesh.at("faces").size_value()==42774 &&
              meta.at("geometry_pixels").size_value()==4800 &&
              meta.at("ct_pixels").dump()=="[4453,4800,4796]","changed CT product coverage");
        const auto a=read_tifxyz(ref/product), b=read_tifxyz(dir/product);
        check(a.mask.shape==b.mask.shape && a.mask.data==b.mask.data,"geometry mask mismatch");
        double delta=0;
        for (std::size_t i=0;i<a.mask.data.size();++i) if (a.mask.data[i]) {
            for (int k=0;k<3;++k) {
                const auto error=std::abs(a.xyz.data[3*i+k]-b.xyz.data[3*i+k]);
                check(error<=0.01,"physical XYZ mismatch");
                delta=std::max(delta,error);
            }
        }
        std::cout<<R"(,"mesh":)"<<mesh.dump()<<R"(,"geometry_pixels":4800,"ct_pixels":)"
                 <<meta.at("ct_pixels").dump()<<R"(,"max_xyz_delta_um":)"<<delta;
    } else {
        check(!report.at("global_converged").boolean(),"expected partial sweep test");
    }
    std::cout<<R"(,"physical_review":"unassessed"})"<<'\n';
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
CPP

recipe() {
    cat > "$1-source.json" <<EOF
{"schema":"sprezzatura-native-v1","frame":"PHerc0139/w035-local",
 "calibration":"Rectified 9.362um volume, depth 6:23. Unit W step for numerical testing only.",
 "sheet_step":1,"grid":{"origin_xyz":[0,0,0],"spacing_xyz":[9.362,9.362,9.362],"shape_zyx":[17,80,80]},
 "ct":{"path":"ct.npy","sha256":"$ct"},
 "solver":{"device":$2,"chunk":$3,"maxiter":3,"local_maxiter":4000,"local_rtol":1e-10,"rtol":1e-8}}
EOF
}
native() { PATH=/nonexistent "$cli" "$@"; }
full() {
    local name=$1
    recipe "$name" "$2" 80
    cat > "$name.json" <<EOF
{"schema":"sprezzatura-volume-v1","source":"$name-source.json",
 "surface":{"slab_cells":4,"level":0.5,"pitch_um":9.362,"offsets_um":[-9.362,0,9.362]}}
EOF
    native scroll run --config "$name.json" --output "$name" --sweeps 0 > "$name-pause.json"
    grep -q '"status":"PAUSED"' "$name-pause.json"
    native scroll run --config "$name.json" --output "$name" > "$name-result.json"
    native verify-tifxyz --source "$name/products/render/data/tifxyz" > "$name-verified.json"
    native scroll run --config "$name.json" --output "$name" > "$name-replay.json"
    cmp "$name-result.json" "$name-replay.json"
    ./check full "$name"
    cat > "$name-audit.json" <<EOF
{"schema":"sprezzatura-surface-audit-v1","tifxyz":"$name/products/render/data/tifxyz",
 "ct":{"path":"ct.npy","sha256":"$ct"},"field":"$name/solve/sweep-1/field.npy",
 "mask":"$name/prepare/complete/observed.npy",
 "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[9.362,9.362,9.362],"shape_zyx":[17,80,80]},
 "level":0.5,"pitch_um":9.362,"sheet_step":1,
 "max_error_sheets":0.003,"max_stretch":1.03,"max_unobserved":1}
EOF
    native audit-surface --config "$name-audit.json" --output "$name-audit" > "$name-audit-result.json"
    grep -q '"unobserved_vertices":0' "$name-audit-result.json"
    grep -q '"status":"NUMERICAL_CHECKS_PASSED"' "$name-audit-result.json"
    cat "$name-audit-result.json"
}
split() {
    local name=$1
    recipe "$name" "$2" 32
    native scroll prepare --config "$name-source.json" --output "$name-prep" > "$name-prep.json"
    local config=$name-prep/complete/solve.json
    native scroll solve --config "$config" --output "$name" --sweeps 1 > "$name-first.json"
    native scroll solve --config "$config" --output "$name" --sweeps 2 > "$name-result.json"
    native scroll solve --config "$config" --output "$name" --sweeps 2 > "$name-replay.json"
    cmp "$name-result.json" "$name-replay.json"
    ./check split "$name"
}
full cpu '"cpu"'
if ((devices)); then full gpu '"cuda:0"'; fi
if ((devices==2)); then
    split cpu-split '"cpu"'
    split gpu2 '["cuda:0","cuda:1"]'
    # Reopen the same recipe after reversing visibility. This targets the
    # UUID assignment rather than a change in the input file or its path.
    if [[ ${CUDA_VISIBLE_DEVICES:-} == GPU-*,GPU-* ]]; then
        swapped="${CUDA_VISIBLE_DEVICES#*,},${CUDA_VISIBLE_DEVICES%%,*}"
        if CUDA_VISIBLE_DEVICES="$swapped" native scroll solve --config gpu2-prep/complete/solve.json \
                --output gpu2 --sweeps 2 > swap.log 2>&1; then
            echo 'Accepted a changed physical device order' >&2
            exit 1
        fi
        grep -q 'changed inputs or executable' swap.log
        native scroll solve --config gpu2-prep/complete/solve.json --output gpu2 --sweeps 2 > restored.json
        cmp gpu2-result.json restored.json
        echo '{"reordered_device_rejected":true}'
    fi
fi
printf '%s  ct.npy\n' "$ct" | sha256sum --check --status
printf '{"status":"REAL_CROP_PASS","physical_review":"unassessed"}\n'
