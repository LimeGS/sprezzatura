// SPDX-License-Identifier: Apache-2.0
#include "wf/fibre_pairs.hpp"
#include "wf/arrays.hpp"
#include "wf/pipeline.hpp"
#include "wf/prepare_grid.hpp"
#include "wf/sweeps.hpp"
#include "wf/stream_verify.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace wf::flow;
using Index = std::size_t;
constexpr Shape shape{8,8,24};
constexpr Geometry grid{{100,200,300},{9,9,9}};

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class F> void reject(F run) {
    try { run(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid fibre pairs accepted");
}

struct Pair { float a[3], b[3], weight; std::uint32_t tag; };

void write(const Path& path, const std::vector<Pair>& pairs, const char* magic = "SPZPAIR1",
           std::size_t cut = 0) {
    std::string bytes(magic, 8);
    for (const auto& p : pairs) {
        char record[32];
        std::memcpy(record, &p, 32);
        bytes.append(record, 32);
    }
    bytes.resize(bytes.size() - cut);
    std::ofstream(path, std::ios::binary | std::ios::trunc) << bytes;
}

// Source samples are 4.5 μm apart, so index (2,4,6) is grid node (1,2,3).
const std::vector<Pair> fixture{
    {{2,4,6},{6,4,6},1,0 | 2 << 8},       // row, node 625 to 627
    {{2,4,6},{6,4,6},.1F,0 | 2 << 8},     // weak
    {{2,4,6},{6,4,6},1,0 | 0 << 8},       // lag 0, not selected below
    {{2,4,6},{1000,4,6},1,0 | 2 << 8},    // outside the grid
    {{2,4,6},{2,4,6},1,0 | 2 << 8},       // one point
    {{2,4,6},{2,8,6},.5F,1 | 3 << 8},     // row, node 625 to 673
};

void rows(const Path& folder) {
    static_assert(sizeof(Pair) == 32);
    const auto path = folder / "pairs.bin";
    write(path, fixture);
    FibrePairOptions o;
    o.source_spacing = {4.5,4.5,4.5};
    o.source_origin = {100,200,300};
    o.lags = {2,3};
    FibrePairCounts counts;
    const auto c = fibre_pair_constraints(path, shape, grid, 250, o, &counts);
    check(c.weights.data == std::vector<double>{250,125}, "fibre pair weights");
    check(c.nodes.shape == std::vector<Index>{2,16} && c.targets.data == std::vector<double>{0,0} &&
          c.groups.data == std::vector<double>{-1,-1}, "fibre pair row layout");
    const Index base = (3*8+2)*24+1;
    for (Index row = 0; row < 2; ++row)
        for (Index k = 0; k < 16; ++k) {
            const double expected = k == 0 ? 1 : k == 8 ? -1 : 0;
            check(c.coefficients.data[row*16+k] == expected, "fibre pair coefficient");
        }
    check(c.nodes.data[0] == base && c.nodes.data[8] == base+2 && c.nodes.data[16] == base &&
          c.nodes.data[24] == base+48, "fibre pair nodes");
    check(counts.records == 6 && counts.rows == 2 && counts.weak == 1 && counts.lag == 1 &&
          counts.outside == 1 && counts.coincident == 1 && counts.unsupported == 0,
          "fibre pair counts");
    auto confirmed = o;
    confirmed.caller_confirms = true;
    const auto same = fibre_pair_constraints(path, shape, grid, 250, confirmed);
    check(same.nodes.data == c.nodes.data && same.coefficients.data == c.coefficients.data &&
          same.weights.data == c.weights.data, "caller confirmation changed the fibre pair rows");
    o.lags.clear();
    check(fibre_pair_constraints(path, shape, grid, 250, o).weights.data ==
          std::vector<double>{250,250,125}, "each fibre pair lag");
    Array mask{{8,8,24}, std::vector<double>(8*8*24, 1)};
    mask.data[base+48] = 0;
    o.support = &mask;
    check(fibre_pair_constraints(path, shape, grid, 250, o, &counts).weights.data ==
          std::vector<double>{250,250} && counts.unsupported == 1, "fibre pair support");
    o.require_support = false;
    check(fibre_pair_constraints(path, shape, grid, 250, o, &counts).weights.data ==
          std::vector<double>{250,250,125} && counts.unsupported == 0, "fibre pair require_support=false");
    o.require_support = true;
    o.support = nullptr;
    o.max_pairs = 2;
    reject([&] { fibre_pair_constraints(path, shape, grid, 250, o); });
    o.max_pairs = 3;
    // A batch above 4,096 records uses several threads. The rows keep the record order.
    std::vector<Pair> many;
    for (Index i = 0; i < 70000; ++i)
        many.push_back({{2,4,6},{float(4 + i % 40),4,6},1,0});
    write(path, many);
    o.max_pairs = 70000;
    const auto wide = fibre_pair_constraints(path, shape, grid, 1, o);
    check(wide.weights.data.size() == 70000, "fibre pair batch count");
    for (Index i = 0; i < 70000; i += 997) {
        const double x = 2 + (i % 40) / 2.0;
        check(wide.nodes.data[i*16+8] == double(base - 1 + Index(x)), "fibre pair batch order");
    }
}

void bad(const Path& folder) {
    const auto path = folder / "bad.bin";
    FibrePairOptions o;
    o.source_spacing = {4.5,4.5,4.5};
    o.source_origin = {100,200,300};
    auto read = [&] { fibre_pair_constraints(path, shape, grid, 250, o); };
    write(path, fixture, "SPZPAIR2");
    reject(read);
    write(path, fixture, "SPZPAIR1", 1);
    reject(read);
    for (auto pair : {Pair{{NAN,4,6},{6,4,6},1,0}, Pair{{2,4,6},{6,4,6},2,0},
                      Pair{{2,4,6},{6,4,6},1,2}, Pair{{2,4,6},{6,4,6},1,1U << 16}}) {
        write(path, {pair});
        reject(read);
    }
    write(path, fixture);
    read();
    o.source_spacing = {0,4.5,4.5};
    reject(read);
    o.source_spacing = {4.5,4.5,4.5};
    o.min_weight = 2;
    reject(read);
    o.min_weight = .2;
    reject([&] { fibre_pair_constraints(path, shape, grid, 0, o); });
}

void recipe(const Path& folder) {
    write(folder / "pairs.bin", fixture);
    auto doc = parse_json(R"({"schema":"sprezzatura-native-v1","frame":"test","calibration":"linear",
      "sheet_step":1,"grid":{"origin_xyz":[100,200,300],"spacing_xyz":[9,9,9],"shape_zyx":[8,8,24]},
      "observations":{"target":"g.npy","weights":"w.npy","observed":"m.npy"},
      "reference":"zero.npy","reference_weight":"w.npy",
      "fibres":{"fibre_pairs":"pairs.bin","spacing_um":[4.5,4.5,4.5],"origin_um":[100,200,300],
                "lags":[2,3]}})").object();
    const Index n = 8*8*24;
    Array target{{8,8,24,3}, std::vector<double>(3*n)};
    for (Index i = 0; i < n; ++i) target.data[i*3] = 1;
    save_array(folder / "g.npy", target);
    Array mask{{8,8,24}, std::vector<double>(n, 1)};
    save_array(folder / "w.npy", mask);
    save_array(folder / "m.npy", mask, "|b1");
    save_array(folder / "zero.npy", {{8,8,24}, std::vector<double>(n)});
    auto r = read_recipe(Json(doc), folder);
    auto obs = observe(r);
    check(constraints_for(r, obs.mask).weights.data == std::vector<double>{250,125},
          "fibre pair recipe rows");
    doc["fibres"] = parse_json(R"({"fibre_pairs":"pairs.bin"})");
    reject([&] { read_recipe(Json(doc), folder); });
}

void paged(const Path& folder) {
    namespace fs=std::filesystem;
    const Index n=8*8*24;
    Array phase{{8,8,24},std::vector<double>(n)}, prob=phase;
    Array normal{{8,8,24,3},std::vector<double>(n*3)};
    for (Index i=0;i<n;++i) {
        phase.data[i]=i%24;
        prob.data[i]=1;
        normal.data[3*i]=1;
    }
    prob.data[673]=0;
    save_array(folder/"phase.npy",phase);
    save_array(folder/"prob.npy",prob);
    save_array(folder/"normal.npy",normal);
    // One full page plus an off-grid pair and a fractional row crossing
    // the two solve windows. The support hole drops the last fixture row.
    auto pairs=fixture;
    for (Index i=0;i<4095;++i)
        pairs.push_back({{2,4,6},{2,6,6},.5F,2 << 8});
    pairs.push_back({{.5F,4,6},{45.5F,4,6},.75F,2 << 8});
    write(folder/"pairs.bin",pairs);
    auto doc=parse_json(R"({"schema":"sprezzatura-native-v1","frame":"test","calibration":"linear",
      "sheet_step":1,"grid":{"origin_xyz":[100,200,300],"spacing_xyz":[9,9,9],"shape_zyx":[8,8,24]},
      "winding":{"probability":"prob.npy","normal":"normal.npy","phase":"phase.npy"},
      "reference":"zero.npy","reference_weight":"w.npy",
      "fibres":{"fibre_pairs":"pairs.bin","spacing_um":[4.5,4.5,4.5],"origin_um":[100,200,300],
                "weight":0.125,"lags":[2,3]}})").object();
    auto r=read_recipe(Json(doc),folder);
    const auto obs=observe(r);
    const auto rows=constraints_for(r,obs.mask);
    check(rows.weights.data.size()==4097 && rows.weights.data.back()==.09375,"resident fixture");
    const auto config=folder/"prepare.json";
    doc["solver"]=parse_json(R"({"chunk":12,"method":"schwarz","rtol":1e-10,"spill_rows":true})");
    std::ofstream(config)<<Json(doc).dump();
    RunOptions prep;
    prep.binary_sha256=std::string(64,'d');
    prep.output=folder/"prepared";
    const auto recipe=prep.output/"complete/solve.json";
    scroll_prepare(config,prep);
    const auto pin=read_json(recipe).at("fibres").at("fibre_pairs");
    check(pin.at("sha256").str()==file_hash(folder/"pairs.bin") &&
          pin.at("path").str()==fs::canonical(folder/"pairs.bin").string() &&
          pin.dump()==read_json(prep.output/"PREPARE.json").at("inputs").at("fibre_pairs").dump(),
          "missing pair input pin");
    RunOptions op=prep;
    op.output=folder/"sweeps";
    auto run=[&]{return parse_json(scroll_solve(recipe,op));};
    op.iterations=0;
    const auto paused=run();
    check(paused.at("status").str()=="PAUSED" && paused.at("stencil_rows").size_value()==4097 &&
          paused.at("windows").size_value()==2,"expected two windows with ordered pair pages");
    op.iterations.reset();
    const auto done=run();
    check(done.at("global_converged").boolean() && done.dump()==run().dump(),"pair sweep replay");
    const auto field=load_array(op.output/done.at("field").str());
    check(verify_field(obs,r.geometry,field,1e-10,rows).converged,"paged pair field mismatch");
    pairs.pop_back();
    write(folder/"other.bin",pairs);
    auto other=r;
    other.fibre_pairs.path=folder/"other.bin";
    check(!verify_field(obs,r.geometry,field,1e-10,constraints_for(other,obs.mask)).converged,
          "the subvoxel pair did not affect the product");
    const auto saved=folder/"field/data", input=folder/"prepare/data";
    fs::create_directories(saved);
    fs::create_directories(input);
    save_array(saved/"field.npy",field);
    save_array(saved/"observed.npy",obs.mask,"|b1");
    save_array(input/"target.npy",obs.target);
    save_array(input/"observed.npy",obs.mask,"|b1");
    save_array(input/"weights.npy",obs.weights);
    r.resources.spill_rows=true;
    const auto audit=parse_json(verify_streamed(r,folder,12));
    check(audit.at("paged_windows").size_value()==2 &&
          audit.at("residual").number()==done.at("residual").number(),"streamed pair residual");
    auto limited=read_json(recipe).object();
    auto f=limited.at("fibres").object();
    f["max_pairs"]=parse_json("4096");
    limited["fibres"]=Json(f);
    const auto limit=recipe.parent_path()/"limit.json";
    std::ofstream(limit)<<Json(limited).dump();
    op.output=folder/"over-limit";
    reject([&]{scroll_solve(limit,op);});
    fs::remove(limit);
    check(!fs::exists(op.output),"published truncated pair solve");
    write(folder/"pairs.bin",pairs);
    try { scroll_prepare(config,prep); }
    catch (const std::exception&) { goto after_paged; }
    throw std::runtime_error("preparation accepted a changed fibre input");
after_paged:;
}

void lag_scales_and_winding_cuts(const Path& root) {
    namespace fs = std::filesystem;
    const auto folder = root / "winding-cuts";
    fs::create_directories(folder);

    // 1) lag_scales in direct C++ API and error checks.
    write(folder / "lag_pairs.bin", fixture);
    {
        FibrePairOptions o;
        o.source_spacing = {4.5, 4.5, 4.5};
        o.source_origin = {100, 200, 300};
        o.lags = {2, 3};
        o.lag_scales = {1.0, 1.0, 0.5, 4.0};
        const auto c = fibre_pair_constraints(folder / "lag_pairs.bin", shape, grid, 250, o);
        check(c.weights.data == std::vector<double>{125.0, 500.0}, "lag_scales weights mismatch");
        o.lag_scales = {1.0, 1.0, 0.0, 1.0};
        reject([&] { fibre_pair_constraints(folder / "lag_pairs.bin", shape, grid, 250, o); });
        o.lag_scales = {1.0, 1.0};
        reject([&] { fibre_pair_constraints(folder / "lag_pairs.bin", shape, grid, 250, o); });
    }

    // 2) Winding cuts on SPZPAIR1: phase jump, embedding jump, soft ramp, inter-tile passthrough, prob gate.
    const Index n = 8 * 8 * 24;
    Array prob{{8, 8, 24}, std::vector<double>(n, 0.9)};
    Array phase{{8, 8, 24}, std::vector<double>(n, 0.0)};
    Array normal{{8, 8, 24, 3}, std::vector<double>(n * 3, 0.0)};
    Array emb{{8, 8, 24, 2}, std::vector<double>(n * 2, 0.0)};
    const auto idx = [&](Index z, Index y, Index x) { return (z * 8 + y) * 24 + x; };
    for (Index i = 0; i < n; ++i) normal.data[3 * i] = 1.0;

    // Anchor row at z=3, y=2, x in {1, 2, 3, 4, 6}:
    // Source coords (2*x, 4, 6) correspond to grid (z=3, y=2, x).
    phase.data[idx(3, 2, 1)] = 0.0;
    emb.data[2 * idx(3, 2, 1)] = 1.0;
    phase.data[idx(3, 2, 2)] = 0.7;  // hard phase cut >= 0.45 vs x=1
    emb.data[2 * idx(3, 2, 2)] = 1.0;
    phase.data[idx(3, 2, 3)] = 0.3;  // embedding cut: delta=0.3 >= 0.25 and cos=-1 < 0.25 vs x=1
    emb.data[2 * idx(3, 2, 3)] = -1.0;
    phase.data[idx(3, 2, 4)] = 0.35; // soft ramp: delta=0.35 in (0.25, 0.45), aligned embedding => factor 0.5
    emb.data[2 * idx(3, 2, 4)] = 1.0;
    phase.data[idx(3, 2, 6)] = 0.8;  // x=6 spans tile gap below in multi-tile, or low prob on x=7
    emb.data[2 * idx(3, 2, 6)] = 1.0;
    phase.data[idx(3, 2, 7)] = 0.9;
    prob.data[idx(3, 2, 7)] = 0.2;   // prob < 0.3 => no cut even with large phase delta

    const std::vector<Pair> wc_pairs{
        {{2, 4, 6}, {4, 4, 6}, 1.0F, 0 | (0 << 8)},   // x=1..2: hard phase cut
        {{2, 4, 6}, {6, 4, 6}, 1.0F, 0 | (0 << 8)},   // x=1..3: embedding cut
        {{2, 4, 6}, {8, 4, 6}, 0.8F, 0 | (1 << 8)},   // x=1..4: soft attenuated (0.8 * 0.5 = 0.4)
        {{2, 4, 6}, {12, 4, 6}, 0.8F, 0 | (0 << 8)},  // x=1..6: hard phase cut in single tile, kept across tile gap
        {{2, 4, 6}, {14, 4, 6}, 0.9F, 0 | (1 << 8)},  // x=1..7: prob < 0.3 => untouched (0.9)
    };
    write(folder / "wc_pairs.bin", wc_pairs);

    AfvTile single_tile{prob, phase, {}, &emb, nullptr};
    FibrePairOptions opts;
    opts.source_spacing = {4.5, 4.5, 4.5};
    opts.source_origin = {100, 200, 300};
    opts.min_weight = 0.2;
    opts.lags = {0, 1};
    opts.lag_scales = {2.0, 3.0};
    opts.winding = std::span<const AfvTile>(&single_tile, 1);
    opts.cut_phase_turns = 0.45;
    opts.cut_min_cosine = 0.25;
    opts.soft_phase_turns = 0.25;
    FibrePairCounts wc_counts;
    const auto res = fibre_pair_constraints(folder / "wc_pairs.bin", shape, grid, 10.0, opts, &wc_counts);
    check(wc_counts.records == 5 && wc_counts.winding_cut == 3 && wc_counts.rows == 2,
          "winding_cuts drop counts mismatch");
    // Expected weights: pair 2 => 10 * 3.0 * 0.4 = 12.0; pair 4 => 10 * 3.0 * 0.9 = 27.0
    check(std::abs(res.weights.data.at(0) - 12.0) < 1e-6 &&
          std::abs(res.weights.data.at(1) - 27.0) < 1e-6, "soft winding-cut or lag_scale weights mismatch");

    // 3) Disjoint two-tile test: x=1 in tile 0 [0..5), x=6 in tile 1 [5..10) => inter-tile pair passes through.
    Array p0{{8, 8, 5}, std::vector<double>(8 * 8 * 5, 0.9)}, ph0 = p0;
    Array emb0{{8, 8, 5, 2}, std::vector<double>(8 * 8 * 5 * 2, 0.0)};
    Array p1{{8, 8, 5}, std::vector<double>(8 * 8 * 5, 0.9)}, ph1 = p1;
    for (Index z = 0; z < 8; ++z)
        for (Index y = 0; y < 8; ++y)
            for (Index x = 0; x < 5; ++x) {
                ph0.data[(z * 8 + y) * 5 + x] = phase.data[idx(z, y, x)];
                emb0.data[2 * ((z * 8 + y) * 5 + x)] = emb.data[2 * idx(z, y, x)];
                ph1.data[(z * 8 + y) * 5 + x] = phase.data[idx(z, y, 5 + x)];
            }
    const AfvTile split_tiles[]{{p0, ph0, {0, 0, 0}, &emb0}, {p1, ph1, {0, 0, 5}, nullptr}};
    opts.winding = split_tiles;
    FibrePairCounts split_counts;
    const auto split_res = fibre_pair_constraints(folder / "wc_pairs.bin", shape, grid, 10.0, opts, &split_counts);
    // Pair 0 cut, pair 1 cut, pair 2 kept (0.4), pair 3 kept (0.8 across tile gap), pair 4 kept (0.9)
    check(split_counts.winding_cut == 2 && split_res.weights.data.size() == 3 &&
          std::abs(split_res.weights.data[1] - 10.0 * 2.0 * 0.8) < 1e-6,
          "inter-tile pair was cut across tile boundary");

    // 4) Recipe & scroll_prepare -> scroll_solve end-to-end with single-volume winding_cuts + soft_phase_turns + lag_scales.
    save_array(folder / "prob.npy", prob);
    save_array(folder / "normal.npy", normal);
    save_array(folder / "phase.npy", phase);
    save_array(folder / "emb.npy", emb);
    save_array(folder / "zero.npy", {{8, 8, 24}, std::vector<double>(n, 0.0)});
    save_array(folder / "refw.npy", {{8, 8, 24}, std::vector<double>(n, 1.0)});

    auto doc = parse_json(R"({"schema":"sprezzatura-native-v1","frame":"test","calibration":"linear",
      "sheet_step":1,"grid":{"origin_xyz":[100,200,300],"spacing_xyz":[9,9,9],"shape_zyx":[8,8,24]},
      "winding":{"probability":"prob.npy","normal":"normal.npy","phase":"phase.npy","embedding":"emb.npy","confidence_weights":true},
      "reference":"zero.npy","reference_weight":"refw.npy",
      "fibres":{"fibre_pairs":"wc_pairs.bin","spacing_um":[4.5,4.5,4.5],"origin_um":[100,200,300],
                "weight":10,"lags":[0,1],"lag_scales":[2.0,3.0],"winding_cuts":true,"soft_phase_turns":0.25},
      "solver":{"chunk":12,"method":"schwarz","rtol":1e-10,"spill_rows":true}})")
                   .object();
    const auto resident_r = [&] {
        auto res_doc = doc;
        res_doc.erase("solver");
        return read_recipe(Json(std::move(res_doc)), folder);
    }();
    const auto res_obs = observe(resident_r);
    const auto res_rows = constraints_for(resident_r, res_obs.mask);
    check(res_rows.weights.data.size() == 2 &&
          std::abs(res_rows.weights.data[0] - 12.0) < 1e-6 &&
          std::abs(res_rows.weights.data[1] - 27.0) < 1e-6,
          "resident recipe winding_cuts or soft_phase_turns mismatch");

    const auto cfg = folder / "prepare.json";
    std::ofstream(cfg) << Json(doc).dump();
    RunOptions op;
    op.binary_sha256 = std::string(64, 'e');
    op.output = folder / "prepared";
    const auto prep_done = parse_json(scroll_prepare(cfg, op));
    check(prep_done.at("status").str() == "COMPLETE", "winding_cuts scroll_prepare failed");
    const auto solve_json_path = op.output / "complete/solve.json";
    const auto solve_doc = read_json(solve_json_path);
    const auto fib = solve_doc.at("fibres");
    check(fib.at("fibre_pairs").at("path").str() == "pairs.bin" &&
          !fib.has("winding_cuts") && !fib.has("soft_phase_turns") &&
          !fib.has("cut_phase_turns") && !fib.has("cut_min_cosine") &&
          fib.at("lag_scales").array().size() == 2,
          "solve.json did not pin filtered pairs.bin cleanly");
    check(parse_json(scroll_prepare(cfg, op)).dump() == prep_done.dump(),
          "sealed winding_cuts prepare replay failed");

    op.output = folder / "swept";
    const auto swept = parse_json(scroll_solve(solve_json_path, op));
    check(swept.at("global_converged").boolean() && swept.at("stencil_rows").size_value() == 2,
          "winding_cuts scroll_solve did not converge with expected filtered rows");
    const auto field = load_array(op.output / swept.at("field").str());
    check(verify_field(res_obs, resident_r.geometry, field, 1e-10, res_rows).converged,
          "winding_cuts scroll_solve differs from resident solution");

    // Corrupting staged pairs.bin inside complete/ must invalidate sealed scroll_prepare.
    {
        std::ofstream corrupt(op.output.parent_path() / "prepared/complete/pairs.bin",
                              std::ios::binary | std::ios::app);
        corrupt << std::string(32, '\0');
    }
    op.output = folder / "prepared";
    bool rejected_tamper = false;
    try { scroll_prepare(cfg, op); }
    catch (const std::runtime_error&) { rejected_tamper = true; }
    check(rejected_tamper, "preparation accepted tampered staged pairs.bin");
}

// Path-integral cuts: a chord whose endpoints share a phase but whose interior
// wraps a full turn, and a chord with a dead endpoint, are cut only when
// `path_cuts` is enabled. A clean chord over a weak gap survives both modes.
void path_integral_winding_cuts(const Path& root) {
    const auto folder = root / "winding-cuts";
    const Index n = 8 * 8 * 24;
    Array prob{{8, 8, 24}, std::vector<double>(n, 0.9)};
    Array phase{{8, 8, 24}, std::vector<double>(n, 0.0)};
    const auto idx = [&](Index z, Index y, Index x) { return (z * 8 + y) * 24 + x; };
    for (Index x = 1; x <= 9; ++x) {
        // Row y=2: U-turn aliasing, 0 -> 1 -> 0 turns between x=1 and x=9.
        phase.data[idx(3, 2, x)] = 1.0 - std::abs(double(x) - 5.0) / 4.0;
        // Row y=5: dead endpoint at x=1 and a 0.7-turn drift over live samples.
        phase.data[idx(3, 5, x)] = 0.1 * double(x - 1);
        // Row y=6: constant phase with a weak gap at x=4..6.
        if (x >= 4 && x <= 6) prob.data[idx(3, 6, x)] = 0.2;
    }
    prob.data[idx(3, 5, 1)] = 0.1;
    const std::vector<Pair> pairs{
        {{2, 4, 6}, {18, 4, 6}, 1.0F, 0},   // U-turn chord
        {{2, 10, 6}, {18, 10, 6}, 1.0F, 0}, // dead-endpoint chord
        {{2, 12, 6}, {18, 12, 6}, 1.0F, 0}, // clean bridge over a weak gap
    };
    write(folder / "path_pairs.bin", pairs);
    AfvTile tile{prob, phase, {}, nullptr, nullptr};
    FibrePairOptions opts;
    opts.source_spacing = {4.5, 4.5, 4.5};
    opts.source_origin = {100, 200, 300};
    opts.lags = {0};
    opts.winding = std::span<const AfvTile>(&tile, 1);
    FibrePairCounts endpoint, path;
    const auto plain = fibre_pair_constraints(folder / "path_pairs.bin", shape, grid, 10.0, opts, &endpoint);
    check(endpoint.winding_cut == 0 && plain.weights.data.size() == 3,
          "endpoint winding cuts unexpectedly removed aliased chords");
    opts.path_cuts = true;
    const auto cut = fibre_pair_constraints(folder / "path_pairs.bin", shape, grid, 10.0, opts, &path);
    check(path.winding_cut == 2 && cut.weights.data.size() == 1 &&
          std::abs(cut.weights.data[0] - 10.0) < 1e-9,
          "path winding cuts did not remove exactly the aliased and dead-endpoint chords");

    // Recipe wiring: `path_cuts` requires `winding_cuts`.
    auto doc = parse_json(R"({"schema":"sprezzatura-native-v1","frame":"test","calibration":"linear",
      "sheet_step":1,"grid":{"origin_xyz":[100,200,300],"spacing_xyz":[9,9,9],"shape_zyx":[8,8,24]},
      "winding":{"probability":"prob.npy","normal":"normal.npy","phase":"phase.npy"},
      "reference":"zero.npy","reference_weight":"refw.npy",
      "fibres":{"fibre_pairs":"path_pairs.bin","spacing_um":[4.5,4.5,4.5],"origin_um":[100,200,300],
                "weight":10,"lags":[0],"winding_cuts":true,"path_cuts":true}})").object();
    check(read_recipe(Json(doc), folder).path_cuts, "recipe did not enable path cuts");
    auto fibres = doc.at("fibres").object();
    fibres.erase("winding_cuts");
    doc["fibres"] = Json(std::move(fibres));
    bool rejected = false;
    try { read_recipe(Json(doc), folder); } catch (const std::exception&) { rejected = true; }
    check(rejected, "path_cuts without winding_cuts was accepted");
}
} // namespace

int main() {
    const Path folder = std::filesystem::temp_directory_path() /
        ("wf-fibre-pairs-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(folder);
    rows(folder);
    bad(folder);
    recipe(folder);
    paged(folder);
    lag_scales_and_winding_cuts(folder);
    path_integral_winding_cuts(folder);
    std::filesystem::remove_all(folder);
    std::cout << "fibre pair rows, counts, recipe and rejection fixtures passed\n";
}
