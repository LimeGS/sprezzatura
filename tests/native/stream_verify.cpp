#include "wf/arrays.hpp"
#include "wf/stream_verify.hpp"
#include "wf/scroll.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace wf::flow;
namespace fs = std::filesystem;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Scratch {
    Path root;
    Scratch() {
        auto pattern = (fs::temp_directory_path()/"wf-stream-XXXXXX").string();
        check(::mkdtemp(pattern.data()), "failed to create test directory");
        root = pattern;
    }
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(root,ec);
    }
};

void write(const Path& path, const Array& array, const std::string& dtype = "<f8") {
    fs::remove(path);
    save_array(path,array,dtype);
}

void test() {
    Scratch dir;
    const auto prep = dir.root/"prepare/data", saved = dir.root/"field/data";
    fs::create_directories(prep);
    fs::create_directories(saved);
    Recipe r;
    r.shape = {5,6,8};
    r.geometry.spacing = {1.25,.75,2};
    r.solver.rtol = 1e-9;
    constexpr std::size_t n = 240;
    Array grid{{5,6,8},std::vector<double>(n)};
    Observations obs{Array{{5,6,8,3},std::vector<double>(3*n)},grid,grid};
    for (std::size_t i = 0; i < n; ++i) {
        obs.mask.data[i] = i%3 != 0;
        obs.weights.data[i] = 0.75 + (i%7)*.1;
        for (std::size_t j = 0; j < 3; ++j) obs.target.data[3*i+j] = std::sin(i+3.1*j);
    }
    write(prep/"target.npy",obs.target);
    write(prep/"weights.npy",obs.weights);
    write(prep/"observed.npy",obs.mask,"|b1");
    write(saved/"observed.npy",obs.mask,"|b1");

    Constraints c;
    c.fixed = grid;
    std::fill(c.fixed.data.begin(),c.fixed.data.end(),std::numeric_limits<double>::quiet_NaN());
    c.fixed.data.back() = 3;
    r.fixed.path = dir.root/"fixed.npy";
    write(r.fixed.path,c.fixed);
    c.pairs = Array{{5,2},{0,239,155,2,76,75,74,74,2,155},"<i8"};
    r.pairs.path = dir.root/"pairs.npy";
    write(r.pairs.path,c.pairs,"<i8");

    auto compare = [&](bool gauge, std::size_t free_nodes) {
        const auto solution = solve(obs,r.geometry,r.solver,c);
        check(solution.converged,"resident solve failed");
        const auto resident = verify_field(obs,r.geometry,solution.field,r.solver,c);
        check(resident.converged,"resident verification failed");
        write(saved/"field.npy",solution.field);
        for (std::size_t chunk : {1,2,4,16}) {
            const auto report = parse_json(verify_streamed(r,dir.root,chunk));
            const auto side = chunk+2;
            auto paged = r;
            paged.resources.spill_rows = true;
            const auto replay = parse_json(verify_streamed(paged,dir.root,chunk));
            check(!report.at("paged_windows").size_value() &&
                  replay.at("paged_windows").size_value()==report.at("windows").size_value() &&
                  replay.at("residual").number()==report.at("residual").number() &&
                  replay.at("rhs_norm").number()==report.at("rhs_norm").number(),
                  "paged audit differs from in-memory windows");
            check(report.at("global_converged").boolean(),"residual did not converge");
            check(report.at("implicit_gauge").boolean() == gauge,"wrong gauge");
            check(report.at("windows").size_value() == (1+4/chunk)*(1+5/chunk)*(1+7/chunk),
                  "incomplete traversal");
            check(report.at("max_window_nodes").size_value() <= side*side*side,"unbounded window");
            check(report.at("observed_nodes").size_value() == 160,"support count includes halo");
            check(report.at("free_nodes").size_value() == free_nodes,"incorrect anchor count");
            check(report.at("max_anchor_error").number() == 0,"anchor drift");
            check(std::abs(report.at("residual").number()-resident.residual) < 1e-11,
                  "residual differs from resident");
            check(std::abs(report.at("rhs_norm").number()-resident.rhs_norm) < 1e-11,
                  "RHS differs from resident");
        }
        return solution.field;
    };
    auto reject = [&](const char* expected, std::size_t chunk = 2) {
        try {
            (void)verify_streamed(r,dir.root,chunk);
        } catch (const std::exception& e) {
            if (std::string(e.what()).find(expected) != std::string::npos) return;
            throw;
        }
        throw std::runtime_error(std::string("expected rejection: ")+expected);
    };
    const auto field = compare(false,n-1);
    // A missing scratch directory must never relax explicit paging.
    const char* previous=std::getenv("TMPDIR");
    const std::string original=previous ? previous : "";
    const bool had_tmpdir=previous!=nullptr;
    check(!setenv("TMPDIR",(dir.root/"missing").c_str(),1),"failed to set test TMPDIR");
    r.resources.spill_rows=true;
    bool failed=false;
    try { (void)verify_streamed(r,dir.root,4); }
    catch (const fs::filesystem_error&) { failed=true; }
    check(!(had_tmpdir ? setenv("TMPDIR",original.c_str(),1) : unsetenv("TMPDIR")),
          "failed to restore test TMPDIR");
    check(failed,"missing scratch silently disabled row replay");
    r.resources.spill_rows=false;
    reject("invalid global residual settings",0);
    auto changed = field;
    changed.data.back() += .1;
    write(saved/"field.npy",changed);
    reject("fixed anchor");
    changed = field;
    changed.data[2*48+2*8+2] += .1;
    write(saved/"field.npy",changed);
    reject("exceeded tolerance");
    write(saved/"field.npy",field);
    changed = obs.mask;
    changed.data[0] = 1;
    write(saved/"observed.npy",changed);
    reject("support changed");
    changed.data[0] = 2;
    write(prep/"observed.npy",changed);
    write(saved/"observed.npy",changed);
    reject("not binary");
    write(prep/"observed.npy",obs.mask,"|b1");
    write(saved/"observed.npy",obs.mask,"|b1");

    c.fixed.data.back() = std::numeric_limits<double>::quiet_NaN();
    write(r.fixed.path,c.fixed);
    compare(true,n-1);
    auto invalid = c.fixed;
    invalid.data[0] = std::numeric_limits<double>::infinity();
    write(r.fixed.path,invalid);
    reject("implicit gauge");
    write(r.fixed.path,c.fixed);
    c.reference = obs.weights;
    c.reference_weight = grid;
    c.reference_weight.data.back() = 2;
    r.reference.path = dir.root/"prior.npy";
    r.reference_weight.path = dir.root/"lambda.npy";
    Array padded{{6,6,8},std::vector<double>(6*6*8,-5)};
    std::copy(c.reference.data.begin(),c.reference.data.end(),padded.data.begin()+48);
    write(r.reference.path,padded);
    r.reference.lo = {1,0,0};
    r.reference.hi = {6,6,8};
    write(r.reference_weight.path,c.reference_weight);
    compare(false,n);
    c.reference_weight = Array{{},{.25}};
    write(r.reference_weight.path,c.reference_weight);
    compare(false,n);

    r.reference = r.reference_weight = r.fixed = r.pairs = {};
    c = {};
    std::fill(obs.target.data.begin(),obs.target.data.end(),0);
    write(prep/"target.npy",obs.target);
    compare(true,n-1);
    changed = grid;
    changed.data[1] = 1e-15;
    write(saved/"field.npy",changed);
    reject("exceeded tolerance");
    std::fill(changed.data.begin(),changed.data.end(),1);
    write(saved/"field.npy",changed);
    reject("fixed anchor");
    r.lower.path = "unused";
    reject("quadratic grid");
    r.field.path = "imported";
    reject("no solve");
}

void refined_scroll(const Path& config, RunOptions options, const Observations& original,
                    const Geometry& geometry) {
    const auto root = config.parent_path();
    Constraints terms;
    terms.fixed = original.weights;
    std::fill(terms.fixed.data.begin(),terms.fixed.data.end(),std::numeric_limits<double>::quiet_NaN());
    terms.fixed.data.front() = -24;
    terms.fixed.data.back() = 103;
    terms.pairs = Array{{2,2},{2,3198,5,3002},"<i8"};
    write(root/"fixed.npy",terms.fixed);
    write(root/"pairs.npy",terms.pairs,"<i8");
    auto input = read_json(config).object();
    input["refine"] = Json(true);
    input["fixed"] = Json(std::string("fixed.npy"));
    input["pairs"] = Json(std::string("pairs.npy"));
    const auto request = root/"refinement.json";
    std::ofstream(request) << Json(std::move(input)).dump();
    options.output = root/"refined-scroll";
    const auto receipt = parse_json(scroll_tiles(request,options));
    check(receipt.at("status").str()=="COMPLETE","refinement failed");
    const auto report = parse_json(verify_scroll(options.output,16,options.binary_sha256));
    const auto field = load_array(options.output/"refined/field/data/field.npy");
    const auto resident = verify_field(original,geometry,field,1e-12,terms);
    check(resident.converged && report.at("global_converged").boolean() &&
          report.at("rtol").number()==1e-12,"refined global check failed");
    check(report.at("field_source").str()=="refined" && report.at("gauge_offset").number()==0 &&
          !report.at("implicit_gauge").boolean() && report.at("free_nodes").size_value()==3198,
          "refined anchors were shifted or ignored");
    check(report.at("refined_receipt_sha256").str()==receipt.at("refined_receipt").str() &&
          std::abs(report.at("residual").number()-resident.residual)<1e-10 &&
          std::abs(report.at("rhs_norm").number()-resident.rhs_norm)<1e-10,
          "refined audit differs from resident");
}

void merged_scroll(bool compatible) {
    Scratch dir;
    constexpr std::size_t n = 5*5*128;
    Array grid{{5,5,128},std::vector<double>(n,1)};
    Array target{{5,5,128,3},std::vector<double>(3*n)};
    for (std::size_t i = 0; i < n; ++i) {
        target.data[3*i] = .5;
        // A transverse change in the prescribed X gradient introduces curl.
        // Independent solves now have incompatible boundary fluxes.
        if (!compatible && i/128%5 >= 2) target.data[3*i] += .25;
    }
    write(dir.root/"target.npy",target);
    write(dir.root/"weights.npy",grid);
    grid.data[65] = 0;
    write(dir.root/"mask.npy",grid,"|b1");
    const auto config = dir.root/"scroll.json";
    std::ofstream(config) << R"({
        "schema":"sprezzatura-scroll-v1","shape_zyx":[9,9,255],
        "origin_xyz":[200,20,4],"level_spacing_um":1,"field_spacing_um":2,
        "tile_nodes":64,"overlap_nodes":16,"frame":"analytic",
        "calibration":"one unit per field step","sheet_step":1,
        "observations":{"target":"target.npy","weights":"weights.npy","observed":"mask.npy"},
        "solver":{"rtol":1e-6}
    })";
    RunOptions options;
    options.binary_sha256 = std::string(64,'a');
    options.output = dir.root/"scroll";
    const auto receipt = parse_json(scroll_tiles(config,options));
    check(receipt.at("status").str()=="COMPLETE" && receipt.at("global_converged").is_null()
          && receipt.at("tile_receipts").array().size()==2,"unexpected scroll status");

    // The join's recipe records tiles, not the original global equations.
    // Reconstruct those from the scroll's pinned input descriptors.
    const auto run = read_json(options.output/"SCROLL.json");
    auto global = parse_json(R"({
        "schema":"sprezzatura-native-v1","frame":"analytic",
        "calibration":"one unit per field step","sheet_step":1,
        "grid":{"shape_zyx":[5,5,128],"origin_xyz":[200,20,4],"spacing_xyz":[2,2,2]},
        "solver":{"rtol":1e-6}
    })").object();
    global["observations"] = run.at("sources");
    const auto recipe = read_recipe(Json(std::move(global)),dir.root);
    const auto original = observe(recipe);
    const auto merged = options.output/"merged/field/data";
    auto field = load_array(merged/"field.npy");
    // Only an unanchored objective admits this constant change of gauge.
    const auto offset = field.data.front();
    check(std::abs(offset)>1,"fixture lost its merge offset");
    check(verify_field(original,recipe.geometry,field,recipe.solver).max_anchor_error==std::abs(offset),
          "raw join did not expose its changed gauge");
    for (auto& x : field.data) x -= offset;
    const auto resident = verify_field(original,recipe.geometry,field,recipe.solver);
    check(resident.converged == compatible,"unexpected full-domain residual");
    const auto seal = options.output/"complete/receipt.json";
    const auto before = file_hash(seal);
    auto audit = [&] { return parse_json(verify_scroll(options.output,16,options.binary_sha256)); };
    const auto report = audit();
    check(report.at("global_converged").boolean()==resident.converged &&
          report.at("rtol").number()==recipe.solver.rtol,"incorrect global acceptance");
    check(report.at("implicit_gauge").boolean() && report.at("observed_nodes").size_value()==n-1 &&
          report.at("gauge_offset").number()==offset,"merged support or gauge changed");
    check(std::abs(report.at("residual").number()-resident.residual)<1e-10 &&
          std::abs(report.at("rhs_norm").number()-resident.rhs_norm)<1e-10,
          "merged residual differs from resident");
    check(file_hash(seal)==before && report.at("scroll_receipt_sha256").str()==before &&
          report.at("merged_receipt_sha256").str()==receipt.at("merged_receipt").str(),
          "audit modified or misidentified the scroll");
    auto reject = [&] {
        try { (void)audit(); }
        catch (const std::exception&) { return; }
        throw std::runtime_error("inconsistent scroll passed verification");
    };
    if (compatible) {
        options.binary_sha256[0]='b';
        reject();
        options.binary_sha256[0]='a';
        fs::rename(options.output/"complete",dir.root/"hidden");
        reject();
        check(!fs::exists(options.output/"complete"),"audit regenerated missing receipt");
        fs::rename(dir.root/"hidden",options.output/"complete");
        std::ofstream(merged/"field.npy",std::ios::app) << "damaged";
        reject();
    } else {
        refined_scroll(config,options,original,recipe.geometry);
        target.data[0] += .01;
        write(dir.root/"target.npy",target);
        reject();
    }
}
}

int main() {
    try {
        test();
        merged_scroll(true);
        merged_scroll(false);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
