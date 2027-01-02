#include "wf/arrays.hpp"
#include "wf/stream_verify.hpp"
#include "wf/scroll.hpp"

#include <zlib.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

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

// Linux Release regression. Only the CLI child runs under the 44 MiB limit.
void session_capacity(const Path& binary, std::string_view mode) {
    Scratch dir;
    const auto root = fs::absolute(dir.root);
    const bool gauge = mode == "gauge";
    constexpr std::size_t width = 57001, count = 4*width;
    const Array ones{{2,2,width}, std::vector<double>(count,1)};
    Array expected = ones;
    Array target{{2,2,width,3}, std::vector<double>(3*count)};
    // Opposite Y/Z neighbours cancel, as do both X neighbours (including
    // zero exterior values). A f = diag(A) f, so one Jacobi step is exact.
    constexpr int cosine[] = {1,0,-1,0}, dx[] = {0,-2,0,2};
    for (std::size_t i = 0; i < count; ++i) {
        const auto phase = i%width%4;
        const int y = int(i/width%2), z = int(i/width/2);
        const int amplitude = gauge ? y-z : y+z-1;
        expected.data[i] = amplitude*cosine[phase];
        target.data[3*i] = amplitude*dx[phase];
        target.data[3*i+1] = cosine[phase];
        target.data[3*i+2] = gauge ? -cosine[phase] : cosine[phase];
    }
    // Frozen with NumPy 2.5.5 np.save from 0f96c2c:tests/integration/session_capacity.py.
    // Hash the complete NPY 1.0 bytes, including C order, ZYX shape and <f8 or |b1 dtype.
    const std::string field_sha = gauge
        ? "30fe5edee51dc66552caee716761d5d9ef7d76fb6f51e74aa14bfcd720d9aa0b"
        : "4197e880525626c402e52144070783c1e3d6f4f1fa8b5a26e33a0291f49b1b76";
    const std::string mask_sha = "08e46457a35a89afe569c673753a537ffa58b913a7f6648b8fe8b7c8f450b666";
    const std::string target_sha = gauge
        ? "14910e71af195823415dd29a00d7a4bbdf6fa820205e4364f1b37216d0469705"
        : "cd8fbf99b2b718ae3eac209b2c1901dff8ca03deffd68e6d7791370b28ef78de";
    const std::string weights_sha = "8078d85aadc4a1e10934fc834662b18a563a0758fda16f74878eca2141be131a";
    const std::string scalar_sha = "673106d86d0a03bd99f97a105b7083f596c75fe26d270c7338ca790bb9fe2b0c";
    const std::string nodal_sha = "af742d5e54973165c35a50da6658b4651e6fbf8a452f733aa360e8cb426fe4a9";
    const std::string fixed_sha = "820bb42ccc3b3906638b72b2d8aae047d5fcbfadd4e4ab22e6907fcd5e9df3f5";
    auto save = [&](const std::string& name, const Array& array, const std::string& sha,
                    const char* dtype = "<f8") {
        save_array(root/name,array,dtype);
        if (file_hash(root/name) != sha) throw std::runtime_error("NumPy fixture mismatch: " + name);
        return Json(Json::Object{{"path",Json(name)},{"sha256",Json(sha)}});
    };
    auto recipe = parse_json(R"({
        "schema":"sprezzatura-native-v1","frame":"lab","sheet_step":1,"calibration":"linear",
        "grid":{"shape_zyx":[2,2,57001],"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]},
        "solver":{"mode":"session","spill_rows":true}
    })").object();
    recipe["observations"] = Json(Json::Object{
        {"target",save("target.npy",target,target_sha)}, {"weights",save("weights.npy",ones,weights_sha)},
        {"observed",save("mask.npy",ones,mask_sha,"|b1")}});
    if (mode == "reference" || mode == "scalar") {
        Array penalty = mode == "scalar" ? Array{{},{0}} : Array{ones.shape,std::vector<double>(count)};
        penalty.data.back() = 2;
        recipe["reference"] = save("reference.npy",expected,field_sha);
        recipe["reference_weight"] = save("penalty.npy",penalty,mode == "scalar" ? scalar_sha : nodal_sha);
    } else if (mode == "fixed") {
        // Pin a zero outside the first strip and its halo.
        Array fixed{ones.shape,std::vector<double>(count,std::numeric_limits<double>::quiet_NaN())};
        fixed.data[count-2] = expected.data[count-2];
        recipe["fixed"] = save("fixed.npy",fixed,fixed_sha);
    }
    std::ofstream(root/"input.json") << Json(std::move(recipe)).dump();

    auto call = [&](std::vector<std::string> args, bool bounded = true, bool damaged = false) {
        args.insert(args.begin(),binary.string());
        args.insert(args.end(), {"--output","run"});
        std::vector<char*> argv;
        for (auto& arg : args) argv.push_back(arg.data());
        argv.push_back(nullptr);
        char path[] = "PATH=/nonexistent";
        auto tmp = "TMPDIR=" + root.string();
        char* env[] = {path,tmp.data(),nullptr};
        const auto pid = ::fork();
        check(pid >= 0,"cannot fork session CLI");
        if (!pid) {
            constexpr rlimit limit{44 << 20,44 << 20};
            if (::chdir(root.c_str()) || !std::freopen("report.json","w",stdout) ||
                (damaged && !std::freopen("error","w",stderr)) ||
                (bounded && ::setrlimit(RLIMIT_AS,&limit))) ::_exit(126);
            ::execve(binary.c_str(),argv.data(),env);
            ::_exit(127);
        }
        int status;
        pid_t waited;
        do { waited = ::waitpid(pid,&status,0); } while (waited < 0 && errno == EINTR);
        check(waited == pid && WIFEXITED(status),"session CLI terminated abnormally");
        if (damaged) {
            std::ifstream error(root/"error");
            const std::string text{std::istreambuf_iterator<char>(error),{}};
            check(WEXITSTATUS(status) == 1 && text.find("damaged or stale stage") != text.npos,
                  "expected rejection of changed field member");
            return Json{};
        }
        check(WEXITSTATUS(status) == 0,"session CLI failed");
        return read_json(root/"report.json");
    };
    check(call({"run","--config","input.json","--iterations","0"}).at("status").str() == "PAUSED",
          "expected initial pause");
    const auto solved = call({"resume","--iterations","1"});
    const auto& result = solved.at("result");
    check(solved.at("status").str() == "COMPLETE" && result.at("iterations").integer() == 1 &&
          result.at("residual").number() == 0 && result.at("spill_rows").boolean(),
          "expected exact one-step spill solution");
    auto verify = [&](const Json& report) {
        check(report.at("status").str() == "COMPLETE" && report.at("result").dump() == result.dump(),
              "session replay differs from solution");
    };
    verify(call({"verify"}));
    const auto streamed = call({"verify","--chunk","64"});
    verify(streamed);
    const auto& audit = streamed.at("streamed");
    constexpr auto windows = (width+63)/64;
    check(audit.at("chunk").integer() == 64 && audit.at("global_converged").boolean() &&
          audit.at("implicit_gauge").boolean() == gauge && audit.at("residual").number() == 0 &&
          audit.at("free_nodes").size_value() == count-(gauge || mode == "fixed") &&
          audit.at("observed_nodes").size_value() == count &&
          audit.at("windows").size_value() == windows && audit.at("paged_windows").size_value() == windows,
          "incorrect streamed session audit");
    const auto data = root/"run/field/data";
    check(file_hash(data/"field.npy") == field_sha,"field bytes differ from NumPy");
    check(file_hash(data/"observed.npy") == mask_sha,"mask bytes differ from NumPy");
    const auto field = load_array(data/"field.npy"), mask = load_array(data/"observed.npy");
    check(field.shape == expected.shape && field.data == expected.data,"incorrect session field");
    check(mask.shape == ones.shape && mask.data == ones.data,"incorrect session mask");
    if (mode == "reference") {
        verify(call({"verify"},false));
        std::fstream out(data/"observed.npy",std::ios::in|std::ios::out|std::ios::binary);
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out.seekp(-1,std::ios::end).put('\0');
        out.close();
        check(file_hash(data/"observed.npy") != mask_sha,"changed mask matched NumPy");
        for (bool bounded : {true,false}) call({"verify"},bounded,true);
    } else if (mode == "scalar") {
        // Keep the little-endian descriptor but replace the payload with big-endian 2.0.
        std::fstream out(root/"penalty.npy",std::ios::in|std::ios::out|std::ios::binary);
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out.seekp(-8,std::ios::end).write("\x40\0\0\0\0\0\0\0",8);
        out.close();
        check(file_hash(root/"penalty.npy") != scalar_sha,"byte-swapped scalar matched NumPy");
    }
    std::cout << result.dump() << std::endl;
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

void write_npz(const Path& out_path, const std::vector<std::pair<std::string, Path>>& npy_entries) {
    struct CentralEntry {
        std::string name;
        std::uint32_t crc;
        std::uint32_t size;
        std::uint32_t offset;
    };
    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    auto u16 = [&](std::uint16_t v) {
        char b[2]{static_cast<char>(v & 0xff), static_cast<char>((v >> 8) & 0xff)};
        out.write(b, 2);
    };
    auto u32 = [&](std::uint32_t v) {
        char b[4]{static_cast<char>(v & 0xff), static_cast<char>((v >> 8) & 0xff),
                  static_cast<char>((v >> 16) & 0xff), static_cast<char>((v >> 24) & 0xff)};
        out.write(b, 4);
    };
    std::vector<CentralEntry> cd;
    for (const auto& [name, npy_path] : npy_entries) {
        std::ifstream in(npy_path, std::ios::binary);
        check(bool(in), "write_npz: cannot read member");
        std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto off = static_cast<std::uint32_t>(out.tellp());
        const auto sz = static_cast<std::uint32_t>(bytes.size());
        const auto crc = static_cast<std::uint32_t>(
            crc32(0L, reinterpret_cast<const Bytef*>(bytes.data()), sz));
        u32(0x04034b50u); u16(20); u16(0); u16(0); u16(0); u16(0);
        u32(crc); u32(sz); u32(sz);
        u16(static_cast<std::uint16_t>(name.size())); u16(0);
        out.write(name.data(), static_cast<std::streamsize>(name.size()));
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        cd.push_back({name, crc, sz, off});
    }
    const auto cd_off = static_cast<std::uint32_t>(out.tellp());
    for (const auto& e : cd) {
        u32(0x02014b50u); u16(20); u16(20); u16(0); u16(0); u16(0); u16(0);
        u32(e.crc); u32(e.size); u32(e.size);
        u16(static_cast<std::uint16_t>(e.name.size())); u16(0); u16(0); u16(0); u16(0);
        u32(0); u32(e.offset);
        out.write(e.name.data(), static_cast<std::streamsize>(e.name.size()));
    }
    const auto cd_sz = static_cast<std::uint32_t>(out.tellp()) - cd_off;
    u32(0x06054b50u); u16(0); u16(0);
    u16(static_cast<std::uint16_t>(cd.size()));
    u16(static_cast<std::uint16_t>(cd.size()));
    u32(cd_sz); u32(cd_off); u16(0);
}

void test_coalesced_constraints() {
    Scratch dir;
    const auto prep = dir.root / "prepare/data", saved = dir.root / "field/data";
    fs::create_directories(prep);
    fs::create_directories(saved);
    Recipe r;
    r.shape = {3, 4, 6};
    r.geometry.spacing = {2, 3, 5};
    r.solver.rtol = 1e-10;
    constexpr std::size_t n = 72;
    Array ones{{3, 4, 6}, std::vector<double>(n, 1.0)};
    Array mask = ones;
    mask.data[0] = 0.0;
    Array target{{3, 4, 6, 3}, std::vector<double>(3 * n, 0.0)};
    for (std::size_t i = 0; i < n; ++i)
        target.data[3 * i] = 0.125 + static_cast<double>(i % 6) / 32.0;
    Constraints c;
    c.fixed = Array{{3, 4, 6}, std::vector<double>(n, std::numeric_limits<double>::quiet_NaN())};
    c.fixed.data.front() = 1.125;
    c.fixed.data.back() = 1.125 + 5.0 * 0.25 + 25.0 / 32.0;
    // Plain row, repeated node slots that coalesce (0.25 + 0.75 = 1.0), ignored zero-weight row,
    // and sparse group label well above node count (exact in IEEE-754 binary64).
    c.nodes = {{5, 2}, {0, 71, 1, 1, 31, 31, 64, 64, 2, 5}};
    c.coefficients = {{5, 2}, {1, -1, 0.25, 0.75, 1, 0, 1, 0, 1, -1}};
    c.weights = {{5}, {3, 2, 5, 7, 0}};
    c.targets = {{5}, {-2.03125, 0.28125, 0.28125, 1.5, 99.0}};
    c.groups = {{5}, {-1, 1000000007, 1000000007, 1000000007, 1000000007}};
    Array shape_arr{{3}, {3, 4, 6}};
    const auto npz_dir = dir.root / "npz";
    fs::create_directories(npz_dir);
    write(npz_dir / "nodes.npy", c.nodes, "<i8");
    write(npz_dir / "coefficients.npy", c.coefficients, "<f8");
    write(npz_dir / "weights.npy", c.weights, "<f8");
    write(npz_dir / "targets.npy", c.targets, "<f8");
    write(npz_dir / "groups.npy", c.groups, "<i8");
    write(npz_dir / "shape_zyx.npy", shape_arr, "<i8");
    r.constraints.path = dir.root / "stencils.npz";
    write_npz(r.constraints.path, {
        {"nodes.npy", npz_dir / "nodes.npy"},
        {"coefficients.npy", npz_dir / "coefficients.npy"},
        {"weights.npy", npz_dir / "weights.npy"},
        {"targets.npy", npz_dir / "targets.npy"},
        {"groups.npy", npz_dir / "groups.npy"},
        {"shape_zyx.npy", npz_dir / "shape_zyx.npy"},
    });
    r.fixed.path = dir.root / "fixed.npy";
    write(r.fixed.path, c.fixed);
    Observations obs{target, ones, mask};
    write(prep / "target.npy", obs.target);
    write(prep / "weights.npy", obs.weights);
    write(prep / "observed.npy", obs.mask, "|b1");
    write(saved / "observed.npy", obs.mask, "|b1");
    const auto solution = solve(obs, r.geometry, r.solver, c);
    check(solution.converged, "coalesced constraints solve failed");
    const auto resident = verify_field(obs, r.geometry, solution.field, r.solver, c);
    check(resident.converged, "coalesced constraints resident verify failed");
    write(saved / "field.npy", solution.field);
    check(!fs::exists(prep / "problem.rows"), "unexpected expanded problem.rows");
    for (bool spill : {false, true}) {
        auto cfg = r;
        cfg.resources.spill_rows = spill;
        for (std::size_t chunk : {1, 2, 4}) {
            const auto report = parse_json(verify_streamed(cfg, dir.root, chunk));
            check(report.at("global_converged").boolean(), "coalesced streamed check did not converge");
            check(report.at("observed_nodes").size_value() == 71, "coalesced observed count mismatch");
            check(report.at("max_anchor_error").number() == 0, "coalesced anchor drift");
            check(std::abs(report.at("residual").number() - resident.residual) < 1e-11,
                  "coalesced streamed residual differs from resident");
            check(std::abs(report.at("rhs_norm").number() - resident.rhs_norm) < 1e-11,
                  "coalesced streamed RHS differs from resident");
            if (spill)
                check(report.at("paged_windows").size_value() == report.at("windows").size_value(),
                      "spilled coalesced verification skipped paged windows");
            else
                check(!report.at("paged_windows").size_value(),
                      "resident coalesced verification unexpectedly paged");
        }
    }
}

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--session-capacity") {
            const auto binary = fs::canonical(argv[2]);
            for (const auto mode : {"reference","scalar","fixed","gauge"}) session_capacity(binary,mode);
            return 0;
        }
        check(argc == 1,"usage: workflow_stream_verify_test [--session-capacity CLI]");
        test();
        test_coalesced_constraints();
        merged_scroll(true);
        merged_scroll(false);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
