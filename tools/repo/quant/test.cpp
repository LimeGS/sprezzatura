#include "drivers.hpp"
#include <blosc.h>
#include "npz.hpp"
#include "wf/arrays.hpp"
#include <bit>
#include <fstream>
#include <iostream>
#include <numeric>
#include <set>

namespace {
using namespace quant;
using namespace std::string_literals;
#define CHECK(expr) require(bool(expr), "line " + std::to_string(__LINE__) + ": " #expr)
template<class F> void rejects(F f,std::string_view reason = {}) {
    try { f(); }
    catch (const std::invalid_argument& e) {
        if (!reason.empty() && reason != e.what()) throw;
        return;
    }
    throw std::runtime_error("invalid input was accepted");
}
void near(double actual, double expected) {
    CHECK(std::abs(actual-expected) <= 1e-12);
}
void test_dataset(const Path& root) {
    // SHA256 of sorted compact JSON from the original plan generator.
    for (auto [side,hash] : std::map<int,std::string>{
        {32,"1af814caa636d7ea7a11b63adf136599fe0c3517475bd7515b8e3df2a8e3fcac"},
        {64,"0d1b6aa9fa658b6def636c4bbc30cc86ddf78ee5b41b91fc0c2e1314c9dcac5f"},
        {96,"665af5f4f26b9f7c84dd23337a28361f902ae0674fab57530985691bdc3bf41b"},
        {128,"0680d301cf067f2f42e55c6b1eaa5c11f5dc1855ed3b51659d1086e739edcf06"},
        {192,"0d1b6aa9fa658b6def636c4bbc30cc86ddf78ee5b41b91fc0c2e1314c9dcac5f"}}) {
        CHECK(fingerprint(cohort(side,false)) == hash);
        CHECK(cohort(side,true).size() == 3);
    }
    auto rows = cohort(32,true);
    CHECK(fingerprint(rows) == "a47c44cec09ebbb2af85a55774f339c2824baab5d70d46c2ff519b325771a608");
    const auto fetch = [](const std::string& key) {
        if (key == ".zarray") return R"({"shape":[15000,15000,15000],"chunks":[128,128,128],"dtype":"|u1",
            "compressor":{"id":"blosc"},"filters":null,"order":"C","dimension_separator":"/"})"s;
        int z,y,x;
        CHECK(std::sscanf(key.c_str(),"%d/%d/%d",&z,&y,&x) == 3);
        std::string plain(128*128*128,char(4*z+2*y+x)), compressed(plain.size()+16,0);
        int n = blosc_compress_ctx(1,0,1,plain.size(),plain.data(),compressed.data(),compressed.size(),"blosclz",0,1);
        CHECK(n > 0);
        compressed.resize(n);
        return compressed;
    };
    auto dir = root/"cohort";
    rows[0]["origin_zyx"] = {112,118,123};
    rows[1]["label"] = "crack";
    auto build = [&]{ return build_cohort(dir,32,rows,2,fetch); };
    auto original = rows;
    for (auto field : {"source","volume","label"}) {
        for (auto blank : {"\u00a0"," \t\u0085\u1680\u2009\u2028\u2029\u202f\u205f\u3000\x1f"}) {
            rows[0][field] = blank;
            rejects(build,"invalid "s+field);
        }
        rows = original;
    }
    for (int axis=0; axis<3; ++axis) {
        rows[0]["origin_zyx"][axis] = 15000-32+1;
        rejects(build,"outside scan");
        CHECK(!fs::exists(dir));
        rows = original;
    }
    auto truncated = [&](const std::string& key) {
        auto data = fetch(key);
        if (key != ".zarray") data.pop_back();
        return data;
    };
    rejects([&]{build_cohort(root/"truncated",32,rows,1,truncated);},"invalid Blosc chunk");
    CHECK(!fs::exists(root/"truncated/manifest.json"));
    rows.erase(2);
    rejects(build);
    rows = original;
    rows[1]["origin_zyx"] = {143,149,154};
    rejects(build);
    rows[1]["origin_zyx"][0] = 144;
    auto path = build();
    rejects(build);
    auto windows = manifest(path).at("windows");
    CHECK(windows[1]["label"] == "crack");
    Path raw = windows[0]["path"].get<std::string>();
    CHECK(raw.is_absolute());
    {
        Mapping cube(raw);
        for (int i = 0; i < 32768; ++i)
            CHECK(cube.view()[i] == 4*(i/1024 >= 16)+2*(i/32%32 >= 10)+(i%32 >= 5));
    }
    fs::copy_file(dir/"0001.raw",raw,fs::copy_options::overwrite_existing);
    rejects([&]{manifest(path);});
    auto copy = read(path);
    copy["windows"][0]["sha256"] = windows[1]["sha256"];
    save(path,copy,true);
    rejects([&]{manifest(path);});
    fs::resize_file(raw,1);
    rejects([&]{manifest(path);});

    rows = cohort(192,true);
    rows[0]["origin_zyx"] = {16,32,48};
    rows[1]["origin_zyx"] = {15000-192,0,0};
    rows[1]["label"] = "\u00a0crack\u00a0";
    auto large = manifest(build_cohort(root/"large",192,rows,1,fetch));
    CHECK(large["windows"][1]["label"] == rows[1]["label"]);
    Mapping cube(large["windows"][0]["path"].get<std::string>());
    for (int i=0; i<192*192*192; ++i) {
        int expected = 4*(i/(192*192) >= 112)+2*(i/192%192 >= 96)+(i%192 >= 80);
        if (cube.view()[i] != expected) throw std::runtime_error("wrong 192-cube voxel at "+std::to_string(i));
    }
}
Json success(const Json&) { return {{"passed",true},{"penalty",0.}}; }
Json reject(const Json&) { return {{"passed",false},{"penalty",2.}}; }
Json layer(double cost, size_t rows = 128, std::vector<int> shape = {32,32}) {
    const auto params = std::accumulate(shape.begin(),shape.end(),size_t(1),std::multiplies<>());
    return {{"params",params},{"macs",params*rows},{"input_max",std::vector<double>(shape[1],.5)},
            {"shape",shape},{"cost_ms",cost}};
}
Json calibration(bool winding) {
    Json layers;
    int i = 0;
    if (winding) {
        for (int j = 0; j < 10; ++j) for (auto op : {"attn.qkv","mlp.fc1","mlp.fc2"})
            layers["backbone.blocks."+std::to_string(j)+"."+op] = layer(1,++i,{16,16});
    } else for (int j = 0; j < 7; ++j)
        layers["encoder.stages."+std::to_string(j)+".blocks.0.conv1.conv"] = layer(1,++i,{16,16});
    return {{"model",winding ? "winding" : "qual"},{"layers",layers}};
}
const auto mlp = "backbone.blocks.9.mlp.fc2"s, prev = "backbone.blocks.8.mlp.fc2"s;
void test_search() {
    auto c = calibration(true);
    Json request{{"calibration",c},{"budget",3}};
    Json calls = Json::array();
    auto out = search(request,[&](const auto& layers) { calls.push_back(layers); return success(layers); });
    CHECK(calls.size() == 3 && calls[0].size() == 2 && calls[0].contains(prev) && calls[0].contains(mlp));
    CHECK(calls[1].size() == 20 && calls[2][mlp]["smoothquant_alpha"] == .5);
    CHECK(calls[2][mlp]["input_max"] == std::vector<double>(16,.5));
    CHECK(out["history"].dump().find("input_max") == std::string::npos);
    auto q = calibration(false);
    request = {{"calibration",q},{"budget",4}};
    out = search(request,reject);
    CHECK(out["layers"].empty() && out["rejected"].size() == 3);
    std::vector<size_t> sizes;
    for (auto& row : out["history"]) sizes.push_back(row["layers"].size());
    CHECK(sizes == std::vector<size_t>({3,1,3,4}));
    request["budget"] = 0;
    CHECK(search(request,success)["history"].empty());
    request["budget"] = 8;
    request["objective"] = "reference";
    CHECK(search(request,success)["history"].empty());
    request = {{"calibration",q},{"sensitivity",true},{"formats","fp8"}};
    auto probes = search(request,success)["history"];
    request = {{"calibration",q},{"formats","fp8"},{"budget",24},{"sensitivity_history",probes}};
    out = search(request,[](const Json& x) { return Json{{"passed",x.size() <= 2},{"penalty",x.size()/2.}}; });
    CHECK(out["layers"].size() == 2 && search(request,reject)["layers"].empty());
    std::set<std::string> seen;
    bool joint = false, tested = false;
    for (auto& row : out["history"]) {
        CHECK(seen.insert(row["layers"].dump()).second);
        joint |= row["phase"] == "joint" && row["result"]["passed"] == false;
        tested |= row["layers"] == out["layers"] && row["result"]["passed"] == true;
    }
    CHECK(joint && tested);
    c["layers"]["head.phase"] = layer(1,100000);
    request = {{"calibration",c},{"sensitivity",true}};
    probes = search(request,success)["history"];
    CHECK(probes.size() == 150 && probes[0]["layers"].contains(mlp) && probes[1]["layers"].contains(prev));
    for (auto& row : probes) CHECK(row["layers"].size() == 1 && !row["layers"].contains("head.phase"));
    request["formats"] = "bf16,fp8";
    CHECK(search(request,success)["history"].size() == 60);
    request.update({{"alphas",{0.,.5,1.}},{"clips",{1.,.95}}});
    auto sweep = search(request,success)["history"].dump();
    for (auto key : {"weight_clip","activation_clip","smoothquant_alpha"}) CHECK(sweep.find(key) != sweep.npos);
    request["budget"] = 1;
    CHECK(search(request,success)["history"].size() == 1);
    request["budget"] = 0;
    CHECK(search(request,success)["history"].empty());
    for (auto& info : c["layers"]) info = layer(1,1,{16,12});
    request = {{"calibration",c},{"formats","nvfp4"},{"sensitivity",true}};
    CHECK(search(request,success)["history"].empty());
    c = calibration(true);
    std::vector<int> hist(132*16+1);
    hist[127*16] = 9999;
    hist.back() = 1;
    for (auto& info : c["layers"]) {
        info["input_histogram"] = hist;
        info["input_max"] = std::vector<double>(16,32);
    }
    request = {{"calibration",c},{"native_only",true},{"sensitivity",true}};
    CHECK(search(request,success)["history"].size() == 60);
    request["sensitivity"] = false;
    request["budget"] = 50;
    out = search(request,success);
    CHECK(out["history"][3]["layers"].contains(mlp) && out["history"][4]["layers"].contains(prev));
    bool clipped = false;
    for (auto& row : out["history"]) for (auto& cfg : row["layers"]) {
        CHECK(cfg["weights"] == cfg["activations"] && !cfg.contains("activation_scale"));
        if (row["phase"] == "p999") {
            clipped = true;
            near(cfg["activation_clip"],1.0625/32);
        }
    }
    CHECK(clipped);
    request["calibration"]["layers"][mlp]["input_histogram"][0] = -1;
    rejects([&] { search(request,success); });
    auto sparse = layer(1);
    hist[0] = 99999;
    hist[127*16] = 0;
    sparse["input_histogram"] = hist;
    request["calibration"]["layers"] = {{"backbone.blocks.2.attn.qkv",sparse}};
    out = search(request,success);
    CHECK(!out["history"].empty() && out["history"].dump().find("p99") == std::string::npos);
    for (bool winding : {false,true}) {
        c = calibration(winding);
        for (auto& info : c["layers"]) {
            info["weight_max"] = std::vector<double>(16,1.);
            info["input_max"][0] = 20;
            info["weight_max"][0] = .01;
            info["weight_max"][1] = 3;
        }
        request = {{"calibration",c},{"formats","fp8"},{"budget",12}};
        out = search(request,success);
        bool protected_seen = false, power = false;
        for (auto& row : out["history"]) {
            power |= row["phase"] == "pow2";
            if (row["phase"] != "protected") continue;
            protected_seen = true;
            for (auto& cfg : row["layers"]) {
                CHECK(cfg["protected_channels"] == Json::array({1}));
                CHECK(cfg["smoothquant_alpha"] == .5);
            }
            auto cost = row["cost"];
            CHECK(cost["protected_params"] == cost["selected_params"].get<size_t>()/16);
            near(cost["weight_saving_fraction"],.5*15/16*row["layers"].size()/c["layers"].size());
            request["sensitivity_history"] = Json::array({row});
        }
        CHECK(protected_seen && power);
        request["native_only"] = true;
        CHECK(search(request,success).dump().find("protected_channels") == std::string::npos);
        request["calibration"]["layers"].begin().value()["weight_max"] = Json::array({.1});
        rejects([&] { search(request,success); });
    }
    request = {{"calibration",calibration(true)},{"budget",12}};
    auto smooth = search(request,[](const Json& x) {
        return x.begin().value().contains("smoothquant_pow2") ? success(x) : reject(x);
    });
    CHECK(smooth["control"][mlp]["weights"] == "bf16" && smooth["control"][mlp]["activations"] == "bf16");
    CHECK(smooth["control"][mlp]["smoothquant_pow2"] && smooth["layers"][mlp]["weights"] == "fp8");
    CHECK(smooth["control"][mlp]["input_max"] == std::vector<double>(16,.5));
    request["alphas"] = Json::array();
    CHECK(search(request,success).dump().find("smoothquant") == std::string::npos);
    request.update({{"objective","throughput"},{"budget",2},{"baseline_ms",2.}});
    auto measured = [](const Json& x) { auto r = success(x); r["latency_ms"] = x.size() == 2 ? 1 : 3; return r; };
    CHECK(search(request,measured)["layers"].size() == 2);
    request["baseline_ms"] = .5;
    CHECK(search(request,measured)["layers"].empty());
    request = {{"calibration",calibration(true)}};
    for (auto bad : {Json{{"budget",-1}},Json{{"clips",{0}}},Json{{"alphas",{1.2}}},Json{{"formats","unknown"}}}) {
        bad.update(request);
        rejects([&] { search(bad,success); });
    }
    rejects([&] { search(request,[](const Json&) { return Json{{"passed",true},{"penalty",NAN}}; }); });
    request["calibration"]["layers"][mlp]["input_max"][0] = INFINITY;
    rejects([&] { search(request,success); });
}
void test_cost() {
    Json six;
    for (int i = 0; i < 6; ++i) six[std::to_string(i)] = layer(.1);
    auto coverage = search({{"objective","speed-quality"},{"reference_ms",.59},{"budget",2},{"formats","fp8"},
                            {"calibration",{{"model","qual"},{"layers",six}}}},success);
    CHECK(coverage["history"][0]["layers"].size() == 3 && coverage["history"][1]["layers"].size() == 5);
    CHECK(total_cost(six) == .6000000000000001);
    for (Pair pair : {Pair{"bad","bad"},Pair{"nvfp4","fp8"}}) {
        rejects([&]{ choices(six,{pair}); });
        rejects([&]{ cost_model(six,{{"0",{{"weights",pair.first},{"activations",pair.second}}}},.59,0); });
    }
    const auto decoder = "decoder.block_192.first"s, projection = "backbone.blocks.1.attn.proj"s;
    const std::vector<int> conv{32,32,3,3,3};
    Json request{{"objective","speed-quality"},{"reference_ms",100.},{"budget",8},{"formats","fp8"}};
    auto& c = request["calibration"];
    c["model"] = "qual";
    auto& layers = c["layers"];
    layers = {{"a",layer(7,8192,conv)},{"b",layer(15,256,conv)},{"c",layer(27,128,conv)}};
    auto out = search(request,success);
    CHECK(out["history"][0]["layers"].size() == 2 && !out["history"][0]["layers"].contains("a"));
    near(out["history"][0]["cost"]["modeled_speedup"],100./79);
    c["model"] = "winding";
    layers = {{decoder,layer(18,128,conv)},{projection,layer(10)},{"heads.Q.0",layer(66)}};
    out = search(request,success);
    CHECK(out["history"][0]["layers"].size() == 2 && out.dump().find("heads.Q.0") == std::string::npos);
    layers = {{decoder,layer(40,128,conv)},{projection,layer(25,128,{32,16})},{mlp,layer(20)}};
    request["formats"] = "nvfp4";
    out = search(request,success);
    for (auto& row : out["history"]) {
        CHECK(row["layers"].size() == 1 && row["layers"][mlp]["activations"] == "nvfp4");
        near(row["cost"]["modeled_speedup"],100./85);
    }
    request["formats"] = "fp8";
    layers = {{mlp,layer(20,64)},{projection,layer(20,128,{32,24})},{"backbone.blocks.1.attn.qkv",layer(20,128,{33,32})}};
    CHECK(search(request,success)["history"].empty());
    for (auto [rows,padded] : {std::pair{69,128},{12000,16384}}) {
        layers = {{mlp,layer(120,rows)}};
        near(search(request,success)["history"][0]["cost"]["modeled_speedup"],2.*rows/padded);
    }
    layers = {{decoder,layer(45,128,conv)},{projection,layer(25)},{mlp,layer(20)}};
    request["budget"] = 5;
    out = search(request,reject);
    CHECK(out["layers"].empty() && out["history"].size() == 5);
    std::set<std::string> seen;
    for (auto& row : out["history"]) CHECK(seen.insert(row["layers"].dump()).second);
    CHECK(!out["frontier"]["frontier"].empty());
    layers = {{decoder,layer(50,128,conv)},{mlp,layer(35)}};
    request["baseline_ms"] = 100;
    out = search(request,[&](const Json& x) {
        auto r = success(x); r["latency_ms"] = x.size() == 1 && x.contains(decoder) ? 80 : 110; return r;
    });
    CHECK(out["layers"].size() == 1 && out["layers"].contains(decoder));
    CHECK(out["frontier"]["speed_source"] == "packed");
    for (int t : {100,110}) CHECK(search(request,[&](const Json& x) {
        auto r = success(x); r["latency_ms"] = t; return r;
    })["layers"].empty());
    request.erase("baseline_ms");
    request["sensitivity_history"] = Json::array({Json{{"layers",{{mlp,{{"weights","fp8"},{"activations","fp8"}}}}},
                                                       {"result",success({})}}});
    request["budget"] = 1;
    out = search(request,reject);
    CHECK(out["layers"].empty() && out["history"][0]["phase"] == "recheck");
    CHECK(out["history"][0]["layers"] == request["sensitivity_history"][0]["layers"]);
    layers = {{mlp,layer(NAN)}};
    rejects([&] { search(request,success); });
    layers = {{mlp,layer(20)}};
    out = search(request,[](const Json& x) { auto r = success(x); r["retry_fraction"] = .25; return r; });
    CHECK(out["layers"].empty() && out["history"][0]["cost"]["modeled_speedup"] < 1);
}
void test_distill(const Path& root) {
    auto path = root/"profile.json";
    Json base{{"model","winding"},{"side",8},{"device","cpu"},{"checkpoint_sha256","test"},
              {"layers",{{"head",{{"weights","fp8"}}}}}};
    std::ofstream(path) << base;
    std::vector<float> a(2*5*512), b(a);
    for (size_t i : {0,2560}) {
        std::fill_n(b.begin()+i,512,.005f);
        std::fill_n(b.begin()+i+512,512,-.001f);
    }
    auto out = distill(path,a,b);
    CHECK(out["layers_sha256"] == "999424936ae3b1cfe5747203e1963fadee51b0eb86910e5994361f900f475b21");
    CHECK(out["surface_input"] == "scaled" && out["windows"] == 2 && out["steps"] == 16);
    CHECK(out["fp32_qdq"] == false && out["factors"].size() == 1);
    const auto& factor = out.at("factors").at(0);
    // NumPy 2.4.6 at c48d8c1. Simultaneous sign inversion is immaterial to the product.
    std::array u{-127,0,1,-127,-12};
    std::array v{127,-102};
    near(factor.at("scale"),7.356591729950331e-06);
    for (int i = 0; i < 5; ++i) for (int j = 0; j < 2; ++j)
        CHECK(factor.at("u").at(i).get<int>()*factor.at("v").at(j).get<int>() == u[i]*v[j]);
    for (int j : {0,1}) {
        double correction = (u[0] + u[2]*std::sin(-.002*std::acos(-1.)) + u[3]*std::cos(-.002*std::acos(-1.))) *
                            v[j]*factor.at("scale").get<double>()*(j ? .005 : .02);
        CHECK(std::abs(b[512*j]+correction) < .0005);
    }
    // Exercise independent logit and phase residuals, including the support margin.
    std::vector<float> reference(2560), student(2560);
    for (int i = 0; i < 512; ++i) {
        student[i] = float((i%5-2)*.7);
        student[512+i] = float((i%9-4)*.125);
        reference[i] = float(student[i]+(i%5 ? -.005 : .015));
        reference[512+i] = float(student[512+i]+(i%9 == 1 ? .002 : -.001));
    }
    auto dual = distill(path,reference,student,2).at("factors");
    const int left[2][5]{{-4,127,-1,0,-1},{-127,-5,-96,-67,-13}};
    const int right[2][2]{{-127,1},{1,127}};
    near(dual[0]["scale"],4.78430935144284e-05);
    near(dual[1]["scale"],7.829576908775794e-06);
    for (int k : {0,1}) for (int i = 0; i < 5; ++i) for (int j : {0,1})
        CHECK(dual[k]["u"][i].get<int>()*dual[k]["v"][j].get<int>() == left[k][i]*right[k][j]);
    base["fp32_qdq"] = true;
    base["surface_input"] = "raw";
    std::ofstream(path) << base;
    out = distill(path,a,a,2);
    CHECK(out["fp32_qdq"] && out["surface_input"] == "raw" && out["factors"].size() == 2);
    for (auto& f : out["factors"]) CHECK(f["v"] == Json::array({0,0}));
    rejects([&] { distill(path,a,Maps(b).subspan(2560)); });
    rejects([&] { distill(path,a,b,3); });
    rejects([&] { distill(path,a,b,1,513); });
    b.back() = NAN;
    rejects([&] { distill(path,a,b); });
    for (auto changes : {Json{{"model","qual"}},Json{{"side",32}},Json{{"layers",Json::object()}},
                         Json{{"output_adapter",Json::object()}}}) {
        auto copy = base;
        copy.update(changes);
        std::ofstream(path) << copy;
        rejects([&] { distill(path,a,a); });
    }
    base["surface_input"] = "other";
    std::ofstream(path) << base;
    try { distill(path,a,a); }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid scale accepted");
}
void test_geometry(const Path& worker) {
    {
        Cube window{"winding",32,2,{}};
        const auto n = window.volume();
        std::vector<float> ref(5*n);
        std::fill_n(ref.begin(),n,-5.f);
        std::fill_n(ref.begin()+2*n,n,1.f);
        std::array errors{13421772*0x1p-29f,13421772*0x1p-53f,25*0x1p-58f,0x1p-59f,3*0x1p-60f};
        for (bool edge : {false,true}) {
            const size_t first = ((edge ? 0 : 4)*32+5)*32+4;
            std::fill_n(ref.begin(),n,-5.f);
            for (size_t j=0; j<errors.size(); ++j) ref[first+3*j] = 1;
            for (bool reverse : {false,true}) {
                auto pred = ref;
                for (size_t j=0; j<errors.size(); ++j) pred[n+first+3*j] = errors[reverse ? 4-j : j];
                auto row = geometry(window,ref,pred);
                auto& m = row["metrics"];
                double expected = reverse ? .005 : 0x1.47ae147ae147cp-8;
                CHECK(m["full"]["phase_mae_turns"] == expected);
                CHECK((edge ? m["edge"] : m)["phase_mae_turns"] == expected);
                CHECK(row["passed"] == reverse);
                if (reverse) CHECK(row["violations"].empty());
                else if (edge) CHECK(row["violations"] == Json::array({"max_phase_mae[full]","max_gradient_mae[full]",
                                                                       "max_phase_mae[edge]","max_gradient_mae[edge]"}));
                else CHECK(row["violations"] == Json::array({"max_phase_mae","max_phase_mae[full]"}));
            }
        }
        // NumPy float64 means at the lane, pairwise and iterator boundaries.
        window.border = 0;
        for (auto [count,expected] : std::map<size_t,double>{{7,0x1.2492492492492p-5},{8,0x1.0000000000001p-5},
                 {128,0x1.000000000001cp-9},{129,0x1.fc07f01fc082cp-10},{8192,0x1.00000000007fcp-15},
                 {8193,0x1.fff0007ffcffap-16},{25000,0x1.4f8b588e388edp-17}}) {
            std::fill_n(ref.begin(),n,-5.f);
            std::fill_n(ref.begin(),count,1.f);
            auto pred = ref;
            std::fill_n(pred.begin()+n,count,0x1p-56f);
            pred[n] = .25f;
            auto m = geometry(window,ref,pred).at("metrics");
            CHECK(m["phase_mae_turns"] == expected && m["full"]["phase_mae_turns"] == expected);
        }
    }
    {
        Cube window{"winding",32,6,{}};
        size_t n = window.volume();
        std::vector<float> ref(5*n);
        std::fill_n(ref.begin(),n,-5.f);
        std::fill_n(ref.begin()+2*n,n,1.f);
        for (int z=6; z<26; ++z) for (int y=6; y<26; ++y) for (int x=6; x<26; ++x)
            ref[(z*32+y)*32+x] = 1;
        for (float tail : {0.f,0x1p-49f}) {
            auto pred = ref;
            size_t count = 0;
            for (size_t i=0; i<n; ++i) if (ref[i] > 0) pred[n+i] = count++ < 320 ? .125f : tail;
            auto row = geometry(window,ref,pred);
            CHECK(row["passed"] == (tail == 0));
            if (tail) CHECK(row["violations"] == Json::array({"max_phase_mae","max_phase_mae[full]"}));
            else CHECK(row["metrics"]["phase_mae_turns"] == .005);
        }
    }
    Cube c{"winding",4,1,{}};
    std::vector<float> a(5*64);
    std::fill_n(a.begin()+128,64,1.f);
    auto b = a;
    std::fill_n(b.begin()+128,64,-1.f);
    auto out = geometry(c,a,b);
    CHECK(out["passed"] && out["penalty"] == 0);
    std::fill_n(b.begin()+80,16,1.f);
    out = geometry(c,a,b);
    CHECK(!out["passed"] && out["metrics"]["level_change_fraction"] == .5);
    CHECK(out["metrics"]["wrapped_mae_turns"] == 0);
    CHECK(out["violations"].dump().find("max_discontinuity") != std::string::npos);
    std::fill_n(b.begin()+128,64,0.f);
    CHECK(geometry(c,a,b)["violations"][0] == "undefined_normals");
    std::fill_n(a.begin(),64,-1.f);
    b = a;
    std::fill_n(b.begin()+64,16,2.f);
    out = geometry(c,a,b);
    CHECK(out["metrics"]["band_dice"].is_null() && out["metrics"]["full"]["reference_voxels"] == 64);
    CHECK(out["metrics"]["edge"]["reference_voxels"] == 56 && out["metrics"]["edge"]["half_turn_exceedances"] == 16);
    CHECK(out["violations"].dump().find("max_level_change[edge]") != std::string::npos);
    CHECK(out["violations"].dump().find("max_gradient_mae[full]") != std::string::npos);
    CHECK(fit_policy(Json::array({out}))["metric"] == "winding-margin-v1");
    std::fill_n(b.begin(),16,-2.f);
    CHECK(geometry(c,a,b)["violations"][0] == "min_dice[full]");
    CHECK(risk(c,a) == 0);
    std::fill_n(a.begin(),16,-1.38629436f);
    std::fill_n(a.begin()+112,16,.49f);
    CHECK(risk(c,a) == .5);
    for (int i = 0; i < 16; ++i) a[i] -= .01f;
    CHECK(risk(c,a) == .666667);
    std::fill_n(a.begin(),64,-2.f);
    CHECK(risk(c,a) == 1 && geometry(c,a,a)["passed"] && !geometry(c,a,b)["passed"]);
    rejects([&] { geometry(c,a,b,{{"typo",1}}); });
    rejects([&] { geometry({"winding",4,2,{}},a,b); });
    b[0] = NAN;
    rejects([&] { geometry(c,a,b); });
    Json rows = Json::array({Json{{"passed",true},{"risk",.1}},Json{{"passed",false},{"risk",.4}},
                             Json{{"passed",false},{"risk",.8}}});
    auto policy = fit_policy(rows);
    CHECK(fallback(policy,.4) && !fallback(policy,.399999) && fallback(policy,NAN));
    CHECK(fallback(fit_policy(Json::array()),0));
    CHECK(fit_policy(Json::array({rows[0]}))["calibration"]["false_negative_rate"].is_null());
    CHECK(fit_policy(rows,.5)["calibration"]["false_negative_rate"] == .5);
    rows[0]["passed"] = false;
    CHECK(audit(policy,rows)["false_negatives"] == 1 && audit(policy,rows)["fallback_count"] == 2);
    rows[0]["risk_metric"] = "old";
    rows[1]["risk_metric"] = "new";
    rejects([&] { fit_policy(rows); });
    c = {"qual",20,8,{}};
    a.assign(16000,0);
    std::fill_n(a.begin(),8000,.5f);
    CHECK(risk(c,a) == .5);
    c.worker = worker;
    b = a;
    b.front() = .75f;
    out = geometry(c,a,b);
    CHECK(out["violations"] == Json::array({"max_node_median[0]"}));
    CHECK(out["penalty"] == 5 && out["risk"] == .85);
    CHECK(fit_policy(Json::array({out}))["metric"] == "ridge-margin-v1");
    b.front() = .25f;
    CHECK(geometry(c,a,b)["violations"] == Json::array({"max_node_change[0]","max_unmatched[0]"}));
    b.front() = .125f;
    rejects([&] { geometry(c,a,b); });
    a.front() = .375f;
    b.front() = .625f;
    auto nodes = geometry(c,a,b)["metrics"]["ridge"][0];
    CHECK(nodes["count_change"] == 0 && nodes["matched_nodes"] == 2);
    near(nodes["unmatched_fraction"],1./3);
}

void test_products(const Path& root) {
    auto a = root/"a.npz", b = root/"b.npz";
    auto write = [](const Path& path, wf::nn::Npz& archive) {
        auto data = archive.finish();
        std::ofstream(path,std::ios::binary).write(reinterpret_cast<char*>(data.data()),data.size());
    };
    for (bool second : {false,true}) {
        wf::nn::Npz mesh;
        double z = second ? 2 : 0;
        double xyz[]{0,0,z,1,0,z,0,1,z}, uv[]{0,0,1,0,0,1};
        int64_t faces[]{0,1,2};
        if (second) std::swap(faces[1],faces[2]);
        mesh.add("vertices_xyz","<f8",{3,3},xyz,sizeof(xyz));
        mesh.add("uv","<f8",{3,2},uv,sizeof(uv));
        mesh.add("faces","<i8",{1,3},faces,sizeof(faces));
        write(second ? b : a,mesh);
    }
    auto mesh = products("mesh",a,b);
    CHECK(mesh["reference_area"] == .5 && mesh["hausdorff_p95"] == 2);
    CHECK(mesh["topology_counts_equal"] && mesh["reference_topology"]["euler"] == 1);
    CHECK(!products("uv",a,b)["topology_counts_equal"]);
    for (bool second : {false,true}) {
        wf::nn::Npz archive;
        double y = second ? 1 : 0;
        double xyz[]{0,y,0,0,y,0};
        bool valid[]{true,!second};
        archive.add("points_xyz","<f8",{1,2,3},xyz,sizeof(xyz));
        archive.add("valid","|b1",{1,2},valid,sizeof(valid));
        write(second ? b : a,archive);
    }
    auto grid = products("grid",a,b);
    CHECK(grid["coverage_dice"] == 2./3 && grid["paired_p95"] == 1);
    wf::flow::save_array(root/"a.npy",{{1,1,3},{0,1,0}});
    wf::flow::save_array(root/"b.npy",{{1,1,3},{0,2,NAN}});
    auto field = products("field",root/"a.npy",root/"b.npy");
    CHECK(field["level_change_fraction"] == .5 && field["lost_voxels"] == 1 && field["half_turn_exceedances"] == 1);
    wf::flow::save_array(root/"c.npy",{{1,1,1},{.49999}});
    wf::flow::save_array(root/"d.npy",{{1,1,1},{.50001}});
    field = products("field",root/"c.npy",root/"d.npy");
    CHECK(field["level_changes"] == 1 && field["half_turn_exceedances"] == 0);
    near(field["max_rounded_change_turns"],.00002);
    auto trace = [](std::vector<float> xyz) {
        std::string data(1,0);
        auto put = [&](uint32_t v) { for (int i = 0; i < 4; ++i) data += char(v >> (8*i)); };
        put(uint32_t(xyz.size()/3));
        for (float x : xyz) put(std::bit_cast<uint32_t>(x));
        return data;
    };
    const auto segment = trace({0,0,0,3,4,0});
    std::ofstream(a) << "SPZFIBR1" << segment;
    std::ofstream(b) << "SPZFIBR1" << segment << segment;
    auto family = products("fibres",a,b)["families"][0];
    CHECK(family["reference_length"] == 5 && family["candidate_length"] == 10 && family["hausdorff_p95"] == 0);
    std::ofstream(b) << "SPZFIBR1" << segment.substr(1);
    rejects([&] { products("fibres",a,b); });
    std::ofstream(a) << "SPZFIBR1" << trace({0,0,0,1,0,0,2,0,0,3,0,0});
    std::ofstream(b) << "SPZFIBR1" << trace({3,0,0,2,0,0,1,0,0,0,0,0});
    CHECK(products("fibres",a,b)["families"][0]["broken_link_fraction"] == 0);
    std::ofstream(b) << "SPZFIBR1" << trace({0,0,0,1,0,0}) << trace({2,0,0,3,0,0});
    near(products("fibres",a,b)["families"][0]["broken_link_fraction"],1./3);
    std::ofstream(b) << "SPZFIBR1";
    family = products("fibres",a,b)["families"][0];
    CHECK(family["broken_link_fraction"] == 1 && family["merged_link_fraction"].is_null());
}
void test_surface(const Path& worker,const Path& root) {
    std::vector<float> a(5*512),b(5*512);
    for (size_t i=0; i<512; ++i) {
        a[i+512] = float(i%8)/4;
        b[i+512] = -2*a[i+512];
        if (i < 64) b[i] = -9;
    }
    auto data = spacing(a,b,8,2);
    CHECK(data["common"] == 448 && data["spacing_samples"] == 216);
    CHECK(data["median_spacing_um"]["scaled"] == 8 && data["median_spacing_um"]["raw"] == 4);
    near(data["band_dice"],14./15);
    std::fill_n(b.begin()+512,512,1);
    CHECK(spacing(a,b,8,2)["spacing_samples"] == 0);
    std::fill_n(b.begin(),512,-9);
    CHECK(spacing(a,b,8,2)["phase_mae_turns"].is_null());
    b.back() = NAN;
    rejects([&]{spacing(a,b,8,2);});
    std::vector<float> maps(320);
    for (size_t i=0; i<64; ++i) {
        maps[i+64] = float(i%4);
        maps[i+128] = -1;
    }
    Path source = root/"tiny", out = root/"pair";
    write_bytes(source,std::string(64,3));
    const auto pin = hash_file(source);
    const auto raw = read_cube(source,64);
    CHECK(digest(raw) == pin);
    write_bytes(source,std::string(64,7),true);
    Json plan{{"tile_sign",-1},{"overlap_power",2},
              {"recipe",{{"frame","local"},{"surface",{{"level",1}}},{"sheet_step",2},
                         {"grid",{{"shape_zyx",{4,4,4}},{"spacing_xyz",{2,2,2}}}}}}};
    auto result = score_maps(worker,plan,raw,maps,maps,out);
    CHECK(wf::flow::load_array(out/"ct.npy").data == std::vector<double>(64,3));
    write_bytes(source,raw,true);
    CHECK(hash_file(source) == pin);
    CHECK(result["passed"] && result["penalty"] == 0 && !fs::exists(out/"deployment-profile.json"));
    CHECK(result["metrics"]["field"]["isolevel_turns"] == .5);
    CHECK(result["metrics"]["field"]["isolevel_side_changes"] == 0);
    auto ref = out/"bf16/tile.npz", pred = out/"candidate/tile.npz";
    auto feather = wf::flow::load_npz(ref,"feather").data;
    auto squared = wf::flow::load_npz(pred,"feather").data;
    CHECK(feather.front() == .125);
    for (size_t i=0; i<64; ++i) CHECK(squared[i] == feather[i]*feather[i]);
    auto normals = wf::flow::load_npz(pred,"normal_xyz").data;
    auto gradients = wf::flow::load_npz(pred,"grad_phi_xyz").data;
    for (size_t i=0; i<192; ++i) {
        CHECK(normals[i] == (i%3 == 0 ? 1 : 0));
        CHECK(gradients[i] == (i%3 == 0 ? .5 : 0));
    }
    auto probabilities = wf::flow::load_npz(pred,"surface_prob").data;
    for (auto p : probabilities) CHECK(p == .5);
    rejects([&]{score_maps(worker,plan,raw,maps,Maps(maps).subspan(1),root/"short-map");},
            "need same-sized single-window Winding maps");
    plan["overlap_power"] = 3;
    rejects([&]{score_maps(worker,plan,raw,maps,maps,root/"bad-power");},"invalid overlap power");
    plan["overlap_power"] = 1;
    plan["tile_sign"] = 0;
    rejects([&]{score_maps(worker,plan,raw,maps,maps,root/"bad-sign");},"invalid gauge or sheet step");
}
void test_bf16(const Path& worker,const Path& root) {
    unsetenv("SPREZZATURA_NN_FIXTURE");
    unsetenv("SPREZZATURA_NN_PROFILE");
    auto output = root/"report.json", cube1 = root/"1.raw", cube2 = root/"2.raw";
    auto invoke = [&](std::string setting, bool qual = false, Names extra = {}) {
        std::filesystem::remove(output);
        const auto side = qual ? 64 : 32;
        std::ofstream(cube1) << std::string(side*side*side,1);
        std::ofstream(cube2) << std::string(side*side*side,2);
        Names args{"--baseline",worker.string(),"--candidate",worker.string(),"--checkpoint",worker.string(),
                   "--worker",worker.string(),"--model",qual ? "qual" : "winding","--side",std::to_string(side),
                   "--candidate-setting","SPREZZATURA_NN_FIXTURE="+setting,"--output",output.string(),
                   "--rounds","1",cube1.string(),cube2.string()};
        args.insert(args.end(),extra.begin(),extra.end());
        auto report = bf16(args);
        CHECK(Json::parse(std::ifstream(output)) == report);
        return report;
    };
    auto report = invoke("fast",false,{"--rounds","2"});
    const auto snapshot = read_cube(cube1,32768);
    std::ofstream(cube1,std::ios::binary|std::ios::in|std::ios::out).put(2);
    CHECK(report["cubes_sha256"][0] == digest(snapshot) && snapshot.front() == 1);
    CHECK(hash_file(cube1) != digest(snapshot));
    rejects([&]{read_cube(cube1,32767);});
    rejects([&]{read_cube(cube1,32769);});
    CHECK(report["passed"] && report["speedup"] == 2 && report["candidate"]["samples"] == 4);
    CHECK(report["candidate"]["median_ms"] == 6 && report["candidate"]["p95_ms"] == 8);
    auto& rounds = report["rounds"];
    CHECK(rounds[0]["order"] == Json::array({"baseline","candidate"}));
    CHECK(rounds[1]["order"] == Json::array({"candidate","baseline"}));
    CHECK(rounds[0]["baseline"]["warmup_ms"] == Json::array({1000.}));
    CHECK(rounds[1]["candidate"]["forward_ms"] == Json::array({4.,8.}));
    CHECK(rounds[0]["windows"][0]["warmup"] && rounds[1]["windows"][1]["geometry"]["metrics"]["full"]["level_changes"] == 0);
    Names raw{"--surface-input","raw"};
    report = invoke("fast",false,raw);
    for (auto name : {"baseline","candidate"}) CHECK(report[name]["settings"]["SPREZZATURA_NN_SURFACE_INPUT"] == "raw");
    setenv("SPREZZATURA_NN_SURFACE_INPUT","raw",1);
    CHECK(invoke("legacy")["surface_input"] == "scaled");
    for (auto mode : {"legacy","wrong"}) {
        rejects([&] { invoke(mode,false,raw); });
        CHECK(!std::filesystem::exists(output));
    }
    rejects([&] { invoke("fast",true,raw); });
    rejects([&] { invoke("fast",false,{"--candidate-setting","SPREZZATURA_NN_SURFACE_INPUT=raw"}); });
    report = invoke("fast",true);
    CHECK(report["passed"] && report["rounds"][0]["windows"][1]["geometry"]["metrics"]["ridge"][0]["matched_nodes"] == 1);
    auto comparison = bench({worker.string(),"qual",worker.string(),"64",cube1.string(),"--ridge-worker",worker.string()});
    CHECK(comparison["windows"][0]["weights"]["probability_mae"] == .0625);
    CHECK(comparison["windows"][0]["both"]["probability_mae"] == .25);
    CHECK(comparison["windows"][0]["ridge_counts"]["both"] == Json::array({1,0}));
    report = invoke("zero");
    auto row = report["rounds"][0]["windows"][1];
    CHECK(!report["passed"] && row["different_values"] == 32768 && row["max_abs"] == 0 && row["geometry"]["passed"]);
    row = invoke("shift")["rounds"][0]["windows"][1];
    CHECK(row["max_abs"] == .25 && !row["geometry"]["passed"]);
    rejects([&] { invoke("fast",false,{"--warmup","0"}); });
    rejects([&] { invoke("bad"); });
    row = invoke("nan")["rounds"][0]["windows"][1];
    CHECK(!row["finite"] && row["max_abs"].is_null() && !row["passed"]);
    auto unstable = root/"unstable";
    std::ofstream(unstable) << 0;
    rejects([&]{ invoke("fast",false,{"--checkpoint",unstable.string()}); });
    CHECK(!fs::exists(output));
    auto copy = root/"baseline-copy", variable = root/"variable";
    fs::copy_file(worker,copy);
    std::ofstream(variable) << 0;
    rejects([&]{ invoke("replace",false,{"--checkpoint",variable.string(),"--baseline",copy.string()}); });
    CHECK(!fs::exists(output));
    fs::remove(root/"count");
    report = invoke("fast",false,{"--rounds","2","--checkpoint",variable.string()});
    CHECK(!report["passed"] && !report["baseline"]["repeatable"] && !report["candidate"]["repeatable"]);
    comparison = bench({worker.string(),"winding",worker.string(),"32",cube1.string(),"--surface-input","raw"});
    CHECK(comparison["surface_input"] == "raw");
    CHECK(comparison["windows"][0]["weights"]["phase_mae_turns"] == .125);
    CHECK(comparison["windows"][0]["both"]["phase_mae_turns"] == .5);
}
} // namespace

int main(int argc,char** argv) try {
    CHECK(argc == 3);
    Temp dir(std::filesystem::current_path());
    setenv("TMPDIR",dir.path.c_str(),1);
    test_dataset(dir.path);
    test_surface(argv[2],dir.path);
    test_distill(dir.path);
    test_search();
    test_cost();
    test_geometry(argv[1]);
    test_products(dir.path);
    test_bf16(argv[1],dir.path);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
