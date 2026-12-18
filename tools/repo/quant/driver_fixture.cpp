// Synthetic benchmark, coordinator and probe. No checkpoint or device is opened for inference.
#include "drivers.hpp"
#include "wf/arrays.hpp"
#include <bitset>
#include <iostream>

using namespace quant;
namespace {
std::string setting(const char* key) {
    auto value = std::getenv(key);
    return value ? value : "";
}
int benchmark(const Names& args) {
    auto device = args.at(0), model = args.at(1), mode = args.at(4), scale = setting(scale_key);
    auto side = std::stoul(args.at(3)), n = side*side*side;
    std::string scenario(Mapping(args.at(2)).view());
    require(setting(profile_key).empty(),"ambient profile leaked");
    if (scenario != "legacy" && !(scenario == "missing" && mode == "bf16"))
        std::cerr << "surface_input " << (scenario == "wrong" ? "scaled" : scale) << '\n';
    if (scenario == "duplicate") std::cerr << "surface_input " << scale << '\n';
    bool control = false, smooth = false;
    if (mode == "profile") {
        auto profile = read(args.at(5));
        require(profile.at("status") == "candidate" && profile.at("surface_input") == scale &&
                profile.at("reference_border") == 0 && !profile.at("protect_phase").get<bool>(),"wrong raw profile");
        control = profile.at("layers").front().at("weights") == "bf16";
        smooth = profile.at("layers").front().contains("smoothquant_alpha");
    }
    std::vector<char> cube(n);
    size_t count = 0;
    while (std::cin.read(cube.data(),n)) {
        ++count;
        if (scenario == "mutate" && mode == "profile" && cube.front() == 4)
            std::ofstream(args.at(2),std::ios::app) << "!";
        if (scenario == "comparator" && mode == "profile" && cube.front() == 4) {
            const auto path = setting("FIXTURE_COMPARATOR");
            fs::copy_file(path,path+".tmp");
            std::ofstream(path+".tmp",std::ios::app) << '!';
            fs::rename(path+".tmp",path);
        }
        if (mode == "calibrate") require(cube.front() == 1,"holdout leaked into calibration");
        if (scenario == "teacher" && mode == "profile" && !control && !read(args.at(5)).contains("output_adapter"))
            require(cube.front() == 1,"student fitted outside calibration");
        const bool diagnostic = scenario == "surface";
        float shift = mode == "profile" && (cube.front() == 4 || (scenario == "control" && (control || !smooth))) ? 1.f : 0.f;
        if (scenario == "teacher" && mode == "profile" && !control) shift = .001f;
        if (scenario == "rim" && mode == "profile" && !control) shift = .25f;
        std::vector<float> maps(5*n);
        for (size_t i=0; i<n; ++i) {
            bool raw = diagnostic && scale == "raw";
            maps[i] = raw ? 2 : 1;
            maps[n+i] = diagnostic ? float(i%side)*(raw ? -.25f : .5f) : shift;
            maps[2*n+i] = raw ? 0 : 1;
            maps[3*n+i] = raw ? 1 : 0;
            if (scenario == "rim" && mode == "profile" && !control && i%side < 2) maps[i] = -5;
        }
        std::cout.write(reinterpret_cast<const char*>(maps.data()),maps.size()*4);
        double latency = mode == "profile" ? (cube.front() == 3 ? 2. : 1.) : 1.5;
        if (device == "cpu") latency = 1.5;
        else if (count == 1) latency = 99;
        std::cerr << "forward_ms " << latency << "\nwindow " << count << " accelerated_total "
                  << (mode == "profile" && device != "cpu" ? count : 0) << '\n';
    }
    require(count && !std::cin.gcount(),"invalid input length");
    if (mode == "calibrate") {
        Json layer{{"params",256},{"macs",32768},{"cost_ms",.6},{"input_max",std::vector<int>(16,1)},
                   {"weight_max",std::vector<int>(16,1)},{"shape",{16,16}}};
        Json cal{{"model",model},{"device",device},{"side",side},{"backend","fixture"},{"windows",count},
                 {"layers",{{"backbone.blocks.0.mlp.fc2",layer},{"decoder.block_192.first",layer}}},
                 {"checkpoint_sha256",hash_file(args.at(2))}};
        if (scenario != "legacy") cal["surface_input"] = scale;
        save(args.at(5),cal);
    }
    return 0;
}
int solve(const Path& output,const Json& recipe) {
    if (recipe.contains("winding_manifest")) {
        Path manifest = recipe.at("winding_manifest").get<std::string>();
        auto doc = read(manifest);
        if (doc.contains("tile_signs")) {
            auto tile = manifest.parent_path()/"tile.npz";
            require(doc.at("tiles").at(0).at("sha256") == hash_file(tile),"tile hash");
        }
    } else require(fs::file_size(recipe.at("fibres").at("fibre_pairs").get<std::string>()) > 8,"bad constraint");
    auto field = output/"field/data", mesh = output/"mesh/data",flat = output/"flatten/data";
    for (auto& path : {field,mesh,flat}) fresh(path);
    bool candidate = fs::current_path().filename() == "candidate" || !setting(profile_key).empty();
    auto mode = candidate ? recipe.value("fixture","") : "";
    if (mode == "block-profile" || mode == "block-report")
        write_bytes(fs::current_path().parent_path()/
                    (mode == "block-profile" ? "deployment-profile.json" : "comparison.json"),"existing");
    if (mode == "fail" || recipe.value("fail_reference",false)) return 3;
    if (mode == "replace") {
        auto file = recipe.at("replace").get<std::string>();
        fs::copy_file(file,file+".tmp");
        std::ofstream(file+".tmp",std::ios::app) << '!';
        fs::rename(file+".tmp",file);
    }
    wf::flow::save_array(field/"field.npy",{{3,3,3},std::vector<double>(27,mode == "field" ? 2. : .5)});
    wf::flow::save_array(field/"observed.npy",{{3,3,3},std::vector<double>(27,1)},"|b1");
    auto vertices = "v 0 0 0\nv 1 0 0\nv 0 1 0\n"s;
    write_bytes(mesh/"mesh.obj",vertices+"f 1 2 3\n");
    write_bytes(flat/"uv.obj",vertices+"vt 0 0\nvt 1 0\nvt 0 1\n"+
                (mode == "flip" ? "f 1/1 3/3 2/2\n" : "f 1/1 2/2 3/3\n"));
    wf::flow::save_array(flat/"xyz.npy",{{3,3,3},std::vector<double>(27,1)});
    wf::flow::save_array(flat/"mask.npy",{{3,3},std::vector<double>(9,1)},"|b1");
    return 0;
}
} // namespace

int main(int argc,char** argv) try {
    const std::string action = argv[1];
    if (action == "check-arms") {
        auto field = [&](const std::string& arm,const std::string& key) {
            return wf::flow::load_npz(Path(argv[2])/arm/"tile.npz",key).data;
        };
        for (int i=0; i<8; ++i) {
            auto name = std::bitset<3>(i).to_string();
            require(field(name,"surface_prob") == field(i&4 ? "111" : "000","surface_prob"),"wrong band");
            require(field(name,"phase") == field(i&2 ? "111" : "000","phase"),"wrong phase");
            auto normal = field(name,"normal_xyz");
            require(i&1 ? normal[1] == 1 : normal[0] == (i&2 ? -1 : 1),"wrong normal orientation");
            if (!i || i == 7) continue;
            for (bool raw : {false,true}) {
                auto key = (raw ? "raw-" : "scaled-")+name;
                auto first = raw ? "101" : "000", second = raw ? "111" : "010";
                for (auto [bit,member] : std::map<int,std::string>{{0,"surface_prob"},{1,"normal_xyz"},{2,"grad_phi_xyz"},{4,"phase"}})
                    require(field(key,member) == field(i&bit ? second : first,member),"incorrect phase ablation");
            }
        }
        return 0;
    }
    if (action == "cpu" || action == "cuda:0") return benchmark(Names(argv+1,argv+argc));
    if (action.ends_with(".obj")) {
        std::cout << Json{{"slim",argc == 3 && std::string(argv[2]) == "--slim"}} << '\n';
        return 2;
    }
    Args args(Names(argv+2,argv+argc),{"output","config","provider","device","checkpoint"});
    Path root = args.at("output");
    if (action == "verify") return fs::exists(root/"field/data/field.npy") ? 0 : 1;
    auto cfg = read(args.at("config"));
    if (action == "run") return solve(root,cfg);
    require(setting("SPREZZATURA_NN_PRECISION") == "bf16" && cfg.at("batch") == 1,"unexpected precision or batch");
    auto profile = setting(profile_key), mode = cfg.value("fixture","");
    bool candidate = !profile.empty();
    Json runtime{{"precision","bf16"}},identity{{"checkpoint_sha256",hash_file(args.at("checkpoint"))}};
    if (candidate) runtime["precision_profile_sha256"] = mode == "receipt" ? "bad" : hash_file(profile);
    if (action == "fibres") {
        fresh(root);
        if (candidate && mode == "retry") std::cerr << "Qual adaptive BF16 retry\n";
        identity.update(runtime);
        identity.update({{"windows",{{"predicted",cfg.value("predicted",1)}}},{"status","TRACED"},{"worker_exit","clean"}});
        save(root/"fibres.json",identity);
        write_bytes(root/"pairs.bin","SPZPAIR1"+std::string(32,0));
        std::string data("SPZFIBR1\0\2\0\0\0",13);
        float points[]{0,0,0,candidate && mode == "drift" ? 1.f : 2.f,0,0};
        data.append(reinterpret_cast<char*>(points),sizeof(points));
        write_bytes(root/"fibres.bin",data);
        return 0;
    }
    require(action == "winding","expected winding");
    auto dir = root/"winding-surface", manifest = dir/"winding_tiles.json";
    auto index = read(dir/"PLAN.json");
    if (mode != "missing") runtime["surface_input"] = mode == "wrong" ? "raw" : setting(scale_key);
    int count = index.value("count",mode == "protected" ? 3 : 1),air = mode == "protected" ? 1 : 0;
    if (candidate && mode == "protected") for (int i=air; i<count; ++i) std::cerr << "Winding protected BF16 pass\n";
    if (candidate && mode == "retry") std::cerr << "Winding adaptive BF16 retry\n";
    if (candidate && mode == "page") std::ofstream(dir/"windows-0.json",std::ios::app) << '!';
    Json sync{{"tile_count",count},{"overlap_edges",count>1 ? 1 : 0}};
    save(manifest,{{"tiles",Json::array()},{"sync",sync}});
    std::cout << Json{{"status","READY"},{"windows_kept",0},{"windows",count},{"windows_inferred",count},
                      {"air_windows",air},{"sync",sync}} << '\n';
    identity.update({{"provider_sha256",hash_file(args.at("provider"))},{"plan_sha256",hash_file(dir/"PLAN.json")},
                     {"runtime",{{"devices",{{"cpu",runtime}}}}}});
    save(dir/"winding_receipt.json",{{"identity",identity},{"manifest_sha256",hash_file(manifest)}});
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
