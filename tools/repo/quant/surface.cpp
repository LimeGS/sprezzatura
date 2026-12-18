#include "drivers.hpp"
#include "wf/arrays.hpp"
#include <bitset>
#include <iostream>

namespace quant {
Json spacing(Maps a,Maps b,size_t side,double pitch) {
    const size_t n = side*side*side;
    require(side >= 3 && side <= 512 && positive(pitch) && a.size() == 5*n && b.size() == 5*n,"invalid maps or pitch");
    for (auto maps : {a,b}) for (float x : maps)
        if (!std::isfinite(x)) throw std::invalid_argument("nonfinite maps");
    size_t old = 0, current = 0, common = 0;
    std::vector<double> left,right;
    Sum error;
    for (size_t i=0; i<n; ++i) {
        constexpr float threshold = -1.38629436f;
        old += a[i] >= threshold;
        current += b[i] >= threshold;
        if (a[i] < threshold || b[i] < threshold) continue;
        ++common;
        error += std::abs(double(a[i+n])-b[i+n]);
        double x = 0, y = 0;
        bool interior = true;
        for (auto stride : {side*side,side,size_t(1)}) {
            size_t coord = i/stride%side;
            if (!coord || coord+1 == side) { interior = false; break; }
            auto square = [&](Maps m) {
                double d = (double(m[n+i+stride])-m[n+i-stride])*.5;
                return d*d;
            };
            x += square(a);
            y += square(b);
        }
        if (interior && x > 0 && y > 0) {
            left.push_back(pitch/std::sqrt(x));
            right.push_back(pitch/std::sqrt(y));
        }
    }
    auto median = [](auto& v){return v.empty() ? Json(nullptr) : Json(quantile(v,.5));};
    return {{"support_voxels",{{"scaled",old},{"raw",current}}},{"common",common},
            {"band_dice",old+current ? Json(2.*common/(old+current)) : Json(nullptr)},
            {"phase_mae_turns",common ? Json(error.value()/common) : Json(nullptr)},
            {"spacing_samples",left.size()},{"median_spacing_um",{{"scaled",median(left)},{"raw",median(right)}}}};
}
namespace {
Json diagnose(const Files& files,const Json& recipe,const Path& root) {
    auto result = reconstruct(files.at("coordinator"),root);
    auto dir = root/"run/field/data", mesh = root/"run/mesh/data/mesh.obj";
    if (fs::exists(dir/"observed.npy") && fs::exists(dir/"field.npy")) {
        auto mask = wf::flow::load_array(dir/"observed.npy"), field = wf::flow::load_array(dir/"field.npy");
        require(field.shape == mask.shape,"invalid support");
        double lo = INFINITY, hi = -INFINITY, level = recipe.at("surface").at("level");
        size_t count=0, above=0;
        for (size_t i=0; i<mask.data.size(); ++i) if (mask.data[i]) {
            double x = field.data[i];
            if (!std::isfinite(x)) throw std::invalid_argument("nonfinite observed field");
            lo = std::min(lo,x);
            hi = std::max(hi,x);
            ++count;
            above += x > level;
        }
        result.update({{"observed",count},{"above_level",above},{"field_sha256",hash_file(dir/"field.npy")}});
        if (count) result["range"] = {lo,hi};
    }
    if (fs::is_regular_file(mesh)) {
        result["mesh_sha256"] = hash_file(mesh);
        if (files.contains("uv_probe")) {
            Names cmd{files.at("uv_probe").string(),mesh.string()};
            if (recipe.at("surface").value("flattening","lscm") == "slim") cmd.push_back("--slim");
            int rc = process(cmd,"/dev/null",root/"probe.stdout",root/"probe.stderr",Json::object(),root);
            require(rc == 0 || rc == 2,tail(root/"probe.stderr"));
            result["uv_probe"] = read(root/"probe.stdout");
        }
    }
    return result;
}

void ablations(Json& report,const Files& files,const Args& args,const Path& root,std::string_view ct,
               size_t side,double pitch,Maps a,Maps b) {
    auto plan = read(files.at("plan")), recipe = plan.at("recipe");
    const auto& surface = recipe.at("surface");
    require(surface.at("level").is_number() && !surface.contains("turn") && !recipe.contains("map_grid"),
            "diagnostic requires a direct surface level on the solve grid");
    if (args.has("uv-probe")) {
        auto method = surface.value("flattening","lscm");
        require((method == "lscm" || method == "slim") && !surface.contains("spiral") &&
                surface.value("seed","lscm") == "lscm" && surface.value("iterations",Json(200)) == 200 &&
                surface.value("rtol",1e-6) == 1e-6,"UV probe requires LSCM or default CPU SLIM");
    }
    auto& grid = recipe.at("grid");
    require(grid.at("spacing_xyz") == Json::array({pitch,pitch,pitch}) &&
            shape3(grid.at("shape_zyx")) == Shape{side,side,side},"plan grid mismatch");
    require((plan.at("tile_sign") == 1 || plan.at("tile_sign") == -1) && plan.value("overlap_power",Json(1)) == 1,
            "invalid single-tile settings");
    recipe["ct"] = (root/"ct.npy").string();
    save_ct(root/"ct.npy",ct,side);
    report["heads"] = {"band","phase","normal"};
    const size_t n = ct.size();
    auto make = [&](int bits) {
        std::vector<float> maps(5*n);
        for (int k=0; k<5; ++k) {
            auto m = bits & (k == 0 ? 4 : k == 1 ? 2 : 1) ? b : a;
            std::copy_n(m.data()+k*n,n,maps.data()+k*n);
        }
        return tile(maps,side,pitch,1);
    };
    auto run_arm = [&](const std::string& group,const std::string& name,const Tile& values) {
        stage_tile(root/name,recipe,values,plan.at("tile_sign"));
        report[group][name] = diagnose(files,recipe,root/name);
    };
    for (int bits=0; bits<8; ++bits) if (!bits || bits == 7 || args.has("ablate"))
        run_arm("reconstructions",std::bitset<3>(bits).to_string(),make(bits));
    if (!args.has("split-phase")) return;
    report["phase_fields"] = {"phase","grad_phi_xyz","normal_xyz"};
    for (int base : {0,5}) {
        auto first = make(base), second = make(base+2);
        for (int bits=1; bits<7; ++bits) {
            auto mixed = first;
            if (bits&4) mixed.phase = second.phase;
            if (bits&2) mixed.gradient = second.gradient;
            if (bits&1) mixed.normal = second.normal;
            run_arm("phase_ablations",(base ? "raw-" : "scaled-")+std::bitset<3>(bits).to_string(),mixed);
        }
    }
}
} // namespace

void surface_study(const Names& args,const Path& executable) {
    Args a(args,{"binary","checkpoint","cube","output","device","side","center-side","spacing-um","plan","coordinator","uv-probe"},
           {"ablate","split-phase"});
    require(a.positional.empty() && (!a.has("split-phase") || a.has("ablate")) &&
            a.has("plan") == a.has("coordinator") && (a.has("plan") || !(a.has("ablate") || a.has("uv-probe"))),
            "invalid surface diagnostic options");
    const size_t side = a.number<size_t>("side",0), center = a.number("center-side",side);
    const double pitch = a.number("spacing-um",0.);
    require(side >= 32 && side <= 512 && side%16 == 0 && center >= 3 && center <= side && (side-center)%2 == 0 &&
            positive(pitch),"invalid crop or pitch");
    Files files{{"offline",executable}};
    for (auto key : {"binary","checkpoint","cube"}) files[key] = fs::canonical(a.at(key));
    for (auto key : {"plan","coordinator","uv-probe"}) if (a.has(key))
        files[key == "uv-probe"s ? "uv_probe" : key] = fs::canonical(a.at(key));
    auto pins = hashes(files);
    if (auto pin = std::getenv(checkpoint_key)) require(pins.at("checkpoint") == pin,"trusted checkpoint mismatch");
    auto root = fs::absolute(a.at("output"));
    auto device = a.get("device","cpu");
    Mapping cube(files.at("cube"));
    size_t n = side*side*side,d = (side-center)/2;
    require(cube.view().size() == n,"expected one uint8 CT cube");
    fresh(root);
    double sum=0,squared=0;
    for (unsigned char v : cube.view()) {sum += v; squared += v*v;}
    std::string ct;
    auto crop = [&](auto append) {
        for (size_t z=d; z<side-d; ++z) for (size_t y=d; y<side-d; ++y) append((z*side+y)*side+d);
    };
    crop([&](size_t i){ct.append(cube.view().substr(i,center));});
    Json report{{"model","winding"},{"precision","bf16"},{"device",device},{"inputs_sha256",pins},
                {"side",side},{"center_side",center},{"spacing_um",pitch},{"center_sha256",digest(ct)},
                {"ct_std",std::sqrt(std::max(0.,squared-sum*sum/n)/(n-1))}};
    std::vector<std::vector<float>> maps;
    for (auto scale : {"scaled"s,"raw"s}) {
        auto path = root/(scale+".bin"), log = root/(scale+".log");
        Names cmd{files.at("binary").string(),device,"winding",files.at("checkpoint").string(),std::to_string(side),"bf16"};
        Json env = network_settings();
        env.erase(profile_key);
        env[scale_key] = scale;
        int rc = process(cmd,files.at("cube"),path,log,env);
        require(!rc,tail(log));
        check_surface(std::string(Mapping(log).view()),scale);
        Mapping tensor(path);
        require(tensor.maps().size() == 5*n,"wrong native map size");
        report["maps_sha256"][scale] = digest(tensor.view());
        auto& values = maps.emplace_back();
        values.reserve(5*ct.size());
        for (size_t k=0;k<5;++k) crop([&](size_t i) {
            auto row = tensor.maps().subspan(k*n+i,center);
            values.insert(values.end(),row.begin(),row.end());
        });
    }
    report["comparison"] = spacing(maps[0],maps[1],center,pitch);
    if (a.has("plan")) ablations(report,files,a,root,ct,center,pitch,maps[0],maps[1]);
    require(hashes(files) == pins,"surface input changed");
    save(root/"comparison.json",report);
    std::cout << (root/"comparison.json").string() << '\n';
}
} // namespace quant
