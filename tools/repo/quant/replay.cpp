#include "drivers.hpp"
#include "npz.hpp"
#include "wf/arrays.hpp"
#include <sstream>

namespace quant {
namespace {
using wf::flow::load_array;
const Json winding_limits{{"max_level_change",.001},{"max_phase_mae",.005},{"min_coverage_dice",.995},
                          {"max_distance_um",1.},{"max_area_change",.01}};
const Json fibre_limits{{"max_length_loss",.005},{"max_extra_traces",.01},{"max_distance_samples",1.},
                        {"max_link_change",.005}};

void archive(const Path& path,wf::nn::Npz& npz) {
    auto bytes = npz.finish();
    write_bytes(path,{reinterpret_cast<const char*>(bytes.data()),bytes.size()});
}

Json obj(const Path& path,const Path& target,bool uv) {
    std::ifstream file(path);
    std::vector<double> xyz,coords;
    std::vector<int64_t> faces;
    for (std::string line; std::getline(file,line);) {
        std::istringstream in(line);
        std::string tag,token;
        in >> tag;
        if (tag == "v" || tag == "vt") {
            for (int i=0; i<(tag == "v" ? 3 : 2); ++i) {
                double x;
                require(bool(in >> x) && std::isfinite(x),"invalid OBJ coordinate");
                (tag == "v" ? xyz : coords).push_back(x);
            }
        } else {
            require(tag == "f","expected a native triangle");
            for (int i=0; i<3; ++i) {
                require(bool(in >> token),"missing triangle index");
                auto key = token.substr(0,token.find('/'));
                int64_t index = 0;
                auto end = key.data()+key.size();
                const auto parsed = std::from_chars(key.data(),end,index);
                require((token == key || token == key+"/"+key) && parsed.ec == std::errc{} &&
                        parsed.ptr == end && index > 0,"invalid or unaligned OBJ index");
                faces.push_back(index-1);
            }
        }
        require(!(in >> token),"unexpected OBJ data");
    }
    const size_t n = xyz.size()/3;
    require(file.eof() && n && !faces.empty() && (!uv || coords.size() == n*2),"invalid OBJ mesh or UV");
    for (auto f : faces) require(size_t(f) < n,"invalid face index");
    wf::nn::Npz npz;
    npz.add("vertices_xyz","<f8",{n,3},xyz.data(),xyz.size()*8);
    npz.add("faces","<i8",{faces.size()/3,3},faces.data(),faces.size()*8);
    if (!coords.empty()) npz.add("uv","<f8",{coords.size()/2,2},coords.data(),coords.size()*8);
    archive(target,npz);
    if (!uv) return nullptr;
    std::vector<double> ratios;
    Sum area,flat;
    for (size_t i=0; i<faces.size(); i+=3) {
        auto cross = [&](const auto& arr,int dim,int x,int y) {
            auto delta = [&](int j,int k){return arr[dim*faces[i+j]+k]-arr[dim*faces[i]+k];};
            return delta(1,x)*delta(2,y)-delta(1,y)*delta(2,x);
        };
        double a = std::hypot(cross(xyz,3,0,1),cross(xyz,3,1,2),cross(xyz,3,2,0));
        if (!a) continue;
        double b = std::abs(cross(coords,2,0,1));
        area += a;
        flat += b;
        ratios.push_back(b/a);
    }
    if (ratios.empty() || !flat.value()) return nullptr;
    for (double& r : ratios) r = std::abs(area.value()/flat.value()*r-1);
    return quantile(ratios,.95);
}

struct Export {
    Files files;
    Json uv_error;
    Export(const Path& root,bool qual,const Json& recipe) {
        if (qual) files["fibres"] = root/"stream/fibres.bin";
        if (recipe.is_null()) return;
        const auto field = root/"run/field/data", flat = root/"run/flatten/data";
        const double step = recipe.at("sheet_step");
        auto values = load_array(field/"field.npy"), mask = load_array(field/"observed.npy");
        require(mask.shape == values.shape && mask.dtype.ends_with("b1") && positive(step),"invalid field support");
        for (size_t i=0; i<mask.data.size(); ++i) {
            values.data[i] = mask.data[i] ? values.data[i]/step : NAN;
            if (mask.data[i] && !std::isfinite(values.data[i])) throw std::invalid_argument("invalid field support");
        }
        files["field"] = root/"supported.npy";
        wf::flow::save_array(files.at("field"),values);
        files["mesh"] = root/"surface.npz";
        files["uv"] = root/"uv.npz";
        obj(root/"run/mesh/data/mesh.obj",files.at("mesh"),false);
        uv_error = obj(flat/"uv.obj",files.at("uv"),true);
        auto xyz = load_array(flat/"xyz.npy"), valid = load_array(flat/"mask.npy");
        wf::nn::Npz grid;
        grid.add("points_xyz","<f8",xyz.shape,xyz.data.data(),xyz.data.size()*8);
        std::vector<unsigned char> bits;
        for (double v : valid.data) {
            if (v != 0 && v != 1) throw std::invalid_argument("invalid grid mask");
            bits.push_back(v != 0);
        }
        grid.add("valid","|b1",valid.shape,bits.data(),bits.size());
        files["grid"] = root/"grid.npz";
        archive(files.at("grid"),grid);
    }
};

Json compare(const Export& a,const Export& b,const Json& recipe) {
    Json result;
    for (auto& [kind,path] : a.files) result[kind] = products(kind,path,b.files.at(kind));
    if (recipe.is_null()) return result;
    result["uv"]["reference_relative_area_error_p95"] = a.uv_error;
    result["uv"]["candidate_relative_area_error_p95"] = b.uv_error;
    if (recipe.at("surface").contains("level")) {
        double level = recipe.at("surface").at("level").get<double>()/recipe.at("sheet_step").get<double>();
        auto x = load_array(a.files.at("field")), y = load_array(b.files.at("field"));
        size_t count = 0;
        for (size_t i=0; i<x.data.size(); ++i)
            count += std::isfinite(x.data[i]) && std::isfinite(y.data[i]) && (x.data[i]>level) != (y.data[i]>level);
        result["field"].update({{"isolevel_turns",level},{"isolevel_side_changes",count}});
    }
    return result;
}

Names violations(const Json& results,const Json& limits,double& penalty) {
    Names failed;
    auto check = [&](bool ok,const std::string& name){ if (!ok) failed.push_back(name); };
    auto maximum = [&](const Json& value,const std::string& key,const std::string& name) {
        check(value.is_number() && value <= limits.at(key),name);
        const double bound = limits.at(key);
        if (value.is_number() && bound > 0) penalty = std::max(penalty,value.get<double>()/bound);
    };
    if (results.contains("fibres")) {
        const auto& groups = results.at("fibres").at("families");
        check(groups.at(0).at("reference_traces") > 0 || groups.at(1).at("reference_traces") > 0,"no reference fibres");
        for (size_t i=0; i<groups.size(); ++i) {
            auto& g = groups.at(i);
            if (g.at("reference_traces") == 0 && g.at("candidate_traces") == 0) continue;
            for (auto& [key,limit] : std::vector<Pair>{{"length_loss_fraction","max_length_loss"},
                    {"excess_trace_fraction","max_extra_traces"},{"hausdorff_p95","max_distance_samples"},
                    {"broken_link_fraction","max_link_change"},{"merged_link_fraction","max_link_change"}}) {
                if (limit == "max_link_change" && !g.contains(key)) continue;
                maximum(g.at(key),limit,"family "+std::to_string(i)+" "+key);
            }
        }
        if (!results.contains("field")) return failed;
    }
    auto& f = results.at("field");
    check(f.at("half_turn_exceedances") == 0,"field exceeds half a turn");
    double shared = f.at("common_voxels"), lost = f.at("lost_voxels"), gained = f.at("gained_voxels");
    double dice = shared ? 2*shared/(2*shared+lost+gained) : 0;
    const double min_dice = limits.at("min_coverage_dice");
    check(shared && dice >= min_dice,"field support");
    maximum(f.at("level_change_fraction"),"max_level_change","level_change_fraction");
    maximum(f.at("mae_turns"),"max_phase_mae","mae_turns");
    for (auto name : {"mesh"s,"uv"s}) {
        auto& m = results.at(name);
        auto& a = m.at("reference_topology");
        auto& b = m.at("candidate_topology");
        check(a.at("euler") == b.at("euler"),name+" Euler characteristic");
        for (auto key : {"nonmanifold_edges","zero_area_faces","negative_orientation_faces"})
            check(b.value(key,size_t(0)) <= a.value(key,size_t(0)),name+" "+key);
        double area = m.at("reference_area");
        maximum(area > 0 ? Json(std::abs(m.at("candidate_area").get<double>()/area-1)) : Json(nullptr),
                "max_area_change",name+" area change");
    }
    auto& g = results.at("grid");
    const auto& coverage = g.at("coverage_dice");
    check(coverage.is_number() && coverage >= min_dice,"raster coverage");
    if (min_dice < 1) penalty = std::max(penalty,(1-std::min(dice,coverage.is_null() ? 0. : coverage.get<double>()))/(1-min_dice));
    maximum(results.at("mesh").at("hausdorff_p95"),"max_distance_um","mesh distance");
    maximum(g.at("hausdorff_p95"),"max_distance_um","grid distance");
    maximum(g.at("paired_p95"),"max_distance_um","paired distance");
    return failed;
}
} // namespace

Json score_maps(const Path& binary,const Json& plan,std::string_view ct,Maps ref,Maps pred,const Path& output) {
    auto recipe = plan.at("recipe");
    const auto& grid = recipe.at("grid");
    const auto shape = shape3(grid.at("shape_zyx"));
    size_t n = shape[0];
    const double pitch = grid.at("spacing_xyz").at(0);
    require(n >= 2 && n <= 512 && shape == Shape{n,n,n} && ref.size() == 5*n*n*n && ref.size() == pred.size(),
            "need same-sized single-window Winding maps");
    require(positive(pitch) && grid.at("spacing_xyz") == Json::array({pitch,pitch,pitch}),"need positive isotropic spacing");
    require((plan.at("tile_sign") == 1 || plan.at("tile_sign") == -1) && positive(recipe.at("sheet_step")),
            "invalid gauge or sheet step");
    const auto power = natural(plan.value("overlap_power",Json(1)));
    require(power == 1 || power == 2,"invalid overlap power");
    require(recipe.at("surface").at("level").is_number() && recipe.at("surface").value("flattening","lscm") != "spiral"
            && !recipe.contains("map_grid"),"need unit reduction, explicit isolevel and indexed UV export");
    fresh(output);
    save_ct(output/"ct.npy",ct,n);
    recipe["ct"] = (output/"ct.npy").string();
    std::vector<Export> exports;
    for (bool candidate : {false,true}) {
        auto root = output/(candidate ? "candidate" : "bf16");
        stage_tile(root,recipe,tile(candidate ? pred : ref,n,pitch,candidate ? power : 1),plan.at("tile_sign"));
        auto status = reconstruct(binary,root);
        if (status.at("status") != "verified") {
            auto action = status.at("status") == "run_failed" ? "run"s : "verify"s;
            require(candidate,"reference reconstruction failed in "+action+": "+status.at("reason").get<std::string>());
            return {{"passed",false},{"penalty",2.},{"violations",{"candidate reconstruction failed in "+action}},
                    {"metrics",Json::object()},{"reason",status.at("reason")}};
        }
        exports.emplace_back(root,false,recipe);
    }
    auto metrics = compare(exports[0],exports[1],recipe);
    double penalty = 0;
    auto failed = violations(metrics,winding_limits,penalty);
    return {{"passed",failed.empty()},{"penalty",std::max(penalty,failed.empty() ? 0. : 2.)},
            {"violations",failed},{"metrics",metrics}};
}
namespace {
std::string scale_of(const Json& doc) {
    if (!doc.contains("surface_input")) return "scaled";
    const auto scale = doc.at("surface_input").get<std::string>();
    require(doc.value("settings",Json::object()).value(scale_key,scale) == scale,"inconsistent profile surface input");
    return scale;
}
Files pages(const Path& index,Json& pins) {
    constexpr size_t limit = 16 << 20;
    if (fs::file_size(index) > limit) return {};
    auto doc = read(index);
    if (doc.value("schema","") != "winding-surface-scroll-paged-v1") return {};
    size_t count = natural(doc.at("count"));
    const auto& list = doc.at("pages");
    require(count && count <= (1<<20) && !doc.contains("windows") && list.is_array() &&
            list.size() == (count+2047)/2048,"invalid winding page count");
    Files files;
    for (size_t i=0; i<list.size(); ++i) {
        auto name = "windows-"+std::to_string(i)+".json";
        auto path = index.parent_path()/name;
        require(!fs::is_symlink(path) && fs::is_regular_file(path) && fs::file_size(path) <= limit &&
                list.at(i) == hash_file(path),"invalid winding page checksum");
        auto rows = read(path);
        require(rows.is_array() && rows.size() == std::min(size_t(2048),count-i*2048),"invalid winding page length");
        files[name] = path;
        pins[name] = list.at(i);
    }
    return files;
}
Json stream_audit(const Path& root,bool qual,const Json& identity,const Path& manifest) {
    size_t predicted,edges = 0;
    if (qual) predicted = natural(identity.at("windows").at("predicted"));
    else {
        auto stream = read(root/"winding.stdout"), sync = read(manifest).at("sync");
        size_t windows = natural(stream.at("windows")),air = natural(stream.at("air_windows"));
        require(stream.at("status") == "READY" && stream.at("windows_kept") == 0 &&
                stream.at("windows_inferred") == windows && sync.at("tile_count") == windows &&
                air <= windows && stream.at("sync") == sync,"invalid winding stream counts");
        predicted = windows-air;
        edges = natural(sync.at("overlap_edges"));
    }
    Mapping log(root/(qual ? "fibres.stderr" : "winding.stderr"));
    auto count = [&](std::string_view marker) {
        size_t n=0, pos=0;
        while ((pos=log.view().find(marker,pos)) != std::string_view::npos) { ++n; pos+=marker.size(); }
        return n;
    };
    auto retries = count(qual ? "Qual adaptive BF16 retry" : "Winding adaptive BF16 retry");
    auto passes = count("Winding protected BF16 pass");
    require(retries <= predicted && passes <= predicted,"invalid BF16 worker counts");
    return {{"predicted",predicted},{"fallback_count",retries},{"protected_passes",passes},{"overlap_edges",edges},
            {"fallback_fraction",predicted ? Json(double(retries)/predicted) : Json(nullptr)},{"accepted_count",predicted-retries}};
}
void stream_checks(const Json& cfg,const Json& runs,Names& failed) {
    const auto& ref = runs.at("bf16").at("stream_audit");
    const auto& test = runs.at("profile").at("stream_audit");
    if (ref.at("predicted") != test.at("predicted") || ref.at("protected_passes") != 0 || ref.at("fallback_count") != 0)
        failed.push_back("inconsistent BF16 control");
    if (test.at("accepted_count") == 0) failed.push_back("no candidate window used");
    bool dual = cfg.value("reference_border",0) || cfg.value("protect_phase",false);
    if (test.at("protected_passes") != (dual ? test.at("predicted") : Json(0))) failed.push_back("protected BF16 pass count");
    bool adaptive = cfg.contains("adaptive") && !cfg.at("adaptive").is_null();
    if (adaptive) {
        double limit = cfg.at("max_retry");
        require(limit >= 0 && limit <= 1,"invalid adaptive retry budget");
        if (test.at("fallback_fraction").is_null() || test.at("fallback_fraction") > limit)
            failed.push_back("adaptive BF16 retry budget");
    } else if (test.at("fallback_count") != 0) failed.push_back("unexpected BF16 retry");
    if (cfg.value("overlap_power",1) == 2 && (adaptive || ref.at("accepted_count") < 2 ||
        test.at("accepted_count") < 2 || ref.at("overlap_edges") < 1 || test.at("overlap_edges") < 1))
        failed.push_back("unverified non-air overlap");
}
} // namespace

Json replay(const Names& args,const Path& executable) {
    Args a(args,{"binary","worker","profile","plan","output"});
    require(a.positional.empty(),"unexpected replay arguments");
    Files sources{{"offline",executable}};
    for (auto name : {"binary","worker","profile","plan"}) sources[name] = fs::canonical(a.at(name));
    auto pins = hashes(sources);
    const auto data = read(sources.at("plan")), cfg = read(sources.at("profile"));
    auto model = cfg.at("model").get<std::string>(), device = cfg.at("device").get<std::string>();
    const bool qual = model == "qual", solve = !qual || data.contains("recipe");
    require((qual || model == "winding") && cfg.at("status") == "validated" && cfg.at("layers").is_object()
            && !cfg.at("layers").empty(),"a validated quantized profile is required");
    auto scale = scale_of(cfg);
    require(cfg.at("schema") == schema_for(scale) && (!qual || scale == "scaled") &&
            data.value("surface_input",scale) == scale,"invalid or conflicting surface input");
    if (cfg.contains("output_adapter")) require(scale_of(cfg.at("output_adapter")) == scale,"adapter surface input mismatch");
    auto resolve = [&](const std::string& key) {
        sources[key] = fs::canonical(sources.at("plan").parent_path()/data.at(key).get<std::string>());
        pins[key] = hash_file(sources.at(key));
    };
    resolve("ct");
    resolve("checkpoint");
    require(cfg.at("checkpoint_sha256") == pins.at("checkpoint"),"checkpoint mismatch");
    if (cfg.contains("code") && cfg.at("code").contains("quant-offline"))
        require(cfg.at("code").at("quant-offline") == pins.at("offline"),"offline comparator mismatch");
    auto stream = data.at("stream");
    stream.update({{"ct",sources.at("ct").string()},{"batch",1}});
    Files copies;
    if (qual) {
        stream.update({{"schema","sprezzatura-fibres-v1"},{"precision","bf16"},{"window",cfg.at("side")},
                       {"border",cfg.at("border")},{"tracer","ridge"}});
        if (cfg.contains("worker_sha256")) require(cfg.at("worker_sha256") == pins.at("worker"),"worker mismatch");
    } else {
        stream["schema"] = "sprezzatura-winding-v1";
        resolve("winding_plan");
        auto index = sources.at("winding_plan");
        copies = pages(index,pins);
        sources.insert(copies.begin(),copies.end());
        copies["PLAN.json"] = index;
    }
    Json recipe,limits = qual ? fibre_limits : winding_limits;
    if (solve) {
        recipe = data.at("recipe");
        require(positive(recipe.at("sheet_step")) && recipe.at("surface").value("flattening","lscm") != "spiral",
                "need positive sheet_step and indexed UV export");
        limits.update(winding_limits);
    }
    auto changes = data.value("limits",Json::object());
    require(changes.is_object(),"invalid limits");
    for (auto& [name,value] : changes.items()) {
        require(limits.contains(name) && value.is_number() && value >= 0,"unknown or invalid replay limit");
        limits[name] = value;
    }
    Json env{{"SPREZZATURA_NN_PRECISION","bf16"},{"SPREZZATURA_NN_LAYOUT","first"},{scale_key,scale}};
    auto settings = cfg.value("settings",Json::object());
    for (auto name : {"SPREZZATURA_NN_THREADS","SPREZZATURA_NN_TF32","SPREZZATURA_NN_ATTENTION_MIB"})
        if (settings.contains(name)) env[name] = settings.at(name).is_string() ? settings.at(name) : Json(settings.at(name).dump());
    if (auto pin = std::getenv(checkpoint_key)) {
        require(pins.at("checkpoint") == pin,"trusted checkpoint mismatch");
        env[checkpoint_key] = pin;
    }
    if (settings.contains(checkpoint_key))
        require(env.contains(checkpoint_key) && settings.at(checkpoint_key) == env.at(checkpoint_key),"missing trusted checkpoint pin");
    Path output = fs::absolute(a.at("output"));
    fresh(output);
    Json report{{"model",model},{"device",device},{"sha256",pins},{"limits",limits},{"runs",Json::object()}};
    if (!qual) report["surface_input"] = scale;
    save(output/"inputs.json",report);
    std::map<Path,Json> staged;
    auto verify = [&] {
        require(hashes(sources) == pins,"inputs changed during replay");
        for (auto& [path,pin] : staged) require(pin == hash_file(path),"winding inputs changed during replay");
    };
    std::vector<Export> exports;
    for (auto label : {"bf16"s,"profile"s}) {
        verify();
        auto root = output/label, folder = root/"stream", winding = folder/"winding-surface";
        fresh(root);
        auto& run = report["runs"][label];
        Json expected;
        if (label == "profile") {
            env[profile_key] = sources.at("profile").string();
            expected = pins.at("profile");
        }
        auto execute = [&](const std::string& action,Names flags) {
            Names cmd{sources.at("binary").string(),action};
            cmd.insert(cmd.end(),flags.begin(),flags.end());
            run["commands"].push_back(cmd);
            save(root/(action+".argv.json"),cmd);
            auto log = root/(action+".stderr");
            int rc = process(cmd,"/dev/null",root/(action+".stdout"),log,env,root);
            if (rc) throw std::runtime_error(action+" failed: "+tail(log));
        };
        save(root/"stream.json",stream);
        if (!qual) {
            fresh(winding);
            for (auto& [name,path] : copies) {
                auto target = winding/name;
                fs::copy_file(path,target);
                staged[target] = pins.at(name == "PLAN.json" ? "winding_plan" : name);
                require(staged.at(target) == hash_file(target),"winding inputs changed during replay");
            }
        }
        execute(qual ? "fibres" : "winding",{"--config",(root/"stream.json").string(),"--provider",sources.at("worker").string(),
                "--device",device,"--checkpoint",sources.at("checkpoint").string(),"--output",folder.string()});
        auto receipt = qual ? folder/"fibres.json" : winding/"winding_receipt.json";
        auto manifest = winding/"winding_tiles.json";
        auto proof = read(receipt);
        const auto& identity = qual ? proof : proof.at("identity");
        const auto& runtime = qual ? identity : identity.at("runtime").at("devices").at(device);
        if (qual) {
            require(identity.at("status") == "TRACED" && natural(identity.at("windows").at("predicted")) &&
                    identity.at("worker_exit") == "clean","empty or incomplete Qual stream");
        } else {
            require(runtime.value("surface_input","") == scale,"Winding surface input mismatch");
            run["surface_input"] = scale;
            require(proof.at("manifest_sha256") == hash_file(manifest) && identity.at("plan_sha256") == pins.at("winding_plan")
                    && identity.at("provider_sha256") == pins.at("worker"),"winding identity mismatch");
        }
        require(identity.at("checkpoint_sha256") == pins.at("checkpoint") &&
                runtime.value("precision_profile_sha256",Json(nullptr)) == expected &&
                runtime.at("precision") == "bf16","stream precision or checkpoint mismatch");
        run["receipt_sha256"] = hash_file(receipt);
        run["stream_audit"] = stream_audit(root,qual,identity,manifest);
        if (solve) {
            auto resolved = recipe;
            resolved["ct"] = sources.at("ct").string();
            if (!qual) resolved["winding_manifest"] = manifest.string();
            else {
                auto pairs = folder/"pairs.bin";
                require(fs::file_size(pairs)>8,"Qual solve needs nonempty pair constraints");
                run["pairs_sha256"] = hash_file(pairs);
                resolved["fibres"]["fibre_pairs"] = pairs.string();
                resolved["fibres"]["spacing_um"] = stream.at("spacing_xyz");
            }
            save(root/"recipe.json",resolved);
            run["recipe_sha256"] = hash_file(root/"recipe.json");
            execute("run",{"--config",(root/"recipe.json").string(),"--output",(root/"run").string()});
            execute("verify",{"--output",(root/"run").string()});
        }
        exports.emplace_back(root,qual,recipe);
        run["products"] = hashes(exports.back().files);
    }
    report["metrics"] = compare(exports[0],exports[1],recipe);
    require(report.at("runs").at("bf16").at("products") == hashes(exports[0].files) &&
            report.at("runs").at("profile").at("products") == hashes(exports[1].files),"replay products changed");
    double penalty = 0;
    auto failed = violations(report.at("metrics"),limits,penalty);
    stream_checks(cfg,report.at("runs"),failed);
    report["violations"] = failed;
    report["passed"] = failed.empty();
    verify();
    const auto comparison = output/"comparison.json";
    if (failed.empty() && solve) {
        std::string payload(Mapping(sources.at("profile")).view());
        Temp pending(output);
        const auto staged_profile = pending.path/"profile", deployment = output/"deployment-profile.json";
        write_bytes(staged_profile,payload);
        save(pending.path/"report",report);
        require(pins.at("profile") == digest(payload) && pins.at("offline") == hash_file(executable),"profile or comparator changed");
        fs::create_hard_link(staged_profile,deployment);
        try {
            require(pins.at("profile") == hash_file(deployment),"deployed profile changed");
            fs::create_hard_link(pending.path/"report",comparison);
        } catch (...) {
            std::error_code ec;
            if (fs::equivalent(staged_profile,deployment,ec)) fs::remove(deployment);
            throw;
        }
    } else save(comparison,report);
    return report;
}
} // namespace quant
