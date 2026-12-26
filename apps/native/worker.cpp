#include "event_limits.hpp"
#include "afv_recipe.hpp"
#include "cuda_field.hpp"
#include "safe_io.hpp"
#include "stream_devices.hpp"
#include "system_error.hpp"
#include "winding_pages.hpp"
#include "transactions.hpp"
#include "wf/arrays.hpp"
#include "wf/fetch.hpp"
#include "wf/fibre_stream.hpp"
#include "wf/inference.hpp"
#include "wf/infer_tiles.hpp"
#include "wf/winding_stream.hpp"
#include "wf/render.hpp"
#include <iostream>
#include "worker.hpp"
#include "wf/pipeline.hpp"
#include "wf/prepare_grid.hpp"
#include "wf/scroll.hpp"
#include "wf/session.hpp"
#include "wf/sheets.hpp"
#include "wf/stream_verify.hpp"
#include "wf/sweeps.hpp"
#include "wf/volume.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <map>
#include <regex>
#include <set>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace wf::flow {
std::string inspect_source(const std::string& operation,const Path& path) {
    if (operation=="hash") return R"({"sha256":)" +quote_json(artifact_hash(path))+"}";
    if (operation=="verify-tifxyz") {
        verify_tifxyz(path);
        return R"({"status":"PASS","physical_review":"unassessed"})";
    }
    if (operation!="inspect") throw std::invalid_argument("unknown source operation");
    Json::List shape;
    for (auto n:array_shape(path)) shape.emplace_back(Json::Number{std::to_string(n)});
    return Json(Json::Object{{"shape",Json(std::move(shape))}}).dump();
}

namespace {
namespace fs = std::filesystem;
using Names = std::set<std::string,std::less<>>;
using Object = Json::Object;

void require(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(std::string("worker: ") + message);
}

bool present(const Path& path) {
    return fs::exists(fs::symlink_status(path));
}

bool inference(const std::string& op) {
    return op=="infer" || op=="infer-tiles" || op=="fibres" || op=="winding";
}

// As in the stdio server the supervisor exclusively owns the root and its
// ancestors. No concurrent rename or mutation is allowed except STOP.
Path clean(const Path& path) {
    require(!path.empty() && path.native().find('\0')==std::string::npos &&
            std::find(path.begin(),path.end(),"..")==path.end(),"invalid local path");
    auto result = fs::absolute(path).lexically_normal();
    if (!result.has_filename()) result=result.parent_path();
    Path current;
    for (const auto& part : result) {
        current /= part;
        require(!fs::is_symlink(fs::symlink_status(current)),"link in local path");
    }
    return result;
}

struct Scope {
    Path root;
    bool cuda=false;

    explicit Scope(const Path& path) : root(clean(path)) {
        require(root!=root.root_path() && fs::is_directory(root) && fs::canonical(root)==root,
                "choose a dedicated worker root");
        (void)safe_io::open_dir_confined(root,root);
    }

    Path inside(const Path& path) const {
        auto result=clean(path);
        const auto rel=result.lexically_relative(root);
        require(!rel.empty() && *rel.begin()!="..","path outside worker root");
        return result;
    }

    Path input(const Path& base,const Json& value) const {
        static const std::regex local("[A-Za-z0-9][A-Za-z0-9_.-]{0,131}");
        const auto& name=value.str();
        require(std::regex_match(name,local) && name!="recipe.json" && name!="source.json" &&
                name!="product.events.jsonl" && name!="product" && name!="STOP","invalid input name");
        const auto result=inside(base/name);
        tree(result,false);
        return result;
    }

    Path bind_input(const Path& base,const Json& value,Names& checked,bool require_child=false) const {
        const auto& name=value.str();
        const Path path(name);
        require(!name.empty() && path.is_relative() && name.find('\0')==name.npos &&
                name.find("//")==name.npos,"expected relative project input");
        for (const auto& part:path)
            require(!part.empty() && part!="." && part!="..","unsafe project input");
        const auto top=path.begin()->string();
        if (checked.insert(top).second) input(base,Json(top));
        if (require_child) require(path.has_parent_path(),"bind the complete tile project");
        const auto result=inside(base/path);
        if (path.has_parent_path()) tree(result,false);
        return result;
    }

    void project_inputs(const std::string& op,const Json& request,const Path& base) const {
        if (op=="recover-field" && request.has("restart_solver")) {
            const auto& solver=request.at("restart_solver");
            require(!solver.has("device") || solver.at("device").str()=="cpu","expected CPU restart");
        }
        Names checked;
        if (op=="export-uvw" && request.at("reference").has("original"))
            bind_input(base,request.at("reference").at("original"),checked,true);
        const auto bind=[&](const Json& spec) {
            bind_input(base,spec.is_object() ? spec.at("path") : spec,checked,op=="recover-tiles");
        };
        const auto visit=[&](const Json& item) {
            for (const auto& field:project_files().at(op).at("inputs").array()) {
                const auto& key=field.str();
                if (!item.has(key)) continue;
                const auto& value=item.at(key);
                if ((key=="c_parallel" || key=="c_perp") && value.is_number()) continue;
                if (value.is_array()) {
                    for (const auto& entry:value.array()) bind(entry);
                } else bind(value);
            }
        };
        visit(request);
        if (op=="materialize-predictions" || op=="mesh-store")
            for (const auto& tile:request.at("tiles").array()) visit(tile);
        if (inference(op)) {
            const auto& config=request.at("config");
            visit(config);
            if (config.has("surface")) visit(config.at("surface"));
            sources(config,base);
        }
        if (op=="query-uvw" || op=="export-uvw") visit(request.at("reference"));
        if (op=="recover-field" && request.has("inputs")) visit(request.at("inputs"));
        if (op=="spiral-quality" || op=="splice-turns") {
            for (const auto& item:request.at("turns").array()) visit(item);
            if (op=="splice-turns") for (const auto& item:request.at("patches").array()) visit(item);
        }
    }

    // A queue administrator selects a single library outside the writable
    // root. Assignments can confirm its digest but never supply a path.
    void authorize_cuda(const Json& job,const Path& queue) {
        const auto* pinned=std::getenv("STUDIO_ENGINE_CUDA_SHA256");
        const auto* lib=std::getenv("WF_CUDA_LIBRARY");
        require(pinned && lib && *lib && job.at("cuda_sha256").str()==pinned,
                "CUDA field plugin is not authorized");
        const auto path=clean(lib);
        const auto rel=path.lexically_relative(queue);
        require(path==Path(lib) && !rel.empty() && *rel.begin()==".." &&
                fs::is_regular_file(path) && fs::hard_link_count(path)==1 && file_hash(path)==pinned,
                "invalid CUDA field plugin");
        cuda=true;
    }

    void check_solver(const Json& recipe) const {
        if (!cuda) return;
        const auto& solver=recipe.at("solver");
        require(solver.at("device").str()=="cuda:0" && solver.at("mode").str()=="resident" &&
                (!solver.has("method") || solver.at("method").str()=="pcg") &&
                (!solver.has("dtype") || solver.at("dtype").str()=="float64") &&
                (!solver.has("preconditioner") || solver.at("preconditioner").str()=="jacobi"),
                "expected resident FP64 Jacobi PCG on cuda:0");
    }

    // Validate every named source before the workflow reads, hashes or
    // resolves it. Nested NPZ paths in winding manifests have their own
    // strict manifest-relative parser.
    void sources(const Json& value,const Path& base) const {
        static const Names keys{
            "ct","mesh","tifxyz","field","mask","target","weights","observed","center_weights",
            "probability","normal","phase","embedding","feather","validity","grad_mag","nx","ny","cos",
            "winding_manifest","prediction_receipt","prior","phase_weights","fixed","constraints",
            "lower","afv","geometry","qual","support","pairs","fibre_pairs","reference","reference_weight","initial"
        };
        if (value.is_array()) {
            for (const auto& part : value.array()) sources(part,base);
        } else if (value.is_object()) {
            for (const auto& [key,item] : value.object()) {
                if ((key=="phase" || key=="cos" || key=="grad_mag") && item.is_number()) continue;
                if (key=="device") require(item.str()=="cpu" || (cuda && item.str()=="cuda:0"),
                                           "unauthorized worker device");
                if (key=="cudss" || (key=="flattening" && item.str()=="cuda-slim"))
                    throw std::invalid_argument("worker: external backends are disabled");
                if (keys.contains(key) || (key=="presence" && (item.is_string() ||
                    (item.is_object() && item.has("path"))))) {
                    check_afv_path(key,item);
                    const auto& name=(item.is_string() ? item : item.at("path")).str();
                    require(!name.empty() && *Path(name).begin()!="STOP","invalid input path");
                    const auto path=inside(base/name);
                    tree(path,false);
                    if (key=="winding_manifest") {
                        const auto manifest=safe_io::read_confined_json(root,path,true);
                        const auto check_tile=[&](const Json& member) {
                            (void)safe_io::open_file_confined(root,inside(path.parent_path()/member.at("path").str()),true);
                        };
                        if (manifest.at("schema").str()=="winding-tiles-paged-v1") {
                            const auto dir=path.parent_path();
                            const auto pages=winding_pages::page_count(manifest);
                            for (std::size_t i=0;i<pages;++i)
                                (void)safe_io::open_file_confined(root,winding_pages::name(dir,false,i),true);
                            winding_pages::visit(manifest,dir,false,[&](const Path&,const std::string&,const Json::List& entries) {
                                for (const auto& entry:entries) {
                                    require(entry.array().size()==2,"expected a tile and sign");
                                    check_tile(entry.array().front());
                                }
                            });
                        } else {
                            for (const auto& member:manifest.at("tiles").array()) check_tile(member);
                        }
                    }
                } else sources(item,base);
            }
        }
    }

    Json config(const Path& file) const {
        const auto request=safe_io::read_confined_json(root,file,true);
        sources(request,file.parent_path());
        return request;
    }

    void tree(const Path& path,bool saved) const {
        safe_io::walk_confined_tree(root,path,true,[&](const Path& file,const struct stat&,int parent_fd,const char* leaf) {
            if (saved && file.filename()=="RUN.json") {
                const auto run=safe_io::read_json_at(parent_fd,leaf,file,true);
                const Path base=run.at("base").str();
                require(base.is_absolute() && inside(base)==base && fs::is_directory(base),
                        "invalid saved run base");
                (void)safe_io::open_dir_confined(root,base);
                sources(run.at("recipe"),base);
            }
        });
    }
};

void stage_plan(const Path& input,const Path& folder) {
    fs::create_directories(folder);
    const auto plan=fs::is_directory(input) ? input/"PLAN.json" : input;
    fs::copy_file(plan,folder/"PLAN.json");
    if (fs::file_size(plan)>(16U<<20)) return;
    const auto doc=read_json(plan);
    if (doc.at("schema").str()=="winding-surface-scroll-paged-v1") {
        require(fs::is_directory(input),"bind a complete winding plan directory");
        winding_pages::visit(doc,input,true,[&](const Path& file,const std::string&,const Json::List&) {
            fs::copy_file(file,folder/file.filename());
        });
    }
}

std::string predict(const std::string& op,const Json& request,const Json& job,const Path& work,
                    const Json& policy,RunOptions options) {
    const bool stream=op=="fibres" || op=="winding";
    const auto& config=request.at("config");
    for (const auto& [key,value]:request.object())
        require(key=="config" || key=="checkpoint" || key=="device" ||
                (stream ? key=="precision_profile" : key=="model") || (op=="winding" && key=="plan"),
                "invalid inference option");
    const auto& weights=job.at("checkpoint_sha256").str();
    const auto& pins=policy.at("checkpoints").array();
    require(std::any_of(pins.begin(),pins.end(),[&](const Json& pin){return pin.str()==weights;}),
            "unauthorized checkpoint");
    const Path checkpoint=work/request.at("checkpoint").str();
    require(safe_io::hash_confined_file(work,checkpoint,true)==weights,"checkpoint changed");
    const auto device=request.has("device") ? request.at("device").str() : "cpu";
    static const std::regex devices("(cpu|cuda:(0|[1-9][0-9]{0,8}))(,(cpu|cuda:(0|[1-9][0-9]{0,8}))){0,15}");
    require((device=="auto" && stream) || (device.size()<=240 && std::regex_match(device,devices) &&
            (stream || device.find(',')==device.npos)),"invalid inference device");
    require((device!="auto" && device.find("cuda:")==device.npos) || policy.at("inference_cuda").boolean(),
            "unauthorized inference device");
    const auto visible=policy.at("inference_cuda_count").integer();
    if (device=="auto") require(visible>0 && visible<=16,"invalid automatic CUDA selection");
    for (auto i=device.find("cuda:");i!=device.npos;i=device.find("cuda:",i+5))
        require(std::stoi(device.substr(i+5))<visible,"unavailable CUDA device");
    const Path provider=std::getenv("SPREZZATURA_PROVIDER");
    require(clean(provider)==provider && fs::is_regular_file(provider) && fs::hard_link_count(provider)==1 &&
            !access(provider.c_str(),X_OK) && file_hash(provider)==job.at("provider_sha256").str(),
            "inference provider changed");
    Path profile;
    if (request.has("precision_profile")) {
        profile=work/request.at("precision_profile").str();
        require(safe_io::hash_confined_file(work,profile,true,16U<<20)==job.at("precision_profile_sha256").str(),
                "precision profile changed");
    } else require(!job.has("precision_profile_sha256"),"unexpected precision profile");
    const auto file=work/".inference.json";
    require(!present(file),"existing inference config");
    transaction::save_json(file,config.dump());
    const auto& data=options.output;
    if (op=="winding") stage_plan(work/request.at("plan").str(),data/"winding-surface");
    const auto text=stream ? (op=="fibres" ? fibre_stream : winding_stream)(file,provider,checkpoint,device,options,profile)
                           : (op=="infer" ? infer : infer_tiles)(file,provider,checkpoint,request.at("model").str(),device,options);
    auto result=parse_json(text).object();
    require(result.at("status").str()==(stream ? (op=="fibres" ? "TRACED" : "READY") : "PREDICTED"),
            "incomplete inference");
    // Paths in a CLI summary belong to this private workspace.
    for (const auto key:{"recipe","prepare","prepare_presence_only","receipt","manifest","fibres","pairs"}) {
        if (!result.contains(key)) continue;
        const auto relative=Path(result.at(key).str()).lexically_relative(data);
        require(!relative.empty() && *relative.begin()!="..","invalid inference product");
        result[key]=Json("data/"+relative.string());
    }
    const auto receipt=read_json(data/(op=="fibres" ? "fibres.json" : op=="winding" ? "winding-surface/winding_receipt.json" :
                                       op=="infer" ? "PREDICTION.json" : "complete/receipt.json"));
    const auto& identity=receipt.has("identity") ? receipt.at("identity") : receipt;
    require(identity.at("checkpoint_sha256").str()==weights &&
            identity.at("provider_sha256").str()==job.at("provider_sha256").str(),"wrong prediction identity");
    for (const auto key:{"provider_sha256","checkpoint_sha256","precision_profile_sha256","tracing","requested_engine",
                         "effective_engine","precision","worker_exit"})
        if (identity.has(key)) result[key]=identity.at(key);
    if (!profile.empty()) {
        const auto& pin=job.at("precision_profile_sha256");
        if (op=="winding") {
            for (const auto& device:identity.at("devices").array())
                require(identity.at("runtime").at("devices").at(device.str()).at("precision_profile_sha256").str()==pin.str(),
                        "winding profile mismatch");
        } else require(identity.at("precision_profile_sha256").str()==pin.str(),"fibre profile mismatch");
        result["precision_profile_sha256"]=pin;
    }
    return Json(std::move(result)).dump();
}

std::string fetch_project(const Json& request,const Path& work,const Path& data,const Json& policy) {
    const bool online=request.has("online") && request.at("online").boolean();
    for (const auto& [key,value]:request.object())
        require(key=="config" || key=="online" || (!online && key=="cache"),"unexpected fetch option");
    require(!online || policy.at("online_fetch").boolean(),"online fetch disabled");
    const auto manifest=work/".fetch.json";
    require(!present(manifest),"existing fetch manifest");
    transaction::save_json(manifest,request.at("config").dump());
    if (!online) {
        const auto cache=work/request.at("cache").str();
        require(fs::is_directory(cache),"expected a complete Zarr cache");
        fs::copy(cache,data,fs::copy_options::recursive);
    }
    fetch_zarr(manifest,data,online);
    return R"({"status":"PASS","source":"pinned-zarr"})";
}

struct Command {
    std::string name,digest;
    std::map<std::string,std::string> args;
    explicit Command(const Json& vector) {
        const auto& raw=vector.array();
        require(raw.size()>=4 && raw.size()<=64,"invalid argv length");
        std::string packed;
        for (const auto& item : raw) {
            const auto& text=item.str();
            require(!text.empty() && text.size()<=8192 &&
                    text.find_first_of("\r\n\0",0,3)==std::string::npos,"invalid argument");
            if (!packed.empty()) packed+='\0';
            packed+=text;
        }
        digest=wf::sha256(packed);
        name=raw[1].str();
        require(name.find(' ')==std::string::npos,"expected one command token");
        const bool prepared=name=="prepared";
        require(raw[0].str()=="sprezzatura",
                "unexpected executable");
        std::size_t at=2;
        if (name=="scroll" || prepared) name+=" "+raw[at++].str();
        static const Names allowed{"run","resume","verify","cancel","sheets","scroll prepare",
                                   "scroll solve","scroll run","scroll tiles","scroll verify","scroll merge",
                                   "prepared build","prepared resume","prepared verify","consensus",
                                   "hash","inspect","verify-tifxyz","plan","scroll plan"};
        require(allowed.contains(name) || geometry_operation(name) || project_files().has(name),"unsupported command");
        require((raw.size()-at)%2==0,"dangling argument");
        for (;at<raw.size();at+=2) {
            std::string flag=raw[at].str();
            if (flag=="--native-iterations") flag="--iterations";
            require(flag.starts_with("--") && !raw[at+1].str().starts_with("--") &&
                    args.emplace(flag,raw[at+1].str()).second,"invalid or duplicate flag");
        }
        if (prepared) require(take("--engine")=="native","native engine required");
    }
    std::string take(const std::string& key) {
        auto node=args.extract(key);
        require(!node.empty(),"missing required argument");
        return node.mapped();
    }
    bool has(const std::string& key) const { return args.contains(key); }
};

std::string manifest(const Scope& scope,const Path& output) {
    auto dir=safe_io::open_dir_confined(scope.root,output);
    std::string name;
    for (const char* file : {"RUN.json","SCROLL.json","SHEETS.json","PREPARE.json","VOLUME.json","receipt.json","EVALUATION.json"}) {
        struct stat st{};
        if (::fstatat(dir.get(),file,&st,AT_SYMLINK_NOFOLLOW)!=0) {
            if (errno==ENOENT) continue;
            throw std::system_error(errno,std::generic_category(),(output/file).string());
        }
        require(name.empty(),"ambiguous workspace");
        name=file;
    }
    require(!name.empty(),"unknown workspace");
    (void)safe_io::open_file_at(dir.get(),name.c_str(),output/name,true);
    return name;
}

std::string request_stop(const Scope& scope,const Path& output) {
    auto dir=safe_io::open_dir_confined(scope.root,output);
    const int fd=::openat(dir.get(),"STOP",O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
    if (fd>=0) wf::sys::require_io(!::close(fd),"cannot close STOP");
    else {
        require(errno==EEXIST,"cannot request stop");
        (void)safe_io::open_file_at(dir.get(),"STOP",output/"STOP",true);
    }
    return R"({"status":"STOP_REQUESTED"})";
}

// Select only committed data. Sweep generations other than the sealed solution
// are private restart files, even while retention keeps their bytes on disk.
Object published_products(const Scope& scope,const Path& output,const std::string& manifest_key,
                          const Json& request,const Json& progress) {
    Object products;
    if (manifest_key=="EVALUATION.json") {
        const auto result=safe_io::read_confined_json(scope.root,output/manifest_key,true);
        if (result.has("operation") && project_files().has(result.at("operation").str())) {
            const std::regex allowed(project_files().at(result.at("operation").str()).at("products").str());
            const auto data=output/"data";
            safe_io::walk_confined_tree(scope.root,data,true,[&](const Path& file,const struct stat&,int fd,const char* leaf) {
                const auto name=file.lexically_relative(data).string();
                if (!std::regex_match(name,allowed)) return;
                auto opened=safe_io::open_file_at(fd,leaf,file,true);
                products.emplace("data/"+name,Json(safe_io::detail::hash_open_fd(opened.get(),file)));
            });
            return products;
        }
        if (result.has("operation") && geometry_operation(result.at("operation").str())) {
            const auto& op=result.at("operation").str();
            static const std::regex chart(R"(chart-[0-9]+\.obj)");
            static const std::regex site(R"(site/(index\.html|levels\.json|dzi/[0-9]+/(w\.dzi|w_files/[0-9]+/[0-9]+_[0-9]+\.png)))");
            safe_io::walk_confined_tree(scope.root,output,true,[&](const Path& file,const struct stat&,int fd,const char* leaf) {
                const auto name=file.lexically_relative(output).string();
                if ((op=="classify-predicates" && name=="codes.npy") ||
                    (op=="orient-grid" && name=="grid.npy") ||
                    (op=="assemble-patches" && (name=="assembly.json" || std::regex_match(name,chart))) ||
                    (op=="scroll site" && std::regex_match(name,site))) {
                    auto opened=safe_io::open_file_at(fd,leaf,file,true);
                    products.emplace(name,Json(safe_io::detail::hash_open_fd(opened.get(),file)));
                }
            });
            if (op=="classify-predicates")
                require(products.at("codes.npy").str()==result.at("codes_sha256").str(),"predicate digest mismatch");
            if (op=="orient-grid")
                require(products.at("grid.npy").str()==result.at("grid_sha256").str(),"orientation digest mismatch");
        }
        if (result.has("residual_sha256")) {
            const auto hash=safe_io::hash_confined_file(scope.root,output/"residual.npy",true);
            require(hash==result.at("residual_sha256").str(),"consensus residual digest mismatch");
            products.emplace("residual.npy",Json(hash));
        }
        return products;
    }
    static const Names files{
        "prepare/data/observed.npy","prepare/data/target.npy","prepare/data/weights.npy","prepare/data/map_support.npy",
        "field/data/field.npy","field/data/observed.npy","field/data/inner_history.npy","mesh/data/mesh.obj","flatten/data/uv.obj",
        "flatten/data/xyz.npy","flatten/data/mask.npy","flatten/data/normals.npy","flatten/data/parent.npy"};
    static const std::string tifxyz=R"(tifxyz/(((normal-)?[xyz]|mask|layers/[0-9]{4}(-mask)?)\.tif|(meta|VERIFIED)\.json))";
    static const std::regex render("render/data/"+tifxyz);
    static const std::regex stitched("complete/stitched/(mesh\\.obj|"+tifxyz+")");
    static const std::regex sheets(R"((source|sheet-[0-9]{4,})/)");
    static const std::regex tiles(R"((merged|refined|tile-[0-9]{3,}-[0-9]{3,}-[0-9]{3,})/)");
    static const std::regex preparation(R"(complete/(target|weights|observed)\.npy)");
    const bool volume=manifest_key=="VOLUME.json";
    const auto solver=volume ? output/"solve" : output;
    const auto batch=volume ? output/"products" : output;
    const bool sheet_batch=manifest_key=="SHEETS.json" || (volume && request.at("surface").has("levels"));
    const bool external=sheet_batch && (volume || (request.has("field") && request.at("surface").has("slab_cells")));
    const bool source_only=sheet_batch && progress.has("workspace") && progress.at("workspace").str()=="source";
    const bool projection=!volume || !progress.has("stage") || progress.at("stage").str()=="products";
    bool joined=false;
    if (projection && sheet_batch && request.has("stitch") && present(batch/"complete/receipt.json")) {
        const auto seal=safe_io::read_confined_json(scope.root,batch/"complete/receipt.json",true);
        if (seal.has("stitched_sha256")) {
            require(artifact_hash(batch/"complete/stitched")==seal.at("stitched_sha256").str(),
                    "stitched product digest mismatch");
            joined=true;
        }
    }
    std::map<Path,Names> committed;
    const auto planned=[&](const Path& run,const std::string& name) {
        auto [entry,fresh]=committed.try_emplace(run);
        if (fresh && present(run/"RUN.json")) {
            // status checks the plan digest and each contiguous stage receipt and payload.
            const auto last=parse_json(wf::flow::status(run)).at("last_stage").str();
            const auto plan=safe_io::read_confined_json(scope.root,run/"PLAN.json",true);
            if (!last.empty()) for (const auto& step:plan.at("stages").array()) {
                entry->second.insert(step.str());
                if (step.str()==last) break;
            }
        }
        return entry->second.contains(name);
    };
    if (((volume && projection) || manifest_key=="receipt.json") && present(solver/"complete/receipt.json")) {
        const auto seal=safe_io::read_confined_json(scope.root,solver/"complete/receipt.json",true);
        require(seal.at("global_converged").boolean(),"incomplete sweep solution");
        const auto solution=solver/("sweep-"+std::to_string(seal.at("sweeps").size_value()))/"field.npy";
        require(safe_io::hash_confined_file(scope.root,solution,true)==seal.at("field_sha256").str(),
                "sweep solution digest mismatch");
        products.emplace(solution.lexically_relative(output).string(),seal.at("field_sha256"));
    }
    safe_io::walk_confined_tree(scope.root,output,true,[&](const Path& file,const struct stat&,int fd,const char* leaf) {
        const auto path=file.lexically_relative(output).string();
        std::string stage=path;
        const bool grid=volume && stage.starts_with("prepare/");
        if (grid) stage.erase(0,8);
        if ((grid || manifest_key=="PREPARE.json") && std::regex_match(stage,preparation)) {
            require(present(file.parent_path()/"receipt.json"),"unsealed preparation");
        } else {
            if (volume) {
                if (!projection || !stage.starts_with("products/")) return;
                stage.erase(0,9);
            }
            std::smatch prefix;
            if (!joined || !std::regex_match(stage,stitched)) {
                if (sheet_batch || manifest_key=="SCROLL.json") {
                    const auto& pattern=sheet_batch ? sheets : tiles;
                    if (!std::regex_search(stage,prefix,pattern,std::regex_constants::match_continuous)) return;
                    if (sheet_batch && (prefix[1]=="source" ? external : source_only)) return;
                    stage=prefix.suffix().str();
                } else if (!volume && manifest_key!="RUN.json") return;
                if (!files.contains(stage) && !std::regex_match(stage,render)) return;
                const auto run=output/path.substr(0,path.size()-stage.size());
                if (!planned(run,stage.substr(0,stage.find('/')))) return;
            }
        }
        auto opened=safe_io::open_file_at(fd,leaf,file,true);
        products.emplace(path,Json(safe_io::detail::hash_open_fd(opened.get(),file)));
    });
    return products;
}

} // namespace

Json queue_policy(const Path& root) {
    const auto enabled=[](const char* key) {
        const auto* value=std::getenv(key);
        return value && std::string_view(value)=="1";
    };
    const auto* pin=std::getenv("STUDIO_ENGINE_PROVIDER_SHA256");
    const auto* exe=std::getenv("SPREZZATURA_PROVIDER");
    const auto* checkpoints=std::getenv("STUDIO_ENGINE_CHECKPOINTS");
    const auto* profile=std::getenv("SPREZZATURA_NN_PRECISION_PROFILE");
    Json provider;
    Json::List approved;
    if (pin && *pin && exe && *exe && checkpoints && *checkpoints && (!profile || !*profile)) {
        const auto path=clean(exe);
        const auto rel=path.lexically_relative(root);
        if (path==Path(exe) && !rel.empty() && *rel.begin()==".." && fs::is_regular_file(path) &&
            fs::hard_link_count(path)==1 && !access(exe,X_OK) && file_hash(path)==pin) {
            approved=parse_json(checkpoints).array();
            for (const auto& hash:approved)
                require(hash.str().size()==64 && hash.str().find_first_not_of("0123456789abcdef")==std::string::npos,
                        "invalid checkpoint pin");
            provider=Json(std::string(pin));
        }
    }
    const bool cuda=enabled("STUDIO_ENGINE_INFERENCE_CUDA");
    const auto visible=cuda && !approved.empty() ? host::discover().devices.size() : 0;
    return Json(Object{{"provider_sha256",provider},{"checkpoints",Json(std::move(approved))},
                       {"inference_cuda",Json(cuda)},
                       {"inference_cuda_count",Json(Json::Number{std::to_string(visible)})},
                       {"online_fetch",Json(WF_ONLINE_FETCH && enabled("STUDIO_ENGINE_ONLINE_FETCH"))}});
}

std::string queue_cuda_probe(const Path& root) {
    const auto* pin=std::getenv("STUDIO_ENGINE_CUDA_SHA256");
    if (!pin || !*pin) return {};
    try {
        const Json job(Object{{"cuda_sha256",Json(std::string(pin))}});
        Scope scope(root);
        scope.authorize_cuda(job,root);
        std::unique_ptr<void,device::CloseLibrary> library;
        (void)device::cuda_solver(false,0,library);
        scope.authorize_cuda(job,root);
        return pin;
    } catch (const std::exception&) {
        return {};
    }
}

std::pair<std::string,int> workflow_worker(const Path& root,const Path& assignment,
                                         const std::string& binary,const std::function<bool()>& stop,const Json* policy) {
    const Scope queue(root);
    const auto file=queue.inside(queue.root/assignment);
    const auto assignment_bytes=safe_io::read_confined_bytes(queue.root,file,true,1048576);
    const auto digest=wf::sha256(assignment_bytes);
    const auto job=parse_json(assignment_bytes);
    static const Names keys{"schema","attempt_id","workspace","output_path","argv",
                            "binary_sha256","config_sha256","source_sha256","manifest_sha256","env","workspace_only","cuda_sha256",
                            "provider_sha256","checkpoint_sha256","precision_profile_sha256"};
    for (const auto& [key,value] : job.object()) require(keys.contains(key),"unexpected assignment field");
    require(job.at("schema").str()=="sprezzatura-attempt-v1" && job.at("binary_sha256").str()==binary,
            "wrong assignment schema or executable");
    require(!job.has("env") || job.at("env").object().empty(),"environment overrides are disabled");
    const auto& id=job.at("attempt_id").str();
    require(!id.empty() && id.size()<=128 && id.find_first_not_of(
            "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_.-")==std::string::npos,
            "invalid attempt id");
    Command cmd(job.at("argv"));
    const auto& op=cmd.name;
    const auto work=queue.inside(queue.root/job.at("workspace").str());
    require(!job.at("workspace").str().empty() && fs::is_directory(work),"missing workspace");
    (void)safe_io::open_dir_confined(queue.root,work);
    const bool isolated=job.has("workspace_only") && job.at("workspace_only").boolean();
    Scope scope(isolated ? work : queue.root);
    if (inference(op)) {
        require(policy && isolated && policy->at("provider_sha256").str()==job.at("provider_sha256").str(),
                "unauthorized inference provider");
    } else require(!job.has("provider_sha256") && !job.has("checkpoint_sha256") &&
                   !job.has("precision_profile_sha256"),"unexpected inference identity");
    if (op=="fetch-zarr") require(policy && isolated,"fetch requires the private queue");
    if (job.has("cuda_sha256")) {
        require(isolated && (op=="run" || op=="verify" || op=="resume"),"invalid CUDA operation");
        scope.authorize_cuda(job,queue.root);
    }
    RunOptions o;
    o.binary_sha256=binary;
    o.output=scope.inside(work/job.at("output_path").str());
    require(o.output.parent_path()==work && o.output==scope.inside(work/cmd.take("--output")),
            "output must match one child of workspace");
    const auto attempt_stop=work/(".stop-"+digest);
    o.stop=[&]{return (stop && stop()) || present(work/"STOP") || present(attempt_stop);};
    const bool query=op=="plan" || op=="scroll plan" || op=="hash" || op=="inspect" || op=="verify-tifxyz";
    const bool project=project_files().has(op);
    const bool evaluation=query || op=="consensus" || geometry_operation(op) || project;
    const bool build=evaluation || op=="run" || op=="prepared build" || op=="scroll merge";
    const bool verify_job=op=="verify" || op=="scroll verify" || op=="prepared verify";
    const bool sweep_audit=op=="scroll verify" && cmd.has("--config");
    const bool sweeps=op=="scroll solve" || op=="scroll run";
    const bool batch=sweeps || op=="sheets" || op=="scroll tiles" || op=="scroll prepare";
    const bool exists=present(o.output);
    require(build ? !exists : (batch || exists),"incompatible workspace state");
    const bool config_required=build || batch || sweep_audit ||
                               (op.starts_with("prepared ") && cmd.has("--config"));
    Path config,source;
    Json request;
    if (config_required) {
        config=scope.inside(work/cmd.take("--config"));
        require(safe_io::hash_confined_file(scope.root,config,true)==job.at("config_sha256").str(),
                "config digest mismatch");
        request=safe_io::read_confined_json(scope.root,config,true);
        if (request.has("schema") && request.at("schema").str()=="sprezzatura-inline-v1") {
            require(op=="plan" || op=="run","inline options require plan or run");
            Names checked;
            for (const char* key:{"source","fibres","fibres-geometry"})
                if (request.has(key)) scope.bind_input(config.parent_path(),request.at(key),checked);
            request=expand_inline(request,config.parent_path());
        }
        if (project) {
            require(isolated && config==work/"recipe.json" && o.output==work/"product",
                    "project operations require an isolated assignment");
            scope.project_inputs(op,request,work);
        } else if (geometry_operation(op) || op=="consensus") {
            Names checked;
            const auto input=[&](const Json& name) { scope.bind_input(config.parent_path(),name,checked); };
            if (op=="assemble-patches") {
                for (const auto& entry:request.at("charts").array()) input(entry.at("mesh"));
            } else if (op=="consensus") {
                input(request.at("field"));
                input(request.at("constraints"));
                if (request.has("center_weights")) input(request.at("center_weights"));
            } else if (op=="orient-grid") {
                input(request.at("grid"));
            } else input(request.at(op=="scroll site" ? "renders" : "rows"));
        } else if (op!="scroll plan") scope.sources(request,config.parent_path());
        scope.check_solver(request);
    } else require(!job.has("config_sha256"),"unexpected config digest");
    if (op=="scroll run") {
        source=scope.inside(config.parent_path()/request.at("source").str());
        require(safe_io::hash_confined_file(scope.root,source,true)==job.at("source_sha256").str(),
                "volume source digest mismatch");
        (void)scope.config(source);
    } else require(!job.has("source_sha256"),"unexpected volume source digest");
    if (op=="run" || op=="resume" || op=="prepared resume") {
        if (cmd.has("--until")) o.until=cmd.take("--until");
    }
    if (!evaluation && !verify_job && op!="cancel" && op!="scroll merge" && op!="scroll prepare") {
        const std::string key=sweeps ? "--sweeps" : "--iterations";
        if (cmd.has(key)) o.iterations=parse_json(cmd.take(key)).size_value();
    }
    if (sweeps && cmd.has("--keep-sweeps")) {
        o.keep_sweeps=parse_json(cmd.take("--keep-sweeps")).size_value();
        require(*o.keep_sweeps>0,"--keep-sweeps must keep at least one sweep");
    }
    std::size_t chunk=0;
    if (verify_job && !sweep_audit && cmd.has("--chunk")) {
        chunk=parse_json(cmd.take("--chunk")).size_value();
        require(chunk>=1 && chunk<=65536,"invalid verification chunk");
    }
    require(cmd.args.empty(),"unexpected argument");
    if (exists) {
        require(fs::is_directory(o.output),"invalid workspace");
        const auto key=manifest(scope,o.output);
        if (safe_io::hash_confined_file(scope.root,o.output/key,true)!=job.at("manifest_sha256").str()) {
            if (verify_job) throw VerificationRefused("worker: workspace digest mismatch");
            throw std::invalid_argument("worker: workspace digest mismatch");
        }
        const auto saved=safe_io::read_confined_json(scope.root,o.output/key,true);
        require(saved.at(key=="receipt.json" ? "binary_sha256" : "executable_sha256").str()==binary,
                "workspace belongs to a different executable");
        const auto& schema=saved.at("schema").str();
        require((key=="RUN.json" && schema=="sprezzatura-workspace-v1") ||
                (key=="SCROLL.json" && schema=="sprezzatura-scroll-run-v1") ||
                (key=="SHEETS.json" && schema=="sprezzatura-sheets-v1") ||
                (key=="PREPARE.json" && schema=="sprezzatura-prepare-grid-v1") ||
                (key=="VOLUME.json" && schema=="sprezzatura-volume-run-v1") ||
                (key=="receipt.json" && schema=="sprezzatura-sweep-run-v1"),
                "invalid workspace manifest");
        if (op!="cancel") {
            const auto expected=op=="sheets" ? "SHEETS.json" : op=="scroll prepare" ? "PREPARE.json" :
                (op=="scroll solve" || sweep_audit) ? "receipt.json" : op=="scroll run" ? "VOLUME.json" :
                op.starts_with("scroll ") ? "SCROLL.json" : "RUN.json";
            require(key==expected,"wrong workspace type");
            if (scope.cuda) scope.check_solver(saved.at("recipe"));
            scope.tree(o.output,true);
            if (sweep_audit) {
                require(config==saved.at("config").str() &&
                        job.at("config_sha256").str()==saved.at("config_sha256").str(),
                        "sweep recipe changed");
            } else if (op=="scroll verify") {
                const auto original=scope.inside(saved.at("config_path").str());
                (void)scope.config(original);
            }
            if (!batch && !sweep_audit && config_required)
                require(config.parent_path()==saved.at("base").str() &&
                        saved.at("recipe").dump()==request.dump(),"prepared config changed");
            if (op.starts_with("prepared "))
                require(saved.at("recipe").has("observations"),"expected prepared observations");
        }
    } else require(!job.has("manifest_sha256"),"unexpected workspace digest");
    auto check=[&] {
        if (scope.cuda) scope.authorize_cuda(job,queue.root);
        if (inference(op)) require(queue_policy(queue.root).dump()==policy->dump(),"provider policy changed");
        require(safe_io::hash_confined_file(queue.root,file,true,1048576)==digest,"assignment changed");
        if (config_required)
            require(safe_io::hash_confined_file(scope.root,config,true)==job.at("config_sha256").str(),
                    "configuration changed");
        if (!source.empty())
            require(safe_io::hash_confined_file(scope.root,source,true)==job.at("source_sha256").str(),
                    "volume source changed");
    };
    check();
    std::string response;
    // One attempt of a working job appends to the log beside its output.
    struct Record {
        bool open=false;
        std::string result;
        Record(const Record&) = delete;
        Record& operator=(const Record&) = delete;
        Record(bool wanted,const std::string& command,const RunOptions& options,const Path& attempt_log) {
            if (!wanted) return;
            try {
                auto log=events::log_path(options.output);
                if (log.empty()) return;
                if (!attempt_log.empty()) {
                    require(!present(attempt_log),"attempt log already exists");
                    log=attempt_log;
                }
                events::open(log,command,options.binary_sha256,options.output,workflow_event_limits());
                open=true;
            } catch (const std::invalid_argument&) {
                throw;
            } catch (const std::exception& e) {
                std::cerr << events::format_log_line(events::Level::warn,"events",
                             std::string("sprezzatura: ") + e.what()) << '\n';
            }
        }
        void fail(const char* message) {
            if (!open) return;
            events::error(message);
            events::close("error",1);
            open=false;
        }
        void finish(const std::string& status,int code) {
            if (!open) return;
            events::close(code==0?"ok":"incomplete",code,status);
            open=false;
        }
        ~Record() { if (open) events::close("error",1); }
    } record(op!="cancel" && (isolated || !verify_job),"worker "+op,o,isolated ? work/(".events-"+digest+".jsonl") : Path{});
    if (record.open) {
        const auto inner=o.stop;
        o.stop=[inner]{return inner() || events::stop_requested();};
    }
    try {
    if (op=="cancel") response=request_stop(scope,o.output);
    else if (geometry_operation(op)) response=evaluate_geometry(op,request,config.parent_path(),o.output,project);
    else if (project) {
        // Recovery recipes pin their final paths. Seal the containing workspace last.
        require(fs::create_directory(o.output),"cannot create project output");
        auto options=o;
        options.output/="data";
        auto result=parse_json(inference(op) ? predict(op,request,job,work,*policy,options) :
                               op=="fetch-zarr" ? fetch_project(request,work,options.output,*policy) :
                               op=="wfrows" ? project_rows(request,work,options.output,o.stop) :
                               project_operation(op,request,config,options.output,binary)).object();
        if (op=="recover-field" && result.contains("restart")) {
            auto recipe=read_json(options.output/"solve.json").object();
            auto observations=recipe.at("observations").object();
            const auto relative=[](const Json& pin,const std::string& name) {
                return Json(Object{{"path",Json(name)},{"sha256",pin.at("sha256")}});
            };
            for (auto& [name,pin]:observations) pin=relative(pin,name+".npy");
            recipe["observations"]=Json(std::move(observations));
            recipe["initial"]=relative(recipe.at("initial"),"field.npy");
            for (auto name:{"fixed","constraints"})
                if (recipe.contains(name)) recipe[name]=relative(recipe.at(name),std::string(name)+
                    (std::string_view(name)=="fixed" ? ".npy" : ".npz"));
            transaction::save_json(options.output/"restart.json",Json(std::move(recipe)).dump());
        } else if (op=="spiral-quality" || op=="splice-turns") {
            Object sources;
            for (const auto& [path,hash]:result.at("sources").object())
                sources.emplace(scope.inside(path).lexically_relative(work).string(),hash);
            result["sources"]=Json(std::move(sources));
        } else if (op=="export-spiral-crossings") result["output"]=Json(std::string("data"));
        else if (op=="export-uvw") {
            auto identity=result.at("identity").object();
            identity.erase("base");
            result["identity"]=Json(std::move(identity));
        }
        response=Json(std::move(result)).dump();
        if (op=="spiral-quality") transaction::save_json(options.output/"SPIRAL-QUALITY.json",response);
        check();
        transaction::save_json(o.output/"EVALUATION.json",Json(Object{
            {"operation",Json(op)},{"result_sha256",Json(wf::sha256(response))}}).dump());
        transaction::sync_path(o.output);
        transaction::sync_path(work);
    }
    else if (op=="consensus") response=evaluate_consensus(config,o.output);
    else if (query) {
        if (op=="plan") response=plan(read_recipe(request,config.parent_path()));
        else if (op=="scroll plan") response=scroll_plan(config);
        else {
            require(request.object().size()==1,"expected one source");
            Names checked;
            response=inspect_source(op,scope.bind_input(work,request.at("source"),checked));
        }
        transaction::Staging stage(work);
        transaction::save_json(stage.path()/"EVALUATION.json",response);
        stage.publish(o.output);
    }
    else if (build) {
        auto r=read_recipe(request,config.parent_path());
        if (op=="prepared build") {
            require(bool(r.target),"expected prepared observations");
            o.until="field";
        }
        if (op=="scroll merge") {
            require(!r.tiles.empty(),"expected explicit merge tiles");
            o.until="field";
        }
        response=run(r,o);
    } else if (op=="sheets") response=run_sheets(config,o);
    else if (op=="scroll tiles") response=scroll_tiles(config,o);
    else if (op=="scroll run") response=scroll_run(config,o);
    else if (op=="scroll prepare") response=scroll_prepare(config,o);
    else if (op=="scroll solve") response=scroll_solve(config,o);
    else if (sweep_audit) response=verify_sweeps(config,o.output,binary);
    else if (op=="scroll verify") response=verify_scroll(o.output,chunk ? chunk : 32,binary);
    else if (verify_job) response=verify(o,chunk);
    else response=resume(o);
    check();
    } catch (const std::exception& e) {
        record.fail(e.what());
        throw;
    }
    const auto result=parse_json(response);
    const bool paused=result.has("status") && result.at("status").str()=="PAUSED";
    const bool failed_audit=(op=="scroll verify" && !result.at("global_converged").boolean()) ||
                            (op=="wfrows" && request.at("action").str()=="verify" && !result.at("converged").boolean());
    const auto code=paused ? 3 : failed_audit ? 4 : 0;
    record.finish(result.has("status") && result.at("status").is_string() ? result.at("status").str() : "",code);
    const auto key=manifest(scope,o.output);
    Object completion{{"schema",Json(std::string("sprezzatura-completion-v1"))},
                      {"attempt_id",Json(id)},{"assignment_sha256",Json(digest)},
                      {"manifest_sha256",Json(safe_io::hash_confined_file(scope.root,o.output/key,true))},
                      {"process_identity",Json(Object{{"binary_sha256",Json(binary)},
                                                      {"argv_sha256",Json(cmd.digest)}})},
                      {"exit_code",Json(Json::Number{std::to_string(code)})},
                      {"killed",Json(false)},{"stop_requested",Json(op=="cancel" || o.stop() || present(o.output/"STOP"))},
                      {"result",result}};
    if (scope.cuda) completion.emplace("cuda_sha256",job.at("cuda_sha256"));
    if (op=="wfrows" && fs::is_directory(o.output/"data/session"))
        completion.emplace("session_sha256",Json(artifact_hash(o.output/"data/session")));
    for (const auto key:{"provider_sha256","checkpoint_sha256","precision_profile_sha256"})
        if (job.has(key)) completion.emplace(key,job.at(key));
    if (isolated && op!="cancel" && (code==0 || paused || (op=="wfrows" && failed_audit)))
        completion.emplace("products",Json(published_products(scope,o.output,key,request,result)));
    auto bytes=Json(std::move(completion)).dump();
    require(bytes.size()<(16U<<20),"completion exceeds receipt limit");
    return {std::move(bytes),code};
}
} // namespace wf::flow
