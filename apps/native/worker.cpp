#include "event_limits.hpp"
#include "safe_io.hpp"
#include "system_error.hpp"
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
#include <set>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace wf::flow {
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
            "ct","mesh","tifxyz","field","mask","target","weights","observed",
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
                    const auto& name=(item.is_string() ? item : item.at("path")).str();
                    require(!name.empty(),"empty input path");
                    const auto path=inside(base/name);
                    tree(path,false);
                    if (key=="winding_manifest") {
                        const auto manifest=safe_io::read_confined_json(root,path,true);
                        for (const auto& member:manifest.at("tiles").array())
                            (void)safe_io::open_file_confined(root,inside(path.parent_path()/member.at("path").str()),true);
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
                                   "prepared build","prepared resume","prepared verify"};
        require(allowed.contains(name),"unsupported command");
        require((raw.size()-at)%2==0,"dangling argument");
        for (;at<raw.size();at+=2) {
            std::string flag=raw[at].str();
            if (prepared && flag=="--native-iterations") flag="--iterations";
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
    for (const char* file : {"RUN.json","SCROLL.json","SHEETS.json","PREPARE.json","VOLUME.json","receipt.json"}) {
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

} // namespace

std::pair<std::string,int> workflow_worker(const Path& root,const Path& assignment,
                                         const std::string& binary,const std::function<bool()>& stop) {
    const Scope queue(root);
    const auto file=queue.inside(queue.root/assignment);
    const auto assignment_bytes=safe_io::read_confined_bytes(queue.root,file,true,1048576);
    const auto digest=wf::sha256(assignment_bytes);
    const auto job=parse_json(assignment_bytes);
    static const Names keys{"schema","attempt_id","workspace","output_path","argv",
                            "binary_sha256","config_sha256","source_sha256","manifest_sha256","env","workspace_only","cuda_sha256"};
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
    if (job.has("cuda_sha256")) {
        require(isolated && (op=="run" || op=="verify" || op=="resume"),"invalid CUDA operation");
        scope.authorize_cuda(job,queue.root);
    }
    RunOptions o;
    o.binary_sha256=binary;
    o.output=scope.inside(work/job.at("output_path").str());
    require(o.output.parent_path()==work && o.output==scope.inside(work/cmd.take("--output")),
            "output must match one child of workspace");
    o.stop=[&]{return (stop && stop()) || present(work/"STOP");};
    const bool build=op=="run" || op=="prepared build" || op=="scroll merge";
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
        request=scope.config(config);
        scope.check_solver(request);
    } else require(!job.has("config_sha256"),"unexpected config digest");
    if (op=="scroll run") {
        source=scope.inside(config.parent_path()/request.at("source").str());
        require(safe_io::hash_confined_file(scope.root,source,true)==job.at("source_sha256").str(),
                "volume source digest mismatch");
        (void)scope.config(source);
    } else require(!job.has("source_sha256"),"unexpected volume source digest");
    if (op=="run" || op=="resume") {
        if (cmd.has("--until")) o.until=cmd.take("--until");
    }
    if (!verify_job && op!="cancel" && op!="scroll merge" && op!="scroll prepare") {
        const std::string key=sweeps ? "--sweeps" : "--iterations";
        if (cmd.has(key)) o.iterations=parse_json(cmd.take(key)).size_value();
    }
    if (op=="scroll solve" && cmd.has("--keep-sweeps")) {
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
        require(safe_io::hash_confined_file(scope.root,o.output/key,true)==job.at("manifest_sha256").str(),
                "workspace digest mismatch");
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
        Record(bool wanted,const std::string& command,const RunOptions& options) {
            if (!wanted) return;
            try {
                const auto log=events::log_path(options.output);
                if (log.empty()) return;
                events::open(log,command,options.binary_sha256,options.output,workflow_event_limits());
                open=true;
            } catch (const std::invalid_argument&) {
                throw;
            } catch (const std::exception& e) {
                std::cerr << "sprezzatura: " << e.what() << '\n';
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
    } record(op!="cancel" && !verify_job && op!="scroll verify","worker "+op,o);
    if (record.open) {
        const auto inner=o.stop;
        o.stop=[inner]{return inner() || events::stop_requested();};
    }
    try {
    if (op=="cancel") response=request_stop(scope,o.output);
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
    const auto code=paused ? 3 : op=="scroll verify" && !result.at("global_converged").boolean() ? 4 : 0;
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
    // Publish a fixed set of regular files, never paths supplied in the recipe.
    // Each hash travels in the result bound to the queue event.
    if (code==0 && job.has("workspace_only") && job.at("workspace_only").boolean() &&
        (op=="run" || op=="resume" || op=="verify")) {
        Object products;
        for (const auto* name : {"field/data/field.npy","prepare/data/observed.npy",
                                 "mesh/data/mesh.obj","flatten/data/uv.obj",
                                 "flatten/data/xyz.npy","flatten/data/mask.npy",
                                 "flatten/data/normals.npy"}) {
            const auto file=o.output/name;
            if (present(file))
                products.emplace(name,Json(safe_io::hash_confined_file(scope.root,file,true)));
        }
        completion.emplace("products",Json(std::move(products)));
    }
    return {Json(std::move(completion)).dump(),code};
}
} // namespace wf::flow
