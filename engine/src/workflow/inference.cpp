#include "wf/inference.hpp"
#include "wf/arrays.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <csignal>
#include <fstream>
#include <spawn.h>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace wf::flow {
namespace {
namespace fs=std::filesystem;
using Object=Json::Object;
using Error=std::invalid_argument;

Json pinned(const Path& dir,const std::string& name) {
    return Json(Object{{"path",Json(name)},{"sha256",Json(file_hash(dir/name))}});
}

void launch(const Path& exe,const Path& checkpoint,const std::string& model,
            const std::string& device,const Path& dir,const RunOptions& options) {
    // No shell, PATH lookup or command from the request file. Keep stdout
    // exclusive to the CLI's JSON response, including for noisy providers.
    std::string args[]{exe.string(),model,device,checkpoint.string(),dir.string()};
    char* argv[]{args[0].data(),args[1].data(),args[2].data(),args[3].data(),args[4].data(),nullptr};
    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions)) throw Error("cannot initialize provider");
    pid_t pid{};
    int rc=posix_spawn_file_actions_adddup2(&actions,STDERR_FILENO,STDOUT_FILENO);
    if (!rc) rc=posix_spawn(&pid,exe.c_str(),&actions,nullptr,argv,environ);
    posix_spawn_file_actions_destroy(&actions);
    if (rc) throw Error("cannot execute inference provider");
    int status=0;
    bool interrupted=false;
    unsigned ticks=0;
    for (;;) {
        const auto child=waitpid(pid,&status,WNOHANG);
        if (child==pid) break;
        if (child<0 && errno!=EINTR) throw Error("cannot collect inference provider");
        if (!interrupted && options.stop && options.stop()) {
            interrupted=true;
            kill(pid,SIGTERM);
        }
        if (interrupted && ++ticks==100) kill(pid,SIGKILL);
        usleep(20000);
    }
    if (interrupted || !WIFEXITED(status) || WEXITSTATUS(status))
        throw Error("inference provider failed, no predictions published");
}
} // namespace

Json prepare_predictions(const Path& config,const Path& provider,const Path& checkpoint,
                         const std::string& model,const std::string& device,
                         const RunOptions& options,const Path& dir) {
    if (!provider.is_absolute() || !fs::is_regular_file(provider) || access(provider.c_str(),X_OK))
        throw Error("supply a trusted, executable absolute --provider path");
    if (model!="winding-surface" && model!="sd2" && model!="qual-v2")
        throw Error("expected winding-surface, sd2 or qual-v2");
    if (device!="cpu") {
        if (!device.starts_with("cuda:") || device.size()<6) throw Error("expected cpu or cuda:N");
        int index;
        const auto end=device.data()+device.size();
        auto parsed=std::from_chars(device.data()+5,end,index);
        if (parsed.ec!=std::errc{} || parsed.ptr!=end || index<0 || device!="cuda:"+std::to_string(index))
            throw Error("invalid CUDA device");
    }
    const auto exe=fs::canonical(provider), weights=fs::canonical(checkpoint);
    const auto provider_hash=file_hash(exe), weight_hash=file_hash(weights);
    const auto path=fs::canonical(config);
    const auto request=read_json(path);
    for (const auto& [key,value]:request.object())
        if (key!="schema" && key!="frame" && key!="calibration" && key!="grid" &&
            key!="sheet_step" && key!="ct" && key!="surface" && key!="solver")
            throw Error("unsupported inference input: "+key);
    const auto r=read_recipe(request,path.parent_path());
    if (!r.ct || !r.needs_solve() || !r.surface.cudss.empty() || !r.cuda_library.empty())
        throw Error("inference requires a calibrated CT recipe and offline CPU reconstruction");
    const auto rel=dir.lexically_relative(r.ct.path);
    if (rel.empty() || *rel.begin()!="..") throw Error("output inside CT source");
    if (model=="qual-v2" && r.solver.method=="schwarz")
        throw Error("Qual fibre constraints require a compatible solver");
    const auto ct=r.ct.read();
    if (ct.shape!=std::vector<std::size_t>(r.shape.begin(),r.shape.end()))
        throw Error("inference crop and grid differ");
    if (model!="winding-surface" && !ct.dtype.ends_with("u1"))
        throw Error("SD2 and Qual require calibrated uint8 CT");
    if (model=="qual-v2" && r.shape!=Shape{128,128,128})
        throw Error("Qual requires a 128 cubed window");
    save_array(dir/"ct.npy",ct,ct.dtype.ends_with("u1")?"|u1":"<f8");
    const auto crop_hash=file_hash(dir/"ct.npy");
    if (options.stop && options.stop()) throw Error("inference interrupted");
    launch(exe,weights,model,device,dir,options);
    if (file_hash(exe)!=provider_hash || file_hash(weights)!=weight_hash || file_hash(dir/"ct.npy")!=crop_hash)
        throw Error("inference input changed");
    confirm_sources(r);

    Object out=request.object();
    if (r.surface.level) out["ct"]=pinned(dir,"ct.npy");
    else out.erase("ct");
    Object files;
    auto member=[&](const std::string& name) {
        auto ref=pinned(dir,name);
        files.emplace(name,ref.at("sha256"));
        return ref;
    };
    if (model=="winding-surface") {
        out["winding"]=Json(Object{{"probability",member("surface_prob.npy")},
                                    {"normal",member("normal_xyz.npy")},{"phase",member("phase.npy")}});
    } else {
        out["presence"]=Json(Object{{"probability",member("presence.npy")}});
        if (model=="qual-v2")
            out["fibres"]=Json(Object{{"qual",member("qual.npy")},{"layout",Json(std::string("ZYX2"))}});
    }
    for (const auto& entry:fs::directory_iterator(dir)) {
        const auto name=entry.path().filename().string();
        if ((!files.contains(name) && name!="ct.npy") || !fs::is_regular_file(entry.symlink_status()) ||
            fs::hard_link_count(entry.path())!=1) throw Error("unexpected provider output");
    }
    const Json receipt(Object{{"schema",Json(std::string("sprezzatura-predictions-v1"))},
        {"provider_sha256",Json(provider_hash)},{"model",Json(model)},{"device",Json(device)},
        {"checkpoint_sha256",Json(weight_hash)},{"source_recipe_sha256",Json(r.digest)},
        {"calibration",request.at("calibration")},{"sheet_step",request.at("sheet_step")},
        {"ct_sha256",Json(crop_hash)},{"grid",request.at("grid")},{"frame",Json(r.frame)},
        {"predictions",Json(std::move(files))}});
    std::ofstream meta(dir/"PREDICTION.json");
    meta.exceptions(std::ios::failbit|std::ios::badbit);
    meta << receipt.dump() << '\n';
    meta.close();
    out["prediction_receipt"]=pinned(dir,"PREDICTION.json");
    return Json(std::move(out));
}
} // namespace wf::flow
