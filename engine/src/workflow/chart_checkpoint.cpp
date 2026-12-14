#include "wf/chart_checkpoint.hpp"
#include "wf/mesh.hpp"
#include "wf/pipeline.hpp"
#include "transactions.hpp"
#include <cmath>
#include <stdexcept>

namespace wf::flow {
namespace {
namespace fs=std::filesystem;
void check(bool ok,const char* why) {
    if (!ok) throw std::invalid_argument(why);
}
Path local_file(const Path& base,const std::string& name) {
    const Path relative(name);
    check(!relative.empty() && relative.is_relative() && name.find('\0')==std::string::npos,
          "expected relative checkpoint path");
    auto path=base;
    for (const auto& part:relative) {
        check(part!=".." && part!="." && !part.empty(),"unsafe checkpoint path");
        path/=part;
        check(!fs::is_symlink(path),"symbolic link in checkpoint");
    }
    check(fs::is_regular_file(path),"missing checkpoint input");
    return path;
}
void verify_hash(const Path& file,const std::string& expected) {
    check(file_hash(file)==expected,"checkpoint digest mismatch");
}
}
ChartCheckpoint load_checkpoint(const Path& source,const Path& original,
                                const std::string& identity_hash,const std::string& latest_hash) {
    check(!std::filesystem::is_symlink(source) && !std::filesystem::is_symlink(original),"symlink input");
    const auto latest=local_file(source,"LATEST.json"),identity=local_file(source,"IDENTITY.json");
    verify_hash(identity,identity_hash);
    verify_hash(latest,latest_hash);
    auto record=read_json(latest);
    auto meta=read_json(identity);
    check(record.at("identity").dump()==meta.dump(),"checkpoint identity mismatch");
    check(meta.at("energy").str()=="symmetric_dirichlet","unsupported checkpoint energy");
    auto iterations=record.at("iterations").size_value();
    auto energy=record.at("energy").number();
    check(iterations>0 && iterations<=200 && energy>0 && std::isfinite(energy) &&
          record.at("converged").is_bool(),"invalid checkpoint state");
    const auto& name=record.at("obj").str();
    const auto obj=local_file(source,name);
    const auto durable=local_file(source,(Path(name).parent_path()/"CHECKPOINT.json").string());
    check(read_json(durable).dump()==record.dump(),"checkpoint batch mismatch");
    if (meta.has("import_sha256"))
        verify_hash(local_file(source,"IMPORTED.json"),meta.at("import_sha256").str());
    const auto& expected=meta.at("source_obj_sha256").str();
    const auto& payload=record.at("obj_sha256").str();
    verify_hash(original,expected);
    verify_hash(obj,payload);
    auto mesh=read_obj(obj);
    const auto reference=read_obj(original);
    check(mesh.vertices==reference.vertices && mesh.faces==reference.faces,"checkpoint geometry mismatch");
    check_chart(mesh,false);
    verify_hash(original,expected);
    verify_hash(obj,payload);
    verify_hash(identity,identity_hash);
    verify_hash(latest,latest_hash);
    check(read_json(durable).dump()==record.dump(),"checkpoint batch changed");
    return {std::move(mesh),std::move(record)};
}
std::string import_checkpoint(const Path& config,const Path& output) {
    auto digest=file_hash(config);
    auto q=read_json(config);
    check(q.object().size()==5 && q.at("schema").str()=="sprezzatura-chart-recovery-v1","invalid checkpoint recipe");
    const auto base=std::filesystem::absolute(config).parent_path();
    const auto& root=q.at("source").str();
    check(!root.empty() && root.find('\0')==std::string::npos,"invalid checkpoint source");
    const auto source=base/root;
    const auto original=local_file(base,q.at("original").str());
    const auto& identity=q.at("identity_sha256").str();
    const auto& latest=q.at("latest_sha256").str();
    auto relative=std::filesystem::weakly_canonical(output).lexically_relative(std::filesystem::canonical(source));
    check(!relative.empty() && *relative.begin()=="..","output inside checkpoint");
    auto checkpoint=load_checkpoint(source,original,identity,latest);
    transaction::Staging stage(std::filesystem::absolute(output).parent_path());
    auto path=stage.path()/"mesh.obj";
    write_obj(path,checkpoint.mesh);
    auto restored=read_obj(path);
    check(restored.uv==checkpoint.mesh.uv && restored.vertices==checkpoint.mesh.vertices &&
          restored.faces==checkpoint.mesh.faces,"checkpoint lost precision");
    const auto text=Json(Json::Object{
        {"schema",Json(std::string("sprezzatura-chart-recovered-v1"))},
        {"config_sha256",Json(digest)},{"identity_sha256",Json(identity)},{"latest_sha256",Json(latest)},
        {"mesh_sha256",Json(file_hash(path))},{"source_iterations",checkpoint.record.at("iterations")},
        {"resume_kind",Json(std::string("existing_uv"))},{"physical_acceptance",Json(false)}
    }).dump();
    transaction::save_json(stage.path()/"RECOVERY.json",text);
    verify_hash(config,digest);
    verify_hash(source/"LATEST.json",latest);
    stage.publish(output);
    return text;
}
}
