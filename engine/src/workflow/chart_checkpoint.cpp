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
std::string continue_export(const Path& config,const Path& output) {
    const auto hash=file_hash(config);
    const auto q=read_json(config);
    check(q.object().size()==5 && q.at("schema").str()=="sprezzatura-tile-recovery-v1","invalid tile recipe");
    const auto& sources=q.at("levels").array();
    const auto& tiles=q.at("tiles").array();
    check(!sources.empty() && sources.size()<=64 && !tiles.empty() && tiles.size()<=65536,"invalid recovery size");
    const auto& identity=q.at("identity_sha256").str();
    const auto& map=q.at("map_sha256").str();
    std::vector<Path> roots;
    for (const auto& item:sources) {
        const auto& name=item.str();
        check(!name.empty() && name.find('\0')==std::string::npos,"invalid level");
        auto path=std::filesystem::absolute(config).parent_path()/name;
        check(!fs::is_symlink(path),"symlinked level");
        path=fs::canonical(path);
        auto rel=fs::weakly_canonical(output).lexically_relative(path.parent_path());
        check(!rel.empty() && *rel.begin()=="..","output inside historical project");
        auto meta=local_file(path.parent_path(),"IDENTITY.json");
        verify_hash(meta,identity);
        verify_hash(local_file(path,"map.npz"),map);
        auto id=read_json(meta);
        const auto& ct=id.at("ct");
        check(!id.at("export_tifxyz").boolean() && ct.at("backend").str()=="vc_reader-zarr-v2-checked-v1" &&
              ct.at("sampler").str()=="vc_reader-float64-support-v1" && !ct.at("native_runtime").is_null()
              && ct.at("sampler_sha256").str().size()==64,"unsupported historical CT identity");
        roots.push_back(path);
    }
    transaction::Staging stage(fs::absolute(output).parent_path());
    auto copy=[](const Path& src,const Path& dst,const std::string& digest) {
        verify_hash(src,digest);
        check(fs::copy_file(src,dst),"tile copy failed");
        verify_hash(dst,digest);
        transaction::sync_path(dst);
    };
    copy(local_file(roots.front().parent_path(),"IDENTITY.json"),stage.path()/"IDENTITY.json",identity);
    copy(local_file(roots.front(),"map.npz"),stage.path()/"map.npz",map);
    fs::create_directory(stage.path()/"render");
    Json::Object receipts;
    Json grid;
    auto padded=[](std::size_t n) {
        check(n<=999999999,"invalid tile offset");
        auto s=std::to_string(n);
        return std::string(9-s.size(),'0')+s;
    };
    for (const auto& tile:tiles) {
        const auto& canvas=tile.at("canvas");
        auto index=tile.at("level_index").size_value();
        check(index<roots.size() && tile.object().size()==3,"invalid source index");
        auto row=canvas.at("row_offset").size_value(),col=canvas.at("column_offset").size_value();
        auto name="tile-"+padded(row)+"-"+padded(col);
        const auto& pin=tile.at("receipt_sha256").str();
        check(receipts.emplace(name,Json(pin)).second,"duplicate tile");
        auto dir=roots[index]/"render";
        check(!fs::is_symlink(dir),"symlinked render root");
        auto receipt=local_file(dir,name+"/TILE.json");
        verify_hash(receipt,pin);
        const auto record=read_json(receipt);
        check(record.at("directory").str()==name && record.at("canvas").dump()==canvas.dump() &&
              record.at("rendering").at("canvas").dump()==canvas.dump() &&
              record.at("tifxyz").object().empty(),"tile canvas or format mismatch");
        auto pitch=canvas.at("pitch").number();
        auto u=canvas.at("global_u0").number(),v=canvas.at("global_v_top").number();
        check(pitch>0 && canvas.at("width").size_value()>0 && canvas.at("height").size_value()>0 &&
              canvas.at("u0").number()==u+static_cast<double>(col)*pitch &&
              canvas.at("v_top").number()==v-static_cast<double>(row)*pitch,"invalid tile grid");
        Json key(Json::List{canvas.at("pitch"),canvas.at("global_u0"),canvas.at("global_v_top")});
        if (grid.is_null()) grid=key;
        check(grid.dump()==key.dump(),"inconsistent tile grid");
        const auto& files=record.at("files");
        check(files.has("image.png") && files.has("mask.png") && files.has("mapping.npz"),"incomplete tile");
        auto dest=stage.path()/"render"/name;
        fs::create_directory(dest);
        for (const auto& [file,sha]:files.object()) {
            check(file=="image.png" || file=="mask.png" || file=="mapping.npz" ||
                  (file.starts_with("source-tile-") && file.ends_with(".json") &&
                   file=="source-tile-"+sha.str()+".json" && sha.str().find_first_not_of("0123456789abcdef")==std::string::npos),
                  "unexpected tile payload");
            copy(local_file(dir,name+"/"+file),dest/file,sha.str());
        }
        copy(receipt,dest/"TILE.json",pin);
        transaction::sync_path(dest);
    }
    transaction::sync_path(stage.path()/"render");
    auto result=Json(Json::Object{{"schema",Json(std::string("sprezzatura-tile-recovery-result-v1"))},
        {"config_sha256",Json(hash)},{"identity_sha256",Json(identity)},{"map_sha256",Json(map)},
        {"receipts",Json(std::move(receipts))},{"coverage_verified",Json(false)},{"physical_acceptance",Json(false)}}).dump();
    transaction::save_json(stage.path()/"RECOVERY.json",result);
    verify_hash(config,hash);
    stage.publish(output);
    return result;
}
}
