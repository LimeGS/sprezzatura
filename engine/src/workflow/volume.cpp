#include "wf/volume.hpp"
#include "wf/events.hpp"
#include "wf/prepare_grid.hpp"
#include "wf/sheets.hpp"
#include "wf/winding_import.hpp"
#include "projection.hpp"
#include "wf/sweeps.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <set>

namespace wf::flow {
namespace {
namespace fs=std::filesystem;
using Object=Json::Object;
using transaction::require;

bool present(const Path& p) { return fs::exists(fs::symlink_status(p)); }
bool contains(const Path& parent,const Path& p) {
    auto rel=p.lexically_relative(parent);
    return !rel.empty() && *rel.begin()!="..";
}
Path separate(const Path& root,const Path& base,const std::string& name) {
    require(!name.empty() && name.find('\0')==std::string::npos,"invalid volume source");
    const auto path=fs::canonical(base/name);
    require(!contains(root,path) && !contains(path,root),"volume input or output overlaps");
    return path;
}

Json pin(const Json& spec,const Path& base,const Path& root) {
    if (!spec.is_string()) for (const auto& [key,value]:spec.object())
        require(key=="path" || key=="sha256","volume requires whole arrays");
    const auto path=separate(root,base,spec.is_string()?spec.str():spec.at("path").str());
    const auto hash=artifact_hash(path);
    if (!spec.is_string() && spec.has("sha256"))
        require(spec.at("sha256").str()==hash,"volume input checksum mismatch");
    return Json(Object{{"path",Json(path.string())},{"sha256",Json(hash)}});
}
void publish(const Path& dir,const char* name,const Json& value) {
    transaction::Staging stage(dir.parent_path());
    transaction::save_json(stage.path()/name,value.dump());
    stage.publish(dir);
}
Json record(const Path& dir,const char* name) {
    const auto p=dir/name;
    require(fs::is_directory(fs::symlink_status(dir)) && fs::is_regular_file(fs::symlink_status(p)) &&
            fs::hard_link_count(p)==1,"volume receipt missing or linked");
    return read_json(p);
}
std::string pause(const char* stage,bool sealed,const Json* solved=nullptr) {
    require(!sealed,"sealed volume contains an incomplete child");
    return R"({"status":"PAUSED","stage":)"+quote_json(stage)
        +(solved ? R"(,"solve_sweeps":)"+solved->at("sweeps").dump() : "")+"}";
}
void check_input_paths(const Json& j,const Path& base,const Path& root,Object& inputs) {
    static const std::set<std::string> sources{
        "ct","qual","support","target","weights","observed","validity","normal","probability","phase","embedding","feather",
        "fixed","initial","pairs","fibre_pairs","afv","geometry","reference","reference_weight","constraints","prediction_receipt","winding_manifest"
    };
    for (const auto& [key,v]:j.object()) {
        if (sources.contains(key) && !v.is_number()) {
            const auto descriptor=pin(v,base,root);
            inputs.emplace(descriptor.at("path").str(),descriptor.at("sha256"));
        } else if (v.is_object()) check_input_paths(v,base,root,inputs);
    }
}
} // namespace

std::string scroll_run(const Path& config,const RunOptions& options) {
    require(!options.keep_sweeps || *options.keep_sweeps>0,"must keep at least one sweep");
    require(options.output.has_filename() && options.output.filename()!="." &&
            options.output.filename()!=".." && options.binary_sha256.size()==64 && options.until.empty(),
            "expected a named volume directory and executable identity");
    const auto root=fs::canonical(fs::absolute(options.output).parent_path())/options.output.filename();
    const auto path=separate(root,fs::current_path(),config.string());
    const auto hash=file_hash(path);
    const auto doc=read_json(path);
    for (const auto& [key,value]:doc.object())
        require(key=="schema" || key=="source" || key=="ct" || key=="ct_grid" ||
                key=="surface" || key=="stitch","unknown volume option");
    require(doc.at("schema").str()=="sprezzatura-volume-v1","unsupported volume schema");
    const auto source=separate(root,path.parent_path(),doc.at("source").str());
    const auto src_hash=file_hash(source);
    const auto request=read_json(source);
    require(request.at("schema").str()=="sprezzatura-native-v1","expected a native grid recipe");
    const auto& surface=doc.at("surface");
    const bool batch=surface.has("levels");
    require(batch!=surface.has("level") && surface.has("slab_cells") &&
            surface.at("slab_cells").size_value()>0,"volume needs slab_cells and a level or levels");
    require(batch || !doc.has("stitch"),"stitch requires levels");
    Object sources;
    check_input_paths(request,source.parent_path(),root,sources);
    require(doc.has("ct") || request.has("ct"),"supply CT for volume sampling");
    const auto ct=doc.has("ct") ? pin(doc.at("ct"),path.parent_path(),root) :
                                 pin(request.at("ct"),source.parent_path(),root);
    const bool shared=request.has("ct") && (!doc.has("ct") ||
        pin(request.at("ct"),source.parent_path(),root).at("path").str()==ct.at("path").str());
    std::optional<Json> explicit_target;
    if (surface.has("target")) {
        explicit_target=pin(surface.at("target"),path.parent_path(),root);
        sources.emplace(explicit_target->at("path").str(),explicit_target->at("sha256"));
    }
    auto preview_doc=doc.object();
    if (explicit_target) {
        auto surf=surface.object();
        surf["target"]=*explicit_target;
        preview_doc["surface"]=Json(std::move(surf));
    }
    auto preview=projection::preview(request,Json(std::move(preview_doc)),ct.at("path").str(),shared);
    const auto& winding=request.has("observations") && request.has("fibres") ? request.at("fibres") : request;
    if (winding.has("winding_manifest")) {
        const auto& spec=winding.at("winding_manifest");
        const auto manifest=separate(root,source.parent_path(),spec.is_string()?spec.str():spec.at("path").str());
        index_winding(preview,manifest);
    }
    // Pin all projection inputs, including the caller-selected cuDSS library,
    // before the first sweep. A paused solve may resume in another process.
    for (const auto& [member,digest]:preview.inputs) {
        require(!contains(root,member),"volume input overlaps output");
        const auto [it,inserted]=sources.emplace(member.string(),Json(digest));
        require(inserted || it->second.str()==digest,"volume input changed");
    }
    const Json identity(Object{
        {"schema",Json(std::string("sprezzatura-volume-run-v1"))},
        {"config",Json(path.string())},{"config_sha256",Json(hash)},
        {"source",Json(source.string())},{"source_sha256",Json(src_hash)},
        {"ct",ct},{"inputs",Json(sources)},{"executable_sha256",Json(options.binary_sha256)}
    });
    if (!present(root)) publish(root,"VOLUME.json",identity);
    transaction::Lease lock(root,false);
    require(record(root,"VOLUME.json").dump()==identity.dump(),"volume identity changed");
    const auto final=root/"complete";
    const bool sealed=present(final);
    events::log_info("scroll.run", "starting volume scroll pipeline",
                     R"({"prepared":)" + std::string(request.has("observations") ? "true" : "false") +
                     R"(,"batch_levels":)" + std::string(batch ? "true" : "false") +
                     R"(,"sealed":)" + std::string(sealed ? "true" : "false") + "}");
    const auto saved=sealed ? record(final,"receipt.json") : Json{};
    const bool prepared=request.has("observations");
    const auto products=root/"products",inputs=root/"surface_input";
    const auto solver=root/"solve",prep=root/"prepare";
    for (const auto& child:{products,inputs,solver,prep})
        if (present(child)) require(fs::is_directory(fs::symlink_status(child)),"invalid volume directory");
    if (prepared) require(!present(prep),"unexpected preparation");
    if (sealed || present(products)) require(present(inputs),"missing volume surface recipe");
    if (sealed || present(inputs)) require(present(solver/"complete"),"missing global solution");
    if (!prepared && (sealed || present(solver))) require(present(prep/"complete"),"missing observation grid");
    auto child=options;
    child.keep_sweeps.reset();
    child.stop=[&]{return (options.stop && options.stop()) || present(root/"STOP");};
    auto solve_config=source;
    Json prep_digest;
    if (!prepared) {
        child.output=prep;
        child.iterations.reset();
        if (parse_json(scroll_prepare(source,child)).at("status").str()!="COMPLETE")
            return pause("prepare",sealed);
        solve_config=prep/"complete/solve.json";
        prep_digest=Json(file_hash(prep/"complete/receipt.json"));
        if (sealed) require(saved.at("preparation_sha256").str()==prep_digest.str(),
                            "preparation receipt changed");
    }
    const auto solve_hash=file_hash(solve_config);
    child.output=solver;
    child.iterations=options.iterations;
    child.keep_sweeps=options.keep_sweeps;
    const auto solved=parse_json(scroll_solve(solve_config,child));
    child.keep_sweeps.reset();
    if (solved.at("status").str()!="COMPLETE") return pause("solve",sealed,&solved);
    require(solved.at("global_converged").boolean(),"volume requires global convergence");
    const auto solution_hash=file_hash(solver/"complete/receipt.json");
    const auto field=solver/solved.at("field").str();
    require(contains(solver,fs::canonical(field)) && file_hash(field)==solved.at("field_sha256").str(),
            "unexpected solved volume field");
    const auto data=read_json(solve_config);
    const auto mask_path=pin(data.at("observations").at("observed"),solve_config.parent_path(),products);
    std::optional<Json> target_path;
    if (surface.has("min_target_cosine") && !surface.has("target"))
        target_path=pin(data.at("observations").at("target"),solve_config.parent_path(),products);
    if (prepared) {
        require(sources.at(mask_path.at("path").str()).str()==mask_path.at("sha256").str(),
                "mask changed after global solve");
        if (target_path)
            require(sources.at(target_path->at("path").str()).str()==target_path->at("sha256").str(),
                    "target changed after global solve");
    }
    Object recipe;
    for (const auto* k:{"schema","frame","calibration","sheet_step","grid"}) {
        require(request.at(k).dump()==data.at(k).dump(),"prepared grid changed");
        recipe.emplace(k,request.at(k));
    }
    recipe["field"]=Json(Object{{"path",Json(field.string())},{"sha256",solved.at("field_sha256")}});
    recipe["mask"]=mask_path;
    recipe["ct"]=ct;
    if (target_path || explicit_target) {
        auto surf=surface.object();
        surf["target"]=target_path ? *target_path : *explicit_target;
        recipe["surface"]=Json(std::move(surf));
    } else recipe["surface"]=surface;
    for (const auto* key:{"ct_grid","stitch"}) if (doc.has(key)) recipe[key]=doc.at(key);
    const Json document(std::move(recipe));
    if (!present(inputs)) publish(inputs,"recipe.json",document);
    require(record(inputs,"recipe.json").dump()==document.dump(),"volume product recipe changed");
    child.output=products;
    child.iterations.reset();
    Json result;
    if (sealed) require(batch ? present(products/"complete") :
                       (present(products/"render") && present(products/"RUN.json")),
                       "missing volume product");
    if (batch) result=parse_json(run_sheets(inputs/"recipe.json",child));
    else {
        const auto r=read_recipe(document,inputs);
        if (!present(products)) result=parse_json(run(r,child));
        else {
            require(record(products,"RUN.json").at("recipe_sha256").str()==r.digest,
                    "volume product workspace changed");
            result=parse_json(sealed ? verify(child) : resume(child));
        }
    }
    if (result.at("status").str()!="COMPLETE") return pause("products",sealed,&solved);
    for (const auto& [name,digest]:sources)
        require(artifact_hash(name)==digest.str(),"volume source changed");
    require(file_hash(path)==hash && file_hash(source)==src_hash && file_hash(solve_config)==solve_hash &&
            file_hash(solver/"complete/receipt.json")==solution_hash &&
            (prepared || file_hash(prep/"complete/receipt.json")==prep_digest.str()) &&
            file_hash(field)==solved.at("field_sha256").str() &&
            artifact_hash(mask_path.at("path").str())==mask_path.at("sha256").str() &&
            (!target_path || artifact_hash(target_path->at("path").str())==target_path->at("sha256").str()) &&
            artifact_hash(ct.at("path").str())==ct.at("sha256").str(),"volume inputs changed");
    const Json report(Object{
        {"schema",Json(std::string("sprezzatura-volume-receipt-v1"))},
        {"status",Json(std::string("COMPLETE"))},{"physical_review",Json(std::string("unassessed"))},
        {"manifest_sha256",Json(file_hash(root/"VOLUME.json"))},
        {"global_converged",Json(true)},{"relative",solved.at("relative")},
        {"field_sha256",solved.at("field_sha256")},
        {"pair_rows",solved.at("pair_rows")},{"stencil_rows",solved.at("stencil_rows")},
        {"preparation_sha256",prep_digest},{"solution_sha256",Json(solution_hash)},
        {"recipe_sha256",Json(file_hash(inputs/"recipe.json"))},
        {"product_sha256",batch ? Json(file_hash(products/"complete/receipt.json")) : result.at("receipt_sha256")}
    });
    if (sealed) require(saved.dump()==report.dump(),"volume receipt mismatch");
    else publish(final,"receipt.json",report);
    auto summary=report.object();
    summary["solve_sweeps"]=solved.at("sweeps");
    return Json(std::move(summary)).dump();
}
} // namespace wf::flow
