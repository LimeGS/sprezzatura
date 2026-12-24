#include "worker.hpp"
#include "safe_io.hpp"
#include "transactions.hpp"
#include "wf/arrays.hpp"
#include "wf/mesh.hpp"
#include "wf/orientation.hpp"
#include "wf/patches.hpp"
#include "wf/pipeline.hpp"
#include "wf/predicates.hpp"

#include <charconv>
#include <cmath>
#include <stdexcept>

namespace wf::flow {
namespace {
void check(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(message);
}
Json count(std::size_t value) { return Json(Json::Number{std::to_string(value)}); }
Json real(double value) {
    char text[64];
    const auto end = std::to_chars(text, text+sizeof text, value);
    check(std::isfinite(value) && end.ec == std::errc{}, "invalid geometry result");
    return Json(Json::Number{std::string(text, end.ptr)});
}
Json::Object orient(const Json& recipe, const Path& base, const Path& out) {
    check(recipe.at("schema").str()=="grid-orientation-v1", "invalid grid orientation recipe");
    for (const auto& [key,value]:recipe.object())
        check(key=="schema" || key=="grid" || key=="spiral_outward_sense" || key=="z_direction_is_top_to_bottom" ||
              key=="left_handed_coordinates" || key=="column_ranges", "unknown grid orientation option");
    const auto& sense=recipe.at("spiral_outward_sense").str();
    auto flag=[&](const char* key)->std::optional<bool> {
        if (!recipe.has(key) || recipe.at(key).is_null()) return {};
        return recipe.at(key).boolean();
    };
    const auto top=flag("z_direction_is_top_to_bottom");
    const auto layout=GridLayout::catalog(sense,top);
    const auto grid=layout.apply(load_array(base/recipe.at("grid").str()));
    std::vector<ColumnRange> ranges;
    if (recipe.has("column_ranges")) for (const auto& item:recipe.at("column_ranges").array()) {
        const auto& pair=item.array();
        check(pair.size()==2,"expected a column interval");
        ranges.push_back({pair[0].size_value(),pair[1].size_value()});
    }
    Json::List mapped;
    for (auto [a,b]:layout.column_ranges(ranges,grid.shape[1]))
        mapped.emplace_back(Json::List{count(a),count(b)});
    auto dtype=grid.dtype;
    if (dtype.starts_with('>')) dtype[0]='<';
    if (dtype=="<f2") dtype="<f4";
    save_array(out/"grid.npy",grid,dtype);
    return {{"grid_orientation",orientation_metadata(sense,top,flag("left_handed_coordinates"))},
            {"column_ranges",Json(std::move(mapped))},{"grid_sha256",Json(file_hash(out/"grid.npy"))}};
}
Json::Object predicates(const Json& recipe, const Path& base, const Path& out) {
    check(recipe.at("schema").str()=="predicates-v1" && recipe.object().size()==3, "invalid predicate recipe");
    const auto& mode=recipe.at("mode").str();
    check(mode=="coverage" || mode=="orientation" || mode=="contact", "unknown predicate mode");
    const auto path=base/recipe.at("rows").str();
    const auto shape=array_shape(path);
    check(shape.size()==2 && shape[1]==24 && shape[0]>=1 && shape[0]<=65536, "expected 1..65536 rows by 24");
    const auto rows=load_array(path);
    check(rows.shape==shape, "predicate shape changed");
    const auto codes=classify_predicates(mode=="coverage" ? Predicate::coverage :
        mode=="contact" ? Predicate::contact : Predicate::orientation, rows.data);
    save_array(out/"codes.npy", Array{{codes.size()},std::vector<double>(codes.begin(),codes.end())}, "|i1");
    return {{"mode",Json(mode)},{"rows",count(codes.size())},{"codes_sha256",Json(file_hash(out/"codes.npy"))}};
}
Json::Object patches(const Json& recipe, const Path& base, const Path& out) {
    const bool scaled=recipe.has("world_unit_um");
    check(recipe.at("schema").str()=="patch-assembly-v1" && recipe.object().size()==(scaled ? 3u : 2u),
          "invalid patch recipe");
    const auto scale=scaled ? recipe.at("world_unit_um").number() : 1.;
    check(scale>0 && std::isfinite(scale), "invalid world unit");
    std::vector<PatchChart> charts;
    for (const auto& entry:recipe.at("charts").array()) {
        check(entry.object().size()==2 && charts.size()<256, "invalid patch chart");
        auto& chart=charts.emplace_back();
        chart.mesh=read_obj(base/entry.at("mesh").str());
        for (const auto& id:entry.at("source_ids").array()) chart.source_ids.push_back(id.size_value());
    }
    auto result=assemble_patches(charts,scale);
    Json::List fits, links;
    for (const auto& link:result.seams.links) {
        Json::List pairs;
        for (const auto& pair:link.vertices) pairs.emplace_back(Json::List{count(pair[0]),count(pair[1])});
        links.emplace_back(Json::Object{{"i",count(link.i)},{"j",count(link.j)},{"length",real(link.length)},
                                        {"vertices",Json(std::move(pairs))}});
    }
    for (std::size_t i=0;i<result.registrations.size();++i) {
        const auto& fit=result.registrations[i];
        Json::Object poses;
        for (const auto& [index,p]:fit.poses)
            poses.emplace(std::to_string(index),Json(Json::List{real(p[0]),real(p[1]),real(p[2])}));
        const auto& shift=result.translations[i];
        fits.emplace_back(Json::Object{{"poses",Json(std::move(poses))},{"initial_cost",real(fit.initial_cost)},
            {"cost",real(fit.cost)},{"iterations",count(fit.iterations)},{"converged",Json(fit.converged)},
            {"translation",Json(Json::List{real(shift[0]),real(shift[1])})}});
    }
    transaction::save_json(out/"assembly.json",Json(Json::Object{
        {"links",Json(std::move(links))},{"registrations",Json(std::move(fits))}}).dump());
    for (std::size_t i=0;i<charts.size();++i) {
        charts[i].mesh.uv=std::move(result.uv[i]);
        write_obj(out/("chart-"+std::to_string(i)+".obj"), charts[i].mesh);
    }
    return {{"charts",count(charts.size())},{"components",count(result.registrations.size())},
            {"shared_edges",count(result.seams.shared_edges)},{"unmatched_edges",count(result.seams.unmatched_edges)},
            {"ambiguous_edges",count(result.seams.ambiguous_edges)}};
}

Shape zyx(const Json& value) {
    const auto& a=value.array();
    check(a.size()==3,"expected a ZYX triple");
    return {a[0].size_value(),a[1].size_value(),a[2].size_value()};
}
Vec xyz(const Json& value) {
    const auto& a=value.array();
    check(a.size()==3,"expected an XYZ triple");
    return {a[0].number(),a[1].number(),a[2].number()};
}
Json coordinates(const Vec& v) {
    return Json(Json::List{real(v[0]),real(v[1]),real(v[2])});
}
std::vector<std::string> labels(const Json& value) {
    std::vector<std::string> result;
    for (const auto& label:value.array()) result.push_back(label.str());
    return result;
}

Json::Object orientation_job(const std::string& op,const Json& r,const Path& base,const Path& out) {
    check(r.at("schema").str()==op+"-v1","invalid geometry schema");
    std::size_t fields=1;
    for (const auto& field:project_files().at(op).at("geometry").array()) {
        auto key=field.str();
        const bool optional=key.ends_with('?');
        if (optional) key.pop_back();
        if (r.has(key)) ++fields;
        else check(optional,"missing geometry option");
    }
    check(r.object().size()==fields,"unexpected geometry option");
    const auto root=std::filesystem::canonical(base);
    const auto input=[&](const Json& value) {
        const auto& name=value.str();
        const Path path(name);
        check(!name.empty() && path.is_relative() && name.find('\0')==name.npos &&
              name.find("//")==name.npos,"expected relative geometry input");
        for (const auto& part:path)
            check(!part.empty() && part!="." && part!="..","invalid geometry input");
        const auto relative=out.lexically_relative(root/path);
        check(!relative.empty() && *relative.begin()=="..","geometry output inside input");
        safe_io::walk_confined_tree(root,root/path,true,{});
        return root/path;
    };
    const auto frame=[&] { return Geometry{xyz(r.at("origin_xyz")),xyz(r.at("spacing_xyz"))}; };
    if (op=="micrometre-mesh") {
        PhysicalMesh source{read_obj(input(r.at("mesh"))),frame(),{}};
        for (const auto& point:r.at("umbilicus").array()) source.umbilicus.push_back(xyz(point));
        auto converted=micrometre_mesh(std::move(source),r.at("voxel_um").number());
        write_obj(out/"mesh.obj",converted.mesh);
        Json::List axis;
        for (const auto& point:converted.umbilicus) axis.push_back(coordinates(point));
        transaction::save_json(out/"geometry.json",Json(Json::Object{
            {"origin_xyz",coordinates(converted.geometry.origin)},{"spacing_xyz",coordinates(converted.geometry.spacing)},
            {"umbilicus",Json(std::move(axis))}}).dump());
        return {{"mesh_sha256",Json(file_hash(out/"mesh.obj"))},{"geometry_sha256",Json(file_hash(out/"geometry.json"))}};
    }
    if (op=="mesh-ct-chunks") {
        const auto chunks=mesh_ct_chunks(read_obj(input(r.at("mesh"))),frame(),zyx(r.at("shape_zyx")),
                                        zyx(r.at("chunk_zyx")),r.has("margin") ? r.at("margin").size_value() : 1);
        Array rows{{chunks.size(),3},{}};
        rows.data.reserve(3*chunks.size());
        for (auto chunk:chunks) for (auto i:chunk) rows.data.push_back(static_cast<double>(i));
        save_array(out/"chunks.npy",rows,"<u8");
        return {{"chunks",count(chunks.size())},{"chunks_sha256",Json(file_hash(out/"chunks.npy"))}};
    }
    if (op=="choose-human-seed") {
        const auto seed=choose_human_seed(load_array(input(r.at("xyz"))),frame(),zyx(r.at("shape_zyx")));
        save_array(out/"excluded.npy",seed.excluded,"|b1");
        return {{"row_column",Json(Json::List{count(seed.row_column[0]),count(seed.row_column[1])})},
                {"xyz",coordinates(seed.xyz)},{"center",coordinates(seed.center)},
                {"excluded_sha256",Json(file_hash(out/"excluded.npy"))}};
    }
    if (op=="save-cuts") {
        std::vector<std::size_t> owners;
        for (const auto& owner:r.at("owners").array()) owners.push_back(owner.size_value());
        const auto edges=save_cuts(read_obj(input(r.at("mesh"))),owners,labels(r.at("directories")),out/"cuts");
        return {{"edges",count(edges)},{"cuts_sha256",Json(file_hash(out/"cuts/CUTS.json"))}};
    }
    if (op=="materialize-predictions") {
        std::vector<ProbabilityTile> tiles;
        std::size_t remaining=32U<<20;
        for (const auto& tile:r.at("tiles").array()) {
            check(tile.object().size()==3,"unexpected prediction tile option");
            const auto support=input(tile.at("support")),probabilities=input(tile.at("probabilities"));
            auto dims=array_shape(support);
            check(dims.size()==3,"expected ZYX support");
            std::size_t n=1;
            for (auto d:dims) {
                check(d && d<=remaining/n,"prediction tiles exceed volume limit");
                n*=d;
            }
            remaining-=n;
            dims.push_back(2);
            check(array_shape(probabilities)==dims,"expected ZYX2 probabilities");
            tiles.push_back({zyx(tile.at("offset_zyx")),load_array(probabilities),load_array(support)});
        }
        materialize_predictions(tiles,zyx(r.at("shape_zyx")),out/"maps");
        return read_json(out/"maps/PROBABILITIES.json").object();
    }
    if (op=="mesh-store") {
        MeshStore store;
        const auto& tiles=r.at("tiles").array();
        check(!tiles.empty(),"empty mesh store");
        for (const auto& tile:tiles) {
            check(tile.object().size()==2,"unexpected mesh tile option");
            store.add(read_obj(input(tile.at("mesh"))),labels(tile.at("keys")));
        }
        return {{"receipt_sha256",Json(store.finish(out/"store"))}};
    }
    if (op=="stream-triangles") {
        const auto dir=out/"batches";
        std::filesystem::create_directory(dir);
        Json::List hashes;
        std::size_t faces=0;
        const auto& digest=r.at("receipt_sha256").str();
        stream_triangles(input(r.at("store")),digest,r.at("batch").size_value(),[&](const Array& block) {
            check(hashes.size()<65536,"too many triangle batches; increase batch size");
            const auto path=dir/(std::to_string(hashes.size())+".npy");
            save_array(path,block);
            hashes.emplace_back(file_hash(path));
            faces+=block.shape[0];
        });
        const auto batches=hashes.size();
        transaction::save_json(dir/"BATCHES.json",Json(Json::Object{
            {"schema",Json(std::string("triangle-batches-v1"))},{"receipt_sha256",Json(digest)},
            {"faces",count(faces)},{"sha256",Json(std::move(hashes))}}).dump());
        return {{"faces",count(faces)},{"batches",count(batches)},{"batches_sha256",Json(file_hash(dir/"BATCHES.json"))}};
    }
    check(op=="build-ranges" || op=="query-ranges","unknown geometry operation");
    const auto field=input(r.at("field")),mask=r.has("mask") ? input(r.at("mask")) : Path{};
    if (op=="build-ranges")
        return {{"receipt_sha256",Json(build_ranges(field,mask,zyx(r.at("chunk_zyx")),out/"index"))}};
    const auto ranges=load_ranges(input(r.at("index")),r.at("receipt_sha256").str(),field,mask);
    const auto lo=zyx(r.at("lower_zyx")),hi=zyx(r.at("upper_zyx"));
    const auto bounds=ranges.tile_bounds(lo,hi);
    ranges.validate_region(field,mask,lo,hi);
    return {{"bounds",bounds ? Json(Json::List{real((*bounds)[0]),real((*bounds)[1])}) : Json()},
            {"field_sha256",Json(ranges.field_hash)},{"mask_sha256",Json(ranges.mask_hash)}};
}
} // namespace

bool geometry_operation(const std::string& op) {
    return op=="classify-predicates" || op=="orient-grid" || op=="assemble-patches" || op=="scroll site" ||
           (project_files().has(op) && project_files().at(op).has("geometry"));
}

std::string evaluate_geometry(const std::string& op,const Json& recipe,const Path& base,const Path& output,bool project) {
    transaction::Staging stage(output.parent_path());
    Json::Object summary;
    if (op=="classify-predicates") summary=predicates(recipe,base,stage.path());
    else if (op=="orient-grid") summary=orient(recipe,base,stage.path());
    else if (op=="assemble-patches") summary=patches(recipe,base,stage.path());
    else if (project_files().has(op)) {
        const auto data=project ? stage.path()/"data" : stage.path();
        if (project) std::filesystem::create_directory(data);
        summary=orientation_job(op,recipe,base,data);
    }
    else {
        check(op=="scroll site" && recipe.at("schema").str()=="scroll-site-v1" && recipe.object().size()==3,
              "invalid scroll site recipe");
        summary=parse_json(scroll_site(base/recipe.at("renders").str(),stage.path()/"site",recipe.at("title").str())).object();
    }
    summary.emplace("operation",Json(op));
    const auto response=Json(std::move(summary)).dump();
    transaction::save_json(stage.path()/"EVALUATION.json",response);
    stage.publish(output);
    return response;
}
} // namespace wf::flow
