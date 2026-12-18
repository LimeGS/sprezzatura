#include "quality.hpp"

#include <charconv>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace fq {
namespace {
Json scaled(const Json& value, double factor) {
    return value.is_null() ? Json{} : number(value.number()/1000/factor);
}
double sig(double v) {
    char buf[64];
    auto end = std::to_chars(buf,buf+sizeof buf,v,std::chars_format::general,2);
    std::from_chars(buf,end.ptr,v);
    return v;
}
const Json& metric(const Row& row, const char* group, const char* key) {
    static const Json missing;
    auto it = row.find(group);
    return it == row.end() ? missing : it->second.at(key);
}
std::array<double,8> key(const Row& row, bool have_refs, bool need_jumps) {
    auto get = [&](const char* group, const char* name) {
        const auto& v = metric(row,group,name);
        return v.is_null() ? 0.0 : v.number();
    };
    const auto& sheet = metric(row,"sheet","sheet_jumps_per_m");
    const auto& jumps = sheet.is_null() ? metric(row,"consensus","consensus_jumps_per_m") : sheet;
    const double cov = get("reference","coverage");
    const double length = get("geometry","total_length_mm");
    if (!get("geometry","curves") || (have_refs && !cov) || (need_jumps && jumps.is_null()))
        return {1, INFINITY, INFINITY, INFINITY, INFINITY, 0, -cov, -length};
    return {0, jumps.is_null() ? 0 : sig(jumps.number()),
            std::floor(get("sheet","drift_wraps_per_cm")/0.25),
            sig(get("reference","reference_switches_per_m")), sig(get("reference","restarts_per_mm_reference")),
            -sig(get(row.contains("matched") ? "matched" : "reference","same_chain_continuity")),
            -sig(cov), -sig(length)};
}
std::string fmt(const Json& v) {
    if (v.is_null()) return "–";
    std::ostringstream out;
    out << std::setprecision(3) << v.number();
    return out.str();
}
} // namespace

Row evaluate(const Tracers& tracers, double voxel_um, const Curves* refs,
             const Label& label, std::string label_name, double spacing,
             RefParams rp, SheetParams sp, size_t workers) {
    require(voxel_um > 0 && std::isfinite(voxel_um), "expected positive finite voxel size");
    const bool reference = refs && !refs->empty();
    auto labelled = [&](const Curves& curves) {
        Row r = score_labelled(curves,label,sp);
        r["sheet_jumps_per_m"] = scaled(r.at("sheet_jumps_per_1000_vox"),voxel_um*1e-6);
        return r;
    };
    auto consensus = [&](const Curves& curves, size_t count) {
        Row r = consensus_shift(curves,{spacing},count);
        r["consensus_jumps_per_m"] = scaled(r.at("consensus_jumps_per_1000_vox"),voxel_um*1e-6);
        return Json(std::move(r));
    };
    std::map<std::string,Row> rows;
    Json::List ranking;
    double target = INFINITY;
    for (const auto& [name,curves] : tracers) {
        require(!rows.contains(name),"duplicate tracer: "+name);
        ranking.emplace_back(name);
        auto& row = rows[name];
        row["geometry"] = Json(geometry(curves,voxel_um));
        if (label) {
            auto s = labelled(curves);
            s["labelling"] = Json(label_name);
            s["drift_wraps_per_cm"] = scaled(s.at("drift_wraps_per_1000_vox"),voxel_um*1e-4);
            row["sheet"] = Json(std::move(s));
        }
        if (spacing) row["consensus"] = consensus(curves,workers);
        if (reference) {
            Row r = score(*refs,curves,rp);
            target = std::min(target,r.at("coverage").number());
            r["reference_switches_per_m"] = scaled(r.at("reference_switches_per_1000_vox"),voxel_um*1e-6);
            auto& restarts = r.at("restarts_per_1000_vox_reference");
            r["restarts_per_mm_reference"] = restarts.is_null() ? Json{} : number(restarts.number()/voxel_um);
            row["reference"] = Json(std::move(r));
        }
    }
    if (reference && tracers.size() > 1) for (const auto& [name,curves] : tracers) {
        auto prefix = matched_prefix(*refs,curves,target,rp);
        auto m = score(*refs,prefix,rp);
        rows[name]["matched"] = Json(Row{{"target_coverage",number(target)}, {"coverage",m.at("coverage")},
            {"curves_kept",number(prefix.size())}, {"same_chain_continuity",m.at("same_chain_continuity")},
            {"reference_switches_per_m",scaled(m.at("reference_switches_per_1000_vox"),voxel_um*1e-6)}});
    }
    auto rank = [&](const Json& name) { return key(rows.at(name.str()),refs,label || spacing); };
    std::stable_sort(ranking.begin(),ranking.end(),[&](auto& a, auto& b){ return rank(a) < rank(b); });
    Row output;
    for (auto& [name,row] : rows) output[name] = Json(std::move(row));
    Row params{
        {"reference",Json(Row{{"radius",number(rp.radius)},{"margin",number(rp.margin)},{"support",number(rp.support)},
                              {"restart",number(rp.restart)},{"step",number(rp.step)}})},
        {"sheet",Json(Row{{"step",number(sp.step)},{"window",number(sp.window)},{"threshold",number(sp.threshold)},
                          {"drift_min_length",number(sp.drift_min_length)}})},
        {"sheet_spacing_vox",spacing ? number(spacing) : Json{}}};
    return {{"labelling_floor_on_reference",reference && label ? Json(labelled(*refs)) : Json{}},
            {"consensus_floor_on_reference",reference && spacing ? consensus(*refs,1) : Json{}},
            {"voxel_um",number(voxel_um)}, {"parameters",Json(std::move(params))},
            {"ranking",Json(std::move(ranking))}, {"tracers",Json(std::move(output))}};
}

std::string summary(const Row& result) {
    struct Column { const char *title, *group, *field; };
    constexpr Column columns[]{
        {"Sheet jumps/m","sheet","sheet_jumps_per_m"}, {"Consensus jumps/m","consensus","consensus_jumps_per_m"},
        {"Drift wraps/cm","sheet","drift_wraps_per_cm"}, {"Ref switches/m","reference","reference_switches_per_m"},
        {"Re-seeds/mm","reference","restarts_per_mm_reference"}, {"Coverage","reference","coverage"},
        {"Continuity","reference","same_chain_continuity"}, {"Matched continuity","matched","same_chain_continuity"},
        {"Length mm","geometry","total_length_mm"}, {"N50 mm","geometry","n50_mm"},
        {"Turns >60°/m","geometry","sharp_turns_per_m"}};
    const auto& ranking = result.at("ranking").array();
    auto cell = [&](const Json& name, Column c) -> const Json& {
        return metric(result.at("tracers").at(name.str()).object(),c.group,c.field);
    };
    std::vector<Column> used;
    std::string out = "| Rank | Tracer |";
    for (auto c : columns) {
        if (std::any_of(ranking.begin(),ranking.end(),[&](auto& n){ return !cell(n,c).is_null(); })) {
            used.push_back(c);
            out += std::string(" ")+c.title+" |";
        }
    }
    out += "\n|---|---|";
    for (size_t i = 0; i < used.size(); ++i) out += "---:|";
    out += "\n";
    size_t rank = 0;
    for (auto& name : ranking) {
        out += "| "+std::to_string(++rank)+" | "+name.str()+" |";
        for (auto c : used) out += " "+fmt(cell(name,c))+" |";
        out += "\n";
    }
    const auto& floor = result.at("labelling_floor_on_reference");
    if (!floor.is_null()) out += "\nLabelling floor: the human reference fibres themselves show "
        +fmt(floor.at("sheet_jumps_per_m"))+" sheet jumps/m under the same labelling.\n";
    return out;
}

void write(const Row& result, const Path& dir) {
    std::filesystem::create_directories(dir);
    auto save = [&](const char* name, const std::string& text) {
        std::ofstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(dir/name);
        file << text;
        file.close();
    };
    save("fibre_quality.json",Json(result).dump());
    save("fibre_quality.md",summary(result));
}
} // namespace fq
