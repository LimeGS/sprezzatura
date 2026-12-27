#pragma once
// Read the audited TIFXYZ lattice. A tile owns its upper and left halo only
// at the outside of the atlas. Coordinates are half-open global row/column indices.
#include "wf/arrays.hpp"
#include "wf/multi_turn/turn_cut.hpp"
#include "wf/surface_audit.hpp"
#include <fstream>
#include "wf/json.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>
#include <zlib.h>

namespace turn_maps {
using namespace wf::flow;
using Id = std::int64_t;
using Index = std::size_t;
using Object = Json::Object;
using List = Json::List;

inline Json number(auto x) {
    char text[64];
    const auto [end, ec] = std::to_chars(text, text + sizeof text, x);
    if (ec != std::errc{}) throw std::runtime_error("Cannot encode turn metric");
    return Json(Json::Number{std::string(text, end)});
}
inline Json range(auto a, auto b) { return Json(List{number(a), number(b)}); }

struct Extent {
    Index r0 = SIZE_MAX, r1 = 0, c0 = SIZE_MAX, c1 = 0, pixels = 0;
    void add(Index r, Index c) {
        r0 = std::min(r, r0);
        r1 = std::max(r + 1, r1);
        c0 = std::min(c, c0);
        c1 = std::max(c + 1, c1);
        ++pixels;
    }
};

struct Join {
    std::map<Index, Index> rows;
    std::vector<double> errors;
    Id left = 0, right = 0;
    Index observed = 0;
    bool consistent = true;
    void add(Index r, double error, Id from, Id to, bool supported) {
        if (supported) ++observed;
        if (rows.empty()) {
            left = from;
            right = to;
        }
        consistent = consistent && left == from && right == to;
        ++rows[r];
        errors.push_back(error);
    }
};

inline void heat(const Path& path, const Array& data, double yellow, double red) {
    const std::uint32_t h = static_cast<std::uint32_t>(data.shape.at(0));
    const std::uint32_t w = static_cast<std::uint32_t>(data.shape.at(1));
    const Index stride = 1 + 4 * Index(w);
    std::vector<unsigned char> raw(Index(h) * stride, 0);
    constexpr std::array<int, 3> low{13, 112, 119}, mid{255, 201, 72}, high{193, 35, 57};
    for (Index r = 0; r < h; ++r) {
        unsigned char* row = raw.data() + r * stride + 1;
        for (Index c = 0; c < w; ++c) {
            const double x = data.data[r * w + c];
            if (!std::isfinite(x)) continue;
            const double t = std::clamp(x < yellow ? x / yellow : (x - yellow) / (red - yellow), 0., 1.);
            for (Index d = 0; d < 3; ++d)
                row[4 * c + d] = static_cast<unsigned char>(
                    std::lround(x < yellow ? std::lerp(low[d], mid[d], t) : std::lerp(mid[d], high[d], t)));
            row[4 * c + 3] = 255;
        }
    }
    uLongf zlen = compressBound(static_cast<uLong>(raw.size()));
    std::vector<unsigned char> zbuf(zlen);
    if (compress2(zbuf.data(), &zlen, raw.data(), static_cast<uLong>(raw.size()), Z_BEST_SPEED) != Z_OK)
        throw std::runtime_error("Cannot compress heatmap PNG");
    zbuf.resize(zlen);
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    static constexpr unsigned char sig[8]{137, 80, 78, 71, 13, 10, 26, 10};
    out.write(reinterpret_cast<const char*>(sig), 8);
    auto write_be = [&](std::uint32_t v) {
        const unsigned char b[4]{static_cast<unsigned char>(v >> 24), static_cast<unsigned char>(v >> 16),
                                 static_cast<unsigned char>(v >> 8), static_cast<unsigned char>(v)};
        out.write(reinterpret_cast<const char*>(b), 4);
    };
    auto chunk = [&](const char tag[4], const unsigned char* body, std::uint32_t len) {
        write_be(len);
        out.write(tag, 4);
        if (len) out.write(reinterpret_cast<const char*>(body), len);
        uLong c = crc32(0L, Z_NULL, 0);
        c = crc32(c, reinterpret_cast<const Bytef*>(tag), 4);
        if (len) c = crc32(c, body, len);
        write_be(static_cast<std::uint32_t>(c));
    };
    unsigned char ihdr[13]{
        static_cast<unsigned char>(w >> 24), static_cast<unsigned char>(w >> 16),
        static_cast<unsigned char>(w >> 8),  static_cast<unsigned char>(w),
        static_cast<unsigned char>(h >> 24), static_cast<unsigned char>(h >> 16),
        static_cast<unsigned char>(h >> 8),  static_cast<unsigned char>(h),
        8, 6, 0, 0, 0};
    chunk("IHDR", ihdr, 13);
    chunk("IDAT", zbuf.data(), static_cast<std::uint32_t>(zbuf.size()));
    chunk("IEND", nullptr, 0);
}

inline Object quality(const turn_cut::Metrics& m) {
    return {{"mean_min_support", m.count ? number(m.support) : Json{}},
            {"bend_samples", number(m.bends)},
            {"bend_deg_p95", m.bends ? number(m.bend) : Json{}},
            {"distortion_p95", m.count ? number(m.stretch) : Json{}},
            {"score", number(m.score)}};
}

inline Json describe(const turn_cut::Search& cut) {
    const auto& base = cut.trials.at(0);
    const auto& best = cut.trials.at(cut.selected);
    List reference, scores;
    for (const auto& [k, m] : base.joins) {
        auto obj = quality(m);
        obj["pair"] = range(k, k + 1);
        obj["common_rows"] = number(base.common(k));
        obj["joined_rows"] = number(m.rows);
        obj["duplicate_crossings"] = number(m.count - m.rows);
        obj["gaps_inside_span"] = number(m.gaps);
        obj["both_observed"] = number(m.observed);
        obj["error_px_p95"] = number(m.step);
        obj["error_px_max"] = number(m.peak);
        reference.emplace_back(std::move(obj));
    }
    for (const auto& [angle, t] : cut.trials)
        scores.emplace_back(Object{{"degrees", number(angle)}, {"eligible", Json(t.valid)}, {"score", number(t.score)}});
    std::ofstream report;
    report.exceptions(std::ios::badbit | std::ios::failbit);
    report.open("cut_scores.json");
    report << Json(std::move(scores)).dump() << '\n';
    report.close();
    return Json(Object{{"mode", Json(std::string(cut.automatic ? "auto" : "positive_x"))},
                       {"angle_deg", number(cut.selected)},
                       {"candidates", number(cut.trials.size())},
                       {"eligible", number(cut.eligible)},
                       {"selected_eligible", Json(best.valid)},
                       {"score", number(best.score)},
                       {"positive_x_score", number(base.score)},
                       {"positive_x_joins", Json(std::move(reference))}});
}

inline void render(const Path& manifest, const std::string& zero, Array (*read_layer)(const char*),
                   const std::string& mode = "positive_x") {
    const auto m = read_json(manifest);
    const auto first = m.at("level").integer(), last = m.at("turn_end").integer();
    const auto height = m.at("grid_shape").array().at(0).size_value();
    const auto width = m.at("grid_shape").array().at(1).size_value();
    std::map<Id, Extent> extents;
    std::map<Id, Join> joins;
    List pieces;
    std::map<Index, std::pair<double, double>> frontier;
    if (first >= last || double(last) - double(first) + 1 > m.at("covered_pixels").number())
        throw std::runtime_error("More turns than covered pixels");
    if (mode != "auto" && mode != "positive_x") throw std::runtime_error("Invalid turn cut mode");
    // Enforce cross-tile 3D triangle contact verification whenever multiple tiles exist.
    const auto contacts_json = parse_json(audit_atlas_contacts(manifest));
    turn_cut::Search cut(m, mode == "auto");
    double tolerance = -1;
    for (const auto& tile : m.at("sheets").array()) {
        const auto audit = read_json(Path(tile.at("tag").str()) / "AUDIT.json");
        const double limit = audit.at("error_limit_sheets").number();
        if (tolerance >= 0 && limit != tolerance) throw std::runtime_error("Inconsistent projection limits");
        tolerance = limit;
        cut.tile(manifest.parent_path(), tile, limit);
    }
    cut.finish(tolerance);
    // Also save global native +X turn_index.npy so post-tracking cut evaluation can reuse it.
    Array global_turns{{height, width}, std::vector<double>(height * width, NAN)};
    Index pixels = 0;
    for (const auto& tile : m.at("sheets").array()) {
        const Path dir = tile.at("tag").str();
        const auto& rows = tile.at("row_range").array();
        const auto& cols = tile.at("col_range").array();
        const auto y = rows.at(0).size_value(), x = cols.at(0).size_value();
        const auto end_y = rows.at(1).size_value(), end_x = cols.at(1).size_value();
        auto owner = load_array(dir / "turn_index.npy");
        auto seam = load_array(dir / "seam_error_px.npy");
        auto support = load_array(dir / "support.npy");
        const auto layer = manifest.parent_path() / tile.at("tifxyz").str() / "layers" / (zero + ".tif");
        const auto ct = read_layer(layer.c_str());
        const auto dy = owner.shape.at(0), dx = owner.shape.at(1);
        if (dy + y != end_y || dx + x != end_x || end_y > height || end_x > width || seam.shape != owner.shape ||
            support.shape != owner.shape || ct.shape != std::vector<Index>{1, dy, dx})
            throw std::runtime_error("Incorrect placement of joint tile");
        for (Index i = 0; i < owner.data.size(); ++i) {
            const Index r = y + i / dx, c = x + i % dx;
            if ((y && r == y) || (x && c == x)) continue;
            if (std::isfinite(owner.data[i])) global_turns.data[r * width + c] = owner.data[i];
        }
        heat(dir / "seam_error_px.png", seam, .02, .10);
        if (cut.selected) {
            const auto grid = read_tifxyz(manifest.parent_path() / tile.at("tifxyz").str());
            turn_cut::Sample prev;
            for (Index i = 0; i < owner.data.size(); ++i) {
                seam.data[i] = NAN;
                if (!std::isfinite(owner.data[i])) continue;
                const auto p = cut.axis.sample(static_cast<Id>(owner.data[i]), grid, i);
                owner.data[i] = double(cut.axis.piece(p, cut.selected));
                if (i % dx && std::isfinite(owner.data[i - 1]) && owner.data[i] != owner.data[i - 1])
                    seam.data[i] = cut.axis.error(prev, p);
                prev = p;
            }
        }
        save_array(dir / "piece_index.npy", owner);
        save_array(dir / "cut_error_px.npy", seam, "<f4");
        std::map<Id, Extent> local;
        for (Index i = 0; i < owner.data.size(); ++i) {
            const Index r = y + i / dx, c = x + i % dx, key = r * width + c;
            const double v = owner.data[i];
            const bool shared = (y && r == y) || (x && c == x);
            if (shared) {
                const auto prev = frontier.find(key);
                if (prev == frontier.end() ? !std::isnan(v) : prev->second != std::pair{v, ct.data[i]})
                    throw std::runtime_error("Tile owners or CT values disagree at a shared pixel");
            }
            if (std::isfinite(v) && ((end_y < height && r + 1 == end_y) || (end_x < width && c + 1 == end_x)))
                frontier[key] = {v, ct.data[i]};
            else if (shared)
                frontier.erase(key);
            if (shared || !std::isfinite(v)) continue;
            const auto k = static_cast<Id>(v);
            if (k < first || k > last || v != double(k)) throw std::runtime_error("Invalid turn index");
            extents[k].add(r, c);
            local[k].add(r, c);
            ++pixels;
            if (std::isfinite(seam.data[i])) {
                if (!(i % dx) || std::abs(owner.data[i - 1] - v) != 1) throw std::runtime_error("Nonadjacent turns");
                const auto other = static_cast<Id>(owner.data.at(i - 1));
                joins[std::min(k, other)].add(r, seam.data[i], other, k,
                                              support.data[i] == 1 && support.data[i - 1] == 1);
            }
        }
        std::vector<bool> placed(owner.data.size());
        for (const auto& [k, b] : local) {
            const Index w = b.c1 - b.c0;
            Array piece{{b.r1 - b.r0, w}, std::vector<double>((b.r1 - b.r0) * w, NAN)};
            for (Index r = b.r0; r < b.r1; ++r)
                for (Index c = b.c0; c < b.c1; ++c) {
                    const Index i = (r - y) * dx + c - x;
                    if (owner.data[i] == double(k)) piece.data[(r - b.r0) * w + c - b.c0] = ct.data[i];
                }
            const Path name = dir / ("turn_" + std::to_string(k) + ".npy");
            save_array(name, piece, "<f4");
            piece = load_array(name);
            for (Index j = 0; j < piece.data.size(); ++j)
                if (std::isfinite(piece.data[j])) {
                    const Index i = (b.r0 - y + j / w) * dx + b.c0 - x + j % w;
                    if (placed[i] || owner.data[i] != double(k) || piece.data[j] != ct.data[i])
                        throw std::runtime_error("Overlapping or changed CT piece");
                    placed[i] = true;
                }
            pieces.emplace_back(Object{{"turn", number(k)},
                                       {"file", Json(name.string())},
                                       {"row_range", range(b.r0, b.r1)},
                                       {"col_range", range(b.c0, b.c1)},
                                       {"pixels", number(b.pixels)}});
        }
        for (Index i = 0; i < placed.size(); ++i) {
            if ((y && i < dx) || (x && !(i % dx))) continue;
            if (placed[i] != std::isfinite(ct.data[i])) throw std::runtime_error("Missing CT piece");
        }
        for (auto& value : support.data) value = 1 - value;
        heat(dir / "support.png", support, .5, 1.);
        heat(dir / "distortion.png", load_array(dir / "distortion.npy"), .02, .10);
        heat(dir / "field_error.png", load_array(dir / "field_error.npy"), .025, .05);
        heat(dir / "cut_error_px.png", seam, .02, .10);
    }
    if (!frontier.empty() || pixels != m.at("covered_pixels").size_value())
        throw std::runtime_error("Incomplete joint atlas");
    save_array("atlas_turn_index.npy", global_turns);
    List boxes, edges;
    for (Id k = first; k <= last; ++k) {
        const auto& b = extents[k];
        boxes.emplace_back(Object{{"turn", number(k)},
                                  {"pixels", number(b.pixels)},
                                  {"row_range", b.pixels ? range(b.r0, b.r1) : Json{}},
                                  {"col_range", b.pixels ? range(b.c0, b.c1) : Json{}}});
        if (k == last) continue;
        const auto& next = extents[k + 1];
        auto& seam = joins[k];
        const Index start = std::max(b.r0, next.r0), stop = std::min(b.r1, next.r1);
        const Index expected = stop > start ? stop - start : 0;
        const auto count = seam.errors.size();
        std::sort(seam.errors.begin(), seam.errors.end());
        const auto& measured = cut.trials.at(cut.selected).joins;
        const auto info = measured.contains(k) ? measured.at(k) : turn_cut::Metrics{};
        if (info.count != count || info.observed != seam.observed || info.rows != seam.rows.size() ||
            cut.trials.at(cut.selected).common(k) != expected)
            throw std::runtime_error("Cut measurements differ from placed pieces");
        Object obj{{"pair", range(k, k + 1)},
                   {"from", count ? number(seam.left) : Json{}},
                   {"to", count ? number(seam.right) : Json{}},
                   {"consistent", Json(seam.consistent)},
                   {"common_rows", number(expected)},
                   {"joined_rows", number(seam.rows.size())},
                   {"both_observed", number(seam.observed)},
                   {"gaps_inside_span",
                    number(count ? seam.rows.rbegin()->first - seam.rows.begin()->first + 1 - seam.rows.size() : 0)},
                   {"duplicate_crossings", number(count - seam.rows.size())},
                   {"error_px_p95", count ? number(seam.errors[(count * 95 - 1) / 100]) : Json{}},
                   {"error_px_max", count ? number(seam.errors.back()) : Json{}}};
        obj.merge(quality(info));
        edges.emplace_back(std::move(obj));
    }
    std::cout << Json(Object{{"cut", describe(cut)},
                             {"atlas_contacts", contacts_json},
                             {"turns", Json(std::move(boxes))},
                             {"joins", Json(std::move(edges))},
                             {"grid_shape", m.at("grid_shape")},
                             {"pitch_um", m.at("pitch_um")},
                             {"zero_layer_round_trip", Json(true)},
                             {"pieces", Json(std::move(pieces))}})
                     .dump()
              << '\n';
}

inline Json describe_post_track_cut(const Path& manifest, const Path& xyz_path, const Path& code_path,
                                    const Path& turns_path) {
    const auto m = read_json(manifest);
    const auto xyz = load_array(xyz_path);
    const auto code = load_array(code_path);
    const auto turns = load_array(turns_path);
    const auto res = turn_cut::evaluate_on_final_mask(m, xyz, code, turns);
    List joins;
    const turn_cut::Axis axis(m);
    if (res.has_valid_cut) {
        for (Id k = axis.first; k < axis.last; ++k) {
            joins.emplace_back(Object{{"pair", range(k, k + 1)},
                                      {"common_rows", number(res.common_rows.at(k))},
                                      {"joined_rows", number(res.joined_rows.at(k))}});
        }
    }
    return Json(Object{
        {"has_valid_cut", Json(res.has_valid_cut)},
        {"status", Json(std::string(res.has_valid_cut ? "VALID_CUT" : "NO_VALID_CUT"))},
        {"selected_angle_deg", res.has_valid_cut ? number(res.selected_angle) : Json{}},
        {"single_component_bridges_all", Json(res.single_component_bridges_all)},
        {"spanning_components", number(res.spanning_components)},
        {"worst_step_p95", res.has_valid_cut && std::isfinite(res.worst_step_p95) ? number(res.worst_step_p95) : Json{}},
        {"joins", Json(std::move(joins))}});
}
} // namespace turn_maps
