#pragma once
#include "wf/multi_turn/track_3d.hpp"

namespace hybrid {
using namespace track_3d;

// Three explicit evidence states (criterion 5):
// 0 = OBSERVED (direct complete support, no contradiction),
// 1 = INFERRED (recoverable via independent CT + H/V evidence),
// 2 = FORBIDDEN (physical/topological contradiction; NEVER re-admitted by smoothing/recovery).
enum EvidenceState : unsigned {
    ev_observed = 0,
    ev_inferred = 1,
    ev_forbidden = 2
};

inline bool allowed(double reason, unsigned bits) {
    return (reason == 2 || reason == 6 || reason == 7 || reason == 8) &&
           !(bits & (competing | between_bands | diverged | alternative));
}

// Allow dark-guide v11 candidates ONLY as exploratory proposals (or validated when explicitly
// connected to a shared flank without any FORBIDDEN/competing/diverged contradiction).
inline bool allowed_dark_candidate(double reason, unsigned bits) {
    return (reason == 2 || reason == 4 || reason == 6 || reason == 7 || reason == 8) &&
           !(bits & (competing | diverged | alternative));
}

inline std::vector<Index> connected(const Array& base, const Array& labels,
                                    const std::vector<bool>& roots, const std::vector<bool>& candidates) {
    std::vector<bool> seen = roots;
    std::vector<Index> queue;
    for (Index i = 0; i < seen.size(); ++i)
        if (seen[i]) queue.push_back(i);
    const Index seeds = queue.size();
    for (Index a = 0; a < queue.size(); ++a) {
        const auto i = queue[a];
        neighbors(i, base.shape[1], seen.size(), [&](Index j) {
            if (seen[j] || !candidates[j] || labels.data[j] != labels.data[i]) return;
            seen[j] = true;
            queue.push_back(j);
        });
    }
    queue.erase(queue.begin(), queue.begin() + seeds);
    return queue;
}

inline unsigned parse_flag_byte(double raw) {
    check(std::isfinite(raw) && raw >= 0.0 && raw <= 255.0 && std::floor(raw) == raw,
          "Invalid or nonfinite track_flags entry");
    return static_cast<unsigned>(raw);
}

inline void run(const Path& manifest, const Path& base, const Path& material, double limit) {
    check(limit == .02 || limit == .06, "Invalid hybrid limit");
    const auto m = read_json(manifest), a = read_json(base / "tracking.json"), b = read_json(material / "report.json");
    const auto hash = artifact_hash(manifest);
    const double floor = a.at("ct_floor").number();
    check(a.at("paired").boolean() && a.at("recovery_limit").number() == .02 &&
              a.at("manifest_sha256").str() == hash && b.at("manifest_sha256").str() == hash &&
              b.at("ct_floor").number() == floor,
          "Hybrid requires matching paired 2% and CT-first inputs");
    const Index rows = m.at("grid_shape").array().at(0).size_value();
    const Index cols = m.at("grid_shape").array().at(1).size_value();
    check(rows && cols && rows <= max_pixels / cols && rows <= 16384, "Invalid hybrid crop");
    const Index n = rows * cols;
    const Path base_dir = std::filesystem::absolute(manifest).parent_path();
    const VolumeDefaults vol_defaults = parse_volume_defaults(m, base_dir);
    const Path fibres_path = resolve_manifest_path(base_dir, m.at("fibres").at("path").str());
    check(artifact_hash(fibres_path) == m.at("fibres").at("sha256").str(), "Hybrid source mismatch");
    require_volume_pin_spec(m.at("ct"), "Hybrid source mismatch");
    require_volume_pin_spec(m.at("field"), "Hybrid source mismatch");
    require_volume_pin_spec(m.at("mask"), "Hybrid source mismatch");
    const turn_cut::Axis axis(m);
    const double pitch = axis.pitch, step = m.at("sheet_step").number(), phase = turn_level(0, parse_turn(m.at("turn")));
    const Volume ct(m.at("ct"), m.at("ct_grid"), base_dir, vol_defaults);
    const Volume field(m.at("field"), m.at("grid"), base_dir, vol_defaults);
    const Volume mask(m.at("mask"), m.at("grid"), base_dir, vol_defaults);
    const Fibres hv(ct, fibres_path, floor);
    std::vector<Vec> normals(n);
    auto [rays, covered, h, v] = read_guide(m, manifest, rows, cols, pitch, ct, hv, &normals);
    auto read = [&](const Path& path, bool xyz = false) {
        std::vector<Index> shape{rows, cols};
        if (xyz) shape.push_back(3);
        check(array_shape(path) == shape, "Mismatched hybrid input shape");
        return load_array(path);
    };
    const auto old = read(base / "track_code.npy"), flags = read(base / "track_flags.npy");
    const auto left = read(base / "track_left.npy"), right = read(base / "track_right.npy");
    auto flat = read(base / "track_flat_xyz_um.npy", true), image = read(base / "track_flat_ct.npy");
    const auto code = read(material / "material_code.npy"), labels = read(material / "material_component.npy");
    const auto target = read(material / "material_xyz_um.npy", true);
    const bool has_air_map = std::filesystem::exists(material / "material_from_air.npy");
    const Array from_air = has_air_map ? read(material / "material_from_air.npy")
                                       : Array{{rows, cols}, std::vector<double>(n, 0)};

    auto at = [](const Array& x, Index i) -> Vec { return {x.data[i * 3], x.data[i * 3 + 1], x.data[i * 3 + 2]}; };
    auto point = [&](Index i) { return at(flat, i); };

    // Integrity check (P1-07): validate flags finite/integer AND verify baseline track_flat_ct
    // matches ct(track_flat_xyz_um) and stays >= floor before reusing base samples.
    Array evidence_state{old.shape, std::vector<double>(n, double(ev_inferred))};
    for (Index i = 0; i < n; ++i) {
        const unsigned bits = parse_flag_byte(flags.data[i]);
        const bool is_forbidden = (old.data[i] == 9) || (old.data[i] == 5) ||
                                  ((bits & competing) != 0);
        if (is_forbidden) {
            evidence_state.data[i] = double(ev_forbidden);
        } else if (rays[i].valid && mask.support_class(rays[i].p) == SupportClass::complete) {
            evidence_state.data[i] = double(ev_observed);
        } else {
            evidence_state.data[i] = double(ev_inferred);
        }
        if (old.data[i] == 1) {
            const Vec p = point(i);
            const double expected_ct = ct(p);
            const double stored_ct = image.data[i];
            const double tol = 1e-3 * (1.0 + std::abs(expected_ct));
            check(std::isfinite(expected_ct) && std::isfinite(stored_ct) &&
                      expected_ct >= floor - 1e-4 && std::abs(stored_ct - expected_ct) <= tol,
                  "Baseline track_flat_ct disagrees with CT volume or floor");
        }
    }

    Array live = old, source{old.shape, std::vector<double>(n, 0)}, fraction{old.shape, std::vector<double>(n, NAN)};
    Array exploratory_code = old, exploratory_flat = flat, exploratory_ct = image;
    std::vector<double> winding(n, NAN);
    std::vector<bool> roots(n), eligible(n), exploratory_eligible(n);
    Index baseline = 0, proposed = 0, possible = 0, exploratory_added = 0;
    for (Index i = 0; i < n; ++i) {
        const auto& ray = rays[i];
        const Vec q = at(target, i);
        if (old.data[i] == 1) {
            ++baseline;
            source.data[i] = 1;
            winding[i] = field(point(i)) / step;
            roots[i] = code.data[i] == 1 && labels.data[i] > 0 && length(difference(point(i), q)) <= 4 * pitch &&
                       ct.material(point(i), q, floor) && same_layer(point(i), q, winding[i], field(q) / step, axis, phase);
            continue;
        }
        if (code.data[i] != 1) continue;
        ++proposed;
        // FORBIDDEN regions are NEVER re-admitted into either validated or exploratory rasters.
        if (evidence_state.data[i] == double(ev_forbidden)) continue;
        const unsigned bits = parse_flag_byte(flags.data[i]);
        const bool is_air = from_air.data[i] > 0 || !(ct(ray.p) >= floor);
        if (!ray.valid || !(labels.data[i] > 0) || !(length(difference(ray.p, q)) <= 4 * pitch) ||
            !(ct(q) >= floor) || !same_layer(ray.p, q, field(ray.p) / step, field(q) / step, axis, phase))
            continue;
        if (is_air) {
            // Air-projected CT surface candidates go to exploratory product; never auto-authorized
            // unless connected through a verified flank without competing bands.
            if (allowed_dark_candidate(old.data[i], bits)) {
                exploratory_eligible[i] = true;
            }
            continue;
        }
        if (!allowed(old.data[i], bits) || !ct.material(ray.p, q, floor)) continue;
        auto arrival = [&](double d) {
            return !std::isfinite(d) || (std::abs(d) <= 2 && ct.material(ray.p, ray.point(d), floor));
        };
        if (!arrival(left.data[i]) || !arrival(right.data[i])) continue;
        eligible[i] = true;
        exploratory_eligible[i] = true;
        ++possible;
    }
    check(baseline == a.at("tracked").size_value(), "Hybrid baseline count mismatch");
    const auto order = connected(old, labels, roots, eligible);
    for (Index i : order) {
        auto& ray = rays[i];
        bool conflict = false;
        neighbors(i, cols, n, [&](Index j) {
            if (live.data[j] == 1 && labels.data[j] > 0 && labels.data[j] != labels.data[i]) conflict = true;
        });
        if (conflict) continue;
        const auto delta = difference(at(target, i), ray.p);
        // Require non-zero movement toward the CT surface (do not label f=0 old guide as CT addition).
        for (double f : {1., .75, .5, .25, .125, .0625}) {
            Vec p = ray.p;
            for (Index d = 0; d < 3; ++d) p[d] += f * delta[d];
            if (!same_turn(field, ray, p, axis, step, phase)) continue;
            const auto anchors = hv.anchor(ct, p, normals[i]);
            if (!anchors && (parse_flag_byte(flags.data[i]) & unobserved)) continue;
            auto near = [&](double d) {
                return !std::isfinite(d) ||
                       (length(difference(ray.point(d), p)) <= 2 * pitch && ct.material(ray.point(d), p, floor));
            };
            if (!near(left.data[i]) || !near(right.data[i])) continue;
            std::copy(p.begin(), p.end(), flat.data.begin() + 3 * i);
            winding[i] = field(p) / step;
            if (!compatible_at(i, live, point, rays, winding, axis, phase, ct, floor, pitch, 1 + limit)) continue;
            live.data[i] = 1;
            ray.anchors = anchors;
            fraction.data[i] = f;
            break;
        }
    }
    Index added = 0;
    for (;;) {
        Index before = 0;
        for (Index i : order) before += (live.data[i] == 1);
        prune(live, rays, &old);
        retain_supported_faces(live, rays);
        for (Index i : order) eligible[i] = live.data[i] == 1;
        const auto reached = connected(old, labels, roots, eligible);
        added = reached.size();
        if (before == added) break;
        for (Index i : order) live.data[i] = old.data[i];
        for (Index i : reached) live.data[i] = 1;
    }

    for (Index i = 0; i < n; ++i) {
        if (old.data[i] == 1) {
            check(live.data[i] == 1, "Hybrid lost a paired sample");
        } else if (live.data[i] == 1) {
            source.data[i] = 2;
            image.data[i] = ct(point(i));
        } else {
            live.data[i] = old.data[i];
            fraction.data[i] = NAN;
            std::fill_n(flat.data.begin() + 3 * i, 3, NAN);
        }
    }
    // Build the separate exploratory raster AFTER cleanup (P1-B / criterion 8): includes
    // validated pixels PLUS connected non-forbidden v11 air-projected candidates for inspection.
    exploratory_code = live;
    exploratory_flat = flat;
    exploratory_ct = image;
    const auto exp_order = connected(live, labels, roots, exploratory_eligible);
    auto exp_point = [&](Index i) { return at(exploratory_flat, i); };
    for (Index i : exp_order) {
        if (exploratory_code.data[i] == 1) continue;
        bool exp_conflict = false;
        neighbors(i, cols, n, [&](Index j) {
            if (exploratory_code.data[j] == 1 && labels.data[j] != labels.data[i]) exp_conflict = true;
        });
        if (exp_conflict) continue;
        const Vec q = at(target, i);
        std::copy(q.begin(), q.end(), exploratory_flat.data.begin() + 3 * i);
        winding[i] = field(q) / step;
        if (compatible_at(i, exploratory_code, exp_point, rays, winding, axis, phase, ct, floor, pitch, 1.10)) {
            exploratory_code.data[i] = 1;
            exploratory_ct.data[i] = ct(q);
            ++exploratory_added;
        } else {
            std::fill_n(exploratory_flat.data.begin() + 3 * i, 3, NAN);
        }
    }

    const auto dist_stats = save_distortion(flat, image, pitch);
    save_array("track_flat_xyz_um.npy", flat);
    save_array("track_flat_ct.npy", image, "<f4");
    save_array("track_code.npy", live, "|u1");
    save_array("evidence_state.npy", evidence_state, "|u1");
    save_array("exploratory_code.npy", exploratory_code, "|u1");
    save_array("exploratory_xyz_um.npy", exploratory_flat);
    save_array("exploratory_ct.npy", exploratory_ct, "<f4");
    save_array("source.npy", source, "|u1");
    save_array("fraction.npy", fraction, "<f4");

    Array post_turn{{rows, cols}, std::vector<double>(n, NAN)};
    for (Index i = 0; i < n; ++i) {
        if (live.data[i] != 1) continue;
        const Vec p = point(i);
        const double w = field(p) / step;
        if (std::isfinite(w)) post_turn.data[i] = std::round(w - phase - axis.h * axis.angle_turns(p));
    }
    save_array("track_turn_index.npy", post_turn, "<f8");
    const Json post_cut = turn_maps::describe_post_track_cut(manifest, "track_flat_xyz_um.npy", "track_code.npy",
                                                             "track_turn_index.npy");
    Json::Object rep{
        {"schema", Json(std::string("sprezzatura-hybrid-v1"))},
        {"physical_acceptance", Json(false)},
        {"manifest_sha256", Json(hash)},
        {"ct_floor", number(floor)},
        {"limit", number(limit)},
        {"effective_base_limit", number(0.02)},
        {"effective_new_limit", number(limit)},
        {"covered", number(covered)},
        {"baseline", number(baseline)},
        {"proposed", number(proposed)},
        {"eligible", number(possible)},
        {"attached", number(order.size())},
        {"added", number(added)},
        {"retained", number(baseline + added)},
        {"exploratory_added", number(exploratory_added)},
        {"exploratory_retained", number(baseline + added + exploratory_added)},
        {"triangles", number(dist_stats.triangles)},
        {"triangulated_pixels", number(dist_stats.triangulated_pixels)},
        {"triangulated_components", number(dist_stats.triangulated_components)},
        {"longest_continuous_cols", number(dist_stats.longest_continuous_cols)},
        {"distortion_p50", std::isfinite(dist_stats.p50) ? number(dist_stats.p50) : Json{}},
        {"distortion_p95", std::isfinite(dist_stats.p95) ? number(dist_stats.p95) : Json{}},
        {"distortion_p99", std::isfinite(dist_stats.p99) ? number(dist_stats.p99) : Json{}},
        {"distortion_max", std::isfinite(dist_stats.max_val) ? number(dist_stats.max_val) : Json{}}};
    if (!post_cut.is_null()) rep["post_track_cut"] = std::move(post_cut);
    Json::Object remote_sources;
    if (!ct.remote_receipt.is_null()) remote_sources.emplace("ct", ct.remote_receipt);
    if (!field.remote_receipt.is_null()) remote_sources.emplace("field", field.remote_receipt);
    if (!mask.remote_receipt.is_null()) remote_sources.emplace("mask", mask.remote_receipt);
    if (!remote_sources.empty()) rep["remote_sources"] = Json(std::move(remote_sources));
    std::cout << Json(std::move(rep)).dump() << '\n';
}
} // namespace hybrid
