#include "quality.hpp"

#include <charconv>
#include <numbers>
#include <numeric>

namespace fq {
Json number(double value) {
    require(std::isfinite(value), "non-finite report value");
    char buf[64];
    auto end = std::to_chars(buf, buf + sizeof buf, value);
    return Json(Json::Number{std::string(buf, end.ptr)});
}

double Curve::length() const {
    double sum = 0;
    for (size_t i = 1; i < xyz.size(); ++i) sum += norm(xyz[i] - xyz[i-1]);
    return sum;
}

Samples resample(const Points& xyz, double step) {
    if (xyz.empty()) return {};
    Values arc(xyz.size());
    for (size_t i = 1; i < xyz.size(); ++i) arc[i] = arc[i-1] + norm(xyz[i] - xyz[i-1]);
    if (arc.back() == 0) return {{xyz.front()}, {0}};
    const double count = std::ceil(arc.back() / step);
    require(count >= 1 && count < Points{}.max_size(), "invalid resampling extent");
    const size_t n = static_cast<size_t>(count);
    Samples result{Points(n+1), Values(n+1)};
    const double stride = arc.back() / n;
    size_t j = 0;
    for (size_t i = 0; i < n; ++i) {
        const double s = result.arc[i] = stride * i;
        while (j+1 < xyz.size() && arc[j+1] <= s) ++j;
        result.xyz[i] = xyz[j];
        if (s > arc[j] && j+1 < xyz.size())
            for (size_t d = 0; d < 3; ++d)
                result.xyz[i][d] += (xyz[j+1][d] - xyz[j][d]) / (arc[j+1] - arc[j]) * (s - arc[j]);
    }
    result.xyz.back() = xyz.back();
    result.arc.back() = arc.back();
    return result;
}

Curves clip(const Curves& curves, Vec lo, Vec hi) {
    auto inside = [&](Vec p) {
        for (size_t d = 0; d < 3; ++d) if (!(lo[d] <= p[d] && p[d] < hi[d])) return false;
        return true;
    };
    Curves out;
    for (const auto& c : curves) {
        std::vector<std::pair<size_t, size_t>> pieces;
        for (size_t i = 0; i < c.xyz.size();) {
            if (!inside(c.xyz[i])) { ++i; continue; }
            size_t a = i++;
            while (i < c.xyz.size() && inside(c.xyz[i])) ++i;
            pieces.emplace_back(a, i);
        }
        for (size_t k = 0; k < pieces.size(); ++k) {
            auto [a, b] = pieces[k];
            if (b-a < 2) continue;
            const auto id = pieces.size() > 1 ? c.id + "#" + std::to_string(k) : c.id;
            out.push_back({id, Points(c.xyz.begin()+a, c.xyz.begin()+b), c.family, c.tree.value_or(c.id), c.sheet});
        }
    }
    return out;
}

Row geometry(const Curves& curves, double voxel_um) {
    const double flank = 69.12 / voxel_um, cos_max = std::cos(std::numbers::pi / 3);
    double scored = 0;
    size_t turns = 0;
    Values mm;
    for (const auto& c : curves) {
        mm.push_back(c.length() * voxel_um / 1000);
        auto [xyz, arc] = resample(c.xyz, 1);
        if (arc.empty() || arc.back() < 2 * flank) continue;
        scored += arc.back() - 2 * flank;
        bool previous = false;
        for (size_t i = 0; i < arc.size(); ++i) {
            if (arc[i] < flank || arc[i]+flank > arc.back()) continue;
            const auto a = std::lower_bound(arc.begin(), arc.end(), arc[i]-flank) - arc.begin();
            const auto b = std::lower_bound(arc.begin(), arc.end(), arc[i]+flank) - arc.begin();
            const Vec u = xyz[i]-xyz[a], v = xyz[b]-xyz[i];
            const bool flag = dot(u,v) / std::max(norm(u)*norm(v), 1e-12) < cos_max;
            turns += flag && !previous;
            previous = flag;
        }
    }
    std::sort(mm.begin(), mm.end(), std::greater<>());
    const double total = std::accumulate(mm.begin(), mm.end(), 0.0);
    const auto cut = std::find_if(mm.begin(), mm.end(), [](double v) { return v < 1; });
    const double long_mm = std::accumulate(mm.begin(), cut, 0.0);
    double n50 = 0, sum = 0;
    for (double v : mm) if ((sum += v) >= total/2) { n50 = v; break; }
    const auto n = mm.size();
    return {{"curves", number(n)}, {"total_length_mm", number(total)}, {"n50_mm", number(n50)},
            {"median_length_mm", number(n ? (mm[n/2] + mm[(n-1)/2])/2 : 0)},
            {"curves_at_least_1mm", number(cut-mm.begin())},
            {"length_in_curves_at_least_1mm_share", number(total ? long_mm/total : 0)},
            {"sharp_turns", number(turns)},
            {"sharp_turns_per_m", scored ? number(turns/(scored*voxel_um/1e6)) : Json{}}};
}
} // namespace fq
