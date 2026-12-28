#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace hv {
using Point = std::array<double, 3>;
using Scores = std::array<double, 2>; // V, H
struct Sample {
    double ct;
    Scores scores{};
    bool valid = true;
};
struct Run {
    int lo, hi;
    double center() const { return .5 * (lo + hi); }
};
struct Candidate {
    double depth;
    int first, last; // bracketing support indices
    int order;       // 0 CT only, +1 V to H, -1 H to V
    bool continuous = false;
};

// E0 mirrors only the candidate gate of paired::Graph. No graph expansion.
inline std::vector<Candidate> ct_pairs(const std::vector<Sample> &ray, double floor) {
    std::vector<Candidate> out;
    Run prev{-1, -1};
    int n = int(ray.size());
    for (int i = 0; i < n;) {
        if (!ray[i].valid) {
            prev = {-1, -1};
            ++i;
            continue;
        }
        if (ray[i].ct < floor) {
            ++i;
            continue;
        }
        int start = i;
        while (i < n && ray[i].valid && ray[i].ct >= floor)
            ++i;
        if (start == 0 || !ray[start - 1].valid || i == n || !ray[i].valid || i - start < 3) {
            prev = {-1, -1};
            continue;
        }
        Run next{start, i - 1};
        if (prev.lo >= 0 && start - prev.hi >= 3 && next.center() - prev.center() >= 6)
            out.push_back({.5 * (prev.hi + start), prev.hi, start, 0});
        prev = next;
    }
    return out;
}

inline int dominant(const Sample &s) {
    auto [v, h] = s.scores;
    if (!s.valid || std::max(v, h) < .25 || std::abs(h - v) < .25 * (h + v))
        return 0;
    return h > v ? 1 : -1;
}

// E1 keeps either sign. E2 selects +1. Never use CT intensity to select
// these candidates: CT valleys are evaluated separately as a proxy.
inline std::vector<Candidate> transitions(const std::vector<Sample> &ray, int max_span) {
    std::vector<Candidate> out;
    int previous = -1;
    for (int i = 0; i < int(ray.size()); ++i) {
        if (!ray[i].valid) {
            previous = -1;
            continue;
        }
        int f = dominant(ray[i]);
        if (!f)
            continue;
        if (previous >= 0 && i - previous <= max_span && dominant(ray[previous]) != f && previous >= 1 &&
            i + 1 < int(ray.size()) && dominant(ray[previous - 1]) == -f && dominant(ray[i + 1]) == f) {
            out.push_back({.5 * (previous + i), previous, i, f});
        }
        previous = i;
    }
    return out;
}

inline Point sub(Point a, Point b) {
    for (int k = 0; k < 3; ++k)
        a[k] -= b[k];
    return a;
}
inline Point advance(Point p, Point n, double d) {
    for (int k = 0; k < 3; ++k)
        p[k] += d * n[k];
    return p;
}
inline double dot(Point a, Point b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline double length(Point p) { return std::sqrt(dot(p, p)); }

struct Trace {
    int family;
    std::vector<Point> points;
};
struct Witness {
    int family;
    double depth;
    Point tangent;
};
struct Evidence {
    std::vector<Witness> witnesses;
    // E3 requires two separate, non-collinear contiguous trace segments.
    // Test either orientation so the reversed control receives identical filters.
    bool supports(const Candidate &c, double reach) const {
        for (auto &a : witnesses) {
            if (a.family != (c.order < 0) || a.depth >= c.depth || c.depth - a.depth > reach)
                continue;
            for (auto &b : witnesses)
                if (a.family != b.family && b.depth > c.depth && b.depth - c.depth <= reach &&
                    std::abs(dot(a.tangent, b.tangent)) <= .8660254037844386)
                    return true;
        }
        return false;
    }
};

// Distances in source voxels. Use a maximum per family so long or oversampled
// polylines cannot create probability mass merely by repeating points.
inline Evidence project(const std::vector<Trace> &lines, Point origin, Point n, std::vector<Sample> &ray,
                        bool rasterize) {
    Evidence ev;
    for (auto &line : lines) {
        Point start{}, previous{};
        bool have_start = false;
        for (auto p : line.points) {
            auto r = sub(p, origin);
            double t = dot(r, n);
            auto lateral = advance(r, n, -t);
            double d2 = dot(lateral, lateral);
            if (t < 0 || t > double(ray.size() - 1) || d2 > 36) {
                have_start = false;
                continue;
            }
            if (rasterize) {
                for (int j = std::max(0, int(t) - 3); j <= std::min(int(ray.size() - 1), int(t) + 4);
                     ++j) {
                    auto &s = ray[j].scores[line.family];
                    s = std::max(s, std::exp(-.5 * (d2 / 9 + (j - t) * (j - t))));
                }
            }
            if (!have_start || length(sub(previous, p)) > 3.5 || std::abs(dot(sub(p, start), n)) > 1.5) {
                start = p;
                have_start = true;
            }
            previous = p;
            auto delta = sub(p, start);
            auto span = length(delta);
            if (span >= 4) {
                auto tangent = advance({}, delta, 1 / span);
                if (std::abs(dot(n, tangent)) <= .35)
                    ev.witnesses.push_back({line.family, t - .5 * dot(delta, n), tangent});
                start = p;
            }
        }
    }
    return ev;
}
} // namespace hv
