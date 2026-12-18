#pragma once

#include "quality.hpp"
#include <numeric>

namespace fq {
// Balanced point tree. Keep sample indices in curve order for stable tie breaking.
class Index {
    std::vector<size_t> order;

    void build(size_t a, size_t b, size_t axis) {
        if (b-a <= 16) return;
        size_t m = a + (b-a)/2;
        std::nth_element(order.begin()+a, order.begin()+m, order.begin()+b,
                         [&](size_t i, size_t j) { return xyz[i][axis] < xyz[j][axis]; });
        build(a, m, (axis+1)%3);
        build(m+1, b, (axis+1)%3);
    }

    template<class F>
    void visit(Vec p, double r, size_t a, size_t b, size_t axis, F& hit) const {
        if (b-a <= 16) {
            for (; a < b; ++a) {
                size_t j = order[a];
                const Vec d = xyz[j] - p;
                const double d2 = dot(d,d);
                if (d2 <= r*r) hit(j, d2);
            }
            return;
        }
        size_t m = a + (b-a)/2;
        const Vec d = xyz[order[m]] - p;
        const double d2 = dot(d,d);
        if (d2 <= r*r) hit(order[m],d2);
        double delta = -d[axis];
        if (delta <= r) visit(p, r, a, m, (axis+1)%3, hit);
        if (delta >= -r) visit(p, r, m+1, b, (axis+1)%3, hit);
    }
public:
    Points xyz;
    Values arc, weight;
    std::vector<size_t> owner, starts{0};

    Index(const Curves& curves, double step, bool canonical = false) {
        for (size_t k = 0; k < curves.size(); ++k) {
            const auto& points = curves[k].xyz;
            auto s = canonical && !points.empty() && points.back() < points.front()
                ? resample(Points(points.rbegin(), points.rend()), step) : resample(points, step);
            xyz.insert(xyz.end(), s.xyz.begin(), s.xyz.end());
            arc.insert(arc.end(), s.arc.begin(), s.arc.end());
            owner.insert(owner.end(), s.xyz.size(), k);
            starts.push_back(xyz.size());
            // Match gradient(arc): full one-sided weights at the endpoints.
            for (size_t i = 0; i < s.arc.size(); ++i) {
                size_t a = i ? i-1 : i, b = std::min(i+1, s.arc.size()-1);
                weight.push_back(a == b ? 0 : (s.arc[b]-s.arc[a])/(b-a));
            }
        }
        order.resize(xyz.size());
        std::iota(order.begin(), order.end(), size_t{0});
        build(0, order.size(), 0);
    }

    template<class F> void near(Vec p, double radius, F hit) const {
        visit(p, radius, 0, order.size(), 0, hit);
    }
};
} // namespace fq
