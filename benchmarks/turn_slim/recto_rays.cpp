// E20 independent reference-ray audit. Coordinates and ray depth are CT voxels.
// Compile with g++ -std=c++20 -O3 -shared -fPIC recto_rays.cpp -o recto_rays.so
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using Id = std::int64_t;
using Vec = std::array<double, 3>;
using Face = std::array<Id, 3>;
constexpr double reach = 12;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double tol = 1e-7;

Vec sub(Vec a, Vec b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec cross(Vec a, Vec b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double dot(Vec a, Vec b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
struct Hit {
    double low = inf, high = -inf;
    void test(Vec p, Vec n, Vec a, Vec b, Vec c) {
        Vec e = sub(b, a), f = sub(c, a), s = sub(p, a), h = cross(n, f), q = cross(s, e);
        double d = dot(e, h);
        if (std::abs(d) < 1e-12) {
            // A coplanar segment has no unique normal intersection.
            // Clip the segment in barycentric coordinates. Fail closed on contact.
            Vec z = cross(e, f);
            double area2 = dot(z, z);
            if (std::abs(dot(z, s)) > 1e-9 * std::sqrt(area2) + reach * std::abs(d))
                return;
            double u = dot(cross(s, f), z) / area2, v = dot(cross(e, s), z) / area2;
            double du = dot(h, z) / area2, dv = dot(cross(e, n), z) / area2;
            double left = -reach, right = reach;
            auto clip = [&](double x, double rate) {
                if (rate > 0)
                    left = std::max(left, (-tol - x) / rate);
                else if (rate < 0)
                    right = std::min(right, (-tol - x) / rate);
                else if (x < -tol)
                    left = inf;
            };
            clip(u, du);
            clip(v, dv);
            clip(1 - u - v, -du - dv);
            if (left <= right) {
                low = -reach;
                high = reach;
            }
            return;
        }
        double u = dot(s, h) / d, v = dot(n, q) / d, t = dot(f, q) / d;
        if (u >= -tol && v >= -tol && u + v <= 1 + tol && std::abs(t) <= reach) {
            low = std::min(low, t);
            high = std::max(high, t);
        }
    }
};
struct Node {
    Vec lo{inf, inf, inf}, hi{-inf, -inf, -inf};
    Id first = 0, end = 0, right = 0;
    bool contains(Vec p, Vec n) const {
        double a = -reach, b = reach;
        for (int i = 0; i < 3; ++i) {
            // Include the full barycentric tolerance at the bounding faces.
            double pad = tol * (1 + 3 * (hi[i] - lo[i]));
            double x = lo[i] - pad - p[i], y = hi[i] + pad - p[i];
            if (n[i] == 0) {
                if (x > 0 || y < 0)
                    return false;
                continue;
            }
            x /= n[i];
            y /= n[i];
            if (x > y)
                std::swap(x, y);
            a = std::max(a, x);
            b = std::min(b, y);
            if (a > b)
                return false;
        }
        return true;
    }
};
struct Tree {
    const Vec *x;
    std::vector<Face> faces;
    std::vector<Node> nodes;
    Id build(Id first, Id end) {
        Id idx = static_cast<Id>(nodes.size());
        nodes.emplace_back();
        Node box;
        box.first = first;
        box.end = end;
        for (Id i = first; i < end; ++i)
            for (Id v : faces[i])
                for (int k = 0; k < 3; ++k) {
                    box.lo[k] = std::min(box.lo[k], x[v][k]);
                    box.hi[k] = std::max(box.hi[k], x[v][k]);
                }
        if (end - first > 8) {
            Id mid = first + (end - first) / 2;
            Vec d = sub(box.hi, box.lo);
            auto k = std::max_element(d.begin(), d.end()) - d.begin();
            auto key = [&](Face a) { return x[a[0]][k] + x[a[1]][k] + x[a[2]][k]; };
            std::nth_element(faces.begin() + first, faces.begin() + mid, faces.begin() + end,
                             [&](Face a, Face b) { return key(a) < key(b); });
            build(first, mid);
            box.right = build(mid, end);
        }
        nodes[idx] = box;
        return idx;
    }
    void query(Id idx, Vec p, Vec n, Hit &h) const {
        const Node &b = nodes[idx];
        if (!b.contains(p, n))
            return;
        if (b.right) {
            query(idx + 1, p, n, h);
            query(b.right, p, n, h);
        } else
            for (Id i = b.first; i < b.end; ++i) {
                auto [a, c, d] = faces[i];
                h.test(p, n, x[a], x[c], x[d]);
            }
    }
};
} // namespace
extern "C" int recto_hits(Id count, const Vec *origin, const Vec *normal, Id nv, const Vec *xyz, Id nf,
                          const Face *faces, double *out) {
    try {
        if (count < 1 || nv < 3 || nf < 1)
            return 1;
        for (Id j = 0; j < nf; ++j) {
            for (Id v : faces[j])
                if (v < 0 || v >= nv)
                    return 1;
            auto [a, b, c] = faces[j];
            auto z = cross(sub(xyz[b], xyz[a]), sub(xyz[c], xyz[a]));
            if (!(dot(z, z) > 0 && std::isfinite(dot(z, z))))
                return 1;
        }
        Tree t{xyz, std::vector<Face>(faces, faces + nf), {}};
        t.build(0, nf);
        for (Id j = 0; j < count; ++j) {
            Hit h;
            t.query(0, origin[j], normal[j], h);
            out[2 * j] = h.low;
            out[2 * j + 1] = h.high;
        }
        return 0;
    } catch (...) {
        return 1;
    }
}
