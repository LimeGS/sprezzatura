// Standalone strict-strip atlas validation. A connected triangulated disk,
// mapped with all positive faces and a simple boundary, has degree one.
// Triangles in the same domain cannot then overlap in positive area.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
namespace {
struct P {
  double x, y;
};
struct Edge {
  int a, b;
  double lo, hi, l, h;
};
int orient(P a, P b, P c) {
  const long double x = static_cast<long double>(b.x) - a.x;
  const long double y = static_cast<long double>(b.y) - a.y;
  const long double u = static_cast<long double>(c.x) - a.x;
  const long double v = static_cast<long double>(c.y) - a.y;
  const long double p = x * v, q = y * u;
  // Ambiguous signs fail closed.
  const long double tol = (std::abs(p) + std::abs(q)) * 32 *
                          std::numeric_limits<long double>::epsilon();
  return (p - q > tol) - (p - q < -tol);
}
} // namespace
extern "C" int check(int parts, int64_t count, const int *s,
                     const int64_t *offsets, const double *uv, int64_t *stats) {
  if (parts <= 0 || count <= 0 || offsets[0] != 0 || offsets[parts] != count)
    return -1;
  int64_t pairs = 0, faces = 0, edges = 0, candidates = 0;
  std::vector<Edge> boundary;
  std::vector<P> v;
  for (int k = 0; k < parts; k++) {
    const int n = s[4 * k + 3], axis = s[4 * k + 2];
    stats[4] = k;
    if (axis < 0 || axis > 1 || n < 1 || n > 100000000 ||
        offsets[k + 1] - offsets[k] != 2 * (n + 1))
      return -2;
    const int nv = 2 * (n + 1);
    const double *input = uv + 2 * offsets[k];
    v.resize(nv);
    double xmin = input[0], xmax = input[0], ymin = input[1], ymax = input[1];
    for (int j = 0; j < nv; j++) {
      P p{input[2 * j], input[2 * j + 1]};
      if (!std::isfinite(p.x) || !std::isfinite(p.y))
        return -3;
      v[j] = p;
      xmin = std::min(xmin, p.x);
      xmax = std::max(xmax, p.x);
      ymin = std::min(ymin, p.y);
      ymax = std::max(ymax, p.y);
    }
    for (int j = 0; j < 2 * n; j += 2) {
      int b = j + 1 + axis, c = j + 2 - axis;
      if (orient(v[b], v[j], v[c]) != 1 || orient(v[b], v[c], v[j + 3]) != 1)
        return -4;
      faces += 2;
    }
    if (ymax - ymin > xmax - xmin)
      for (auto &p : v)
        std::swap(p.x, p.y);
    boundary.clear();
    auto append = [&](int a, int b) {
      P p = v[a], q = v[b];
      boundary.push_back({a, b, std::min(p.x, q.x), std::max(p.x, q.x),
                          std::min(p.y, q.y), std::max(p.y, q.y)});
    };
    for (int j = 0; j < 2 * n; j += 2) {
      append(j, j + 2);
      append(j + 3, j + 1);
    }
    append(1, 0);
    append(2 * n, 2 * n + 1);
    std::sort(boundary.begin(), boundary.end(),
              [](const Edge &a, const Edge &b) { return a.lo < b.lo; });
    edges += nv;
    for (int a = 0; a < nv; a++) {
      auto f = boundary[a];
      for (int b = a + 1; b < nv && boundary[b].lo <= f.hi; b++) {
        auto g = boundary[b];
        pairs++;
        if (f.h < g.l || g.h < f.l)
          continue;
        if (f.a == g.b || f.b == g.a) {
          // Adjacent edges are allowed to meet at their common endpoint.
          // Reject a collinear reversal, which would imply positive-length
          // contact.
          int center = f.a == g.b ? f.a : f.b;
          int other0 = f.a == g.b ? f.b : f.a;
          int other1 = f.a == g.b ? g.a : g.b;
          const P p = v[center], q = v[other0], r = v[other1];
          if (orient(p, q, r) == 0 &&
              (q.x - p.x) * (r.x - p.x) + (q.y - p.y) * (r.y - p.y) >= 0)
            return -5;
          continue;
        }
        candidates++;
        const P p = v[f.a], q = v[f.b], r = v[g.a], t = v[g.b];
        if (orient(p, q, r) * orient(p, q, t) > 0 ||
            orient(r, t, p) * orient(r, t, q) > 0)
          continue;
        return -6;
      }
    }
  }
  stats[0] = faces;
  stats[1] = edges;
  stats[2] = pairs;
  stats[3] = candidates;
  stats[4] = -1;
  return 0;
}
