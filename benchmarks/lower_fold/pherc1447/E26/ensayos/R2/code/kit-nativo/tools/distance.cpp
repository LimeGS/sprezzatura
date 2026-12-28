// Nearest point on a triangle soup in the native CT coordinate frame.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace {
using I = std::int32_t;
using P = std::array<double, 3>;
constexpr double inf = std::numeric_limits<double>::infinity();
P load(const double *p, std::size_t i) {
  return {p[3 * i], p[3 * i + 1], p[3 * i + 2]};
}
P sub(P a, P b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
P cross(P a, P b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
double dot(P a, P b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double segment2(P p, P a, P b) {
  auto d = sub(b, a), r = sub(p, a);
  double s = dot(d, d);
  if (s == 0)
    return dot(r, r);
  double t = std::clamp(dot(r, d) / s, 0., 1.);
  if (t == 1.)
    r = sub(p, b);
  else
    for (int j = 0; j < 3; ++j)
      r[j] -= d[j] * t;
  return dot(r, r);
}
double triangle2(P p, P a, P b, P c) {
  auto ab = sub(b, a), ac = sub(c, a), ap = sub(p, a), n = cross(ab, ac);
  double den = dot(n, n);
  if (den > 0 && dot(cross(ab, ap), n) >= 0 && dot(cross(ap, ac), n) >= 0 &&
      dot(cross(sub(c, b), sub(p, b)), n) >= 0) {
    double h = dot(ap, n);
    return h * h / den;
  }
  // This also handles repeated corners and collinear faces.
  return std::min({segment2(p, a, b), segment2(p, b, c), segment2(p, c, a)});
}
struct Node {
  P lo{inf, inf, inf}, hi{-inf, -inf, -inf};
  I first = 0, end = 0, right = 0;
  void add(P v) {
    for (int k = 0; k < 3; k++) {
      lo[k] = std::min(lo[k], v[k]);
      hi[k] = std::max(hi[k], v[k]);
    }
  }
  double bound(P p) const {
    double d = 0;
    for (int j = 0; j < 3; ++j) {
      double x = p[j] - std::clamp(p[j], lo[j], hi[j]);
      d += x * x;
    }
    return d;
  }
};
struct Tree {
  const double *points;
  const I *faces;
  std::vector<I> ids;
  std::vector<Node> nodes;
  P vertex(std::size_t face, int j) const {
    return load(points, faces[3 * face + j]);
  }
  I build(I first, I end) {
    I pos = static_cast<I>(nodes.size());
    nodes.emplace_back();
    Node n;
    n.first = first;
    n.end = end;
    for (I i = first; i < end; ++i)
      for (int j = 0; j < 3; ++j)
        n.add(vertex(ids[i], j));
    if (end - first > 8) {
      int axis = 0;
      for (int j = 1; j < 3; ++j)
        if (n.hi[j] - n.lo[j] > n.hi[axis] - n.lo[axis])
          axis = j;
      auto center = [&](I id) {
        return vertex(id, 0)[axis] + vertex(id, 1)[axis] + vertex(id, 2)[axis];
      };
      I middle = first + (end - first) / 2;
      std::nth_element(ids.begin() + first, ids.begin() + middle,
                       ids.begin() + end,
                       [&](I a, I b) { return center(a) < center(b); });
      build(first, middle);
      n.right = build(middle, end);
    }
    nodes[pos] = n;
    return pos;
  }
  void visit(I index, P p, double &best, I &hit) const {
    const Node &n = nodes[index];
    if (n.right) {
      I a = index + 1, b = n.right;
      double x = nodes[a].bound(p), y = nodes[b].bound(p);
      if (y < x) {
        std::swap(a, b);
        std::swap(x, y);
      }
      if (x <= best)
        visit(a, p, best, hit);
      if (y <= best)
        visit(b, p, best, hit);
      return;
    }
    for (I i = n.first; i < n.end; ++i) {
      I id = ids[i];
      double d = triangle2(p, vertex(id, 0), vertex(id, 1), vertex(id, 2));
      if (d < best || (d == best && id < hit)) {
        best = d;
        hit = id;
      }
    }
  }
};
} // namespace
extern "C" int nearest_faces(const double *p, const I *t, I nf, const double *q,
                             std::size_t nq, double *d, I *ids) noexcept {
  try {
    Tree tree{p, t, {}, {}};
    tree.ids.resize(nf);
    std::iota(tree.ids.begin(), tree.ids.end(), 0);
    tree.nodes.reserve(nf / 3 + 1);
    tree.build(0, nf);
    for (std::size_t i = 0; i < nq; ++i) {
      double best = inf;
      I hit = -1;
      tree.visit(0, load(q, i), best, hit);
      if (hit < 0 || !std::isfinite(best))
        return 1;
      d[i] = std::sqrt(best);
      ids[i] = hit;
    }
    return 0;
  } catch (...) {
    return 2;
  }
}
