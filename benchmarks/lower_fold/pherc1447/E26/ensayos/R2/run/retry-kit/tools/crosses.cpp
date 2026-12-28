// Proper segment/triangle intersections strictly inside both. Excludes
// coplanarity, tangencies and edge/vertex hits. One witness per face pair.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
namespace {
using I = std::array<int, 3>;
using P = std::array<double, 3>;
using V = std::array<double, 3>;
V sub(P a, P b) {
  return {double(a[0]) - b[0], double(a[1]) - b[1], double(a[2]) - b[2]};
}
V cross(V a, V b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
double dot(V a, V b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
bool pierce(P p, P q, P a, P b, P c, V &out) {
  V e = sub(b, a), f = sub(c, a), dir = sub(q, p), s = sub(p, a),
    h = cross(dir, f), r = cross(s, e);
  double den = dot(e, h);
  if (std::abs(den) < 1e-10)
    return false;
  double u = dot(s, h) / den, v = dot(dir, r) / den, t = dot(f, r) / den;
  constexpr double eps = 1e-7;
  if (u > eps && v > eps && u + v < 1 - eps && t > eps && t < 1 - eps) {
    for (int k = 0; k < 3; k++)
      out[k] = p[k] + dir[k] * t;
    return true;
  }
  return false;
}
struct Box {
  P lo{1e20f, 1e20f, 1e20f}, hi{-1e20f, -1e20f, -1e20f};
  void add(P p) {
    for (int k = 0; k < 3; k++) {
      lo[k] = std::min(lo[k], p[k]);
      hi[k] = std::max(hi[k], p[k]);
    }
  }
  bool overlap(const Box &o) const {
    for (int k = 0; k < 3; k++)
      if (lo[k] > o.hi[k] || hi[k] < o.lo[k])
        return false;
    return true;
  }
};
struct Node : Box {
  int first = 0, end = 0, right = 0;
};
struct Tree {
  const P *a;
  const I *fa;
  const P *b;
  const I *fb;
  std::vector<int> ids;
  std::vector<Node> nodes;
  int *pairs;
  V *pts;
  int cap, total = 0;
  int build(int s, int e) {
    int j = nodes.size();
    nodes.emplace_back();
    Node z;
    z.first = s;
    z.end = e;
    for (int t = s; t < e; t++)
      for (int v : fb[ids[t]])
        z.add(b[v]);
    if (e - s > 12) {
      int axis = 0;
      for (int k = 1; k < 3; k++)
        if (z.hi[k] - z.lo[k] > z.hi[axis] - z.lo[axis])
          axis = k;
      auto mid = [&](int id) {
        auto f = fb[id];
        return b[f[0]][axis] + b[f[1]][axis] + b[f[2]][axis];
      };
      int m = (s + e) / 2;
      std::nth_element(ids.begin() + s, ids.begin() + m, ids.begin() + e,
                       [&](int l, int r) { return mid(l) < mid(r); });
      build(s, m);
      z.right = build(m, e);
    }
    nodes[j] = z;
    return j;
  }
  void query(int node, int i, const Box &box) {
    const Node &n = nodes[node];
    if (!n.overlap(box))
      return;
    if (n.right) {
      query(node + 1, i, box);
      query(n.right, i, box);
      return;
    }
    auto x = fa[i];
    for (int s = n.first; s < n.end; s++) {
      int j = ids[s];
      auto y = fb[j];
      Box z;
      for (int t : y)
        z.add(b[t]);
      if (!z.overlap(box))
        continue;
      V w;
      for (int k = 0; k < 3; k++) {
        int r = (k + 1) % 3;
        if (pierce(a[x[k]], a[x[r]], b[y[0]], b[y[1]], b[y[2]], w) ||
            pierce(b[y[k]], b[y[r]], a[x[0]], a[x[1]], a[x[2]], w)) {
          if (total < cap) {
            pairs[2 * total] = i;
            pairs[2 * total + 1] = j;
            pts[total] = w;
          }
          total++;
          break;
        }
      }
    }
  }
};
} // namespace
extern "C" int intersections(int na, const P *a, const I *fa, int nb,
                             const P *b, const I *fb, int cap, int *pairs,
                             V *pts) {
  Tree tree{a, fa, b, fb, {}, {}, pairs, pts, cap};
  tree.ids.resize(nb);
  std::iota(tree.ids.begin(), tree.ids.end(), 0);
  tree.nodes.reserve(nb / 3);
  tree.build(0, nb);
  for (int i = 0; i < na; i++) {
    Box z;
    for (int v : fa[i])
      z.add(a[v]);
    tree.query(0, i, z);
  }
  return tree.total;
}
