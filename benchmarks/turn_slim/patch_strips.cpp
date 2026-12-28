// Construct exact one-cell-wide strips in a consistently triangulated grid.
// Source cell order is (B,A,C) and (B,C,D) for
// A=(x,y),B=(x,y+1),C=(x+1,y),D=(x+1,y+1).
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
namespace {
using namespace std;
struct V {
  double x, y;
  V operator+(V q) const { return {x + q.x, y + q.y}; }
  V operator-(V q) const { return {x - q.x, y - q.y}; }
  V operator*(double k) const { return {x * k, y * k}; }
  V normal() const { return {-y, x}; }
};
struct P {
  double x, y, z;
  P operator-(P q) const { return {x - q.x, y - q.y, z - q.z}; }
};
double norm(V x) { return sqrt(x.x * x.x + x.y * x.y); }
double dot(P x, P y) { return x.x * y.x + x.y * y.y + x.z * y.z; }
double norm(P x) { return sqrt(dot(x, x)); }
double cross(V a, V b) { return a.x * b.y - a.y * b.x; }
P cross(P a, P b) {
  return {a.y * b.z - b.y * a.z, a.z * b.x - b.z * a.x, a.x * b.y - b.x * a.y};
}
struct Local {
  double a, b, c;
  Local(P x, P y) {
    a = norm(x);
    b = dot(x, y) / a;
    c = norm(cross(x, y)) / a;
  }
  V place(V o, V t) const {
    V e = t - o;
    return o + (e * b + e.normal() * c) * (1 / norm(e));
  }
  double error(V x, V y) const {
    V m = x * (1 / a), n = (y - m * b) * (1 / c);
    if (!(cross(m, n) > 0))
      throw runtime_error("flip or degenerate surface");
    return fabs(0.5 * norm(V{m.x + n.y, m.y - n.x}) - 1) +
           0.5 * norm(V{m.x - n.y, m.y + n.x});
  }
};
struct Tri {
  V p[3];
  bool first(const Tri &t) const {
    for (int j = 0; j < 3; j++) {
      V a = p[j], b = p[(j + 1) % 3];
      bool sep = true;
      for (V c : t.p) {
        if ((a.x != c.x || a.y != c.y) && (b.x != c.x || b.y != c.y) &&
            cross(b - a, c - a) > 0) {
          sep = false;
          break;
        }
      }
      if (sep)
        return true;
    }
    return false;
  }
  bool overlaps(const Tri &t) const { return !first(t) && !t.first(*this); }
};
struct Cell {
  V a, b, c, d;
  Tri left() const { return {{b, a, c}}; }
  Tri right() const { return {{b, c, d}}; }
  bool overlaps(const Cell &t) const {
    return left().overlaps(t.left()) || left().overlaps(t.right()) ||
           right().overlaps(t.left()) || right().overlaps(t.right());
  }
};
struct Box {
  double x0, y0, x1, y1;
  Box() = default;
  Box(Cell q) {
    x0 = min({q.a.x, q.b.x, q.c.x, q.d.x});
    y0 = min({q.a.y, q.b.y, q.c.y, q.d.y});
    x1 = max({q.a.x, q.b.x, q.c.x, q.d.x});
    y1 = max({q.a.y, q.b.y, q.c.y, q.d.y});
  }
  Box(Box a, Box b) {
    x0 = min(a.x0, b.x0);
    x1 = max(a.x1, b.x1);
    y0 = min(a.y0, b.y0);
    y1 = max(a.y1, b.y1);
  }
  bool intersects(Box b) const {
    return x0 < b.x1 && x1 > b.x0 && y0 < b.y1 && y1 > b.y0;
  }
};
struct Chain {
  int n = 0, capacity = 1;
  vector<Box> boxes;
  vector<Cell> cells;
  Chain(int w) {
    while (capacity < w)
      capacity *= 2;
    boxes.resize(capacity * 2);
    cells.resize(capacity);
  }
  void append(Cell t) {
    cells[n] = t;
    int i = n + capacity;
    boxes[i] = Box(t);
    while (i > 1) {
      if (i % 2 == 0)
        boxes[i / 2] = boxes[i];
      else
        boxes[i / 2] = Box(boxes[i - 1], boxes[i]);
      i /= 2;
    }
    n++;
  }
  bool overlaps(Cell q, Box b, int k, int start, int span) const {
    if (start >= n || !boxes[k].intersects(b))
      return false;
    if (span == 1)
      return q.overlaps(cells[start]);
    return overlaps(q, b, 2 * k, start, span / 2) ||
           overlaps(q, b, 2 * k + 1, start + span / 2, span / 2);
  }
  bool overlaps(Cell q) const {
    return n && overlaps(q, Box(q), 1, 0, capacity);
  }
};
// 1 means vertical. Graph source -> each run top -> below or left -> row start
// -> sink. A source-side cell belongs to a horizontal strip, sink-side to
// vertical. A crossed arc counts exactly one strip start. Arc capacities are
// unit. Repeated DFS on implicit residual edges avoids large graph structures.
static vector<unsigned char> cover(int w, int h, const int *grid, int &flow) {
  const int n = w * h;
  const int step[4] = {-1, w, 1, -w};
  // Bits 0/1 are residual left/down, 2/3 right/up, bit 4 the row-start arc.
  vector<unsigned char> res(n), dead(n), parent(n), dir(n);
  vector<int> seen(n), stack;
  vector<int> sources;
  for (int i = 0; i < n; i++)
    if (grid[i] >= 0) {
      if (i < w || grid[i - w] < 0)
        sources.push_back(i);
      res[i] = (i % w == 0 || grid[i - 1] < 0) ? 16 : 1;
      if (i + w < n && grid[i + w] >= 0)
        res[i] |= 2;
    }
  flow = 0;
  int epoch = 0;
  for (int s : sources)
    if (!dead[s]) {
      stack.clear();
      stack.push_back(s);
      epoch++;
      seen[s] = epoch;
      dir[s] = 0;
      int t = s;
      while (true) {
        if (res[t] & 16) {
          res[t] ^= 16;
          flow++;
          while (t != s) {
            int j = parent[t];
            res[t] ^= 1 << (j ^ 2);
            t -= step[j];
            res[t] ^= 1 << j;
          }
          break;
        }
        bool moved = false;
        while (dir[t] < 4) {
          int j = dir[t]++;
          if (!(res[t] & (1 << j)))
            continue;
          int k = t + step[j];
          if (dead[k] || seen[k] == epoch)
            continue;
          parent[k] = j;
          dir[k] = 0;
          seen[k] = epoch;
          stack.push_back(k);
          t = k;
          moved = true;
          break;
        }
        if (!moved) {
          if (t == s) {
            for (int i : stack)
              dead[i] = 1;
            break;
          }
          t -= step[parent[t]];
        }
      }
    }
  for (int i = 0; i < n; i++)
    dead[i] = !dead[i];
  return dead;
}
} // namespace

// Inputs are contiguous matrices from patch_turn.Lattice. Each occupied
// quad owns two source triangles with IDs 2*quad[i] and 2*quad[i]+1.
// Allocate index[4*n], uv[4*n][2], tri[2*n][3], chart[2*n], stats[7].
// Result is the number of rows used in index/uv, or negative on failure.
extern "C" int strips(int w, int h, int n, int mode, const int *quad,
                      const int *ids, const double *points, int *index,
                      double *uv, int *tri, int *chart, double *stats) {
  using namespace std;
  try {
    if (w < 2 || h < 2 || n < 1 || mode < 0 || mode > 2 ||
        1LL * w * h > 100000000 || n > 1LL * (w - 1) * (h - 1) || !quad ||
        !ids || !points || !index || !uv || !tri || !chart || !stats)
      return -1;
    {
      vector<unsigned char> seen(n);
      int count = 0;
      for (int i = 0; i < w * h; i++)
        if (quad[i] >= 0) {
          int k = quad[i];
          if (i % w == w - 1 || i / w == h - 1 || k >= n || seen[k])
            return -2;
          seen[k] = 1;
          count++;
        }
      if (count != n)
        return -2;
    }
    int flow = -1;
    auto vertical = mode == 2 ? cover(w, h, quad, flow)
                              : vector<unsigned char>(w * h, mode);
    auto point = [&](int i) -> P {
      return {points[3 * i], points[3 * i + 1], points[3 * i + 2]};
    };
    int parts = 0, cells = 0, runs = 0, edges = 0, peak = 0, nuv = 0;
    double err = 0, area = 0, length = 0;
    Chain chain(max(w, h));
    for (int axis = 0; axis < 2; axis++) {
      if (mode != 2 && mode != axis)
        continue;
      int u = axis ? w : 1, v = axis ? 1 : w;
      int W = axis ? h : w, H = axis ? w : h;
      auto push = [&](int i, V q) {
        if (nuv >= 4 * n || ids[i] < 0)
          throw runtime_error("invalid output vertex");
        index[nuv] = ids[i];
        uv[2 * nuv] = axis ? q.y : q.x;
        uv[2 * nuv + 1] = axis ? q.x : q.y;
        nuv++;
      };
      for (int y = 0; y < H - 1; y++) {
        chain.n = 0;
        for (int x = 0; x < W - 1; x++) {
          int i = x * u + y * v;
          if (quad[i] < 0 || vertical[i] != axis) {
            chain.n = 0;
            continue;
          }
          P A = point(i), B = point(i + v), C = point(i + u),
            D = point(i + u + v);
          if (y && quad[i - v] >= 0) {
            edges++;
            length += norm(C - A);
          }
          Local first(A - B, C - B), second(C - B, D - B);
          if (!chain.n)
            runs++;
          for (;;) {
            V a = chain.n ? chain.cells[chain.n - 1].c : V{0, 0};
            V b = chain.n ? chain.cells[chain.n - 1].d : V{0, first.a};
            V c = first.place(b, a), d = second.place(b, c);
            Cell q{a, b, c, d};
            if (chain.overlaps(q)) {
              chain.n = 0;
              continue;
            }
            double e1 = first.error(a - b, c - b),
                   e2 = second.error(c - b, d - b);
            if (!(e1 <= .01 && e2 <= .01))
              return -3;
            err = max({err, e1, e2});
            if (!chain.n) {
              if (x && quad[i - u] >= 0) {
                edges++;
                length += first.a;
              }
              push(i, a);
              push(i + v, b);
              parts++;
            }
            int ai = nuv - 2, bi = nuv - 1, ci = nuv, di = nuv + 1;
            push(i + u, c);
            push(i + v + u, d);
            if (axis)
              swap(bi, ci);
            int j = quad[i];
            int *f = tri + 6 * j;
            f[0] = bi;
            f[1] = ai;
            f[2] = ci;
            f[3] = bi;
            f[4] = ci;
            f[5] = di;
            chart[2 * j] = chart[2 * j + 1] = parts - 1;
            chain.append(q);
            peak = max(peak, chain.n);
            cells++;
            area += .5 * (first.a * first.c + second.a * second.c);
            break;
          }
        }
      }
    }
    if (cells != n || nuv != 2 * (n + parts) || (mode == 2 && flow != runs))
      return -4;
    stats[0] = parts;
    stats[1] = runs;
    stats[2] = peak;
    stats[3] = edges;
    stats[4] = length;
    stats[5] = err;
    stats[6] = area;
    return nuv;
  } catch (...) {
    return -5;
  }
}
