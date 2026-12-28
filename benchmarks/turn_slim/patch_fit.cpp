// E21, offline UV fit for an extracted four-voxel turn lattice.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>

using std::vector;
struct XY {
  double x = 0, y = 0;
  XY operator+(XY b) const { return {x + b.x, y + b.y}; }
  XY operator-(XY b) const { return {x - b.x, y - b.y}; }
  XY operator*(double s) const { return {x * s, y * s}; }
  XY &operator+=(XY b) {
    x += b.x;
    y += b.y;
    return *this;
  }
  XY &operator-=(XY b) {
    x -= b.x;
    y -= b.y;
    return *this;
  }
};
inline double det(XY a, XY b) { return a.x * b.y - a.y * b.x; }
inline double dot(XY a, XY b) { return a.x * b.x + a.y * b.y; }
inline double sq(XY a) { return dot(a, a); }
inline double norm(XY a) { return sqrt(sq(a)); }
struct P {
  double x, y, z;
  P operator-(P b) const { return {x - b.x, y - b.y, z - b.z}; }
};
inline double dot(P a, P b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline P cross(P a, P b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double norm(P a) { return sqrt(dot(a, a)); }
// Upper triangular physical edge frame and weight.
struct M {
  double a, b, c, weight;
  M(P x, P y) {
    a = norm(x);
    b = dot(x, y) / a;
    c = norm(cross(x, y)) / a;
    weight = std::min(2., 32. / (a * a + b * b + c * c));
  }
  double error(XY u, XY v) const {
    XY x = u * (1 / a), y = (v - x * b) * (1 / c);
    return fabs(.5 * norm(XY{x.x + y.y, x.y - y.x}) - 1) +
           .5 * norm(XY{x.x - y.y, x.y + y.x});
  }
};
struct Tri {
  int i, j, k;
  M m;
};
using Vec = vector<XY>;
// Additive multilevel preconditioner on a rectangular background lattice.
struct Levels {
  struct Level {
    int w, h;
    Vec b;
  };
  vector<Level> levels;
  Levels(int w, int h) {
    while (true) {
      levels.push_back({w, h, Vec(w * h)});
      if (std::min(w, h) <= 3)
        break;
      w = w / 2 + 1;
      h = h / 2 + 1;
    }
  }
  void apply(const Vec &g, Vec &z) {
    levels[0].b = g;
    for (int k = 1; k < (int)levels.size(); k++) {
      auto &[w, h, f] = levels[k - 1];
      auto &[u, v, b] = levels[k];
      std::fill(b.begin(), b.end(), XY{});
      for (int i = 0; i < h; i++) {
        for (int j = 0; j < w; j += 2) {
          XY q = f[i * w + j];
          if (j > 0)
            q += f[i * w + j - 1] * .5;
          if (j + 1 < w)
            q += f[i * w + j + 1] * .5;
          int t = (i / 2) * u + j / 2;
          if (i % 2) {
            b[t] += q * .5;
            b[t + u] += q * .5;
          } else
            b[t] += q;
        }
        if (w % 2 == 0) {
          XY q = f[(i + 1) * w - 1] * .5;
          int t = (i / 2) * u + w / 2;
          if (i % 2) {
            b[t] += q * .5;
            b[t + u] += q * .5;
          } else
            b[t] += q;
        }
      }
    }
    for (int k = int(levels.size()) - 1; k > 0; k--) {
      auto &[w, h, f] = levels[k - 1];
      auto &[u, v, b] = levels[k];
      for (int i = 0; i < h; i++) {
        int t = (i / 2) * u;
        if (i % 2) {
          for (int j = 0; j < w; j += 2, t++) {
            XY q = (b[t] + b[t + u]) * .5;
            f[i * w + j] += q;
            if (j + 1 < w)
              f[i * w + j + 1] += q * .5 + (b[t + 1] + b[t + 1 + u]) * .25;
          }
        } else {
          for (int j = 0; j < w; j += 2, t++) {
            f[i * w + j] += b[t];
            if (j + 1 < w)
              f[i * w + j + 1] += (b[t] + b[t + 1]) * .5;
          }
        }
      }
    }
    z.swap(levels[0].b);
  }
};
struct Patch {
  int w, h;
  Vec uv;
  vector<Tri> faces;
  Patch(int w, int h, const P *x, const unsigned char *mask, int stride)
      : w(w), h(h), uv(w * h) {
    faces.reserve(2 * (w - 1) * (h - 1));
    for (int r = 0; r < h; r++)
      for (int c = 0; c < w; c++) {
        int a = r * stride + c, i = r * w + c;
        uv[i] = {c * 4., r * 4.};
        if (c + 1 == w || r + 1 == h || !mask[a])
          continue;
        faces.push_back(
            {i, i + 1, i + w, M(x[a + 1] - x[a], x[a + stride] - x[a])});
        int j = a + stride + 1;
        faces.push_back({i + w + 1, i + w, i + 1,
                         M(x[j - 1] - x[j], x[j - stride] - x[j])});
      }
  }
  // Minimize the rotation-invariant metric residual on a free boundary.
  void fit(int iters) {
    Vec g(w * h), p(w * h), d(w * h), z(w * h);
    Levels pre(w, h);
    double prev = 0;
    for (int it = 0; it < iters; it++) {
      std::fill(g.begin(), g.end(), XY{});
      for (auto &t : faces) {
        auto [a, b, c, wt] = t.m;
        auto x = uv[t.j] - uv[t.i], y = uv[t.k] - uv[t.i];
        XY rot = {a * x.x + b * y.x + c * y.y, a * x.y + b * y.y - c * y.x};
        rot = rot * (1 / std::max(1e-30, norm(rot)));
        XY r = (x - rot * a) * wt,
           s = (y - rot * b - XY{-rot.y, rot.x} * c) * wt;
        g[t.j] += r;
        g[t.k] += s;
        g[t.i] -= r + s;
      }
      pre.apply(g, z);
      double gg = 0, cross = 0;
      for (int k = 0; k < w * h; k++) {
        gg += dot(g[k], z[k]);
        cross += dot(g[k], p[k]);
      }
      if (gg < 1.e-16)
        break;
      double beta = prev > 0 ? std::clamp((gg - cross) / prev, 0., .97) : 0;
      p.swap(z);
      prev = gg;
      double gd = 0, dd = 0;
      for (int k = 0; k < w * h; k++) {
        d[k] = p[k] + d[k] * beta;
        gd += dot(d[k], g[k]);
      }
      if (gd <= 0) {
        d = p;
        gd = gg;
      }
      for (auto &t : faces)
        dd += t.m.weight * (sq(d[t.j] - d[t.i]) + sq(d[t.k] - d[t.i]));
      double alpha = -1.15 * gd / std::max(dd, 1e-30);
      for (int k = 0; k < w * h; k++)
        uv[k] += d[k] * alpha;
    }
  }
};

struct Edge {
  int a, b;
};
struct Repair {
  Patch &p;
  int w, h;
  vector<Edge> border;
  vector<int> cells;
  vector<int> labels;
  int parts = 0;
  Repair(Patch &m) : p(m), w(m.w), h(m.h), cells(w * h, -1) {
    for (int i = 0; i < (int)p.faces.size(); i += 2)
      cells[p.faces[i].i] = i / 2;
    labels.resize(p.faces.size() / 2, -1);
    for (int i = 0; i < (int)p.faces.size(); i += 2) {
      int a = p.faces[i].i;
      if (a < w || cells[a - w] < 0)
        border.push_back({a, a + 1});
      if (cells[a + 1] < 0)
        border.push_back({a + 1, a + w + 1});
      if (cells[a + w] < 0)
        border.push_back({a + w + 1, a + w});
      if (a % w == 0 || cells[a - 1] < 0)
        border.push_back({a + w, a});
      if (labels[i / 2] >= 0)
        continue;
      vector<int> q = {a};
      labels[i / 2] = parts;
      while (!q.empty()) {
        int b = q.back();
        q.pop_back();
        for (int z : {b - 1, b + 1, b - w, b + w})
          if (z >= 0 && cells[z] >= 0 && labels[cells[z]] < 0) {
            q.push_back(z);
            labels[cells[z]] = parts;
          }
      }
      parts++;
    }
  }
  vector<int> fails() {
    const Vec &u = p.uv;
    vector<int> bad;
    for (auto &t : p.faces)
      if (det(u[t.j] - u[t.i], u[t.k] - u[t.i]) < .01) {
        bad.insert(bad.end(), {t.i, t.j, t.k});
      }
    struct Box {
      double lo, hi, ymin, ymax;
      int a, b;
    };
    vector<Box> boxes;
    boxes.reserve(border.size());
    for (auto [a, b] : border) {
      auto x = u[a], y = u[b];
      boxes.push_back({std::min(x.x, y.x), std::max(x.x, y.x),
                       std::min(x.y, y.y), std::max(x.y, y.y), a, b});
    }
    std::sort(boxes.begin(), boxes.end(),
              [](auto a, auto b) { return a.lo < b.lo; });
    for (int i = 0; i < int(boxes.size()); i++) {
      auto f = boxes[i];
      auto a = u[f.a], b = u[f.b];
      for (int j = i + 1; j < int(boxes.size()) && boxes[j].lo <= f.hi; j++) {
        auto g = boxes[j];
        if (g.ymin > f.ymax || g.ymax < f.ymin || f.a == g.a || f.a == g.b ||
            f.b == g.a || f.b == g.b)
          continue;
        auto c = u[g.a], d = u[g.b];
        if (det(b - a, c - a) * det(b - a, d - a) <= 0 &&
            det(d - c, a - c) * det(d - c, b - c) <= 0)
          bad.insert(bad.end(), {f.a, f.b, g.a, g.b});
      }
    }
    std::sort(bad.begin(), bad.end());
    bad.erase(std::unique(bad.begin(), bad.end()), bad.end());
    return bad;
  }
  XY base(int i) { return {4. * (i % w), 4. * (i / w)}; }
  // Project small or negative signed areas along the area gradient.
  void untangle(bool full) {
    Vec &u = p.uv;
    for (int pass = 0; pass < (full ? 36 : 7); ++pass) {
      int n = 0;
      for (auto &t : p.faces) {
        XY a = u[t.j] - u[t.i], b = u[t.k] - u[t.i];
        double o = det(a, b);
        if (o >= .04)
          continue;
        XY g = {b.y, -b.x}, h = {-a.y, a.x};
        double k = (.08 - o) / std::max(1.e-9, sq(g) + sq(h) + sq(g + h));
        k = std::min(.65, k);
        u[t.i] -= (g + h) * k;
        u[t.j] += g * k;
        u[t.k] += h * k;
        ++n;
      }
      if (!n)
        break;
    }
  }
  bool fix(bool full) {
    untangle(full);
    Vec &u = p.uv;
    vector<int> tag(w * h, -1);
    vector<unsigned char> active(w * h);
    for (auto &t : p.faces)
      active[t.i] = active[t.j] = active[t.k] = 1;
    for (int pass = 0; pass < (full ? 60 : 42); pass++) {
      if (full && pass > 0) {
        untangle(full);
      }
      auto nodes = fails();
      if (nodes.empty())
        return true;
      // Smooth only active nodes near residual failures. Inactive
      // background nodes carry no observations of the surface.
      int r = full ? 1 + std::min(4, pass / 10) : std::min(24, 1 << (pass / 7));
      vector<int> change;
      for (int id : nodes) {
        int y = id / w, x = id % w;
        for (int i = std::max(0, y - r); i <= std::min(h - 1, y + r); i++)
          for (int j = std::max(0, x - r); j <= std::min(w - 1, x + r); j++) {
            int z = i * w + j;
            if ((!full || active[z]) && tag[z] != pass) {
              change.push_back(z);
              tag[z] = pass;
            }
          }
      }
      Vec values;
      for (int z : change) {
        int i = z / w, j = z % w;
        XY v = {};
        int n = 0;
        for (int di : {-r, 0, r})
          for (int dj : {-r, 0, r}) {
            if ((di == 0 && dj == 0) || i + di < 0 || i + di >= h ||
                j + dj < 0 || j + dj >= w)
              continue;
            int a = z + di * w + dj;
            if (full && !active[a])
              continue;
            v += u[a] - base(a);
            n++;
          }
        if (n == 0)
          v = u[z] - base(z);
        else
          v = v * (1. / n);
        values.push_back(u[z] * .26 + (base(z) + v) * .74);
      }
      for (int k = 0; k < (int)change.size(); k++)
        u[change[k]] = values[k];
    }
    return fails().empty();
  }
};
// Gradient of a soft exceedance count plus a coercive strain term.
// Huber-like roll off keeps poorly conditioned slivers from dominating.
double curve(double e, double t, double width, double gain) {
  return gain * std::max(0., 1. - std::abs(e - t) / width);
}
void polish(Patch &a, int iters) {
  int n = a.uv.size();
  Vec g(n), d(n), p(n), z(n);
  Levels pre(a.w, a.h);
  double prev = 0;
  for (int it = 0; it < iters; it++) {
    std::fill(g.begin(), g.end(), XY{});
    for (auto &t : a.faces) {
      auto [A, B, C, W] = t.m;
      XY x = (a.uv[t.j] - a.uv[t.i]) * (1. / A),
         y = (a.uv[t.k] - a.uv[t.i] - x * B) * (1. / C);
      XY q = (x + XY{y.y, -y.x}) * .5, r = x - q;
      double s = sqrt(sq(q) + 1.e-9), v = sqrt(sq(r) + 1e-6),
             h = sqrt((s - 1) * (s - 1) + 1e-6);
      double e = h + v;
      double b = std::min(0., s - v - .08);
      double wt = std::min(45., 1.8 * A * A * C * C / (A * A + B * B + C * C));
      double g0 = .022 * e + curve(e, .03, .013, .001) +
                  curve(e, .10, .035, .042) + curve(e, .20, .083, .19);
      XY dq = q * ((g0 * (s - 1) / h + .35 * b) * wt * .5 / s),
         dr = r * ((g0 - .35 * b) * wt * .5 / v);
      XY dy = XY{dr.y - dq.y, dq.x - dr.x} * (1. / C);
      XY dx = (dq + dr - dy * B) * (1. / A);
      g[t.j] += dx;
      g[t.k] += dy;
      g[t.i] -= dx + dy;
    }
    pre.apply(g, z);
    double gg = 0, cr = 0;
    for (int k = 0; k < n; k++) {
      gg += dot(g[k], z[k]);
      cr += dot(g[k], p[k]);
    }
    if (gg < 1e-18)
      break;
    double beta = prev > 0 ? std::clamp((gg - cr) / prev, 0., .56) : 0;
    p.swap(z);
    prev = gg;
    double alpha = it * 3 < iters * 2 ? .145 : .065;
    for (int k = 0; k < n; k++) {
      d[k] = p[k] + d[k] * beta;
      a.uv[k] -= d[k] * alpha;
    }
  }
}

// Outer decisions and acceptance rely on exact face and physical-area
// quantiles. This smooth surrogate is only used for the UV search.
struct QuantilePolish {
  double reg, orient, gain, narrow;
  static double squared(double z) { return z * z; }
  // Soft exceedance indicator for a threshold c. Integrate a
  // triangular kernel with half-width w and accumulate its slope.
  static double hill(double e, double c, double w, double height, double &gl) {
    double d = (e - c) / w;
    if (d <= -1)
      return 0;
    if (d >= 1)
      return height * w;
    gl += height * (1 - std::abs(d));
    return height * w * (d < 0 ? .5 * squared(1 + d) : 1 - .5 * squared(1 - d));
  }

  double gradient(const Patch &a, Vec &g, bool eval) const {
    if (eval)
      std::fill(g.begin(), g.end(), XY{});
    double energy = 0;
    for (auto &t : a.faces) {
      auto [A, B, C, W] = t.m;
      XY x = (a.uv[t.j] - a.uv[t.i]) * (1. / A),
         y = (a.uv[t.k] - a.uv[t.i] - x * B) * (1. / C);
      // Split J into conformal p and anti-conformal q parts. The signed
      // principal stretches are |p| +/- |q|. Smooth the two absolute
      // values in max(|stretch - 1|) to get a differentiable objective.
      XY p = (x + XY{y.y, -y.x}) * .5, q = x - p;
      double r = std::sqrt(sq(p) + .00000001), s = std::sqrt(sq(q) + .000001),
             d = std::sqrt(squared(r - 1.) + .000001);
      double h = std::min(0., r - s - .025), e = s + d;
      // Cap the scale and downweight nearly singular 3-D triangles.
      double w = std::min(25., 1.9 * A * A * C * C / (A * A + B * B + C * C));
      double gl = reg * e;
      double loss = .5 * reg * e * e + .5 * orient * h * h;
      loss += hill(e, .03, .012, .0025, gl);
      loss += hill(e, .10, .024, gain, gl);
      loss += hill(e, .20, .060 * narrow, .138, gl);
      energy += w * loss;
      if (eval) {
        XY dp = p * ((gl * (r - 1) / d + orient * h) * w * .5 / r),
           dq = q * ((gl - orient * h) * w * .5 / s);
        XY dx = dp + dq, dy = XY{dq.y - dp.y, dp.x - dq.x} * (1. / C);
        XY R = (dx - dy * B) * (1. / A);
        g[t.j] += R;
        g[t.k] += dy;
        g[t.i] -= R + dy;
      }
    }
    return energy;
  }
  void optimize(Patch &a, int iters) const {
    int n = a.uv.size();
    Vec g(n), p(n), d(n), z(n), X(n);
    // Preconditioned Polak-Ribiere with a sufficient decrease test.
    // Restart on poor descent and abandon failed backtracking steps.
    Levels pre(a.w, a.h);
    double prev = 0, beta = 0, alpha = .25;
    for (int it = 0; it < iters; it++) {
      double E = gradient(a, g, true);
      pre.apply(g, z);
      double gg = 0, cr = 0;
      for (int k = 0; k < n; k++) {
        gg += dot(g[k], z[k]);
        cr += dot(g[k], p[k]);
      }
      if (gg < 1.e-20)
        break;
      beta = prev > 0 ? std::clamp((gg - cr) / prev, 0., .95) : 0.;
      p.swap(z);
      prev = gg;
      double gd = 0;
      for (int k = 0; k < n; k++) {
        d[k] = p[k] + d[k] * beta;
        gd += dot(d[k], g[k]);
      }
      if (gd <= .05 * gg) {
        d = p;
        gd = gg;
      }
      X.swap(a.uv);
      alpha = std::min(2., alpha * 1.6);
      for (int trial = 0; trial < 14; trial++) {
        for (int k = 0; k < n; k++)
          a.uv[k] = X[k] - d[k] * alpha;
        double E2 = gradient(a, g, false);
        if (E2 < E - .03 * alpha * gd)
          break;
        if (trial == 13) {
          a.uv.swap(X);
          return;
        }
        alpha *= .5;
      }
    }
  }
};
inline void polish(Patch &p) {
  // First distribute strain near the 10% and 20% thresholds. Then put
  // less weight on the 10% threshold and widen the capture range at 20%.
  QuantilePolish{.04, .4, .026, 1.4}.optimize(p, 32);
  QuantilePolish{.012, .45, .01, 1.8}.optimize(p, 40);
}

// Run once after orientation repair. Restrict updates to a ring around
// high-stretch faces. This is a local heuristic. Accept candidates only
// after checking orientation, overlaps and both sets of quantiles.
struct LocalClamp {
  Patch &p;
  bool conservative = false;
  vector<unsigned char> move;
  vector<int> active;
  vector<int> last;
  int epoch = 1;
  vector<float> mobility;
  Vec old;
  vector<Edge> border;
  struct Guard {
    int i, j, k;
  };
  vector<Guard> guards;
  struct Weights {
    double a, b, c;
  };
  Weights weights(const auto &t) {
    return {mobility[t.i], mobility[t.j], mobility[t.k]};
  }
  bool any(const Tri &t) { return move[t.i] || move[t.j] || move[t.k]; }
  void add(vector<unsigned char> &m, const Tri &t) {
    m[t.i] = m[t.j] = m[t.k] = 1;
  }
  double err(const Tri &t) {
    return t.m.error(p.uv[t.j] - p.uv[t.i], p.uv[t.k] - p.uv[t.i]);
  }
  LocalClamp(Patch &m, double trigger, int radius) : p(m), move(m.uv.size()) {
    for (auto &t : p.faces)
      if (err(t) > trigger)
        add(move, t);
    for (int k = 0; k < radius; k++) {
      auto next = move;
      for (auto &t : p.faces)
        if (any(t))
          add(next, t);
      move.swap(next);
    }
    for (int k = 0; k < (int)p.faces.size(); k++)
      if (any(p.faces[k]))
        active.push_back(k);
  }
  // Minimum weighted squared displacement to the supporting plane.
  void project(const auto &t, XY a, XY b, double gap, double relax) {
    XY c = a + b;
    auto [i, j, k] = weights(t);
    double den = sq(a) * j + sq(b) * k + sq(c) * i;
    if (den <= 1e-20)
      return;
    double u = gap * relax / den;
    last[t.i] = last[t.j] = last[t.k] = epoch;

    p.uv[t.i] -= c * (u * i);
    p.uv[t.j] += a * (u * j);
    p.uv[t.k] += b * (u * k);
  }
  // For Jacobian J, the largest singular value equals the sum of
  // conformal and anti-conformal norms. Project its first-order constraint.
  void stretch(const Tri &t, double bound) {
    auto [A, B, C, W] = t.m;
    XY x = (p.uv[t.j] - p.uv[t.i]) * (1. / A),
       y = (p.uv[t.k] - p.uv[t.i] - x * B) * (1. / C);
    XY q = (x + XY{y.y, -y.x}) * .5, r = x - q;
    double s = norm(q), v = norm(r);
    if (s + v <= bound + 1.e-7)
      return;
    XY dq = q * (.5 / std::max(1e-10, s)), dr = r * (.5 / std::max(1e-10, v));
    XY dy = XY{dr.y - dq.y, dq.x - dr.x} * (1. / C);
    XY dx = (dq + dr - dy * B) * (1. / A);
    project(t, dx, dy, bound - (s + v),
            conservative ? (epoch < 500    ? .024
                            : epoch < 1200 ? .12
                                           : 1.)
                         : 1.);
  }
  void upright(const auto &t) {
    XY a = p.uv[t.j] - p.uv[t.i], b = p.uv[t.k] - p.uv[t.i];
    double d = det(a, b);
    if (d >= (conservative ? .011 : .012))
      return;
    project(t, {b.y, -b.x}, {-a.y, a.x}, (conservative ? .014 : .016) - d, 1.);
  }
  // Add local orientation constraints at boundary crossings, choosing a
  // separating line witnessed before the trial. Check the result independently.
  void detect() {
    struct Box {
      int a, b;
      double lo, hi;
    };
    vector<Box> boxes;
    for (auto [a, b] : border)
      boxes.push_back({a, b, std::min(p.uv[a].x, p.uv[b].x),
                       std::max(p.uv[a].x, p.uv[b].x)});
    std::sort(boxes.begin(), boxes.end(),
              [](auto a, auto b) { return a.lo < b.lo; });
    for (int i = 0; i < (int)boxes.size(); i++)
      for (int j = i + 1; j < (int)boxes.size() && boxes[j].lo <= boxes[i].hi;
           j++) {
        int a = boxes[i].a, b = boxes[i].b, c = boxes[j].a, d = boxes[j].b;
        if (a == c || a == d || b == c || b == d)
          continue;
        auto x = p.uv[a], y = p.uv[b], z = p.uv[c], w = p.uv[d];
        if (det(y - x, z - x) * det(y - x, w - x) > 0 ||
            det(w - z, x - z) * det(w - z, y - z) > 0)
          continue;
        double best = 0;
        Guard g1{}, g2{};
        auto test = [&](int u, int v, int m, int n) {
          XY e = old[v] - old[u];
          double l =
              std::min(det(e, old[m] - old[u]), det(e, old[n] - old[u])) /
              norm(e);
          if (l > best) {
            best = l;
            g1 = {u, v, m};
            g2 = {u, v, n};
          }
        };
        test(a, b, c, d);
        test(b, a, c, d);
        test(c, d, a, b);
        test(d, c, a, b);
        if (best > 0) {
          auto has = [&](Guard t) {
            return std::any_of(guards.begin(), guards.end(), [&](Guard m) {
              return t.i == m.i && t.j == m.j && t.k == m.k;
            });
          };
          if (!has(g1))
            guards.push_back(g1);
          if (!has(g2))
            guards.push_back(g2);
        }
      }
  }
  void fit(Repair &solver, double bound, int iters, double pin, bool slow) {
    if (active.empty())
      return;
    conservative = slow;
    border = solver.border;
    old = p.uv;
    mobility.resize(move.size());
    // Penalize moving vertices that support already accurate faces.
    for (int id : active) {
      auto &t = p.faces[id];
      if (err(t) > .2)
        continue;
      for (int k : {t.i, t.j, t.k})
        mobility[k] += pin;
    }
    for (int k = 0; k < (int)move.size(); k++)
      mobility[k] = move[k] / (1.f + mobility[k]);

    last.resize(move.size());

    vector<int> work = active;
    int until = iters + 1200;
    for (int it = 0; it < until; it++) {
      // Refresh all faces periodically. Between refreshes, revisit
      // only the neighborhoods affected by recent projections.
      if (it % 128 == 0 || it == iters) {
        work = active;
      } else if (it % 8 == 0) {
        work.clear();
        for (int id : active) {
          auto &t = p.faces[id];
          if (last[t.i] + 8 >= epoch || last[t.j] + 8 >= epoch ||
              last[t.k] + 8 >= epoch)
            work.push_back(id);
        }
      }
      if (it < iters)
        for (int id : work)
          stretch(p.faces[id], bound);
      for (int id : work)
        upright(p.faces[id]);
      if (conservative && it == iters)
        guards.clear();
      if (it % 100 == 0 || (conservative && it < 200 && it % 10 == 0))
        detect();
      for (auto &t : guards)
        upright(t);
      epoch++;
      if (it > iters + (conservative ? 450 : 0) && work.empty())
        break;
    }
  }
};

// Blend a one-ring around unresolved crossings toward the last valid map.
// Keep source vertices and the CT lookup fixed throughout.
inline void relaxCrossings(LocalClamp &f, Repair &solver) {
  Patch &a = f.p;
  int w = a.w, h = a.h;
  f.mobility.assign(f.move.begin(), f.move.end());
  for (int trial = 0; trial < 80; trial++) {
    auto nodes = solver.fails();
    if (nodes.empty())
      break;

    vector<int> patch;
    int radius = 1;
    for (int z : nodes)
      for (int i = -radius; i <= radius; i++)
        for (int j = -radius; j <= radius; j++) {
          int id = z + i * w + j;
          if (z % w + j >= 0 && z % w + j < w && id >= 0 && id < w * h &&
              f.move[id])
            patch.push_back(id);
        }
    std::sort(patch.begin(), patch.end());
    patch.erase(std::unique(patch.begin(), patch.end()), patch.end());
    for (int z : patch)
      a.uv[z] = a.uv[z] * .98 + f.old[z] * .02;
    f.guards.clear();
    for (int i = 0; i < 300; i++) {
      if (i % 20 == 0)
        f.detect();
      for (int id : f.active)
        f.upright(a.faces[id]);
      for (auto &t : f.guards)
        f.upright(t);
    }
  }
}

// Input buffers use the parent row stride. Output UVs are dense in the box.
// Labels follow occupied cells in row order. out[0:3] holds triangle count,
// component count and area. The last six values are exceedance counts and
// areas. Return -1 on invalid inputs, 0 on repair failure and 1 for an audit
// candidate.
extern "C" int patch(int w, int h, const P *x, const unsigned char *m,
                     int stride, int full, double *out, XY *uv, int *labels) {
  try {
    if (w < 2 || h < 2 || stride < w || int64_t(stride) * h > 100000000 || !x ||
        !m || !out || (full < 0 || full > 3))
      return -1;
    Patch p(w, h, x, m, stride);
    if (p.faces.empty())
      return -1;
    for (const auto &t : p.faces)
      if (!(t.m.c > 0) || !(t.m.a > 0) || !std::isfinite(t.m.a + t.m.c))
        return -1;
    p.fit(full ? 70 : 20);
    if (full)
      polish(p);
    else
      polish(p, 12);
    Repair solver(p);
    bool ok = solver.fix(full);
    // Mode 1 is the raw quantile fit. Modes 2 and 3 also constrain
    // extreme stretching. The final SVD audit determines acceptance.
    if (ok && full == 2) {
      LocalClamp one(p, 1., 4);
      one.fit(solver, 1.86, 26000, 0., false);
      ok = solver.fails().empty();
    }
    if (ok && full == 3) {
      {
        LocalClamp one(p, 1., 4);
        one.fit(solver, 1.975, 19000, 8., true);
        relaxCrossings(one, solver);
      }
      LocalClamp two(p, 1., 4);
      two.fit(solver, 1.975, 19000, 8., true);
      ok = solver.fails().empty();
    }
    std::fill(out, out + 9, 0.);
    out[0] = p.faces.size();
    out[1] = solver.parts;
    for (auto &t : p.faces) {
      double e = t.m.error(p.uv[t.j] - p.uv[t.i], p.uv[t.k] - p.uv[t.i]);
      double area = t.m.a * t.m.c * .5;
      if (!std::isfinite(e) || !(area > 0))
        return -1;
      out[2] += area;
      int j = 3;
      for (double b : {.03, .1, .2}) {
        if (e > b) {
          out[j]++;
          out[j + 3] += area;
        }
        j++;
      }
    }
    if (uv)
      std::copy(p.uv.begin(), p.uv.end(), uv);
    if (labels)
      std::copy(solver.labels.begin(), solver.labels.end(), labels);
    return ok;
  } catch (...) {
    return -1;
  }
}
