// Comparison on identical full cells. The solver is unmodified E21.
#include "patch_strips.cpp"
#include <cstdint>

namespace {
struct result {
  double peak = 0, sq = 0, over = 0, area_over = 0, area_sq = 0;
  void add(double err, double area) {
    if (!(err >= 0 && std::isfinite(err)))
      throw runtime_error("nonfinite residual");
    peak = max(peak, err);
    sq += err * err;
    if (err > 0.01) {
      over += 1;
      area_over += area;
    }
    area_sq += area * err * err;
  }
  void emit(double *p) const {
    p[0] = peak;
    p[1] = sq;
    p[2] = over;
    p[3] = area_over;
    p[4] = area_sq;
  }
};
// E21 computes its local error at construction via conformal and anticonformal
// norms. This independent SVD uses the Gram eigenvalues and determinant.
void verifyFace(P u, P v, V s, V t, double pitch, result &before, result &after,
                double &area) {
  const double a = dot(u, u), b = dot(u, v), c = dot(v, v),
               dbl = norm(cross(u, v));
  const double hi = sqrt(.5 * (a + c + hypot(a - c, 2 * b)));
  if (!(a > 0 && dbl > 0 && hi > 0 && std::isfinite(dbl)))
    throw runtime_error("degenerate XYZ");
  area += .5 * dbl;
  before.add(max(std::abs(1 - pitch / hi), std::abs(pitch * hi / dbl - 1)), .5 * dbl);
  const double x = sqrt(a);
  const V m = s * (1 / x), n = (t - m * (b / x)) * (x / dbl);
  const double aa = m.x * m.x + m.y * m.y, bb = m.x * n.x + m.y * n.y,
               cc = n.x * n.x + n.y * n.y;
  const double det = cross(m, n),
               top = sqrt(.5 * (aa + cc + hypot(aa - cc, 2 * bb)));
  if (!(det > 0 && top > 0))
    throw runtime_error("UV fold");
  // At unit scale rounding can reverse the order of the two singular
  // values by one ulp. Absolute deviations are independent of their order.
  after.add(max(std::abs(1 - det / top), std::abs(top - 1)), .5 * dbl);
}
} // namespace
// segments has [parts, 4] rows: first grid row, column, axis, cell count.
// Each chart consists of a single run and has independent UV coordinates.
extern "C" int audited(int w, int h, int n, int parts, int count,
                       const int *quad, const double *xyz, double pitch,
                       const int *index, const double *uv, const int *tri,
                       const int *chart, int *segments, double *out) {
  try {
    result before, after;
    int cells = 0, edges = 0, joined = 0;
    double area = 0, cutLength = 0;
    auto point = [&](int j) -> P {
      return {xyz[3 * j], xyz[3 * j + 1], xyz[3 * j + 2]};
    };
    auto coord = [&](int j) -> V { return {uv[2 * j], uv[2 * j + 1]}; };
    for (int i = 0; i < h * w; i++) {
      const int id = quad[i];
      if (id < 0)
        continue;
      if (id != cells++ || i % w == w - 1 || i / w == h - 1)
        return -1;
      const int ci = chart[2 * id];
      if (ci < 0 || ci >= parts || chart[2 * id + 1] != ci)
        return -2;
      const int *f = tri + 6 * id;
      const int src[6] = {i + w, i, i + 1, i + w, i + 1, i + 1 + w};
      for (int k = 0; k < 6; k++)
        if (f[k] < 0 || f[k] >= count || index[f[k]] != src[k])
          return -3;
      if (f[0] != f[3] || f[2] != f[4])
        return -4;
      const P A = point(i), B = point(i + w), C = point(i + 1),
              D = point(i + 1 + w);
      const V a = coord(f[1]), b = coord(f[0]), c = coord(f[2]),
              d = coord(f[5]);
      verifyFace(C - A, B - A, c - a, b - a, pitch, before, after, area);
      verifyFace(B - D, C - D, b - d, c - d, pitch, before, after, area);
      int *seg = segments + 4 * ci;
      if (!seg[3]) {
        seg[0] = i / w;
        seg[1] = i % w;
        // chart vertices are emitted top-bottom (horizontal)
        // or left-right (vertical), beginning at A.
        seg[2] = (f[2] == f[1] + 1) ? 1 : 0;
      }
      if (i != seg[0] * w + seg[1] + seg[3] * (seg[2] ? w : 1))
        return -5;
      seg[3]++;
      if (i % w && quad[i - 1] >= 0) {
        const int id0 = quad[i - 1];
        const int *g = tri + 6 * id0;
        if (chart[2 * id0] == ci) {
          if (g[2] != f[1] || g[5] != f[0])
            return -6;
          joined++;
        } else {
          edges++;
          cutLength += norm(B - A);
        }
      }
      if (i >= w && quad[i - w] >= 0) {
        const int id0 = quad[i - w];
        const int *g = tri + 6 * id0;
        if (chart[2 * id0] == ci) {
          if (g[0] != f[1] || g[5] != f[2])
            return -7;
          joined++;
        } else {
          edges++;
          cutLength += norm(C - A);
        }
      }
    }
    if (cells != n || joined + parts != cells)
      return -8;
    for (int j = 0; j < parts; j++)
      if (segments[4 * j + 3] < 1)
        return -9;
    before.emit(out);
    after.emit(out + 5);
    out[10] = area;
    out[11] = edges;
    out[12] = cutLength;
    return 0;
  } catch (...) {
    return -10;
  }
}
