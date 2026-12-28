// Affine sampling of the same NE-SW triangles as the metric audit.
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
struct V {
  double x, y;
  V operator-(V q) const { return {x - q.x, y - q.y}; }
};
double det(V a, V b) { return a.x * b.y - a.y * b.x; }
struct Chart {
  double c, s, x, y;
  V map(V a) const { return {c * a.x - s * a.y + x, s * a.x + c * a.y + y}; }
};
struct Frame {
  int h, w;
  unsigned char *image;
  std::uint64_t *count;
  bool draw(V a, V b, V c, double u, double v, double w0) {
    V e = b - a, f = c - a;
    const double d = det(e, f);
    if (!(d > 0))
      return false;
    int left = std::ceil(std::min({a.x, b.x, c.x})),
        right = std::floor(std::max({a.x, b.x, c.x}));
    int top = std::ceil(std::min({a.y, b.y, c.y})),
        bottom = std::floor(std::max({a.y, b.y, c.y}));
    if (left < 0 || right >= w || top < 0 || bottom >= h)
      return false;
    bool seen = false;
    for (int i = top; i <= bottom; i++)
      for (int j = left; j <= right; j++) {
        V r{j - a.x, i - a.y};
        double l = det(r, f) / d, m = det(e, r) / d;
        if (l < -1e-9 || m < -1e-9 || l + m > 1 + 1e-9)
          continue;
        image[i * w + j] = static_cast<unsigned char>(
            std::clamp(u + l * (v - u) + m * (w0 - u) + .5, 0., 255.));
        seen = true;
      }
    count[0]++;
    count[1] += seen;
    return true;
  }
};
} // namespace
extern "C" int raster(int h, int w, const unsigned char *valid,
                      const unsigned char *ct, const V *uv,
                      const unsigned char *id, const Chart *trans,
                      double *limits, int oh, int ow, unsigned char *out,
                      std::uint64_t *count) {
  Frame frame{oh, ow, out, count};
  for (int i = 0; i < h - 1; i++)
    for (int j = 0; j < w - 1; j++) {
      int a = i * w + j, b = a + 1, c = a + w, d = c + 1;
      if (!(valid[a] && valid[b] && valid[c] && valid[d]))
        continue;
      const int k = id[a];
      const auto &q = trans[k];
      V A = q.map(uv[a]), B = q.map(uv[b]), C = q.map(uv[c]), D = q.map(uv[d]);
      if (!out) {
        auto *p = limits + 4 * k;
        p[0] = std::min({p[0], A.x, B.x, C.x, D.x});
        p[1] = std::min({p[1], A.y, B.y, C.y, D.y});
        p[2] = std::max({p[2], A.x, B.x, C.x, D.x});
        p[3] = std::max({p[3], A.y, B.y, C.y, D.y});
      } else if (!frame.draw(A, B, C, ct[a], ct[b], ct[c]) ||
                 !frame.draw(D, C, B, ct[d], ct[c], ct[b]))
        return 1;
    }
  return 0;
}
