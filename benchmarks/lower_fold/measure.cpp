// Measure the forward XYZ-to-UV differential on every occupied cell.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
namespace {
using U = std::uint64_t;
struct V {
  double x, y;
};
struct P {
  double x, y, z;
};
P diff(P a, P b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V diff(V a, V b) { return {a.x - b.x, a.y - b.y}; }
double dot(P a, P b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double norm(P a) { return std::sqrt(dot(a, a)); }
P cross(P a, P b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
// Linear buckets to 200 percent. Beyond that range preserve the binary
// exponent and the 12 most significant mantissa bits. No sample is discarded.
U bucket(double e) {
  if (e <= 2.)
    return static_cast<U>(e * 1.e6 + .5);
  return 2000001 + ((std::bit_cast<U>(e) - std::bit_cast<U>(2.)) >> 40);
}
struct Acc {
  U *counts, *hist;
  double area = 0, ss = 0, peak = 0, cut = 0;
  bool face(P u, P v, V s, V t) {
    const double a = dot(u, u), b = dot(u, v), volume = norm(cross(u, v));
    if (!(a > 0 && volume > 0 && std::isfinite(volume)))
      return false;
    const double scale = std::sqrt(a);
    const V m{s.x / scale, s.y / scale};
    const double proj = b / scale;
    const V n{(t.x - proj * m.x) * scale / volume,
              (t.y - proj * m.y) * scale / volume};
    const double det = s.x * t.y - s.y * t.x;
    const double i = m.x * m.x + m.y * m.y, j = m.x * n.x + m.y * n.y,
                 k = n.x * n.x + n.y * n.y;
    const double hi = std::sqrt(.5 * (i + k + std::hypot(i - k, 2 * j)));
    const double lo = hi > 0 ? std::abs(det) / volume / hi : 0.;
    if (!std::isfinite(det) || !std::isfinite(hi) || !std::isfinite(lo))
      return false;
    const double e = std::max(std::abs(1. - lo), std::abs(hi - 1.));
    if (!std::isfinite(e * e))
      return false;
    ++hist[bucket(e)];
    area += .5 * volume;
    ss += e * e;
    peak = std::max(peak, e);
    counts[3] += det < 0;
    counts[4] += det == 0;
    counts[5] += e > .01;
    counts[6] += e > .10;
    counts[7] += e > .20;
    return true;
  }
};
} // namespace
// Row and column ends are exclusive cell limits in the tile. A halo of one
// preceding row and one column on both sides supports vertex ownership.
extern "C" int measure_tile(int w, int r0, int r1, int c0, int c1,
                            const double *xyz, const unsigned char *mask,
                            const double *uv, const std::int64_t *label,
                            U *hist, U *counts, double *values) {
  Acc out{counts, hist};
  auto point = [&](int i) -> P {
    return {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
  };
  auto plane = [&](int i) -> V { return {uv[2 * i], uv[2 * i + 1]}; };
  auto valid = [&](int i) {
    return mask[i] && mask[i + 1] && mask[i + w] && mask[i + w + 1];
  };
  for (int y = r0; y < r1; y++) {
    for (int x = c0; x < c1; x++) {
      const int i = y * w + x;
      if (!valid(i))
        continue;
      if (label && label[i] < 0)
        return 1;
      const bool left = x && valid(i - 1), above = y && valid(i - w);
      const bool nw = x && y && valid(i - w - 1),
                 ne = y && x + 2 < w && valid(i - w + 1);
      // In global row-major order the first incident cell owns a vertex.
      ++counts[0];
      counts[1] += 1 + (!left) + (!above && !ne) + (!above && !left && !nw);
      const P a = point(i), b = point(i + 1), c = point(i + w),
              d = point(i + w + 1);
      const P ab = diff(b, a), ac = diff(c, a);
      if (label && left && label[i - 1] != label[i]) {
        ++counts[2];
        out.cut += norm(ac);
      }
      if (label && above && label[i - w] != label[i]) {
        ++counts[2];
        out.cut += norm(ab);
      }
      // A-B-C and D-C-B use the NE-SW diagonal in column-row space.
      const V s = uv ? plane(i) : V{0, 0}, t = uv ? plane(i + 1) : V{1, 0},
              u = uv ? plane(i + w) : V{0, 1},
              v = uv ? plane(i + w + 1) : V{1, 1};
      if (!out.face(ab, ac, diff(t, s), diff(u, s)) ||
          !out.face(diff(c, d), diff(b, d), diff(u, v), diff(t, v)))
        return 2;
    }
  }
  values[0] = out.area;
  values[1] = out.ss;
  values[2] = out.peak;
  values[3] = out.cut;
  return 0;
}
