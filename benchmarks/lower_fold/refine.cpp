// Local forward-metric relaxation on a fixed XYZ lattice. Translation and
// rotation of a whole chart commute with this energy. Never open an edge during
// a sweep.
#include <algorithm>
#include <cmath>

namespace {
struct P {
  double x, y, z;
};
struct V {
  double x, y;
  V operator+(V b) const { return {x + b.x, y + b.y}; }
  V operator-(V b) const { return {x - b.x, y - b.y}; }
  V operator*(double s) const { return {x * s, y * s}; }
};
double dot(V a, V b) { return a.x * b.x + a.y * b.y; }
double norm(V a) { return std::sqrt(dot(a, a)); }
double det(V a, V b) { return a.x * b.y - a.y * b.x; }
P operator-(P a, P b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
double dot(P a, P b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
struct Face {
  V base, dx, pred;
  double inv;
  double error(V q) const {
    V dy = (q - pred) * inv;
    if (det(dx, dy) <= 1e-9)
      return 1e100;
    // For a positive orientation the two complex coefficients give singular
    // values.
    return std::abs(.5 * norm({dx.x + dy.y, dx.y - dy.x}) - 1) +
           .5 * norm({dx.x - dy.y, dx.y + dy.x});
  }
};
} // namespace
extern "C" void relax(int h, int w, int phase, int rounds,
                      const unsigned char *mask, const P *p, V *u) {
  const int off[7] = {1, w, w - 1, -1, -w, 1 - w, 1};
  for (int it = 0; it < rounds; it++)
    for (int color = 0; color < 3; color++) {
#pragma omp parallel for schedule(static)
      for (int y = 1; y < h - 1; y++) {
        for (int x = 1 + ((color - phase + y - 1 + 12) % 3); x < w - 1;
             x += 3) {
          const int i = y * w + x;
          if (!(mask[i] && mask[i - w - 1] && mask[i - w] && mask[i - w + 1] &&
                mask[i - 1] && mask[i + 1] && mask[i + w - 1] && mask[i + w] &&
                mask[i + w + 1]))
            continue;
          Face f[6];
          V delta{};
          double total = 0, peak = 0, loss = 0;
          for (int j = 0; j < 6; j++) {
            int a = i + off[j], b = i + off[j + 1];
            const P edge = p[b] - p[a], ray = p[i] - p[a];
            double len = std::sqrt(dot(edge, edge)), s = dot(edge, ray) / len;
            double alt = std::sqrt(std::max(1e-16, dot(ray, ray) - s * s));
            V dx = (u[b] - u[a]) * (1 / len);
            V pred = u[a] + dx * s;
            V dy = (u[i] - pred) * (1 / alt);
            V polar{dx.x + dy.y, dx.y - dy.x};
            f[j] = {u[a], dx, pred, 1 / alt};
            double err = f[j].error(u[i]);
            loss += err * err;
            peak = std::max(peak, err);
            V optimum = pred + V{-polar.y, polar.x} *
                                   (alt / std::max(norm(polar), 1e-12));
            double weight = 1 / (alt * alt);
            delta = delta + (optimum - u[i]) * weight;
            total += weight;
          }
          delta = delta * (.93 / total);
          for (int t = 0; t < 4; t++) {
            V next = u[i] + delta;
            double after = 0, high = 0;
            for (const auto &face : f) {
              double e = face.error(next);
              high = std::max(high, e);
              after += e * e;
              if (after >= loss)
                break;
            }
            if (after < loss && high <= std::max(.42, peak)) {
              u[i] = next;
              break;
            }
            delta = delta * .45;
          }
        }
      }
    }
}
