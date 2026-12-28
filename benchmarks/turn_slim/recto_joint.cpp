// Coupled CT depth and UV descent on a fixed oriented triangle soup.
// An update changes XYZ only on the original ray, inside its measured interval.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
using Id = std::int32_t;
using Face = std::array<Id, 3>;
using P = std::array<double, 3>;
using UV = std::array<double, 2>;
template <size_t D>
std::array<double, D> sub(std::array<double, D> a,
                          const std::array<double, D> &b) {
  for (size_t k = 0; k < D; ++k)
    a[k] -= b[k];
  return a;
}
template <size_t D>
double dot(const std::array<double, D> &a, const std::array<double, D> &b) {
  double d = 0;
  for (size_t k = 0; k < D; ++k)
    d += a[k] * b[k];
  return d;
}
P cross(P a, P b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
struct Node {
  P xyz, normal;
  UV uv;
  double target;
};
struct Step {
  double z, u, v;
};
struct Acc {
  Step g{};
  double w = 0;
};
struct Result {
  double loss = 0, peak = 0;
};
struct Joint {
  const Node *p;
  const Face *faces;
  Id count, nfaces;
  std::vector<P> x;
  std::vector<UV> u;
  std::vector<Acc> grad;

  Result evaluate(const std::vector<Step> &s, double weight, bool derivative,
                  double *errors) {
    Result result;
    for (Id i = 0; i < count; ++i) {
      const auto &r = p[i];
      const auto &a = s[i];
      for (int j = 0; j < 3; ++j)
        x[i][j] = r.xyz[j] + a.z * r.normal[j];
      u[i] = {r.uv[0] + a.u, r.uv[1] + a.v};
      const double residual = a.z - r.target;
      result.loss += weight * residual * residual;
      if (derivative)
        grad[i] = {{2 * weight * residual, 0, 0}, 2 * weight};
    }
    for (Id l = 0; l < nfaces; ++l) {
      const auto [i, j, k] = faces[l];
      P a = sub(x[j], x[i]), b = sub(x[k], x[i]), r = cross(a, b);
      UV v = sub(u[j], u[i]), w = sub(u[k], u[i]);
      double area = v[0] * w[1] - v[1] * w[0];
      double d = dot(r, r);
      if (!(area > 0 && d > 0))
        return {INFINITY, INFINITY};
      if (!derivative && !errors) {
        P old = cross(sub(p[j].xyz, p[i].xyz), sub(p[k].xyz, p[i].xyz));
        if (dot(r, old) < 0.15 * dot(old, old))
          return {INFINITY, INFINITY};
        P normals{};
        for (int h = 0; h < 3; h++)
          normals[h] = p[i].normal[h] + p[j].normal[h] + p[k].normal[h];
        if (dot(r, normals) * dot(old, normals) < 0)
          return {INFINITY, INFINITY};
      }
      double A = dot(a, a), B = dot(a, b), C = dot(b, b), L = dot(v, v),
             M = dot(v, w), N = dot(w, w);
      // T = trace(G^-1 H), J = sqrt(det(H)/det(G)).
      double root = std::sqrt(d), T = (A * N - 2 * B * M + C * L) / d,
             J = area / root;
      double t = std::sqrt(T + 2 * J);
      double peak =
          std::abs(t * 0.5 - 1) + 0.5 * std::sqrt(std::max(0., T - 2 * J));
      if (!std::isfinite(peak))
        return {INFINITY, INFINITY};
      if (errors)
        errors[l] = peak;
      result.peak = std::max(result.peak, peak);
      // Mean squared deviation of the two principal stretches from 1.
      result.loss += 0.5 * T + 1 - t;
      if (!derivative)
        continue;
      double dt = (0.5 - 0.5 / t) / d, dj = -1 / t,
             dd = -T * dt - 0.5 * J * dj / d;
      double ga = 2 * (dt * N + dd * C), gb = -2 * (dt * M + dd * B),
             gc = 2 * (dt * L + dd * A);
      double pre = (A + C + L + N) / d;
      P qa{}, qb{};
      for (int h = 0; h < 3; ++h) {
        qa[h] = ga * a[h] + gb * b[h];
        qb[h] = gb * a[h] + gc * b[h];
      }
      UV dv = {2 * dt * (C * v[0] - B * w[0]) + dj * w[1] / root,
               2 * dt * (C * v[1] - B * w[1]) - dj * w[0] / root};
      UV dw = {2 * dt * (A * w[0] - B * v[0]) - dj * v[1] / root,
               2 * dt * (A * w[1] - B * v[1]) + dj * v[0] / root};
      for (int h = 0; h < 3; ++h) {
        Id id = faces[l][h];
        Acc &g = grad[id];
        double f = h == 0 ? -1. : double(h == 1),
               z = h == 0 ? -1. : double(h == 2);
        g.g.z += f * dot(qa, p[id].normal) + z * dot(qb, p[id].normal);
        g.g.u += f * dv[0] + z * dw[0];
        g.g.v += f * dv[1] + z * dw[1];
        g.w += pre;
      }
    }
    return result;
  }
};
} // namespace
extern "C" int recto_fit(Id count, Id nfaces, const Node *p, const Face *faces,
                         int steps, double weight, double maxuv, Step *output,
                         double *errors, double *log) {
  static_assert(sizeof(Node) == sizeof(double) * 9 &&
                sizeof(Step) == sizeof(double) * 3);
  try {
    if (count <= 0 || nfaces <= 0 || steps < 0 || weight <= 0 || maxuv < 0)
      return -1;
    for (Id i = 0; i < nfaces; ++i)
      for (Id id : faces[i])
        if (id < 0 || id >= count)
          return -1;
    Joint j{p,
            faces,
            count,
            nfaces,
            std::vector<P>(count),
            std::vector<UV>(count),
            std::vector<Acc>(count)};
    std::vector<Step> s(count), trial(count);
    double rate = 1;
    int done = 0;
    for (int it = 0; it < steps; ++it) {
      auto before = j.evaluate(s, weight, true, nullptr);
      bool accepted = false;
      for (int line = 0; line < 22; ++line, rate *= 0.5) {
        for (Id i = 0; i < count; ++i) {
          double v = -rate / j.grad[i].w, t = p[i].target;
          const auto &g = j.grad[i].g;
          trial[i] = {
              std::clamp(s[i].z + v * g.z, std::min(0., t), std::max(0., t)),
              std::clamp(s[i].u + v * g.u, -maxuv, maxuv),
              std::clamp(s[i].v + v * g.v, -maxuv, maxuv)};
        }
        auto after = j.evaluate(trial, weight, false, nullptr);
        if (after.loss < before.loss && std::isfinite(after.loss)) {
          s.swap(trial);
          accepted = true;
          rate = std::min(4., 1.25 * rate);
          ++done;
          break;
        }
      }
      if (!accepted)
        break;
    }
    auto last = j.evaluate(s, weight, false, errors);
    if (!std::isfinite(last.loss))
      return -2;
    log[0] = last.loss;
    log[1] = last.peak;
    log[2] = done;
    std::copy(s.begin(), s.end(), output);
    return 0;
  } catch (...) {
    return -3;
  }
}
