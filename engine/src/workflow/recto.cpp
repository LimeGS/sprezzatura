// Local E6 experiment. XYZ coordinates are relative to the CT patch.
#include "recto_obj_io.hpp"
#include "transactions.hpp"
#include "wf/arrays.hpp"
#include "wf/correction.hpp"
#include "wf/mesh.hpp"
#include "wf/pipeline.hpp"
#include "wf/volume_source.hpp"
#include <algorithm>
#include <cmath>
#include <future>
#include <set>

namespace wf::flow {
namespace {
using transaction::require;
using I = std::size_t;
using Face = std::array<I, 3>;
using Points = std::vector<Vec>;
constexpr double um = 8.64;
Vec plus(Vec a, Vec b, double t = 1) {
  for (I j = 0; j < 3; ++j)
    a[j] += b[j] * t;
  return a;
}
Vec diff(Vec a, Vec b) { return plus(a, b, -1); }
double dot(Vec a, Vec b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double length(Vec a) { return std::sqrt(dot(a, a)); }
Vec cross(Vec a, Vec b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
Vec point(const double *a) { return {a[0], a[1], a[2]}; }
I index(double x, I size) {
  require(x >= 0 && x < size && std::floor(x) == x, "invalid E6 index");
  return static_cast<I>(x);
}

struct Volume {
  const Array &a;
  I at(I x, I y, I z) const { return (z * a.shape[1] + y) * a.shape[2] + x; }
  double last(I j) const { return a.shape[2 - j] - 1; }
  double sample(Vec p) const {
    Shape q{};
    for (I j = 0; j < 3; ++j) {
      if (!(p[j] >= 0 && p[j] <= last(j)))
        return std::numeric_limits<double>::quiet_NaN();
      q[j] = static_cast<I>(std::min(std::floor(p[j]), last(j) - 1));
      p[j] -= q[j];
    }
    double sum = 0;
    for (I z = 0; z < 2; ++z)
      for (I y = 0; y < 2; ++y)
        for (I x = 0; x < 2; ++x)
          sum += a.data[at(q[0] + x, q[1] + y, q[2] + z)] *
                 (z ? p[2] : 1 - p[2]) * (y ? p[1] : 1 - p[1]) *
                 (x ? p[0] : 1 - p[0]);
    return sum;
  }
};

// Global row indices, forward children only. The four leaf columns are
// ordered depths for recto, horizontal, vertical and back.
struct Forest {
  const Array &a;
  std::vector<I> roots;
  const double *row(I i) const { return a.data.data() + 9 * i; }
  explicit Forest(const Array &input) : a(input) {
    const I count = a.shape.at(0);
    require(a.shape == std::vector<I>{count, 9} && count > 0,
            "bad E6 forest shape");
    std::vector<bool> used(count);
    for (I i = 0; i < count; ++i) {
      auto r = row(i);
      if (!i || r[0] != row(i - 1)[0]) {
        require(r[0] == roots.size() && !used[i], "bad E6 tree id");
        roots.push_back(i);
      } else
        require(used[i], "unreachable E6 row");
      if (r[1] == -2) {
        require(r[3] == -1 && r[4] == -1 && r[5] >= -15 && r[5] < r[6] &&
                    r[6] < r[7] && r[7] < r[8] && r[8] <= 15,
                "bad E6 leaf");
      } else {
        index(r[1], 33);
        for (I k : {3, 4}) {
          I child = index(r[k], count);
          require(child > i && row(child)[0] == r[0] && !used[child],
                  "bad E6 child");
          used[child] = true;
        }
      }
    }
    require(roots.size() == 48, "expected 48 E6 trees");
  }
  std::pair<double, double> predict(Volume ct, Vec p, Vec n) const {
    std::array<double, 33> x{};
    for (I j = 0; j < 17; ++j) {
      x[j] = ct.sample(plus(p, n, double(j) - 8));
      if (j)
        x[16 + j] = x[j] - x[j - 1];
    }
    double r = 0, b = 0;
    for (auto i : roots) {
      auto t = row(i);
      while (t[1] != -2) {
        const float feature = static_cast<float>(x[static_cast<I>(t[1])]);
        t = row(static_cast<I>(t[feature <= t[2] ? 3 : 4]));
      }
      r += t[5];
      b += t[8];
    }
    return {r / roots.size(), b / roots.size()};
  }
};

struct Winding {
  Volume w;
  Vec origin;
  double level;
  double step = 2;
  Vec grid(Vec p) const { return plus({}, diff(p, origin), 0.5); }
  bool allowed(double v, double seed, double eps) const {
    return std::abs(v - seed) <= 0.35 + eps &&
           std::abs(v - level) <= std::max(0.35, std::abs(seed - level)) + eps;
  }
  Vec gradient(Vec q) const {
    Vec g{};
    for (I j = 0; j < 3; ++j) {
      Vec a = q;
      a[j] = std::min(std::floor(q[j]), w.last(j) - 1);
      Vec b = a;
      b[j] += 1;
      g[j] = (w.sample(b) - w.sample(a)) / (step * um);
    }
    return g;
  }
  double bound(Vec q, Vec n, double target) const {
    auto g = gradient(q);
    const double pitch = std::clamp(1 / std::max(1e-12, length(g)), 40., 600.);
    const double seed = w.sample(q), sign = std::copysign(1., target);
    double t = 0;
    for (double s = 0.5; s * um <= std::min(120., 0.35 * pitch) + 1e-12;
         s += 0.5) {
      if (!allowed(w.sample(plus(q, n, sign * s / step)), seed, 1e-12))
        break;
      t = s;
    }
    return std::clamp(target, -t, t);
  }
};

// Compare both singular stretches and the oriented face normal to the seed.
bool unsafe(const Points &seed, const Points &v, Face f) {
  auto [a, b, c] = f;
  Vec u = diff(seed[b], seed[a]), d = diff(seed[c], seed[a]), ref = cross(u, d);
  const double base = length(ref);
  if (base <= 1e-24)
    return false;
  Vec x = diff(v[b], v[a]), y = diff(v[c], v[a]), normal = cross(x, y);
  const double area = length(normal), l = std::max(1e-12, length(u));
  Vec s = plus({}, x, 1 / l),
      t = plus({}, plus(y, s, -dot(u, d) / l), 1 / std::max(1e-12, base / l));
  double g = dot(s, s), h = dot(t, t),
         major = 0.5 * (g + h + std::hypot(g - h, 2 * dot(s, t)));
  return dot(normal, ref) < 0.35 * base * area || major > 1.45 * 1.45 ||
         area * 1.45 < base * std::sqrt(major);
}

I guard(Mesh &mesh, const Points &seed, const Points &change,
        const std::vector<bool> &valid, const Winding *field) {
  const Points locked = mesh.vertices;
  const I count = seed.size();
  std::vector<double> scale(count, 1), mag(count);
  std::vector<Face> check;
  for (auto f : mesh.faces) {
    if (unsafe(seed, locked, f)) {
      for (auto i : f)
        scale[i] = 0;
    } else
      check.push_back(f);
  }
  for (I i = 0; i < count; ++i)
    mag[i] = length(change[i]);
  for (int pass = 0; pass < 256; ++pass) {
    std::vector<bool> off(count);
    for (I i = 0; i < count; ++i) {
      auto v = mesh.vertices[i] = plus(locked[i], change[i], scale[i]);
      if (field && valid[i] && scale[i] > 0)
        off[i] = !field->allowed(field->w.sample(field->grid(v)),
                                 field->w.sample(field->grid(seed[i])), 1e-7);
    }
    for (auto f : check)
      if (unsafe(seed, mesh.vertices, f)) {
        double peak = 0;
        for (auto i : f)
          peak = std::max(peak, mag[i] * scale[i]);
        for (auto i : f)
          if (mag[i] * scale[i] >= peak - 1e-12)
            off[i] = true;
      }
    if (std::none_of(off.begin(), off.end(), [](bool x) { return x; })) {
      I reduced = 0;
      for (I i = 0; i < count; ++i)
        if (valid[i] && scale[i] < 1)
          ++reduced;
      return reduced;
    }
    for (I i = 0; i < count; ++i)
      if (off[i]) {
        scale[i] *= 0.8;
        if (scale[i] < 1e-4)
          scale[i] = 0;
      }
  }
  throw std::runtime_error("E6 geometry did not converge");
}

// Fit the material center, leaving the recto offset to the mesh stage.
void splat(Volume w, Vec q, double residual, std::vector<double> &sum,
           std::vector<double> &weight) {
  Shape lo{}, hi{};
  for (I j = 0; j < 3; ++j) {
    lo[j] = static_cast<I>(std::max(0., std::ceil(q[j] - 5)));
    hi[j] = static_cast<I>(std::min(w.last(j), std::floor(q[j] + 5)));
  }
  for (I z = lo[2]; z <= hi[2]; ++z)
    for (I y = lo[1]; y <= hi[1]; ++y)
      for (I x = lo[0]; x <= hi[0]; ++x) {
        auto d = diff({double(x), double(y), double(z)}, q);
        const double r2 = dot(d, d);
        if (r2 > 25)
          continue;
        double k = std::exp(-r2 / 12.5);
        I i = w.at(x, y, z);
        sum[i] += residual * k;
        weight[i] += k;
      }
}
// Central differences inside, one-sided at boundaries. Halve the
// displacement of every stencil sample involved in a direction reversal.
// A zero original gradient has no direction to preserve.
I protect_gradient(Array &w, const std::vector<double> &base, bool diagnostic) {
  const I nx = w.shape[2], ny = w.shape[1], nz = w.shape[0];
  const Shape stride{1, nx, nx * ny}, extent{nx, ny, nz};
  I initial = 0;
  for (I pass = 0; pass < 64; ++pass) {
    std::vector<bool> mark(base.size());
    I conflicts = 0;
    for (I z = 0; z < nz; ++z)
      for (I y = 0; y < ny; ++y)
        for (I x = 0; x < nx; ++x) {
          const Shape q{x, y, z};
          const I i = (z * ny + y) * nx + x;
          Shape lo{}, hi{};
          Vec g{}, h{};
          for (I j = 0; j < 3; ++j) {
            lo[j] = q[j] ? i - stride[j] : i;
            hi[j] = q[j] + 1 < extent[j] ? i + stride[j] : i;
            const double scale = (i == lo[j] || i == hi[j]) ? 1. : 0.5;
            g[j] = (base[hi[j]] - base[lo[j]]) * scale;
            h[j] = (w.data[hi[j]] - w.data[lo[j]]) * scale;
          }
          if (dot(g, g) > 0 && dot(g, h) <= 0) {
            ++conflicts;
            for (I j = 0; j < 3; ++j)
              mark[lo[j]] = mark[hi[j]] = true;
          }
        }
    if (!pass)
      initial = conflicts;
    if (!conflicts || diagnostic)
      return initial;
    for (I i = 0; i < base.size(); ++i)
      if (mark[i]) {
        const double d = (w.data[i] - base[i]) / 2;
        w.data[i] = std::abs(d) < 1e-10 ? base[i] : base[i] + d;
      }
  }
  throw std::runtime_error("E6 gradient protection did not converge");
}

std::string correct(const Path &config, const Path &output, bool field_mode) {
  namespace fs = std::filesystem;
  require(!output.empty() && !fs::exists(fs::symlink_status(output)),
          "expected fresh E6 output");
  const auto config_hash = artifact_hash(config);
  auto j = read_json(config);
  std::set<std::string> keys{"method", "nodes",  "faces", "ct",
                             "field",  "forest", "level", "field_origin_vox"};
  if (field_mode)
    keys.insert("diagnostic_unguarded");
  for (auto &[key, value] : j.object())
    require(keys.contains(key), "unknown E6 key");
  require(j.at("method").str() == "e6", "expected E6 method");
  const bool diagnostic =
      j.has("diagnostic_unguarded") && j.at("diagnostic_unguarded").boolean();
  Json::Object hashes;
  std::map<Path, std::string> sources{{config, config_hash}};
  auto load = [&](std::string name) {
    auto path = j.at(name).str();
    require(!path.empty() && path.find('\0') == std::string::npos,
            "bad E6 path");
    auto file = config.parent_path() / path;
    require(fs::is_regular_file(file), "expected a local E6 array");
    const auto hash = artifact_hash(file);
    sources.emplace(file, hash);
    hashes.emplace(name, Json(hash));
    auto a = load_array(file);
    for (double x : a.data)
      require(std::isfinite(x), "nonfinite E6 input");
    return a;
  };
  const auto nodes = load("nodes"), faces = load("faces"), ct = load("ct"),
             trees = load("forest");
  auto w = load("field");
  const Forest model(trees);
  const auto count = nodes.shape.at(0);
  require(count > 0 && nodes.shape == std::vector<I>{count, 9} &&
              faces.shape.size() == 2 && faces.shape[0] && faces.shape[1] == 3,
          "bad E6 patch");
  require(ct.shape == std::vector<I>{128, 128, 128} && w.shape.size() == 3,
          "expected local E6 volumes");
  for (double x : ct.data)
    require(x >= 0 && x <= 255 && std::floor(x) == x,
            "invalid E6 CT intensity");
  for (auto d : w.shape)
    require(d >= 2 && d <= 128, "invalid E6 field extent");
  Vec origin{};
  auto &values = j.at("field_origin_vox").array();
  require(values.size() == 3, "expected E6 XYZ origin");
  for (I jx = 0; jx < 3; ++jx)
    origin[jx] = values[jx].number();
  Winding field{{w}, origin, j.at("level").number()};
  Mesh mesh;
  std::vector<bool> valid(count);
  Points seed(count), change(count);
  std::vector<double> sum(w.data.size()), weight(sum.size());
  I supported = 0, reduced = 0, conflicts = 0;
  for (I k = 0; k < faces.data.size(); k += 3) {
    auto a = faces.data.data() + k;
    Face f{index(a[0], count), index(a[1], count), index(a[2], count)};
    require(f[0] != f[1] && f[0] != f[2] && f[1] != f[2], "invalid E6 face");
    mesh.faces.push_back(f);
  }
  for (I i = 0; i < count; ++i) {
    auto a = nodes.data.data() + 9 * i;
    Vec p = seed[i] = point(a), n = point(a + 3), locked = point(a + 6),
        delta = diff(locked, p);
    mesh.vertices.push_back(locked);
    Vec q = field.grid(p);
    require(std::abs(length(n) - 1) < 1e-6 && length(delta) < 15 &&
                length(cross(delta, n)) < 1e-6 &&
                std::abs(field.w.sample(q) - field.level) <= 0.35,
            "invalid E6 seed or normal");
    if (*std::min_element(p.begin(), p.end()) < 15 ||
        *std::max_element(p.begin(), p.end()) > 112)
      continue;
    auto [r, b] = model.predict({ct}, p, n);
    if (field_mode) {
      const Vec center = plus(q, n, 0.25 * (r + b));
      const double v = field.w.sample(center);
      if (!std::isfinite(v))
        continue;
      splat(field.w, center, std::clamp(field.level - v, -0.12, 0.12), sum,
            weight);
    } else {
      change[i] = diff(plus(p, n, field.bound(q, n, r)), locked);
    }
    valid[i] = true;
    ++supported;
  }
  require(supported > 0, "no supported E6 seeds");
  const auto dest = fs::absolute(output);
  transaction::Staging stage(dest.parent_path());
  if (field_mode) {
    const auto base = w.data;
    for (I i = 0; i < sum.size(); ++i)
      w.data[i] += 0.75 * sum[i] / std::max(1., weight[i]);
    conflicts = protect_gradient(w, base, diagnostic);
    save_array(stage.path() / "corrected.npy", w);
  } else {
    reduced = guard(mesh, seed, change, valid, &field);
    Array out{{count, 3}, {}};
    for (auto &p : mesh.vertices)
      for (auto &x : p) {
        out.data.push_back(x);
        x *= um;
      }
    save_array(stage.path() / "vertices.npy", out);
    write_obj(stage.path() / "mesh.obj", mesh);
  }
  Json report(Json::Object{
      {"method", Json(std::string("e6"))},
      {"target", Json(std::string(field_mode ? "material_center" : "recto"))},
      {"physical_acceptance", Json(false)},
      {"gradient_guard", Json(field_mode && !diagnostic)},
      {"gradient_conflicts_before",
       Json(Json::Number{std::to_string(conflicts)})},
      {"config_sha256", Json(config_hash)},
      {"inputs", Json(hashes)},
      {"supported", Json(Json::Number{std::to_string(supported)})},
      {"backtracked", Json(Json::Number{std::to_string(reduced)})}});
  transaction::save_json(stage.path() / "CORRECTION.json", report.dump());
  for (auto &[file, hash] : sources)
    require(artifact_hash(file) == hash, "changed E6 input");
  stage.publish(dest);
  return report.dump();
}
} // namespace
std::string correct_mesh(const Path &config, const Path &output) {
  return correct(config, output, false);
}
std::string correct_recto_field(const Path &config, const Path &output) {
  return correct(config, output, true);
}
namespace {
namespace fs = std::filesystem;
Json count_json(I n) { return Json(Json::Number{std::to_string(n)}); }
VolumeSource source(const std::string &name, const RectoObjOptions &opt,
                    const Path &dest) {
  Json spec(name);
  if (name.starts_with("https://") || name.starts_with("s3://"))
    spec = Json(Json::Object{{"url", Json(name)}});
  else if (fs::is_directory(name) && fs::is_directory(Path(name) / "0") &&
           !fs::exists(Path(name) / ".zarray") &&
           (fs::exists(Path(name) / ".zgroup") ||
            (fs::exists(Path(name) / "zarr.json") &&
             read_json(Path(name) / "zarr.json").at("node_type").str() ==
                 "group")))
    spec = Json((Path(name) / "0").string());
  VolumeOpenOptions open;
  open.pin_local = false; // Never hash a multi-terabyte local array.
  open.forbidden_output = dest;
  auto src = VolumeSource::open_spec(
      spec, "E6 volume", fs::current_path(),
      {opt.cache_dir, opt.online, opt.max_cache_bytes}, open);
  require(src.shape().size() == 3, "E6 needs a ZYX array");
  for (auto n : src.shape())
    require(n >= 2 && n <= (std::uint64_t(1) << 40),
            "invalid E6 volume dimensions");
  return src;
}

struct Frame {
  Vec origin{};
  double step = 2;
  Vec grid(Vec p) const { return plus({}, diff(p, origin), 1 / step); }
};
Frame field_frame(const VolumeSource &src, const RectoObjOptions &opt) {
  Frame f;
  auto root = src.path();
  Json meta(Json::Object{});
  if (fs::exists(root / "zarr.json")) {
    const auto z = read_json(root / "zarr.json");
    if (z.has("attributes"))
      meta = z.at("attributes");
  } else if (fs::exists(root / ".zattrs"))
    meta = read_json(root / ".zattrs");
  auto vector = [](const Json &v) {
    require(v.array().size() == 3, "expected XYZ vector");
    return Vec{v.array()[0].number(), v.array()[1].number(),
               v.array()[2].number()};
  };
  if (meta.has("ct_voxel_um"))
    require(std::abs(meta.at("ct_voxel_um").number() - um) < 1e-6,
            "E6 needs 8.64 um CT");
  if (!opt.field_origin_vox.empty())
    f.origin = vector(parse_json("[" + opt.field_origin_vox + "]"));
  else if (meta.has("origin_xyz_um")) {
    Vec ct{};
    if (meta.has("ct_origin_xyz_um"))
      ct = vector(meta.at("ct_origin_xyz_um"));
    f.origin = plus({}, diff(vector(meta.at("origin_xyz_um")), ct), 1 / um);
  }
  if (!opt.field_step.empty())
    f.step = parse_json(opt.field_step).number();
  else if (meta.has("spacing_xyz_um")) {
    auto d = vector(meta.at("spacing_xyz_um"));
    require(d[0] == d[1] && d[0] == d[2],
            "E6 requires isotropic field spacing");
    f.step = d[0] / um;
  }
  require(f.step >= 0.5 && f.step <= 64, "invalid field cell size");
  for (auto &x : f.origin)
    if (std::abs(x - std::round(x)) < 1e-10)
      x = std::round(x);
  return f;
}

struct Window {
  Shape lo{}, hi{};
  Vec local(Vec p) const {
    for (I j = 0; j < 3; ++j)
      p[j] -= lo[2 - j];
    return p;
  }
};
bool window(VolumeSource &src, Vec p, I radius, Window &a) {
  for (I j = 0; j < 3; ++j) {
    const I d = 2 - j;
    if (!(p[j] >= 0 && p[j] <= src.shape()[d] - 1))
      return false;
    I center = static_cast<I>(p[j]);
    a.lo[d] = center < radius ? 0 : center - radius;
    a.hi[d] = std::min(src.shape()[d], center + radius + 2);
  }
  return true;
}
struct TileReader {
  VolumeSource &src;
  ArrayReader reader;
  std::set<Shape> requested;
  explicit TileReader(VolumeSource &s, I budget = 0)
      : src(s), reader(s.path(), budget) {}
  void queue(const Window &a) {
    if (!src.cache())
      return;
    auto &c = src.chunks();
    for (I z = a.lo[0] / c[0]; z <= (a.hi[0] - 1) / c[0]; ++z)
      for (I y = a.lo[1] / c[1]; y <= (a.hi[1] - 1) / c[1]; ++y)
        for (I x = a.lo[2] / c[2]; x <= (a.hi[2] - 1) / c[2]; ++x)
          requested.insert({z, y, x});
  }
  void prepare() {
    if (!src.cache())
      return;
    src.cache()->ensure_chunks({requested.begin(), requested.end()});
    requested.clear();
  }
  Array read(const Window &a) { return reader.crop(a.lo, a.hi); }
};
struct Work {
  I id;
  Window c, w;
};
struct Estimate {
  I supported = 0, excluded = 0, weak = 0, ambiguous = 0, blocks = 0,
    reduced = 0;
};
Vec normal(const Points &vertices, Face f) {
  return cross(diff(vertices[f[1]], vertices[f[0]]),
               diff(vertices[f[2]], vertices[f[0]]));
}

Estimate refine(Mesh &mesh, const Forest &model, VolumeSource &ct,
                VolumeSource &w, const Frame &frame, I edge) {
  const Points seed = mesh.vertices;
  const I count = seed.size();
  Points normals(count), change(count);
  std::vector<bool> valid(count), degenerate(count);
  for (auto f : mesh.faces) {
    Vec g = normal(seed, f);
    for (auto i : f) {
      normals[i] = plus(normals[i], g);
      if (length(g) <= 1e-12)
        degenerate[i] = true;
    }
  }
  Estimate stats;
  // Group by decoded field chunk before the CT block to bound
  // decompression churn when a field chunk spans many CT blocks.
  std::map<std::pair<Shape, Shape>, std::vector<I>> groups;
  for (I i = 0; i < count; ++i) {
    Vec p = seed[i];
    if (degenerate[i] || length(normals[i]) < 1e-12) {
      ++stats.ambiguous;
      continue;
    }
    Shape key{}, brick{};
    Vec q = frame.grid(p);
    bool ok = true;
    for (I j = 0; j < 3; ++j) {
      const I d = 2 - j;
      if (p[j] < 8 || p[j] > double(ct.shape()[d]) - 9) {
        ok = false;
        break;
      }
      if (!(q[j] >= 0 && q[j] <= w.shape()[d] - 1)) {
        ok = false;
        break;
      }
      if (!w.chunks().empty())
        brick[d] = static_cast<I>(q[j]) / w.chunks()[d];
      key[d] = static_cast<I>(p[j]) / edge;
    }
    if (ok)
      groups[{brick, key}].push_back(i);
    else
      ++stats.excluded;
  }
  stats.blocks = groups.size();
  // A single interpolated sample can span eight 16 MiB field chunks.
  TileReader image(ct), field(w, 192u << 20);
  std::vector<Work> batch;
  const I radius = I(std::ceil(14 / frame.step));
  auto process = [&]() {
    if (ct.is_remote() && w.is_remote() && ct.path() != w.path()) {
      auto next = std::async(std::launch::async, [&] { field.prepare(); });
      image.prepare();
      next.get();
    } else {
      image.prepare();
      field.prepare();
    }
    for (auto &job : batch) {
      const I i = job.id;
      Vec p = seed[i], q = job.w.local(frame.grid(p));
      Vec n = plus({}, normals[i], 1 / length(normals[i]));
      // Contrast is invariant under normal reversal. Skip the expensive
      // field decode on masked or unsupported profiles.
      const Array patch = image.read(job.c);
      double low = 256, high = -1;
      Vec local = job.c.local(p);
      for (int k = -8; k <= 8; ++k) {
        double x = Volume{patch}.sample(plus(local, n, k));
        require(x >= 0 && x <= 255.000001, "E6 needs CT intensities in 0..255");
        low = std::min(x, low);
        high = std::max(x, high);
      }
      if (high - low < 35 || high < 80) {
        ++stats.weak;
        continue;
      }
      const Array grid = field.read(job.w);
      Volume volume{grid};
      const double level = volume.sample(q);
      Winding wf{volume, {}, level, frame.step};
      Vec gradient = wf.gradient(q);
      double orientation = dot(n, gradient);
      if (!std::isfinite(level) || !std::isfinite(orientation) ||
          std::abs(orientation) < std::max(1e-10, 0.2 * length(gradient))) {
        ++stats.ambiguous;
        continue;
      }
      if (orientation < 0)
        n = plus({}, n, -1);
      double shift = wf.bound(q, n, model.predict({patch}, local, n).first);
      // The global guard may shrink moves. Check its complete discrete
      // scale sequence while the W halo is resident.
      for (double t = 1; t >= 1e-4; t *= 0.8) {
        if (!wf.allowed(volume.sample(plus(q, n, t * shift / frame.step)),
                        level, 1e-7)) {
          shift = 0;
          break;
        }
      }
      change[i] = plus({}, n, shift);
      valid[i] = true;
      ++stats.supported;
    }
    batch.clear();
  };

  for (auto &[key, ids] : groups) {
    for (auto i : ids) {
      Work job{i, {}, {}};
      if (!window(ct, seed[i], 8, job.c) ||
          !window(w, frame.grid(seed[i]), radius, job.w)) {
        ++stats.excluded;
        continue;
      }
      image.queue(job.c);
      field.queue(job.w);
      batch.push_back(job);
      if (batch.size() >= 4096 || image.requested.size() >= 96 ||
          field.requested.size() >= 32)
        process();
    }
  }
  if (!batch.empty())
    process();
  require(stats.supported > 0,
          "no E6 support: check volume frame, units, CT signal and normals");
  // All vertices have a single owner. Check faces across block boundaries.
  stats.reduced = guard(mesh, seed, change, valid, nullptr);
  return stats;
}
} // namespace

std::string correct_obj(const RectoObjOptions &opt, const Path &output) {
  const auto dest = fs::absolute(output);
  require(!output.empty() && !fs::exists(fs::symlink_status(dest)),
          "expected a new OBJ output");
  require(opt.units == "um" || opt.units == "voxel",
          "expected --units voxel or um");
  require(opt.block_size >= 16 && opt.block_size <= 256,
          "invalid block size (16..256)");
  const double units = opt.units == "um" ? um : 1.;
  require(fs::is_regular_file(opt.mesh) && fs::is_regular_file(opt.forest),
          "expected OBJ and E6 model files");
  const auto mesh_hash = artifact_hash(opt.mesh),
             model_hash = artifact_hash(opt.forest);
  auto obj = recto_io::read(opt.mesh, units);
  auto trees = load_array(opt.forest);
  for (double x : trees.data)
    require(std::isfinite(x), "nonfinite E6 forest");
  Forest model(trees);
  auto ct = source(opt.ct, opt, dest), w = source(opt.field, opt, dest);
  require(ct.path() != w.path(), "expected different field and CT volumes");
  auto frame = field_frame(w, opt);
  auto &mesh = obj.mesh;
  auto stats = refine(mesh, model, ct, w, frame, opt.block_size);
  Points computed(obj.input_normals.size());
  for (I k = 0; k < obj.normals.size(); ++k) {
    auto g = normal(mesh.vertices, mesh.faces[k]);
    for (I id : obj.normals[k])
      if (id != recto_io::absent)
        computed[id] = plus(computed[id], g);
  }
  for (I i = 0; i < computed.size(); ++i) {
    const double mag = length(computed[i]);
    if (mag > 1e-12)
      computed[i] =
          plus({}, computed[i],
               (dot(computed[i], obj.input_normals[i]) < 0 ? -1. : 1.) / mag);
    else
      computed[i] = obj.input_normals[i];
  }
  transaction::Staging temp(dest.parent_path());
  auto file = temp.path() / "mesh.obj";
  recto_io::write(opt.mesh, file, mesh, computed, units);
  ct.verify_pin();
  w.verify_pin();
  require(artifact_hash(opt.mesh) == mesh_hash &&
              artifact_hash(opt.forest) == model_hash,
          "changed E6 input");
  Json report(Json::Object{{"method", Json(std::string("e6"))},
                           {"physical_acceptance", Json(false)},
                           {"mesh_sha256", Json(mesh_hash)},
                           {"forest_sha256", Json(model_hash)},
                           {"output_sha256", Json(artifact_hash(file))},
                           {"units", Json(opt.units)},
                           {"vertices", count_json(mesh.vertices.size())},
                           {"triangles", count_json(mesh.faces.size())},
                           {"blocks", count_json(stats.blocks)},
                           {"block_size", count_json(opt.block_size)},
                           {"supported", count_json(stats.supported)},
                           {"outside", count_json(stats.excluded)},
                           {"weak_ct", count_json(stats.weak)},
                           {"ambiguous_normal", count_json(stats.ambiguous)},
                           {"backtracked", count_json(stats.reduced)},
                           {"ct", ct.remote_receipt_json()},
                           {"field", w.remote_receipt_json()}});
  require(::link(file.c_str(), dest.c_str()) == 0,
          "cannot publish new OBJ without replacement");
  transaction::sync_path(dest.parent_path());
  return report.dump();
}
} // namespace wf::flow
