#pragma once

#include "transactions.hpp"
#include <charconv>
#include <cmath>
#include <iomanip>
#include <sstream>

// Keep a separate corner index for each OBJ normal. Never resolve external
// materials. A second pass changes coordinates and normals only, preserving
// arbitrary UV seams, polygon indices, groups and material assignments.
namespace wf::flow::recto_io {
using transaction::require;
using I = std::size_t;
constexpr I absent = std::numeric_limits<I>::max();
struct Corner {
  I v;
  I normal = absent;
};
struct Obj {
  Mesh mesh;
  std::vector<std::array<I, 3>> normals;
  std::vector<Vec> input_normals;
};

inline I reference(std::string_view word, I count) {
  std::int64_t x = 0;
  auto r = std::from_chars(word.data(), word.data() + word.size(), x);
  require(r.ec == std::errc{} && r.ptr == word.data() + word.size() && x != 0,
          "invalid OBJ index");
  if (x > 0) {
    require(I(x) <= count, "OBJ index out of range");
    return I(x) - 1;
  }
  require(x >= -static_cast<std::int64_t>(count),
          "negative OBJ index out of range");
  return count - I(-x);
}
inline Corner corner(std::string_view word, I nv, I nt, I nn) {
  auto slash = word.find('/');
  Corner c{reference(word.substr(0, slash), nv)};
  if (slash == word.npos)
    return c;
  word.remove_prefix(slash + 1);
  slash = word.find('/');
  if (slash != 0)
    reference(word.substr(0, slash), nt);
  if (slash != word.npos)
    c.normal = reference(word.substr(slash + 1), nn);
  return c;
}

inline Vec triple(std::istringstream &in) {
  Vec p{};
  for (auto &x : p)
    require(bool(in >> x) && std::isfinite(x) && std::abs(x) < 1e10,
            "invalid OBJ coordinates");
  return p;
}

inline Obj read(const Path &path, double units) {
  std::ifstream input(path);
  require(input.good(), "cannot read OBJ");
  std::string line;
  Obj o;
  I uv = 0;
  while (std::getline(input, line)) {
    require(line.size() < (1u << 24) && line.find('\0') == line.npos,
            "invalid OBJ line");
    std::istringstream in(line.substr(0, line.find('#')));
    in.imbue(std::locale::classic());
    std::string tag;
    if (!(in >> tag))
      continue;
    if (tag == "v") {
      auto p = triple(in);
      for (auto &x : p)
        x /= units;
      o.mesh.vertices.push_back(p);
    } else if (tag == "vn")
      o.input_normals.push_back(triple(in));
    else if (tag == "vt") {
      double u = 0;
      require(bool(in >> u) && std::isfinite(u),
              "invalid OBJ texture coordinate");
      ++uv;
    } else if (tag == "f") {
      std::string item;
      std::vector<Corner> polygon;
      while (in >> item)
        polygon.push_back(
            corner(item, o.mesh.vertices.size(), uv, o.input_normals.size()));
      require(polygon.size() >= 3, "expected an OBJ polygon");
      // Use a fan only for normal estimation and local distortion checks.
      for (I j = 2; j < polygon.size(); ++j) {
        auto a = polygon[0], b = polygon[j - 1], c = polygon[j];
        require(a.v != b.v && b.v != c.v && c.v != a.v,
                "repeated OBJ face vertex");
        o.mesh.faces.push_back({a.v, b.v, c.v});
        o.normals.push_back({a.normal, b.normal, c.normal});
      }
    } else
      require(tag == "g" || tag == "s" || tag == "o" || tag == "usemtl" ||
                  tag == "mtllib" || tag == "l" || tag == "p" || tag == "vp" ||
                  tag == "usemap" || tag == "maplib" || tag == "bevel" ||
                  tag == "lod",
              "unsupported OBJ primitive or directive");
  }
  require(input.eof() && !input.bad() && !o.mesh.faces.empty(),
          "expected polygonal OBJ");
  return o;
}

inline void write(const Path &original, const Path &output, const Mesh &mesh,
                  const std::vector<Vec> &normals, double units) {
  std::ifstream input(original);
  std::ofstream out(output);
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.imbue(std::locale::classic());
  out << std::setprecision(17);
  std::string line;
  I v = 0, n = 0;
  while (std::getline(input, line)) {
    std::istringstream in(line);
    in.imbue(std::locale::classic());
    std::string tag;
    in >> tag;
    if (tag != "v" && tag != "vn") {
      out << line << '\n';
      continue;
    }
    triple(in);
    const auto &p = tag == "v" ? mesh.vertices.at(v++) : normals.at(n++);
    out << tag;
    for (double x : p)
      out << ' ' << x * (tag == "v" ? units : 1.);
    if (in.good()) {
      std::string tail;
      std::getline(in, tail);
      out << tail;
    }
    out << '\n';
  }
  require(input.eof() && !input.bad() && v == mesh.vertices.size() &&
              n == normals.size(),
          "changed OBJ input");
  out.close();
  transaction::sync_path(output);
}
} // namespace wf::flow::recto_io
