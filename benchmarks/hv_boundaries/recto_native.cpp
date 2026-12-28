#include "wf/arrays.hpp"
#include "wf/sheet_extract.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace wf::flow;

int main(int argc, char **argv) try {
  if (argc != 4)
    throw std::invalid_argument("usage: recto_native CROP WORK LEVEL");
  const Path crop(argv[1]), work(argv[2]);
  const double level = std::stod(argv[3]), um = 8.64;
  const auto ct = load_array(crop / "ct.npy"),
             field = load_array(work / "w.npy"),
             trace = load_array(work / "lines.npy"),
             origin = load_array(work / "origin.npy");
  if (!std::isfinite(level) ||
      ct.shape != std::vector<std::size_t>{128, 128, 128} ||
      trace.shape.size() != 2 || trace.shape[1] != 5 || origin.data.size() != 3)
    throw std::runtime_error("bad crop or geometry");
  Geometry geo;
  SheetEvidence evidence;
  evidence.ct = &ct;
  for (int j = 0; j < 3; j++) {
    geo.origin[j] = origin.data[j] * um;
    geo.spacing[j] = 2 * um;
    evidence.ct_geometry.spacing[j] = um;
  }
  for (std::size_t i = 0; i < trace.data.size(); i += 5) {
    const double *a = trace.data.data() + i;
    if (a[0] != 0 && a[0] != 1)
      throw std::runtime_error("bad family");
    if (a[1] == 1)
      evidence.fibres.push_back({static_cast<std::uint8_t>(a[0]), {}});
    if (evidence.fibres.empty() || a[0] != evidence.fibres.back().family ||
        (a[1] != 0 && a[1] != 1))
      throw std::runtime_error("bad trace");
    Vec p{};
    for (int j = 0; j < 3; j++) {
      if (!std::isfinite(a[2 + j]) || std::abs(a[2 + j]) > 100000)
        throw std::runtime_error("bad coordinate");
      p[j] = um * a[2 + j];
    }
    evidence.fibres.back().points_um.push_back(p);
  }
  auto s = extract_surface_nets(field, {}, geo, level);
  auto vertices = s.mesh.vertices, normals = s.normals;
  SheetLockOptions opt;
  opt.surface_side = "recto";
  auto report = lock_mesh_to_sheet(s.mesh, s.normals, field, geo, 1., evidence,
                                   opt, std::nullopt, level);
  Array table{{vertices.size(), 9}, {}}, faces{{s.mesh.faces.size(), 3}, {}};
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    for (auto x : vertices[i])
      table.data.push_back(x / um);
    for (auto x : normals[i])
      table.data.push_back(x);
    for (auto x : s.mesh.vertices[i])
      table.data.push_back(x / um);
  }
  for (auto f : s.mesh.faces)
    for (auto v : f)
      faces.data.push_back(static_cast<double>(v));
  save_array(work / "nodes.npy", table);
  save_array(work / "faces.npy", faces, "<i8");
  std::cout << vertices.size() << " " << report.vertices_ct_locked << " "
            << report.vertices_fibre_locked << "\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << "\n";
  return 1;
}
