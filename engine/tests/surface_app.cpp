// Test adapter for the explicit --app-run OBJ interface of surface-probe and
// surface-atlas. Run the candidate's own LSCM and CPU SLIM on the input mesh.
#include "wf/mesh.hpp"
#include "wf/slim_cpu.hpp"

#include <iostream>
#include <stdexcept>
#include <string_view>

int main(int argc, char** argv) try {
    using namespace wf::flow;
    using namespace std::literals;
    if (argc != 6 || argv[1] != "flatboi"sv || argv[3] != "200"sv ||
        argv[4] != "symmetric_dirichlet"sv || argv[5] != "--tol=1e-6"sv) {
        throw std::invalid_argument("unexpected surface adapter arguments");
    }
    const Path source(argv[2]);
    if (source.filename() != "inputmesh.obj") {
        throw std::invalid_argument("unexpected surface adapter input");
    }
    auto mesh = read_obj(source);
    seed_lscm(mesh);
    const SlimReport report = refine_slim(mesh, 200, 1e-6);
    if (!report.metric_pass || !check_chart(mesh)) {
        throw std::runtime_error("surface adapter chart failed validation");
    }
    write_obj(source.parent_path() / "inputmesh_flatboi.obj", mesh);
    std::cout << "Sprezzatura CPU SLIM, final energy " << report.final_energy << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
