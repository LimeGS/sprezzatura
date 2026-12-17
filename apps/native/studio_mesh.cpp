// Bounded slab extraction for the Studio adapter. It owns the output directory
// and stages only digest-checked, private inputs. This process has no network.
#include "wf/mesh.hpp"
#include "wf/slabs.hpp"

#include <charconv>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
double number(std::string_view value) {
    double parsed=0;
    const auto end=value.data()+value.size();
    const auto result=std::from_chars(value.data(),end,parsed);
    if (result.ec!=std::errc{} || result.ptr!=end || !std::isfinite(parsed))
        throw std::invalid_argument("invalid native mesh parameter");
    return parsed;
}
}

int main(int argc, char** argv) {
    using namespace wf::flow;
    try {
        if (argc!=12)
            throw std::invalid_argument("expected field mask obj level slab origin_xyz spacing_xyz");
        const auto slab=number(argv[5]);
        if (slab<1 || slab>65536 || slab!=std::floor(slab))
            throw std::invalid_argument("invalid slab size");
        Geometry geometry;
        for (std::size_t i=0;i<3;++i) {
            geometry.origin[i]=number(argv[6+i]);
            geometry.spacing[i]=number(argv[9+i]);
            if (!(geometry.spacing[i]>0))
                throw std::invalid_argument("invalid mesh spacing");
        }
        const auto mesh=extract_slabs(argv[1],argv[2],geometry,number(argv[4]),static_cast<std::size_t>(slab));
        write_obj(argv[3],mesh);
        std::cout << R"({"vertices":)" << mesh.vertices.size()
                  << R"(,"faces":)" << mesh.faces.size() << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
