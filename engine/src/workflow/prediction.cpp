#include "wf/prediction.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace wf::flow {
namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

// Check the product before allocating or indexing channel arrays. Reject
// malformed in-memory arrays as well as malformed on-disk predictions.
std::size_t volume(const Array& a, std::size_t start, std::size_t channels) {
    std::size_t n = 1;
    for (std::size_t k = start; k < start + 3; ++k) {
        const auto extent = a.shape.at(k);
        require(extent && extent <= a.data.max_size()/3/n, "invalid prediction extent");
        n *= extent;
    }
    require(a.data.size() == n*channels, "prediction size disagrees with shape");
    return n;
}

float component(double raw) {
    return std::clamp((static_cast<float>(raw) - 128.f)/127.f, -1.f, 1.f);
}
} // namespace

Array qual_channels(Array probability, std::string_view layout) {
    require(layout == "2ZYX" || layout == "ZYX2", "expected Qual layout 2ZYX or ZYX2");
    const bool last = layout == "ZYX2";
    require(probability.shape.size() == 4 && probability.shape[last ? 3 : 0] == 2,
            "expected two Qual channels V,H in the declared layout");
    const auto n = volume(probability, last ? 0 : 1, 2);
    for (const auto p : probability.data)
        require(p >= 0 && p <= 1, "invalid Qual probability");
    if (!last) return probability;

    Array result{{2, probability.shape[0], probability.shape[1], probability.shape[2]},
                 std::vector<double>(2*n), probability.dtype};
    for (std::size_t i = 0; i < n; ++i) {
        result.data[i] = probability.data[2*i];
        result.data[n+i] = probability.data[2*i+1];
    }
    return result;
}

std::array<float,3> lasagna_direction(double nx, double ny) {
    require(nx >= 0 && nx <= 255 && ny >= 0 && ny <= 255, "invalid encoded Lasagna normal");
    // Decode the positive-Z hemisphere in FP32, including normals whose
    // rounded X,Y coordinates land just outside the unit disk.
    const float x = component(nx), y = component(ny);
    const float z = std::sqrt(std::max(0.f, 1.f - x*x - y*y));
    const float norm = std::sqrt(x*x + y*y + z*z);
    return {x/norm,y/norm,z/norm};
}

LasagnaMaps decode_lasagna(const Array& grad_mag, const Array& nx, const Array& ny,
                           const Array& cos, const Array& validity, const Geometry& geo,
                           double encode_scale, double grad_mag_factor) {
    require(grad_mag.shape.size() == 3, "expected ZYX Lasagna products");
    const auto n = volume(grad_mag, 0, 1);
    for (const auto* a : {&nx, &ny, &cos, &validity})
        require(a->shape == grad_mag.shape && a->data.size() == n, "Lasagna lattice mismatch");
    require(validity.dtype.ends_with("b1"), "expected boolean validity");
    for (const auto* a : {&grad_mag, &nx, &ny, &cos})
        require(!a->dtype.ends_with("b1"), "expected numerical Lasagna product");
    for (double spacing : geo.spacing)
        require(std::isfinite(spacing) && spacing > 0, "invalid input spacing");
    require(std::isfinite(encode_scale) && encode_scale > 0 &&
            std::isfinite(grad_mag_factor) && grad_mag_factor > 0, "invalid Lasagna calibration");
    const auto factor = grad_mag_factor / encode_scale;
    require(std::isfinite(factor) && factor > 0, "unrepresentable Lasagna scale");
    auto scalar = [&] { return Array{grad_mag.shape, std::vector<double>(n), "<f4"}; };
    auto normal_shape = grad_mag.shape;
    normal_shape.push_back(3);
    LasagnaMaps result{scalar(), {normal_shape, std::vector<double>(3*n), "<f4"},
                       {grad_mag.shape, std::vector<double>(n), "|b1"}, scalar()};
    for (std::size_t i = 0; i < n; ++i) {
        const auto g = grad_mag.data[i];
        require(std::isfinite(g) && g >= 0, "invalid Lasagna gradient");
        for (const auto* a : {&nx, &ny, &cos})
            require(a->data[i] >= 0 && a->data[i] <= 255, "invalid Lasagna encoded product");
        require(validity.data[i] == 0 || validity.data[i] == 1, "invalid Lasagna mask value");

        const auto direction = lasagna_direction(nx.data[i],ny.data[i]);
        const Vec world{direction[0]/geo.spacing[0],direction[1]/geo.spacing[1],
                        direction[2]/geo.spacing[2]};
        const double length = std::sqrt(world[0]*world[0] + world[1]*world[1] + world[2]*world[2]);
        const double density = g * factor * length;
        require(std::isfinite(density) && density <= std::numeric_limits<float>::max() &&
                (!g || static_cast<float>(density) > 0), "Lasagna density outside FP32 range");
        if (!g || !validity.data[i]) continue;
        result.support.data[i] = 1;
        result.surface_phase.data[i] = static_cast<float>(cos.data[i])/255.f;
        result.density.data[i] = static_cast<float>(density);
        for (std::size_t d = 0; d < 3; ++d)
            result.normals.data[3*i+d] = static_cast<float>(world[d] / std::max(length, 1.e-12));
    }
    return result;
}

} // namespace wf::flow
