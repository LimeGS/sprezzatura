#include "layers.hpp"

#include <stdexcept>

namespace wf::nn {
namespace {
constexpr float GROUP_EPS = 1e-5f;
constexpr std::size_t GROUPS = 8;

// Keep the orientation head and FP32 phasor refinement outside the decoder profile.
Tensor decoder_apply(Backend& b, const Layer& layer, const Tensor& x) {
    return layer.precision_name.starts_with("decoder.") ? b.benchmark_apply(layer, x) : b.apply(layer, x);
}
} // namespace

Loader::Loader(Backend& backend, const std::map<std::string, Array>& tensors, std::string name)
    : b(backend), weights(tensors), model(std::move(name)) {}

void Loader::check(bool ok, const std::string& what) const {
    if (!ok) throw std::runtime_error(model + " weights: " + what);
}

const Array& Loader::get(const std::string& name) const {
    const auto it = weights.find(name);
    check(it != weights.end(), name + " is missing");
    return it->second;
}

Buffer Loader::vector(const std::string& name, std::size_t count) const {
    const auto& a = get(name);
    check(a.data.size() == count, name + " has an unexpected size");
    return b.floats(a.data);
}

Layer Loader::conv(const std::string& name, std::array<int, 3> stride, int dilation) const {
    const auto& weight = get(name + ".weight");
    check(weight.shape.size() == 5, name + " is not a 3D convolution");
    std::array<int, 3> pad;
    for (int a = 0; a < 3; ++a) {
        check(weight.shape[2+std::size_t(a)]%2 == 1, name + " has an even kernel");
        pad[std::size_t(a)] = int(weight.shape[2+std::size_t(a)]/2)*dilation;
    }
    auto layer = b.convolution(weight, has(name + ".bias") ? &get(name + ".bias") : nullptr, stride, pad, false,
                               {dilation, dilation, dilation});
    layer.precision_name = name;
    return layer;
}

Layer Loader::up(const std::string& name) const {
    const auto& weight = get(name + ".weight");
    check(weight.shape.size() == 5 && weight.shape[2] == 2 && weight.shape[3] == 2 && weight.shape[4] == 2,
          name + " is not a stride two transposed convolution");
    return b.convolution(weight, has(name + ".bias") ? &get(name + ".bias") : nullptr, {2, 2, 2}, {0, 0, 0}, true);
}

Layer Loader::linear(const std::string& name) const {
    Array weight = get(name + ".weight");
    check(weight.shape.size() == 2, name + " is not a linear layer");
    weight.shape = {weight.shape[0], weight.shape[1], 1, 1, 1};
    auto layer = b.convolution(weight, has(name + ".bias") ? &get(name + ".bias") : nullptr, {1, 1, 1}, {0, 0, 0}, false);
    layer.precision_name = name;
    return layer;
}

Normed Loader::normed(const std::string& convolution, const std::string& norm, std::array<int, 3> stride) const {
    Normed u;
    u.conv = conv(convolution, stride);
    u.weight = vector(norm + ".weight", u.conv.out);
    u.bias = vector(norm + ".bias", u.conv.out);
    return u;
}

ResBlock Loader::block(const std::string& name) const {
    ResBlock k;
    k.first = normed(name + ".first", name + ".norm_first");
    k.second = normed(name + ".second", name + ".norm_second");
    if (has(name + ".skip.weight")) {
        k.skip = conv(name + ".skip");
        k.project = true;
    }
    check(k.project || k.first.conv.in == k.second.conv.out, name + " needs a skip projection");
    return k;
}

std::pair<Buffer, Buffer> Loader::projection(const std::string& name, std::size_t in, std::size_t out) const {
    const auto& weight = get(name + ".weight");
    check(weight.shape == std::vector<std::size_t>{out, in, 1, 1, 1}, name + " has an unexpected shape");
    return {b.floats(weight.data), has(name + ".bias") ? vector(name + ".bias", out) : Buffer{}};
}

Tensor conv_norm_silu(Backend& b, const Normed& unit, const Tensor& x) {
    auto y = decoder_apply(b, unit.conv, x);
    b.group_norm(y, GROUPS, unit.weight, unit.bias, GROUP_EPS, Act::silu);
    return y;
}

Tensor residual(Backend& b, const ResBlock& k, const Tensor& x) {
    auto y = conv_norm_silu(b, k.first, x);
    auto z = decoder_apply(b, k.second.conv, y);
    y = {};
    const auto skip = k.project ? decoder_apply(b, k.skip, x) : x;
    // silu(normalised z + skip) in one pass over z.
    b.group_norm(z, GROUPS, k.second.weight, k.second.bias, GROUP_EPS, Act::silu, 0, &skip);
    return z;
}

} // namespace wf::nn
