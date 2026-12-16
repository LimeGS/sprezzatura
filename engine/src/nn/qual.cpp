#include "qual.hpp"

#include <stdexcept>

namespace wf::nn {
namespace {
constexpr float EPS = 1e-5f, SLOPE = .01f;

void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error("Qual weights: " + what);
}
} // namespace

QualNet::QualNet(Backend& backend, const std::map<std::string, Array>& weights) : b(backend) {
    const auto has = [&](const std::string& name) { return weights.count(name) > 0; };
    const auto get = [&](const std::string& name) -> const Array& {
        const auto it = weights.find(name);
        check(it != weights.end(), name + " is missing");
        return it->second;
    };
    const auto unit = [&](const std::string& name, std::array<int, 3> stride, bool norm) {
        const auto& weight = get(name + ".conv.weight");
        check(weight.shape.size() == 5, name + " is not a 3D convolution");
        std::array<int, 3> pad;
        for (std::size_t a = 0; a < 3; ++a) {
            check(weight.shape[2+a]%2 == 1, name + " has an even kernel");
            pad[a] = int(weight.shape[2+a]/2);
        }
        Unit u;
        u.conv = b.convolution(weight, has(name + ".conv.bias") ? &get(name + ".conv.bias") : nullptr, stride, pad, false);
        u.conv.precision_name = name + ".conv";
        u.norm = norm;
        if (norm) {
            const auto& gamma = get(name + ".norm.weight");
            const auto& beta = get(name + ".norm.bias");
            check(gamma.data.size() == u.conv.out && beta.data.size() == u.conv.out, name + " normalisation differs");
            u.weight = b.floats(gamma.data);
            u.bias = b.floats(beta.data);
        }
        return u;
    };
    std::size_t count = 0;
    while (has("encoder.stages." + std::to_string(count) + ".blocks.0.conv1.conv.weight")) ++count;
    check(count >= 2 && count <= 16, "unsupported number of stages");
    // The kernel of a transposed convolution is the stride of the stage it undoes.
    std::vector<std::array<int, 3>> strides(count, {1, 1, 1});
    for (std::size_t s = 1; s < count; ++s) {
        const auto& up = get("decoder.transpconvs." + std::to_string(count-1-s) + ".weight");
        check(up.shape.size() == 5, "invalid transposed convolution");
        for (std::size_t a = 0; a < 3; ++a) {
            strides[s][a] = int(up.shape[2+a]);
            check(strides[s][a] >= 1 && strides[s][a] <= 4, "unsupported stride");
            total[a] *= std::size_t(strides[s][a]);
        }
    }
    stem = unit("encoder.stem.convs.0", {1, 1, 1}, true);
    check(stem.conv.in == 1, "the network takes one channel");
    std::size_t channels = stem.conv.out;
    for (std::size_t s = 0; s < count; ++s) {
        encoder.emplace_back();
        for (std::size_t k = 0;; ++k) {
            const std::string name = "encoder.stages." + std::to_string(s) + ".blocks." + std::to_string(k);
            if (!has(name + ".conv1.conv.weight")) break;
            check(k < 64, "too many blocks");
            Block block;
            const std::array<int, 3> stride = k ? std::array<int, 3>{1, 1, 1} : strides[s];
            block.first = unit(name + ".conv1", stride, true);
            block.second = unit(name + ".conv2", {1, 1, 1}, true);
            check(block.first.conv.in == channels && block.second.conv.in == block.first.conv.out,
                  name + " channels differ");
            block.pool = stride;
            for (const char* at : {".skip.0", ".skip.1"})
                if (has(name + at + ".conv.weight")) {
                    block.skip = unit(name + at, {1, 1, 1}, true);
                    block.project = true;
                    check(block.skip.conv.in == channels && block.skip.conv.out == block.second.conv.out,
                          name + " skip channels differ");
                }
            check(block.project || channels == block.second.conv.out, name + " needs a skip projection");
            channels = block.second.conv.out;
            encoder.back().push_back(std::move(block));
        }
    }
    for (std::size_t i = 0; i+1 < count; ++i) {
        const std::size_t s = count-1-i;  // the stage this step undoes
        Up up;
        up.up = b.convolution(get("decoder.transpconvs." + std::to_string(i) + ".weight"),
                              has("decoder.transpconvs." + std::to_string(i) + ".bias")
                                  ? &get("decoder.transpconvs." + std::to_string(i) + ".bias") : nullptr,
                              strides[s], {0, 0, 0}, true);
        up.conv = unit("decoder.stages." + std::to_string(i) + ".convs.0", {1, 1, 1}, true);
        check(!has("decoder.stages." + std::to_string(i) + ".convs.1.conv.weight"),
              "more than one decoder convolution per stage");
        const std::size_t below = encoder[s-1].back().second.conv.out;
        check(up.up.in == channels && up.conv.conv.in == up.up.out+below, "decoder channels differ");
        channels = up.conv.conv.out;
        decoder.push_back(std::move(up));
    }
    const std::string seg = "decoder.seg_layers." + std::to_string(count-2);
    const auto& weight = get(seg + ".weight");
    check(weight.shape.size() == 5 && weight.shape[0] == 4 && weight.shape[1] == channels &&
          weight.shape[2]*weight.shape[3]*weight.shape[4] == 1, "invalid segmentation head");
    head = b.convolution(weight, &get(seg + ".bias"), {1, 1, 1}, {0, 0, 0}, false);
}

Tensor QualNet::run(const Unit& unit, const Tensor& x, Act act) const {
    auto y = (&unit == &stem) ? b.apply(unit.conv, x) : b.benchmark_apply(unit.conv, x);
    if (unit.norm) b.group_norm(y, y.shape.c, unit.weight, unit.bias, EPS, act, SLOPE);
    else if (act != Act::none) b.activate(y, act, SLOPE);
    return y;
}

Tensor QualNet::forward(const Tensor& ct) const {
    const auto& s = ct.shape;
    if (s.c != 1 || s.d%total[0] || s.h%total[1] || s.w%total[2])
        throw std::runtime_error("Qual input does not fit the network strides");
    auto x = run(stem, ct, Act::leaky);
    std::vector<Tensor> skips;
    for (const auto& stage : encoder) {
        for (const auto& block : stage) {
            auto y = b.benchmark_apply(block.second.conv, run(block.first, x, Act::leaky));
            Tensor residual = x;
            if (block.pool != std::array<int, 3>{1, 1, 1}) residual = b.average_pool(residual, block.pool);
            if (block.project) residual = run(block.skip, residual, Act::none);
            b.instance_norm_add(y, block.second.weight, block.second.bias, EPS, residual, SLOPE);
            x = std::move(y);
        }
        skips.push_back(x);
    }
    for (std::size_t i = 0; i < decoder.size(); ++i) {
        auto up = b.apply(decoder[i].up, x);
        x = run(decoder[i].conv, b.concatenate({up, skips[skips.size()-2-i]}), Act::leaky);
        skips[skips.size()-1-i] = {};
    }
    return b.apply(head, x);
}

} // namespace wf::nn
