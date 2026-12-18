// Compares every backend operation with the CPU float32 reference on fixed
// pseudo-random data. Guide: docs/guides/field/native-networks.md
#include "serve.hpp"
#include "tensor.hpp"

#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace wf::nn {
namespace {

struct Random {
    std::uint64_t state = 0x9e3779b97f4a7c15ull;
    float next() {  // uniform in [-1, 1)
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        return float(state >> 40)/float(1 << 23) - 1;
    }
    std::vector<float> values(std::size_t count, float scale = 1, float shift = 0) {
        std::vector<float> v(count);
        for (auto& x : v) x = shift + scale*next();
        return v;
    }
};

struct Case {
    Backend& b;
    Random random{};
    Tensor input(Shape s) { const auto v = random.values(s.count()); return b.upload(s, v.data()); }
    Layer layer(std::size_t out, std::size_t in, int k, int stride, int pad, bool transposed, int dilation = 1) {
        Array w{{transposed ? in : out, transposed ? out : in, std::size_t(k), std::size_t(k), std::size_t(k)}, {}};
        w.data = random.values(out*in*std::size_t(k*k*k), .2f);
        Array bias{{out}, random.values(out, .1f)};
        return b.convolution(w, &bias, {stride, stride, stride}, {pad, pad, pad}, transposed,
                             {dilation, dilation, dilation});
    }
    Buffer floats(std::size_t n, float scale, float shift) { return b.floats(random.values(n, scale, shift)); }
};

using Values = std::vector<float>;

// Compare the chunked reduction with a centered two-pass reference.
void check_nonzero(Backend& b, double limit) {
    const Shape s{2, 1, 9, 9, 9};
    std::vector<std::uint8_t> raw(s.count());
    for (std::size_t i = 0; i < raw.size(); ++i)
        raw[i] = i%5 ? std::uint8_t(i < s.voxels() ? i%251+1 : 255-i%3) : 0;
    auto x = b.bytes(s, raw.data());
    b.zscore_nonzero(x);
    const auto found = b.download(x);
    for (std::size_t start = 0; start < raw.size(); start += s.voxels()) {
        const auto end = start+s.voxels();
        double sum = 0, count = 0, squared = 0;
        for (auto i = start; i < end; ++i) {
            sum += raw[i];
            count += raw[i] != 0;
        }
        const double mean = sum/count;
        for (auto i = start; i < end; ++i)
            if (raw[i]) squared += (raw[i]-mean)*(raw[i]-mean);
        for (auto i = start; i < end; ++i) {
            const double expected = raw[i] ? (raw[i]-mean)/std::sqrt(squared/count) : 0;
            if (!(std::abs(found[i]-expected) <= limit))
                throw std::runtime_error("nonzero CT normalization differs from the centered reference");
        }
    }
}

// Compare each shortcut with the original operations on the very same backend.
// The usual BF16 tolerance would hide lost rounding between the affine map and skip.
void check_shortcuts(Backend& b) {
    Case c{b};
    const Shape s{2, 32, 3, 5, 7};
    const auto weight = c.floats(s.c, .5f, 1), bias = c.floats(s.c, .2f, 0);
    const auto x = c.input(s), skip = c.input(s);
    const auto same = [](const Values& a, const Values& other) {
        return a.size() == other.size() && !std::memcmp(a.data(), other.data(), a.size()*sizeof(float));
    };
    const auto before = b.download(x);
    auto expected = b.Backend::normalised_copy(x, weight, bias, 1e-5f);
    auto actual = b.normalised_copy(x, weight, bias, 1e-5f);
    if (!same(before, b.download(x)) || !same(b.download(expected), b.download(actual)))
        throw std::runtime_error("channel normalisation copy changed the input or result");
    b.Backend::instance_norm_add(expected, weight, bias, 1e-5f, skip, .01f);
    b.instance_norm_add(actual, weight, bias, 1e-5f, skip, .01f);
    if (!same(b.download(expected), b.download(actual)))
        throw std::runtime_error("fused instance normalisation changed the residual result");
}

// Every operation in a fixed order. Both backends draw the same random numbers.
std::vector<std::pair<std::string, Values>> run(Backend& backend) {
    Case c{backend};
    auto& b = backend;
    std::vector<std::pair<std::string, Values>> out;
    const Shape s{2, 8, 12, 10, 14};
    auto x = c.input(s);
    out.emplace_back("upload", b.download(x));
    out.emplace_back("convolution", b.download(b.apply(c.layer(16, 8, 3, 1, 1, false), x)));
    out.emplace_back("strided convolution", b.download(b.apply(c.layer(16, 8, 3, 2, 1, false), x)));
    out.emplace_back("dilated convolution", b.download(b.apply(c.layer(8, 8, 3, 1, 2, false, 2), x)));
    out.emplace_back("point convolution", b.download(b.apply(c.layer(4, 8, 1, 1, 0, false), x)));
    out.emplace_back("transposed convolution", b.download(b.apply(c.layer(4, 8, 2, 2, 0, true), x)));
    { auto y = c.input(s); b.standardise(y, .1f); out.emplace_back("standardise", b.download(y)); }
    { auto y = c.input(s); b.group_norm(y, 8, c.floats(8, .5f, 1), c.floats(8, .2f, 0), 1e-5f, Act::leaky, .01f);
      out.emplace_back("instance norm", b.download(y)); }
    { auto y = c.input(s); b.group_norm(y, 4, c.floats(8, .5f, 1), c.floats(8, .2f, 0), 1e-5f, Act::silu);
      out.emplace_back("group norm", b.download(y)); }
    { auto y = c.input(s); b.channel_norm(y, c.floats(8, .5f, 1), c.floats(8, .2f, 0), 1e-5f, Act::relu);
      out.emplace_back("channel norm", b.download(y)); }
    { auto y = c.input(s); const auto r = c.input(s);
      b.group_norm(y, 4, c.floats(8, .5f, 1), c.floats(8, .2f, 0), 1e-5f, Act::silu, 0, &r);
      out.emplace_back("group norm residual", b.download(y)); }
    { auto y = c.input(s); const auto r = c.input(s);
      b.channel_norm(y, c.floats(8, .5f, 1), c.floats(8, .2f, 0), 1e-5f, Act::relu, &r);
      out.emplace_back("channel norm residual", b.download(y)); }
    { auto y = c.input(s); b.activate(y, Act::silu); out.emplace_back("activate", b.download(y)); }
    { auto y = c.input(s); b.add(y, c.input(s), c.floats(8, .5f, 0), Act::relu); out.emplace_back("add", b.download(y)); }
    out.emplace_back("average pool", b.download(b.average_pool(c.input(s), {2, 2, 2})));
    out.emplace_back("concatenate", b.download(b.concatenate({c.input(s), c.input({2, 3, 12, 10, 14})})));
    out.emplace_back("resize", b.download(b.resize(c.input({2, 3, 5, 6, 7}), {10, 9, 14})));
    out.emplace_back("gated", b.download(b.gated(c.input(s))));
    {
        const std::size_t heads = 2, pairs = 4, prefix = 3;
        const std::array<std::size_t, 3> grid{3, 4, 5};
        auto tokens = b.tokens(c.input({2, 3*heads*2*pairs, grid[0], grid[1], grid[2]}),
                               c.floats(prefix*3*heads*2*pairs, 1, 0), prefix);
        out.emplace_back("tokens", b.download(tokens));
        Rotary rotary{c.floats(heads*pairs*3, 2, 0), heads, pairs, prefix, grid};
        auto mixed = b.attention(tokens, c.floats(2*pairs, .5f, 1), c.floats(2*pairs, .5f, 1), 1e-6f, rotary);
        out.emplace_back("attention", b.download(mixed));
        out.emplace_back("grid", b.download(b.grid(mixed, prefix, grid)));
    }
    {
        auto p = b.fibre_probabilities(c.input({1, 3, 40, 40, 40}));
        out.emplace_back("fibre probabilities", b.download(p));
        std::vector<std::uint8_t> reply;
        if (!b.fibre_bytes(p, 8, true, reply)) throw std::runtime_error("fibre bytes are not finite");
        out.emplace_back("fibre bytes", Values(reply.begin(), reply.end()));
        // A smooth field with ridges: nodes must agree in count and position.
        // The ridge input is the float32 output of the softmax, as in the worker.
        std::vector<float> field(3*40*40*40, 0);
        for (std::size_t f = 1; f < 3; ++f)
            for (std::size_t z = 0; z < 40; ++z)
                for (std::size_t y = 0; y < 40; ++y)
                    for (std::size_t x2 = 0; x2 < 40; ++x2) {
                        const float u = float(f == 2 ? z : y) - 20 - 3*std::sin(float(x2)*.2f), v = float(f == 2 ? y : z) - 19.5f;
                        field[((f*40+z)*40+y)*40+x2] = 8*std::exp(-(u*u+v*v)/6) - 4;
                    }
        Values nodes;
        for (const auto& family : b.ridge_nodes(b.fibre_probabilities(b.upload({1, 3, 40, 40, 40}, field.data())), 0, 8, {})) {
            nodes.push_back(float(family.size()));
            for (const auto& node : family) {
                const auto* raw = reinterpret_cast<const float*>(&node);
                nodes.insert(nodes.end(), raw, raw+10);
            }
        }
        out.emplace_back("ridge nodes", std::move(nodes));
    }
    {
        // Surface model operations. Float32 inputs keep the phase and the eigenvector exact in every storage.
        const Shape cube{2, 6, 8, 8, 8};
        const auto features = c.input(cube);
        out.emplace_back("project", b.download(b.project(features, c.floats(3*6, .5f, 0), c.floats(3, .2f, 0))));
        out.emplace_back("means", b.means(features));
        { auto y = c.input(cube); b.shift(y, c.random.values(12)); out.emplace_back("shift", b.download(y)); }
        out.emplace_back("area pool", b.area_pool(c.input({2, 2, 9, 10, 11}), {4, 4, 4}));
        const auto band = b.exact({2, 1, 8, 8, 8}, c.random.values(2*512, 3).data());
        const auto phase = b.exact({2, 1, 8, 8, 8}, c.random.values(2*512, 1.5f).data());
        out.emplace_back("exact", b.download(phase));
        Values sums;
        for (const auto& sample : b.phase_sums(phase, band)) sums.insert(sums.end(), sample.begin(), sample.end());
        out.emplace_back("phase sums", std::move(sums));
        const auto ct = c.input({2, 1, 8, 8, 8});
        out.emplace_back("phasor pool", b.phasor_pool(features, ct, ct, phase, band, 4));
        // The sign of an eigenvector is free: compare its outer product.
        const auto normal = b.orientation_normal(b.exact({2, 5, 8, 8, 8}, c.random.values(2*5*512).data()));
        const auto axes = b.download(normal);
        Values outer;
        for (std::size_t n = 0; n < 2; ++n)
            for (std::size_t v = 0; v < 512; ++v)
                for (std::size_t i = 0; i < 3; ++i)
                    for (std::size_t j = i; j < 3; ++j) outer.push_back(axes[(n*3+i)*512+v]*axes[(n*3+j)*512+v]);
        out.emplace_back("orientation normal", std::move(outer));
        // Field nodes of a window without an embedding.
        Tensor none;
        none.shape = {2, 0, 8, 8, 8};
        const auto nodes = b.winding_nodes(band, normal, phase, none, 1, {7, 8, 6}, nullptr, 2, 8., -1);
        Values reduced(nodes.surface_prob);
        reduced.insert(reduced.end(), nodes.phase.begin(), nodes.phase.end());
        reduced.insert(reduced.end(), nodes.grad_phi_xyz.begin(), nodes.grad_phi_xyz.end());
        reduced.push_back(float(nodes.embedding.size() + nodes.channels));
        out.emplace_back("winding nodes", std::move(reduced));
    }
    b.wait();
    return out;
}

} // namespace

int selftest(const std::string& device, const std::string& precision, const std::string& layout) {
    auto reference = make_cpu_backend("fp32", "first");
    // The float32 limit is for exact float32 products: TF32 keeps 10 bits of mantissa.
    if (precision == "fp32") (void)::setenv("SPREZZATURA_NN_TF32", "0", 0);
    auto candidate = make_backend(device, precision, layout);
    const auto expected = run(*reference), found = run(*candidate);
    check_shortcuts(*candidate);
    // bfloat16 keeps 8 bits of mantissa, so its limit is relative to the largest value.
    const double limit = precision == "bf16" ? 4e-2 : 2e-4;
    check_nonzero(*candidate, limit);
    bool passed = true;
    std::cout << candidate->describe() << '\n';
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto& [name, a] = expected[i];
        const auto& b = found[i].second;
        double worst = 0, largest = 1;
        const bool same = a.size() == b.size();
        if (same)
            for (std::size_t j = 0; j < a.size(); ++j) {
                worst = std::max(worst, double(std::fabs(a[j]-b[j])));
                largest = std::max(largest, double(std::fabs(a[j])));
            }
        const bool ok = same && std::isfinite(worst) && worst <= limit*largest;
        passed = passed && ok;
        std::cout << (ok ? "PASS " : "FAIL ") << name << " max difference " << (same ? worst : -1.0)
                  << " of " << largest << '\n';
    }
    return passed ? 0 : 1;
}

} // namespace wf::nn
