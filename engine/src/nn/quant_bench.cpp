// Offline Q/DQ experiment. All operators run on the existing BF16 backend.
#include "qual.hpp"
#include "serve.hpp"
#include "surface.hpp"
#include <algorithm>
#include <cmath>
#include <charconv>
#include <iostream>
#include <stdexcept>
#include <span>

using namespace wf::nn;
namespace {
void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

// Saturating E4M3FN, including subnormals. Round to nearest even.
float e4(float x) {
    const float step = std::ldexp(1.f, std::ilogb(std::max(std::abs(x), 0.015625f))-3);
    return std::clamp(std::nearbyint(x/step)*step, -448.f, 448.f);
}
float e2(float x) {
    const float step = std::abs(x) < 2 ? .5f : std::abs(x) < 4 ? 1.f : 2.f;
    return std::clamp(std::nearbyint(x/step)*step, -6.f, 6.f);
}
float peak(std::span<float> a) {
    float m = 0;
    for (float x : a) {
        check(std::isfinite(x), "nonfinite operand");
        m = std::max(m, std::abs(x));
    }
    return m;
}
void fp8(std::span<float> a) {
    const float scale = peak(a)/448.f;
    if (scale > 0) for (auto& x : a) x = scale*e4(x/scale);
}

// Rows are output channels (weights) or tokens (activations).
// stride is the distance between consecutive reduction channels in memory.
void nvfp4(std::span<float> a, std::size_t rows, std::size_t channels, std::size_t stride) {
    check(channels%16 == 0 && rows*channels == a.size() && (stride == 1 || stride == rows), "bad FP4 shape");
    const float global = peak(a)/(448.f*6);
    if (!global) return;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < channels; c += 16) {
            float* p = a.data() + (stride == 1 ? r*channels+c : r+c*stride);
            float m = 0;
            for (std::size_t k = 0; k < 16; ++k) m = std::max(m, std::abs(p[k*stride]));
            const float s = global*e4(m/(6*global));
            for (std::size_t k = 0; k < 16; ++k) p[k*stride] = s ? s*e2(p[k*stride]/s) : 0.f;
        }
    }
}
void emit(Backend& b, const Tensor& x) {
    const auto a = b.download(x);
    for (auto v : a) check(std::isfinite(v), "nonfinite output");
    std::cout.write(reinterpret_cast<const char*>(a.data()), std::streamsize(a.size()*sizeof(float)));
    check(bool(std::cout), "output error");
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "selftest") {
        check(e4(500) == 448 && e4(-500) == -448 && e4(1.0625f) == 1 &&
              e4(1.1875f) == 1.25f && e4(1.f/512) == 1.f/512 && e4(1.f/1024) == 0, "E4M3");
        check(e2(.25f) == 0 && e2(.75f) == 1 && e2(-5) == -4 && e2(9) == 6, "E2M1");
        std::vector<float> rows(64), tokens(64);
        rows[0] = 6; rows[1] = 5; rows[16] = 3; rows[17] = 1.2f; rows[33] = -6;
        for (std::size_t i = 0; i < 64; ++i) tokens[(i%32)*2+i/32] = rows[i];
        nvfp4(rows, 2, 32, 1);
        nvfp4(tokens, 2, 32, 2);
        check(rows[1] == 4 && rows[17] == 1 && rows[33] == -6 && rows[63] == 0, "block scales");
        for (std::size_t i = 0; i < 64; ++i)
            check(tokens[(i%32)*2+i/32] == rows[i], "token channel order");
        std::vector<float> zeros(16);
        fp8(zeros);
        nvfp4(zeros, 1, 16, 1);
        check(peak(zeros) == 0, "zero tensor");
        return 0;
    }
    check(argc == 6, "usage: sprezzatura-nn-quant DEVICE qual|winding CHECKPOINT SIDE bf16|weights|both");
    const std::string model = argv[2], mode = argv[5];
    const bool qual = model == "qual";
    check(qual || model == "winding", "bad model");
    check(mode == "bf16" || mode == "weights" || mode == "both", "bad mode");
    std::size_t side = 0;
    const std::string size = argv[4];
    const auto parsed = std::from_chars(size.data(), size.data()+size.size(), side);
    check(parsed.ec == std::errc{} && parsed.ptr == size.data()+size.size(), "bad side");
    check(side >= 32 && side <= 512 && side%(qual ? 64 : 16) == 0, "bad side");
    const std::string prefix = qual ? "network_weights/" : "ema_model/";
    auto ck = read_checkpoint(argv[3], [&](const std::string& n) {
        return n.starts_with(prefix) && n.find(".all_modules.") == std::string::npos;
    });
    check(ck.sha256 == (qual ? QUAL_SHA256 : SURFACE_SHA256), "wrong checkpoint digest");
    std::map<std::string, Array> weights;
    std::size_t layers = 0;
    for (auto& [key, w] : ck.tensors) {
        const auto n = key.substr(prefix.size());
        const bool target = qual ? (n.starts_with("encoder.stages.") || n.starts_with("decoder.stages.")) &&
                                     n.ends_with(".conv.weight")
                                 : n.starts_with("backbone.blocks.") && (n.ends_with(".attn.qkv.weight") ||
                                     n.ends_with(".mlp.fc1.weight") || n.ends_with(".mlp.fc2.weight"));
        if (target && mode != "bf16") {
            ++layers;
            if (qual) {
                const auto width = w.data.size()/w.shape.at(0);
                for (std::size_t i = 0; i < w.data.size(); i += width) fp8({w.data.data()+i, width});
            } else nvfp4(w.data, w.shape.at(0), w.shape.at(1), 1);
        }
        weights.emplace(n, std::move(w));
    }
    check(mode == "bf16" || layers == (qual ? 74u : 30u), "unexpected weight coverage");
    auto b = make_backend(argv[1], "bf16", "first");
    std::size_t calls = 0;
    if (mode == "both") b->benchmark_input = [&](const Tensor& x) {
        ++calls;
        auto a = b->download(x);
        if (qual) fp8(a);
        else nvfp4(a, x.shape.voxels(), x.shape.c, x.shape.voxels());
        return b->upload(x.shape, a.data());
    };
    std::cerr << model << ' ' << mode << ' ' << b->describe() << '\n';
    std::unique_ptr<Backend> fine;
    std::unique_ptr<QualNet> q;
    std::unique_ptr<SurfaceNet> w;
    if (qual) q = std::make_unique<QualNet>(*b, weights);
    else {
        fine = make_backend(argv[1], "fp32", "first");
        w = std::make_unique<SurfaceNet>(Loader(*b, weights, "surface v2"), *fine, weights,
            std::stoul(ck.scalars.at("cfg/pooled_phasor_grid")), std::stof(ck.scalars.at("cfg/pooled_phasor_max_turns")));
    }
    weights.clear();
    std::vector<std::uint8_t> raw(side*side*side);
    std::size_t windows = 0;
    while (std::cin.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size()))) {
        calls = 0;
        auto x = b->bytes({1,1,side,side,side}, raw.data());
        if (qual) {
            b->standardise(x, 10);
            emit(*b, b->fibre_probabilities(q->forward(x)));
        } else {
            const auto maps = w->forward(x, 255.f);
            emit(*b, maps.band);
            emit(*b, maps.phase);
            emit(*b, b->orientation_normal(maps.orientation));
        }
        check(mode != "both" || calls == layers, "unexpected activation coverage");
        std::cerr << "window " << ++windows << " weights " << layers << " inputs " << calls << '\n';
    }
    check(windows && std::cin.eof() && !std::cin.gcount(), "empty or partial input");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
