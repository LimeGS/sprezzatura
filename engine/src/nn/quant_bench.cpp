// Offline Q/DQ experiment. All operators run on the existing BF16 backend.
#include "qual.hpp"
#include "serve.hpp"
#include "surface.hpp"
#include "quant/emulation.hpp"
#include "quant/adapter.hpp"
#include <chrono>
#include <fstream>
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

using namespace wf::nn::quant;

void profile_tests() {
    using wf::flow::parse_json;
    const auto rejects = [](auto run) {
        try { run(); } catch (const std::exception&) { return true; }
        return false;
    };
    for (const std::string key : {"backbone.down_projection.stem.convs.0.conv.weight",
                                  "backbone.down_projection.final_proj.weight",
                                  "backbone.blocks.0.attn.proj.weight", "decoder.block_192.first.weight",
                                  "decoder.skip0_proj.0.weight", "decoder.block_96.skip.weight"}) {
        check(target(key, false) && !legacy_target(key, false) && !target(key, true),
              "Winding profile changed the legacy or Qual inventory");
    }
    check(legacy_target("backbone.blocks.0.attn.qkv.weight", false) &&
          !target("decoder.block_192.norm_first.weight", false) && !target("heads.Q.0.weight", false) &&
          !target("heads.phasor.e0.first.weight", false), "Winding target boundary");
    const Array original{{2,2,1,1,1}, {1,4,-1,-4}};
    check(weight_maxima(original) == std::vector<float>({1,4}), "weight maxima axis");
    const auto rule = parse_json(R"({"weights":"bf16","activations":"bf16",
                                       "smoothquant_alpha":0.5,"input_max":[16,1]})");
    auto policy = quant::parse(rule, original);
    check(policy.smooth == std::vector<float>({4,.5f}), "smooth scales");
    auto transformed = original;
    rescale(transformed.data, policy.smooth, 1, false);
    std::vector<float> x = {16,2,1,3};
    emulate_input(x, {1,2,1,1,2}, policy);
    check(x == std::vector<float>({4,.5f,2,6}) && transformed.data == std::vector<float>({4,2,-4,-2}),
          "reciprocal scales");
    check(x[0]*transformed.data[0]+x[2]*transformed.data[1] == 20, "smoothing changed product");
    Policy clipped;
    clipped.weights = "fp8";
    clipped.weight_clip = .5f;
    Array w{{2,2}, {1,4,2,8}};
    emulate_weight(w, clipped);
    check(w.data == std::vector<float>({1,2,2,4}), "clip per output channel");
    Policy token;
    token.activations = "fp8";
    token.per_token = true;
    std::vector<float> values = {1,4096,1,4096};
    emulate_input(values, {1,2,1,1,2}, token);
    check(values[0] == 1 && values[1] == 4096, "FP8 token scales");
    auto protected_rule = quant::parse(parse_json(R"({"weights":"fp8","activations":"fp8",
        "protected_channels":[1],"smoothquant_alpha":1,"input_max":[3.5,7],"smoothquant_pow2":true})"), original);
    check(protected_rule.smooth == std::vector<float>({4,1}), "dyadic scales and protected channels");
    std::vector<float> channels = {4,4,1e8f,-1e8f,4,4,1e8f,-1e8f};
    emulate_input(channels, {2,2,1,1,2}, protected_rule);
    check(channels == std::vector<float>({1,1,1e8f,-1e8f,1,1,1e8f,-1e8f}), "protected activations");
    Array taps{{2,2,1,1,2}, channels};
    emulate_weight(taps, protected_rule);
    check(taps.data == channels, "protected weights and taps");
    check(rejects([&] { quant::parse(parse_json(R"({"weights":"fp8","activations":"fp8",
        "protected_channels":[1,1]})"), original); }), "accepted duplicate channels");
    check(rejects([&] { quant::parse(parse_json(R"({"weights":"fp8","activations":"fp8",
        "protected_channels":[2]})"), original); }), "accepted invalid channel");
    Observation obs;
    obs.input_max.resize(2);
    obs.observe({1,2,1,1,2}, {1,-16,3,0});
    obs.observe({1,2,1,1,2}, {8,4,4,std::numeric_limits<float>::max()});
    check(obs.input_max[0] == 16 && obs.input_max[1] == std::numeric_limits<float>::max() &&
          obs.histogram[0] == 1 && obs.histogram[4079] == 1, "streaming maxima and bins");
    obs.window_ms = {9, 3};
    const auto metadata = parse_json(calibration_json({{"test", obs}}, "qual", "cpu", "test", 64, "hash", 2));
    check(metadata.at("layers").at("test").at("input_histogram").array().size() == 4080, "histogram width");
    check(metadata.at("layers").at("test").at("cost_ms").number() == 6 &&
          metadata.at("layers").at("test").at("cost_samples").size_value() == 4, "median layer cost");
    check(!metadata.has("surface_input"), "Qual calibration includes Winding settings");
    const auto raw_ct = surface_input("raw"), scaled_ct = surface_input("scaled");
    check(input_floor(raw_ct) == 1.f && input_floor(scaled_ct) == 255.f, "wrong surface standardisation floor");
    const auto raw_stats = parse_json(calibration_json({}, "winding", "cpu", "test", 32, "hash", 2, raw_ct));
    const auto scaled_stats = parse_json(calibration_json({}, "winding", "cpu", "test", 32, "hash", 2));
    check(raw_stats.at("surface_input").str() == "raw" && scaled_stats.at("surface_input").str() == "scaled",
          "missing Winding input scale");
    check_surface_input(raw_stats, raw_ct);
    check_surface_input(scaled_stats, scaled_ct);
    const auto legacy = parse_json(R"({"model":"winding","settings":{"SPREZZATURA_NN_SURFACE_INPUT":"raw"}})");
    check_surface_input(legacy, scaled_ct);
    check(rejects([&] { check_surface_input(legacy, raw_ct); }) &&
          rejects([&] { check_surface_input(raw_stats, scaled_ct); }) &&
          rejects([&] { check_surface_input(scaled_stats, raw_ct); }), "accepted incompatible input scale");
    check(rejects([&] { check_surface_input(parse_json(R"({"surface_input":"bad"})"), scaled_ct); }),
          "accepted invalid input scale");
    const auto inconsistent = parse_json(R"({"surface_input":"raw","settings":{"SPREZZATURA_NN_SURFACE_INPUT":"scaled"}})");
    check(rejects([&] { check_surface_input(inconsistent, raw_ct); }), "accepted inconsistent Winding settings");
    obs.window_ms.pop_back();
    check(rejects([&] { calibration_json({{"test", obs}}, "qual", "cpu", "test", 64, "hash", 2); }),
          "accepted missing layer time");
    check(rejects([&] { validate_identity(metadata, "qual", "cpu", 64, "other"); }), "accepted wrong digest");
    check(rejects([&] { validate_identity(metadata, "qual", "cpu", 128, "hash"); }), "accepted wrong side");
    check(rejects([&] { quant::parse(parse_json(R"({"weights":"fp8","activations":"bad"})"), original); }),
          "accepted invalid format");
    check(rejects([&] { quant::parse(parse_json(R"({"weights":"fp8","activations":"fp8","weight_clip":0})"), original); }),
          "accepted zero scale");
    check(rejects([&] { quant::parse(parse_json(R"({"weights":"nvfp4","activations":"bf16"})"), original); }),
          "accepted incomplete FP4 block");
    auto b = make_cpu_backend("bf16", "first");
    Weights ws{{"encoder.stages.0.blocks.0.conv1.conv.weight", original}};
    const auto doc = parse_json(R"({"model":"qual","device":"cpu","side":64,"checkpoint_sha256":"hash",
        "layers":{"encoder.stages.0.blocks.0.conv1.conv":{"weights":"fp8","activations":"bf16","weight_clip":0.5}}})");
    const auto states = quant::install(*b, ws, doc, "qual", "cpu", 64, "hash");
    auto layer = b->convolution(ws.begin()->second, nullptr, {1,1,1}, {0,0,0}, false);
    layer.precision_name = "encoder.stages.0.blocks.0.conv1.conv";
    const auto input = b->upload({1,2,1,1,2}, values.data());
    Observation timed;
    const auto expected = b->download(b->apply(layer, input));
    for (int i = 0; i < 2; ++i)
        check(b->download(timed.measure(*b, layer, input)) == expected, "timing changed output");
    check(timed.window_ms.size() == 2 && timed.window_ms.front() > 0, "layer timing coverage");
    auto output = b->download(b->benchmark_apply(layer, input));
    check(output[0] == 3 && output[2] == -3 && states->at(layer.precision_name).calls == 1,
          "named weight-only dispatch");
    layer.precision_name = "unlisted";
    (void)b->benchmark_apply(layer, input);
    check(states->begin()->second.calls == 1, "unlisted dispatch");
    ws.begin()->second = original;
    const auto fused = parse_json(R"({"model":"qual","device":"cpu","side":64,"checkpoint_sha256":"hash",
        "fp32_qdq":true,"layers":{"encoder.stages.0.blocks.0.conv1.conv":{"weights":"bf16","activations":"fp8"}}})");
    quant::install(*b, ws, fused, "qual", "cpu", 64, "hash");
    layer = b->convolution(original, nullptr, {1,1,1}, {0,0,0}, false);
    layer.precision_name = "encoder.stages.0.blocks.0.conv1.conv";
    const float operands[] = {.71484375f,.5f};
    const auto trial = b->upload({1,2,1,1,1}, operands);
    // Repacking the dequantized input to BF16 first gives 2.765625 instead.
    check(b->download(b->benchmark_apply(layer, trial))[0] == 2.75f, "extra operand rounding");
    const auto control = parse_json(R"({"model":"qual","device":"cpu","side":64,"checkpoint_sha256":"hash",
        "fp32_qdq":true,"layers":{"encoder.stages.0.blocks.0.conv1.conv":{"weights":"bf16","activations":"bf16",
        "smoothquant_alpha":0.5,"input_max":[3.5,7]}}})");
    quant::install(*b, ws, control, "qual", "cpu", 64, "hash");
    check(ws.begin()->second.data == original.data &&
          b->download(b->benchmark_apply(layer, trial)) == b->download(b->apply(layer, trial)),
          "non-quantized SmoothQuant must fold to identity");
    ws.clear();
    check(rejects([&] { quant::install(*b, ws, doc, "qual", "cpu", 64, "hash"); }), "accepted unknown layer");
}

// The residual is optional, source-profile bound and applied once in FP32.
void adapter_tests() {
    auto b = make_cpu_backend("bf16", "first");
    const Shape shape{1,1,2,2,2};
    const std::vector<float> zeros(8);
    auto p = b->exact(shape, zeros.data()), t = b->exact(shape, zeros.data());
    const auto original = p.data;
    quant::OutputAdapter().apply(*b, p, t);
    check(p.data == original, "adapter changed reference output");
    const std::string raw = R"({
        "model":"winding","side":2,"device":"cpu","checkpoint_sha256":"test",
        "layers":{"head":{"weights":"fp8"}},
        "output_adapter":{"schema":"winding-residual-v1","side":2,"device":"cpu",
            "checkpoint_sha256":"test","accelerate":false,"fp32_qdq":false,
            "layers_sha256":"999424936ae3b1cfe5747203e1963fadee51b0eb86910e5994361f900f475b21",
            "factors":[{"u":[1,0,0,0,0],"v":[3,-1],"scale":0.5}]}
    })";
    quant::OutputAdapter(wf::flow::parse_json(raw)).apply(*b, p, t);
    check(!p.half && !t.half && b->download(p)[0] == .02f && b->download(t)[0] == -.0025f,
          "adapter clamp or precision");
    const auto rejected = [](const std::string& changed) {
        try {
            (void)quant::OutputAdapter(wf::flow::parse_json(changed));
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    auto raw_input = raw.substr(0, 1) + R"("surface_input":"raw",)" + raw.substr(1);
    check(rejected(raw_input), "legacy adapter reused with raw CT");
    raw_input.insert(raw_input.find(R"("schema")"), R"("surface_input":"raw",)");
    check(!rejected(raw_input), "matching raw adapter rejected");
    auto changed = raw;
    changed.replace(changed.find("fp8"), 3, "bf16");
    check(rejected(changed), "adapter reused across different profiles");
    check(rejected(raw.substr(0, 1) + R"("fp32_qdq":true,)" + raw.substr(1)),
          "adapter reused across operand staging modes");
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
        profile_tests();
        adapter_tests();
        check(e4(500) == 448 && e4(-500) == -448 && e4(1.0625f) == 1 &&
              e4(1.1875f) == 1.25f && e4(1.f/512) == 1.f/512 && e4(1.f/1024) == 0, "E4M3");
        check(e2(.25f) == 0 && e2(.75f) == 1 && e2(-5) == -4 && e2(9) == 6, "E2M1");
        std::vector<float> rows(64), tokens(64);
        rows[0] = 6; rows[1] = 5; rows[16] = 3; rows[17] = 1.2f; rows[33] = -6;
        for (std::size_t i = 0; i < 64; ++i) tokens[(i%32)*2+i/32] = rows[i];
        nvfp4(rows, 2, 32, 1);
        nvfp4(tokens, 1, 32, 2);
        check(rows[1] == 4 && rows[17] == 1 && rows[33] == -6 && rows[63] == 0, "block scales");
        for (std::size_t i = 0; i < 64; ++i)
            check(tokens[(i%32)*2+i/32] == rows[i], "token channel order");
        std::vector<float> zeros(16);
        fp8(zeros);
        nvfp4(zeros, 1, 16, 1);
        check(peak(zeros) == 0, "zero tensor");
        return 0;
    }
    check(argc == 6 || argc == 7, "usage: sprezzatura-nn-quant DEVICE qual|winding CHECKPOINT SIDE bf16|weights|both|calibrate OUTPUT.json|profile PROFILE.json");
    const std::string model = argv[2], mode = argv[5];
    const bool qual = model == "qual";
    check(qual || model == "winding", "bad model");
    const auto input = qual ? SurfaceInput::scaled : configured_surface_input();
    const bool collecting = mode == "calibrate";
    const bool custom = mode == "profile" || mode == "--profile";
    check((argc == 6 && (mode == "bf16" || mode == "weights" || mode == "both")) ||
          (argc == 7 && (collecting || custom)), "bad mode");
    std::size_t side = 0;
    const std::string size = argv[4];
    const auto parsed = std::from_chars(size.data(), size.data()+size.size(), side);
    check(parsed.ec == std::errc{} && parsed.ptr == size.data()+size.size(), "bad side");
    check(side >= 32 && side <= 512 && side%(qual ? 64 : 16) == 0, "bad side");
    const std::string prefix = qual ? "network_weights/" : "ema_model/";
    auto ck = read_checkpoint(argv[3], [&](const std::string& n) {
        return n.starts_with(prefix) && n.find(".all_modules.") == std::string::npos;
    }, [&](const Checkpoint& header) {
        check(!qual && header.sha256 == SURFACE_SHA256, "requires the current winding checkpoint");
    });
    std::map<std::string, Array> weights;
    for (auto& [key, w] : ck.tensors) weights.emplace(key.substr(prefix.size()), std::move(w));
    auto b = make_backend(argv[1], "bf16", "first");
    const auto stats = collecting ? quant::calibrate(*b, weights, qual) : nullptr;
    std::shared_ptr<quant::Policies> policies;
    quant::OutputAdapter adapter;
    if (custom) {
        const auto profile = wf::flow::read_json(argv[6]);
        if (!qual) check_surface_input(profile, input);
        check((!profile.has("reference_border") || !profile.at("reference_border").size_value()) &&
              (!profile.has("protect_phase") || !profile.at("protect_phase").boolean()),
              "use the paired study driver for protected maps");
        adapter = quant::OutputAdapter(profile);
        policies = quant::install(*b, weights, profile, model, argv[1], side, ck.sha256,
                                  profile.has("accelerate") && profile.at("accelerate").boolean());
    } else if (mode == "weights" || mode == "both") {
        const std::string format = qual ? "fp8" : "nvfp4";
        Json::Object layers;
        for (const auto& [key, w] : weights) {
            if (!quant::legacy_target(key, qual)) continue;
            layers.emplace(key.substr(0, key.size()-7), Json(Json::Object{
                {"weights", Json(format)}, {"activations", Json(mode == "both" ? format : std::string("bf16"))}}));
        }
        check(layers.size() == (qual ? 74u : 30u), "unexpected layer count");
        const Json profile(Json::Object{{"model", Json(model)}, {"device", Json(std::string(argv[1]))},
            {"side", Json(Json::Number{size})}, {"checkpoint_sha256", Json(ck.sha256)}, {"layers", Json(std::move(layers))}});
        policies = quant::install(*b, weights, profile, model, argv[1], side, ck.sha256);
    }
    std::cerr << model << ' ' << mode << ' ' << b->describe() << '\n';
    if (!qual) std::cerr << "surface_input " << input_name(input) << '\n';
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
        b->wait();
        const auto start = std::chrono::steady_clock::now();
        auto x = b->bytes({1,1,side,side,side}, raw.data());
        std::vector<Tensor> outputs;
        if (qual) {
            b->standardise(x, 10);
            outputs.push_back(b->fibre_probabilities(q->forward(x)));
        } else {
            const auto maps = w->forward(x, input_floor(input));
            outputs = {maps.band, maps.phase, b->orientation_normal(maps.orientation)};
            adapter.apply(*b, outputs[0], outputs[1]);
        }
        b->wait();
        const auto elapsed = std::chrono::steady_clock::now()-start;
        std::cerr << "forward_ms " << std::chrono::duration<double, std::milli>(elapsed).count() << '\n';
        for (const auto& output : outputs) emit(*b, output);
        ++windows;
        std::size_t layers = 0, inputs = 0, accelerated = 0;
        if (policies) for (const auto& [name, policy] : *policies) {
            quant::require(policy.calls == windows, "missing or repeated layer " + name);
            layers += policy.weights != "bf16";
            inputs += policy.activations != "bf16";
            accelerated += policy.accelerated;
        }
        std::cerr << "window " << windows << " weights " << layers << " inputs " << inputs
                  << " accelerated_total " << accelerated << '\n';
    }
    check(windows && std::cin.eof() && !std::cin.gcount(), "empty or partial input");
    if (stats) {
        const auto data = quant::calibration_json(*stats, model, argv[1], b->describe(), side, ck.sha256, windows, input);
        std::ofstream out(argv[6]);
        out << data;
        out.close();
        check(bool(out), "cannot write calibration");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
