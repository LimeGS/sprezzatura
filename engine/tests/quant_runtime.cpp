#include "quant/runtime.hpp"
#include <limits>
#include <unistd.h>

namespace {
void check(bool ok) {
    if (!ok) throw std::runtime_error("precision profile regression");
}
template<class F> void rejects(F f) {
    try { f(); } catch (const std::exception&) { return; }
    throw std::runtime_error("accepted invalid precision profile");
}
} // namespace

int main() {
    using wf::nn::quant::RuntimeProfile;
    const auto key = "SPREZZATURA_NN_PRECISION_PROFILE";
    const auto load = [] { return RuntimeProfile::load([](const auto& s) { return s; }); };
    unsetenv(key);
    check(!load());
    char file[] = "quant-test-XXXXXX";
    const int fd = mkstemp(file);
    check(fd >= 0);
    close(fd);
    setenv(key, file, 1);
    std::ofstream(file) << R"({"schema":"sprezzatura-precision-v1","status":"candidate","side":32})";
    rejects(load);
    const std::string raw = R"({"schema":"sprezzatura-precision-v1","status":"validated","side":32,)"
                            R"("border":8,"backend":"test","adaptive":{"threshold":0.5}})";
    std::ofstream(file) << raw;
    const auto profile = load();
    std::ofstream(file) << R"({"schema":"sprezzatura-precision-v1","status":"validated","side":32,)"
                           R"("border":8,"backend":"test","model":"winding","protect_phase":true,)"
                           R"("reference_border":4,"overlap_power":1,)"
                           R"("adaptive":{"metric":"winding-margin-v1","threshold":0.5}})";
    const auto enhanced = load();
    check(enhanced.dual_pass() && enhanced.winding_margin);
    std::ofstream(file) << R"({"schema":"sprezzatura-precision-v1","status":"validated","side":32,)"
                           R"("border":8,"backend":"test","model":"qual","reference_border":4})";
    rejects(load);
    const auto write_scale = [&](const char* version, const char* model, const char* input) {
        std::ofstream(file) << R"({"schema":"sprezzatura-precision-)" << version
                            << R"(","status":"validated","side":32,"border":8,"backend":"test","model":")"
                            << model << R"(","surface_input":")" << input << R"("})";
    };
    write_scale("v1", "winding", "raw");
    rejects(load);
    write_scale("v2", "winding", "scaled");
    rejects(load);
    write_scale("v2", "qual", "raw");
    rejects(load);
    write_scale("v2", "winding", "raw");
    check(bool(load()));
    std::filesystem::remove(file);
    check(profile.sha == raw && profile.adaptive);
    profile.check("bf16", "first", "test");
    rejects([&] { profile.check("fp32", "first", "test"); });
    rejects([&] { profile.check("bf16", "first", "other"); });
    constexpr std::size_t size = 32*32*32;
    std::vector<float> band(size, 1), phase(size, .25f);
    check(profile.fallback(band, phase));
    phase.assign(size, 1.f);
    check(!profile.fallback(band, phase));
    band.assign(size, -1.f);
    check(profile.fallback(band, phase));
    std::vector<float> both(size*2, .5f);
    check(profile.fallback(both));
    both.assign(size*2, 0.f);
    both[0] = .5f;
    check(!profile.fallback(both));
    both[1] = std::numeric_limits<float>::quiet_NaN();
    check(profile.fallback(both));
    std::vector<float> test(size*3, 1), ref(size*3, 0);
    enhanced.restore(test, ref, false);
    check(std::count(test.begin(), test.end(), 1.f) == 3*24*24*24);
    enhanced.restore(test, ref, true);
    check(test == ref);
    std::vector<float> taper{1, .5f};
    auto fixed = enhanced;
    fixed.adaptive = false;
    fixed.overlap_power = 2;
    fixed.taper(taper);
    check(taper[0] == 1 && taper[1] == .25f);
    band.assign(size, -3.f);
    check(enhanced.fallback(band, phase));
    band.front() = -1;
    check(!enhanced.fallback(band, phase));
    phase.front() = .49f;
    check(enhanced.fallback(band, phase));
    phase.front() = .01f;
    band.back() = -1.4f;
    check(enhanced.fallback(band, phase));
}
