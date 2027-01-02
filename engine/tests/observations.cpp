#include "wf/observations.hpp"
#include "wf/arrays.hpp"
#include "../src/workflow/prepare_detail.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {
using namespace wf::flow;

void check(bool result, const char* message) {
    if (!result) throw std::runtime_error(message);
}

void close(double actual, double expected, double tolerance = 1.e-7) {
    check(std::abs(actual - expected) <= tolerance, "unexpected physical target");
}

template<class Callable>
void invalid(Callable op) {
    try {
        op();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid observations accepted");
}

Array volume(Shape shape, double initial = 0.) {
    return {{shape[0], shape[1], shape[2]},
            std::vector<double>(shape[0]*shape[1]*shape[2], initial)};
}

void planar_ct() {
    auto ramp = volume({2,4,5});
    ramp.dtype = "<u2";
    for (std::size_t i = 0; i < ramp.data.size(); ++i) ramp.data[i] = i%5;
    check(classical_threshold(ramp) == 1., "integer Otsu tie changed");
    ramp.dtype = "<f8";
    for (std::size_t i = 0; i < ramp.data.size(); ++i) ramp.data[i] = 0.015 + (i%5)*0.01;
    check(classical_threshold(ramp) == 0.025078125, "float64 Otsu bin changed");
    // A float32 bin edge rounds onto the second intensity. Rebinning as
    // float64 changes the classification of eight samples in this volume.
    ramp.dtype = "<f4";
    for (std::size_t i = 0; i < ramp.data.size(); ++i)
        ramp.data[i] = 0.015f + static_cast<float>(i%5) * 0.01f;
    check(classical_threshold(ramp) == 0.025078123435378075, "float32 Otsu bin changed");
    const double half_ramp[]{0.0149993896484375, 0.024993896484375, 0.035003662109375,
                             0.04498291015625, 0.05499267578125};
    ramp.dtype = "<f2";
    for (std::size_t i = 0; i < ramp.data.size(); ++i) ramp.data[i] = half_ramp[i%5];
    check(classical_threshold(ramp) == 0.0250701904296875, "float16 Otsu bin changed");
    for (std::size_t i = 0; i < ramp.data.size(); ++i) ramp.data[i] = (i%5) * 80 * 0x1p-24;
    check(classical_threshold(ramp) == 130 * 0x1p-24, "subnormal float16 Otsu bin changed");
    // A constant volume has a defined threshold, but adjacent representable
    // values cannot support 256 distinct histogram intervals.
    auto narrow = volume({2,4,5}, 1.);
    narrow.dtype = "<f2";
    narrow.data.back() = 1.0009765625;
    invalid([&] { classical_threshold(narrow); });
    narrow.data.back() = 1.;
    narrow.dtype = "<f4";
    check(classical_threshold(narrow) == 1., "constant CT threshold changed");
    narrow.data.back() = std::nextafter(1.f, 2.f);
    invalid([&] { classical_threshold(narrow); });
    narrow.dtype = "<f8";
    narrow.data.back() = std::nextafter(1., 2.);
    invalid([&] { classical_threshold(narrow); });

    // Frozen CLI probe. threshold_otsu over uint8 patches returns zero.
    // Torch density_normals sees the edge-repeated input halo, then the CLI
    // transforms directors to XYZ, calibrates and orients in physical units.
    auto ct = volume({6,8,32});
    ct.dtype = "|u1";
    for (std::size_t i = 0; i < ct.data.size(); ++i) ct.data[i] = i%4 < 2 ? 255 : 0;
    const Geometry geo{{2,3,4}, {1.5,2.75,3.75}};
    check(classical_threshold(ct) == 0, "calibration threshold changed");
    const auto result = classical(ct, geo, 1.);
    check(result.mask.shape == ct.shape && result.weights.shape == ct.shape &&
          result.target.shape == std::vector<std::size_t>{6,8,32,3}, "CT shape");
    for (std::size_t i = 0; i < ct.data.size(); ++i) {
        check(result.mask.data[i] == 1 && result.weights.data[i] == 1, "CT support changed");
        check(result.target.data[3*i] > 0, "planar sign flipped");
        close(result.target.data[3*i+1], 0);
        close(result.target.data[3*i+2], 0);
    }
    const double expected[]{0.07779224961996078, 0.08887448161840439,
                            0.09980382770299911, 0.1102871522307396};
    for (std::size_t x = 0; x < 4; ++x)
        close(result.target.data[3*((2*8+3)*32+x)], expected[x], 3.e-7);
    ct.dtype = "<f8";
    close(classical_threshold(ct), 255. / 512.);
    invalid([&] { classical(ct, geo, 1., 255.); });
    std::fill(ct.data.begin(), ct.data.end(), 7.);
    invalid([&] { classical(ct, geo, 1.); });
    ct.data[11] = std::numeric_limits<double>::infinity();
    invalid([&] { classical(ct, geo, 1., 3.); });
}

void radial_ct() {
    const Geometry geo{{2,3,4}, {1.5,1.5,3.75}};
    auto ct = volume({4,22,22});
    for (std::size_t i = 0; i < ct.data.size(); ++i) {
        const auto radius = std::hypot(double(i%22)-10.5, double((i/22)%22)-10.5);
        ct.data[i] = std::fmod(radius, 6.) < 2. ? 255 : 0;
    }
    const auto o = classical(ct, geo, 2., 127.);
    auto at = [&](int y, int x, int d) { return o.target.data[3*((2*22+y)*22+x)+d]; };
    close(at(10,3,0), -2*0.077263810, 6.e-7);
    close(at(10,18,0), 2*0.077263787, 6.e-7);
    close(at(4,10,1), -2*0.079665378, 6.e-7);
    close(at(17,10,1), 2*0.079665355, 6.e-7);
    check(std::count(o.mask.data.begin(), o.mask.data.end(), 1.) == 1888, "radial support");
}

void winding_phase() {
    const Geometry geo{{-10,1,3}, {1.5,2.,4.}};
    auto p = volume({3,4,5}, 0.5);
    auto phase = p;
    Array n{{3,4,5,3}, std::vector<double>(phase.data.size()*3)};
    for (std::size_t i = 0; i < p.data.size(); ++i) {
        phase.data[i] = 6. + 3.*(i%5) + (i/5)%4 - 4.*(i/20);
        n.data[3*i] = i%2 ? 2 : -5;
    }
    p.data[3] = 0.199;
    p.data[4] = 0.2;
    p.data[5] = 1;
    auto obs = winding(p, n, phase, geo, 2., -1);
    for (std::size_t i = 0; i < p.data.size(); ++i) {
        const bool supported = i != 3;
        check(obs.mask.data[i] == double(supported), "winding threshold");
        check(obs.weights.data[i] == (supported ? 1. : 1.e-3f), "winding confidence");
        close(obs.target.data[3*i], supported ? -4. : 0., 5.e-7);
        close(obs.target.data[3*i+1], supported ? -(1 - p.data[i]) : 0.);
        close(obs.target.data[3*i+2], supported ? 2.*(1 - p.data[i]) : 0., 2.e-7);
    }
    invalid([&] { winding(p, n, phase, geo, 1., 0); });
    invalid([&] { winding(p, n, phase, geo, 0.); });
    invalid([&] { winding(p, n, phase, Geometry{{}, {1,0,1}}, 1.); });
    invalid([&] { winding(p, n, volume({3,4,5}), geo, 1.); });
    invalid([&] { winding(p, n, volume({1,4,5}), geo, 1.); });
    invalid([&] { winding(p, p, phase, geo, 1.); });
    p.data[0] = 1.1;
    invalid([&] { winding(p, n, phase, geo, 1.); });
    p.data[0] = std::numeric_limits<double>::quiet_NaN();
    invalid([&] { winding(p, n, phase, geo, 1.); });
    p.data[0] = 1.;
    n.data.pop_back();
    invalid([&] { winding(p, n, phase, geo, 1.); });
}

void winding_overlap() {
    const Geometry geo{{2.,3.,4.}, {2.,3.,4.}};
    auto prob = volume({2,3,6}, 1.), a = prob, b = prob;
    Array n{{2,3,6,3}, std::vector<double>(prob.data.size()*3)};
    for (std::size_t i = 0; i < prob.data.size(); ++i) {
        a.data[i] = i%6;
        b.data[i] = 17. - i%6;
        n.data[3*i] = i%2 ? 2 : -2;
    }
    const WindingTile tiles[]{{prob,n,a,{}}, {prob,n,b,{0,0,3}}, {prob,n,a,{0,0,6}}};
    std::vector<int> signs;
    const auto obs = winding_tiles(tiles, {2,3,12}, geo, 1., &signs);
    check(signs == std::vector<int>{1,-1,1}, "winding tile synchronization");
    for (std::size_t i = 0; i < 72; ++i) {
        check(obs.mask.data[i] && obs.weights.data[i] == 1., "tile support");
        close(obs.target.data[3*i], 0.5);
        close(obs.target.data[3*i+1], 0.);
        close(obs.target.data[3*i+2], 0.);
    }
    invalid([&] { winding_tiles(tiles, {2,3,13}, geo, 1., &signs); });
    invalid([&] { winding_tiles(tiles, {2,3,11}, geo, 1., &signs); });
    invalid([&] { winding_tiles({}, {2,3,12}, geo, 1., &signs); });
    check(signs == std::vector<int>{1,-1,1}, "partially returned signs on failure");
    const WindingTile outside[]{{prob,n,a,{0,0,std::numeric_limits<std::size_t>::max()}}};
    invalid([&] { winding_tiles(outside, {2,3,12}, geo, 1.); });
}

void winding_confidence() {
    const Geometry geo{{0,0,0}, {1,1,1}};
    auto p = volume({2,3,5}, 0.5);
    auto phase = p;
    Array n{{2,3,5,3}, std::vector<double>(p.data.size() * 3, 0.)};
    for (std::size_t i = 0; i < p.data.size(); ++i) {
        const auto x = i % 5;
        phase.data[i] = double(x);
        n.data[3 * i] = 1.0;
    }
    p.data[1] = 0.19; // unsupported
    p.data[2] = 0.20; // qp = 0 -> min supported weight 0.05
    p.data[3] = 1.00; // qp = 1, aligned -> weight 1.0
    const auto binary = winding(p, n, phase, geo, 1., 1, false);
    const auto conf = winding(p, n, phase, geo, 1., 1, true);
    check(conf.mask.data == binary.mask.data && conf.target.data == binary.target.data,
          "confidence_weights changed mask or target");
    check(binary.weights.data[2] == 1.0 && binary.weights.data[3] == 1.0,
          "default winding weight changed");
    check(conf.weights.data[1] == 1.e-3f, "unsupported confidence weight changed");
    const auto decoupled = winding(p, n, phase, geo, 1., 1, false, 0.01);
    check(decoupled.weights.data[1] == 0.01f && decoupled.weights.data[3] == 1.0 &&
          decoupled.target.data == binary.target.data, "unobserved_weight changed supported nodes");
    invalid([&] { winding(p, n, phase, geo, 1., 1, false, 0.); });
    invalid([&] { winding(p, n, phase, geo, 1., 1, false, 1.5); });
    close(conf.weights.data[2], 0.05, 1.e-6);
    close(conf.weights.data[3], 1.0, 1.e-6);
    check(conf.weights.data[0] > 0.05 && conf.weights.data[0] < conf.weights.data[3],
          "intermediate probability confidence ordering");

    // Overlapping tiles with opposing phase gradients lower coherence qcoh.
    auto prob_a = volume({5,3,4}, 1.0), ph_a = prob_a, ph_b = prob_a;
    Array na{{5,3,4,3}, std::vector<double>(prob_a.data.size() * 3, 0.)};
    Array nb = na;
    for (std::size_t i = 0; i < prob_a.data.size(); ++i) {
        const auto x = i % 4;
        const auto z = i / 12;
        ph_a.data[i] = double(x);
        na.data[3 * i] = 1.0;
        // Tile B flips on z>=3 while agreeing on majority z<3 (so signs={+1,+1}),
        // keeping d(ph_b)/dz == 0 at both z=0 (agreed) and z=4 (cancelled).
        ph_b.data[i] = z >= 3 ? (10.0 - double(x)) : double(x);
        nb.data[3 * i] = z >= 3 ? -1.0 : 1.0;
    }
    const WindingTile tiles[]{{prob_a, na, ph_a, {}}, {prob_a, nb, ph_b, {0,0,1}}};
    const auto merged = winding_tiles(tiles, {5,3,5}, geo, 1., nullptr, true);
    const std::size_t agreed = (0 * 3 + 1) * 5 + 2;
    const std::size_t partial_cancel = (4 * 3 + 1) * 5 + 1;
    const std::size_t full_cancel = (4 * 3 + 1) * 5 + 2;
    close(merged.weights.data[agreed], 1.0, 1.e-5);
    check(merged.mask.data[partial_cancel] == 1.0 &&
          merged.weights.data[partial_cancel] > 0.30 &&
          merged.weights.data[partial_cancel] < 0.45,
          "overlap coherence failed to downweight partially cancelled region");
    check(merged.mask.data[full_cancel] == 0.0 && merged.weights.data[full_cancel] == 1.e-3f,
          "full overlap cancellation should be unsupported");
}

// Robust synchronisation: weak overlap nodes with a contaminating sign must not
// outvote confident nodes, and components without a shared overlap are
// oriented by their outward XY coherence.
void winding_robust_sync() {
    const Geometry geo{{0,0,0}, {1,1,1}};
    // Tiles are stacked along Z, the scroll axis, with Z normals, so no tile
    // has an outward XY direction and only overlap agreement decides.
    const Shape tile_shape{6,16,2};
    auto make = [&](double initial) { return volume(tile_shape, initial); };
    const std::size_t count = 6 * 16 * 2;
    Array na{{6,16,2,3}, std::vector<double>(count * 3, 0.)}, nb = na, nc = na;
    auto pa = make(1.), pb = make(1.), pc = make(1.);
    auto fa = make(0.), fb = make(0.), fc = make(0.);
    for (std::size_t i = 0; i < count; ++i) {
        const auto z = i / 32, y = (i / 2) % 16;
        fa.data[i] = 0.1 * (double(z) - 6.);
        fb.data[i] = 0.1 * (double(z + 3) - 6.);
        fc.data[i] = -0.1 * (double(z + 6) - 6.);
        na.data[3*i+2] = 1.;
        nb.data[3*i+2] = 1.;
        nc.data[3*i+2] = -1.;
        // Tile B's layers z>=3 overlap tile C. Only row y=8 is confident;
        // the rest is weak and copies C's stored (flipped) orientation.
        if (z >= 3 && y != 8) {
            pb.data[i] = 0.19;
            fb.data[i] = -0.1 * (double(z + 3) - 6.);
            nb.data[3*i+2] = -1.;
        }
    }
    const WindingTile tiles[]{{pa,na,fa,{}}, {pb,nb,fb,{3,0,0}}, {pc,nc,fc,{6,0,0}}};
    std::vector<int> legacy, robust;
    winding_tiles(tiles, {12,16,2}, geo, 1., &legacy);
    winding_tiles(tiles, {12,16,2}, geo, 1., &robust, false, true);
    check(legacy == std::vector<int>{1,1,1}, "weak overlap fixture no longer contaminates legacy sync");
    check(robust == std::vector<int>{1,1,-1}, "robust sync did not recover the confident sign");

    // Two tiles share a single node plane, so no overlap edge exists. The first
    // stores outward normals and the second inward normals.
    const std::size_t flat = 2 * 8 * 6;
    auto pd = volume({2,8,6}, 1.), fd = volume({2,8,6}), fe = volume({2,8,6});
    Array nd{{2,8,6,3}, std::vector<double>(flat * 3, 0.)}, ne = nd;
    for (std::size_t i = 0; i < flat; ++i) {
        const auto x = i % 6;
        fd.data[i] = 5. - double(x);
        fe.data[i] = 5. - double(x + 5);
        nd.data[3*i] = -1.;
        ne.data[3*i] = -1.;
    }
    const WindingTile split[]{{pd,nd,fd,{}}, {pd,ne,fe,{0,0,5}}};
    winding_tiles(split, {2,8,11}, geo, 1., &legacy);
    winding_tiles(split, {2,8,11}, geo, 1., &robust, false, true);
    check(legacy == std::vector<int>{1,1}, "disconnected legacy components changed");
    check(robust == std::vector<int>{1,-1}, "robust sync did not orient disconnected components outward");
}

void target_inpainting() {
    // Two observed sheet planes at x=1 and x=5 (target_x = 0.004 turns/um) flanking a
    // 3-voxel unobserved gap (x=2,3,4, target=0). Masked harmonic diffusion must preserve
    // observed nodes bit-for-bit and propagate 0.004 into the gap.
    const Shape sh{2, 2, 7};
    Observations obs{
        Array{{2, 2, 7, 3}, std::vector<double>(2 * 2 * 7 * 3, 0.)},
        volume(sh, 1.e-4),
        volume(sh, 0.),
    };
    for (std::size_t z = 0; z < 2; ++z)
        for (std::size_t y = 0; y < 2; ++y)
            for (std::size_t x : {1u, 5u}) {
                const std::size_t i = (z * 2 + y) * 7 + x;
                obs.mask.data[i] = 1.;
                obs.weights.data[i] = 0.5;
                obs.target.data[3 * i] = 0.004;
            }
    const auto before = obs.target.data;
    inpaint_target(obs, 0);
    check(obs.target.data == before, "inpaint_target(0) modified target");
    inpaint_target(obs, 4);
    for (std::size_t z = 0; z < 2; ++z)
        for (std::size_t y = 0; y < 2; ++y) {
            for (std::size_t x : {1u, 5u}) {
                const std::size_t i = (z * 2 + y) * 7 + x;
                check(obs.target.data[3 * i] == 0.004 && obs.target.data[3 * i + 1] == 0. &&
                      obs.target.data[3 * i + 2] == 0., "observed node modified by inpaint_target");
            }
            for (std::size_t x : {2u, 3u, 4u}) {
                const std::size_t i = (z * 2 + y) * 7 + x;
                close(obs.target.data[3 * i], 0.004, 1.e-12);
                close(obs.target.data[3 * i + 1], 0., 1.e-12);
                close(obs.target.data[3 * i + 2], 0., 1.e-12);
            }
        }
}

void ct_pitch_correction() {
    constexpr double tau = 6.283185307179586476925286766559;

    // Test A: compressed-sheet recovery with 2x finer mismatched CT grid.
    {
        const Shape ct_sh{6, 64, 64};
        const Geometry ct_geo{{0, 0, 0}, {10, 10, 10}};
        Array ct = volume(ct_sh, 0.);
        for (std::size_t z = 0; z < ct_sh[0]; ++z)
            for (std::size_t y = 0; y < ct_sh[1]; ++y)
                for (std::size_t x = 0; x < ct_sh[2]; ++x) {
                    const double px = static_cast<double>(x) * 10.0;
                    ct.data[(z * ct_sh[1] + y) * ct_sh[2] + x] = 128.0 + 100.0 * std::cos(tau * px / 100.0);
                }

        const Shape sh{3, 32, 32};
        const Geometry geo{{0, 0, 0}, {20, 20, 20}};
        const std::size_t n = sh[0] * sh[1] * sh[2];
        Observations obs{
            Array{{sh[0], sh[1], sh[2], 3}, std::vector<double>(n * 3, 0.)},
            volume(sh, 0.5),
            volume(sh, 1.),
        };
        for (std::size_t i = 0; i < n; ++i) obs.target.data[3 * i] = 0.0070;
        const auto mask_before = obs.mask.data;
        const auto weights_before = obs.weights.data;

        CtPitchOptions opt;
        opt.min_pitch_um = 60.0;
        opt.max_pitch_um = 180.0;
        opt.window_um = 400.0;
        opt.probe_spacing_um = 60.0;
        opt.smooth_passes = 4;
        const auto rep = correct_target_pitch_from_ct(obs, geo, 1.0, ct, ct_geo, opt);
        check(rep.probes_valid > 0, "ct_pitch Test A found no valid probes");
        check(std::abs(rep.median_pitch_um - 100.0) <= 2.0, "ct_pitch Test A pitch mismatch");
        check(std::abs(rep.median_scale - (1.0 / 0.70)) <= 0.03, "ct_pitch Test A scale mismatch");
        const std::size_t center = (1 * sh[1] + 16) * sh[2] + 16;
        close(obs.target.data[3 * center], 0.0100, 0.0003);
        close(obs.target.data[3 * center + 1], 0.0, 1.e-12);
        close(obs.target.data[3 * center + 2], 0.0, 1.e-12);
        check(obs.mask.data == mask_before, "ct_pitch modified mask");
        check(obs.weights.data == weights_before, "ct_pitch modified weights");

        // Partial mask preservation: unobserved node must remain untouched.
        Observations obs_pm{
            Array{{sh[0], sh[1], sh[2], 3}, std::vector<double>(n * 3, 0.)},
            volume(sh, 0.5),
            volume(sh, 1.),
        };
        for (std::size_t i = 0; i < n; ++i) obs_pm.target.data[3 * i] = 0.0070;
        obs_pm.mask.data[center] = 0.0;
        obs_pm.target.data[3 * center] = 0.00123;
        opt.smooth_passes = 0;
        const auto rep_pm = correct_target_pitch_from_ct(obs_pm, geo, 1.0, ct, ct_geo, opt);
        check(rep_pm.probes_valid > 0, "ct_pitch partial-mask test found no valid probes");
        check(obs_pm.target.data[3 * center] == 0.00123, "ct_pitch modified unobserved node");
    }

    // Test B: spatially varying open (200 um, unbiased) vs compressed (100 um, 0.70x biased) sectors.
    {
        const Shape sh{4, 16, 160};
        const Geometry geo{{0, 0, 0}, {10, 10, 10}};
        const std::size_t n = sh[0] * sh[1] * sh[2];
        Array ct = volume(sh, 0.);
        Observations obs{
            Array{{sh[0], sh[1], sh[2], 3}, std::vector<double>(n * 3, 0.)},
            volume(sh, 0.5),
            volume(sh, 1.),
        };
        for (std::size_t z = 0; z < sh[0]; ++z)
            for (std::size_t y = 0; y < sh[1]; ++y)
                for (std::size_t x = 0; x < sh[2]; ++x) {
                    const std::size_t i = (z * sh[1] + y) * sh[2] + x;
                    const double px = static_cast<double>(x) * 10.0;
                    if (px < 800.0) {
                        ct.data[i] = 128.0 + 100.0 * std::cos(tau * px / 200.0);
                        obs.target.data[3 * i] = 0.0050;
                    } else {
                        ct.data[i] = 128.0 + 100.0 * std::cos(tau * (px - 800.0) / 100.0);
                        obs.target.data[3 * i] = 0.0070;
                    }
                }
        CtPitchOptions opt;
        opt.min_pitch_um = 60.0;
        opt.max_pitch_um = 240.0;
        opt.window_um = 500.0;
        opt.probe_spacing_um = 80.0;
        opt.smooth_passes = 2;
        const auto rep = correct_target_pitch_from_ct(obs, geo, 1.0, ct, geo, opt);
        check(rep.probes_valid > 0, "ct_pitch Test B found no valid probes");
        const std::size_t left_i = (2 * sh[1] + 8) * sh[2] + 35;
        const std::size_t right_i = (2 * sh[1] + 8) * sh[2] + 125;
        close(obs.target.data[3 * left_i], 0.0050, 0.0004);
        check(obs.target.data[3 * right_i] >= 0.0092, "ct_pitch Test B did not recover compressed sector");
    }

    // Test C: null & invalid-option controls.
    {
        const Shape sh{4, 16, 64};
        const Geometry geo{{0, 0, 0}, {10, 10, 10}};
        const std::size_t n = sh[0] * sh[1] * sh[2];
        Array ct_const = volume(sh, 100.0);
        Observations obs{
            Array{{sh[0], sh[1], sh[2], 3}, std::vector<double>(n * 3, 0.)},
            volume(sh, 0.5),
            volume(sh, 1.),
        };
        for (std::size_t i = 0; i < n; ++i) obs.target.data[3 * i] = 0.0070;
        const auto before = obs.target.data;
        CtPitchOptions opt;
        opt.min_pitch_um = 60.0;
        opt.max_pitch_um = 180.0;
        opt.window_um = 400.0;
        opt.probe_spacing_um = 60.0;
        const auto rep_const = correct_target_pitch_from_ct(obs, geo, 1.0, ct_const, geo, opt);
        check(rep_const.probes_valid == 0 && obs.target.data == before, "constant CT modified target");

        Array ct_per = volume(sh, 0.);
        for (std::size_t z = 0; z < sh[0]; ++z)
            for (std::size_t y = 0; y < sh[1]; ++y)
                for (std::size_t x = 0; x < sh[2]; ++x)
                    ct_per.data[(z * sh[1] + y) * sh[2] + x] = 128.0 + 100.0 * std::cos(tau * static_cast<double>(x) * 10.0 / 100.0);
        for (std::size_t i = 0; i < n; ++i) obs.target.data[3 * i] = 0.0020; // 5x underestimate > max_scale 1.8
        const auto before_bias = obs.target.data;
        const auto rep_bias = correct_target_pitch_from_ct(obs, geo, 1.0, ct_per, geo, opt);
        check(rep_bias.probes_valid == 0 && obs.target.data == before_bias, "out-of-range bias modified target");

        CtPitchOptions bad;
        bad.min_pitch_um = 200.0; bad.max_pitch_um = 100.0;
        invalid([&] { validate_ct_pitch_options(bad); });
        bad = {}; bad.max_pitch_um = 300.0; bad.window_um = 500.0;
        invalid([&] { validate_ct_pitch_options(bad); });
        bad = {}; bad.min_scale = 1.2;
        invalid([&] { validate_ct_pitch_options(bad); });
        bad = {}; bad.max_scale = 0.9;
        invalid([&] { validate_ct_pitch_options(bad); });
        bad = {}; bad.smooth_passes = 65;
        invalid([&] { validate_ct_pitch_options(bad); });
    }
}

void prob_peaks_correction() {
    constexpr double tau = 6.283185307179586476925286766559;
    const Shape sh{20, 32, 96};
    const Geometry geo{{0, 0, 0}, {19.2, 19.2, 19.2}};
    const std::size_t n = sh[0] * sh[1] * sh[2];
    const double period_nodes = 6.0;
    const double true_rate = 1.0 / (period_nodes * 19.2);
    const double under_rate = 0.80 * true_rate;

    Array prob = volume(sh, 0.0);
    Observations obs{
        Array{{sh[0], sh[1], sh[2], 3}, std::vector<double>(n * 3, 0.0)},
        volume(sh, 1.e-4),
        volume(sh, 0.0),
    };
    for (std::size_t z = 0; z < sh[0]; ++z)
        for (std::size_t y = 0; y < sh[1]; ++y)
            for (std::size_t x = 0; x < sh[2]; ++x) {
                const std::size_t i = (z * sh[1] + y) * sh[2] + x;
                const double wave = 0.5 + 0.5 * std::cos(tau * static_cast<double>(x) / period_nodes);
                const double p = 0.85 * std::pow(wave, 4.0);
                prob.data[i] = p;
                if (p >= 0.20) {
                    obs.mask.data[i] = 1.0;
                    obs.weights.data[i] = 0.5;
                    obs.target.data[3 * i] = under_rate;
                }
            }
    const auto mask_before = obs.mask.data;
    const auto weights_before = obs.weights.data;
    const auto rep = correct_target_pitch_from_prob(obs, prob, geo, 1.0);
    check(rep.probes_valid > 0, "prob_peaks produced zero valid probes");
    if (!(std::abs(rep.median_scale - 1.25) < 0.015)) {
        throw std::runtime_error("prob_peaks median_scale mismatch: " + std::to_string(rep.median_scale));
    }
    check(obs.mask.data == mask_before, "prob_peaks modified mask");
    check(obs.weights.data == weights_before, "prob_peaks modified weights");
    for (std::size_t i = 0; i < n; ++i) {
        if (obs.mask.data[i] == 0.0) {
            check(obs.target.data[3 * i] == 0.0 && obs.target.data[3 * i + 1] == 0.0 &&
                      obs.target.data[3 * i + 2] == 0.0, "prob_peaks modified unobserved node");
        } else {
            check(obs.target.data[3 * i] > under_rate &&
                      obs.target.data[3 * i + 1] == 0.0 &&
                      obs.target.data[3 * i + 2] == 0.0, "prob_peaks altered target direction");
        }
    }
    ProbPeaksOptions bad;
    bad.window_um = 0.0;
    invalid([&] { validate_prob_peaks_options(bad); });
    bad = {}; bad.min_height = 1.2;
    invalid([&] { validate_prob_peaks_options(bad); });
    bad = {}; bad.min_scale = 1.2;
    invalid([&] { validate_prob_peaks_options(bad); });
    bad = {}; bad.max_scale = 0.8;
    invalid([&] { validate_prob_peaks_options(bad); });
    bad = {}; bad.smooth_passes = 65;
    invalid([&] { validate_prob_peaks_options(bad); });
}

void prob_peaks_bias_regressions() {
    constexpr double tau = 6.283185307179586476925286766559;
    const Geometry geo{{0, 0, 0}, {19.2, 19.2, 19.2}};
    auto run_case = [&](double pitch_um, double true_scale, std::size_t nx, bool add_air, double tol) {
        const Shape sh{16, 20, nx};
        const std::size_t n = sh[0] * sh[1] * sh[2];
        const double period_nodes = pitch_um / 19.2;
        const double true_rate = 1.0 / pitch_um;
        const double under_rate = true_rate / true_scale;
        Array prob = volume(sh, 0.0);
        Observations obs{
            Array{{sh[0], sh[1], sh[2], 3}, std::vector<double>(n * 3, 0.0)},
            volume(sh, 1.e-4),
            volume(sh, 0.0),
        };
        for (std::size_t z = 0; z < sh[0]; ++z)
            for (std::size_t y = 0; y < sh[1]; ++y)
                for (std::size_t x = 0; x < sh[2]; ++x) {
                    const std::size_t i = (z * sh[1] + y) * sh[2] + x;
                    const double x_um = static_cast<double>(x) * 19.2;
                    // Half-air end + interior 750 um air cavity when add_air is true.
                    const bool is_air = add_air && ((x_um < 400.0) || (x_um >= 1000.0 && x_um < 1750.0));
                    if (is_air) continue;
                    const double wave = 0.5 + 0.5 * std::cos(tau * static_cast<double>(x) / period_nodes);
                    const double p = 0.85 * std::pow(wave, 4.0);
                    prob.data[i] = p;
                    if (p >= 0.20) {
                        obs.mask.data[i] = 1.0;
                        obs.weights.data[i] = 0.6;
                        obs.target.data[3 * i] = under_rate;
                    }
                }
        const auto rep = correct_target_pitch_from_prob(obs, prob, geo, 1.0);
        check(rep.probes_valid > 0, "prob_peaks regression produced zero valid probes");
        if (!(std::abs(rep.median_scale - true_scale) < tol)) {
            throw std::runtime_error("prob_peaks regression median_scale mismatch: got=" +
                                     std::to_string(rep.median_scale) + " expected=" +
                                     std::to_string(true_scale));
        }
        double sum_s = 0.0;
        std::size_t cnt = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (obs.mask.data[i] == 1.0) {
                sum_s += obs.target.data[3 * i] / under_rate;
                ++cnt;
            }
        }
        check(cnt > 0, "prob_peaks regression had no observed nodes");
        const double mean_s = sum_s / static_cast<double>(cnt);
        if (!(std::abs(mean_s - true_scale) < tol + 0.005)) {
            throw std::runtime_error("prob_peaks regression mean realized scale mismatch: got=" +
                                     std::to_string(mean_s) + " expected=" +
                                     std::to_string(true_scale));
        }
    };
    // Non-integer divisor pitch 180 um (9.375 voxels), scale 1.25.
    run_case(180.0, 1.25, 112, false, 0.015);
    // Tight compressed pitch 89.4 um (~4.66 voxels), scale 1.40.
    run_case(89.4, 1.40, 96, false, 0.03);
    // Half-air / half-papyrus plus 750 um interior air cavity, scale 1.25.
    run_case(180.0, 1.25, 160, true, 0.02);
}

struct ScopedEnv {
    std::string key;
    std::string prev;
    bool had_prev = false;
    ScopedEnv(const char* k, const char* v) : key(k) {
        if (const char* old = std::getenv(k)) {
            had_prev = true;
            prev = old;
        }
        ::setenv(k, v, 1);
    }
    ~ScopedEnv() {
        if (had_prev) ::setenv(key.c_str(), prev.c_str(), 1);
        else ::unsetenv(key.c_str());
    }
};

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const char* tag) {
        path = std::filesystem::temp_directory_path() /
               (std::string("wf-obs-") + tag + "-" + std::to_string(::getpid()));
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

bool same_bits(double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

void prob_peaks_thread_determinism() {
    constexpr double tau = 6.283185307179586476925286766559;
    const Shape sh{28, 36, 96};
    const Geometry geo{{0, 0, 0}, {19.2, 19.2, 19.2}};
    const std::size_t n = sh[0] * sh[1] * sh[2];
    const double period_nodes = 6.5;
    const double true_rate = 1.0 / (period_nodes * 19.2);

    Array prob = volume(sh, 0.0);
    Observations base{
        Array{{sh[0], sh[1], sh[2], 3}, std::vector<double>(n * 3, 0.0)},
        volume(sh, 1.e-4),
        volume(sh, 0.0),
    };
    for (std::size_t z = 0; z < sh[0]; ++z)
        for (std::size_t y = 0; y < sh[1]; ++y)
            for (std::size_t x = 0; x < sh[2]; ++x) {
                const std::size_t i = (z * sh[1] + y) * sh[2] + x;
                const double wave = 0.5 + 0.5 * std::cos(tau * static_cast<double>(x) / period_nodes);
                const double p = 0.85 * std::pow(wave, 4.0);
                prob.data[i] = p;
                if (p >= 0.20) {
                    const double local_under = (0.78 + 0.04 * static_cast<double>(y) / static_cast<double>(sh[1])) * true_rate;
                    base.mask.data[i] = 1.0;
                    base.weights.data[i] = 0.5;
                    base.target.data[3 * i] = local_under;
                }
            }

    ProbPeaksOptions opt;
    opt.probe_spacing_um = 128.0; // yields >= 4*4*15 probes in block to exercise 4 threads

    Observations obs1 = base;
    ProbPeaksReport rep1{};
    {
        ScopedEnv env("WF_SURFACE_THREADS", "1");
        rep1 = correct_target_pitch_from_prob(obs1, prob, geo, 1.0, opt);
    }

    Observations obs4 = base;
    ProbPeaksReport rep4{};
    {
        ScopedEnv env("WF_SURFACE_THREADS", "4");
        rep4 = correct_target_pitch_from_prob(obs4, prob, geo, 1.0, opt);
    }

    check(rep1.probes_valid > 0, "thread determinism produced zero valid probes");
    check(rep1.probes_total == rep4.probes_total, "probes_total differed across thread counts");
    check(rep1.probes_valid == rep4.probes_valid, "probes_valid differed across thread counts");
    check(same_bits(rep1.median_scale, rep4.median_scale), "median_scale differed across thread counts");
    check(same_bits(rep1.p10_scale, rep4.p10_scale), "p10_scale differed across thread counts");
    check(same_bits(rep1.p90_scale, rep4.p90_scale), "p90_scale differed across thread counts");
    check(obs1.target.data.size() == obs4.target.data.size(), "target size mismatch");
    for (std::size_t i = 0; i < obs1.target.data.size(); ++i) {
        check(same_bits(obs1.target.data[i], obs4.target.data[i]),
              "prob_peaks target differed between 1 and 4 threads");
    }
}

void prob_peaks_disk_coalesced_reads() {
    constexpr double tau = 6.283185307179586476925286766559;
    const Geometry geo{{0, 0, 0}, {19.2, 19.2, 19.2}};
    TempDir tmp("prob-peaks-disk");

    auto verify_case = [&](const char* name, Shape sh, bool mosaic) {
        const std::size_t n = sh[0] * sh[1] * sh[2];
        const double period_nodes = 6.0;
        const double true_rate = 1.0 / (period_nodes * 19.2);
        const double under_rate = 0.80 * true_rate;

        Array prob{{sh[0], sh[1], sh[2]}, std::vector<double>(n, 0.0), "<f8"};
        Observations obs{
            Array{{sh[0], sh[1], sh[2], 3}, std::vector<double>(n * 3, 0.0), "<f8"},
            Array{{sh[0], sh[1], sh[2]}, std::vector<double>(n, 1.e-4), "<f8"},
            Array{{sh[0], sh[1], sh[2]}, std::vector<double>(n, 0.0), "<f8"},
        };

        const auto sub = tmp.path / name;
        std::filesystem::create_directories(sub);
        const auto rec_path = sub / "records.bin";
        std::ofstream rec_out(rec_path, std::ios::binary | std::ios::trunc);
        check(rec_out.good(), "failed to open records.bin for writing");

        std::vector<double> row(8 * sh[2], 0.0);
        for (std::size_t z = 0; z < sh[0]; ++z) {
            for (std::size_t y = 0; y < sh[1]; ++y) {
                for (std::size_t x = 0; x < sh[2]; ++x) {
                    const std::size_t i = (z * sh[1] + y) * sh[2] + x;
                    const double wave = 0.5 + 0.5 * std::cos(tau * static_cast<double>(x) / period_nodes);
                    const double p_raw = 0.85 * std::pow(wave, 4.0);
                    const double w_den = mosaic ? (1.0 + 0.25 * static_cast<double>((z + y + x) % 4)) : 1.0;
                    const double p_num = mosaic ? (p_raw * w_den) : p_raw;
                    row[8 * x + 3] = p_num;
                    row[8 * x + 4] = w_den;
                    const double p_eff = static_cast<double>(static_cast<float>(mosaic ? (p_num / w_den) : p_num));
                    prob.data[i] = p_eff;
                    if (p_eff >= 0.20) {
                        obs.mask.data[i] = 1.0;
                        obs.weights.data[i] = 0.5;
                        obs.target.data[3 * i] = under_rate;
                    }
                }
                rec_out.write(reinterpret_cast<const char*>(row.data()),
                              static_cast<std::streamsize>(row.size() * sizeof(double)));
            }
        }
        rec_out.close();
        check(rec_out.good(), "failed writing records.bin");

        const auto target_path = sub / "target.npy";
        const auto observed_path = sub / "observed.npy";
        save_array(target_path, obs.target);
        save_array(observed_path, obs.mask);

        ProbPeaksOptions opt;
        Observations obs_res = obs;
        const auto rep_res = correct_target_pitch_from_prob(obs_res, prob, geo, 1.0, opt);

        const auto field_disk = prep::build_prob_peaks_field_disk(
            target_path, observed_path, rec_path, mosaic, sh, geo, 1.0, opt, {});

        check(rep_res.probes_valid > 0, "disk case produced zero valid probes");
        check(field_disk.report.probes_total == rep_res.probes_total, "disk probes_total mismatch");
        check(field_disk.report.probes_valid == rep_res.probes_valid, "disk probes_valid mismatch");
        check(same_bits(field_disk.report.median_scale, rep_res.median_scale), "disk median_scale mismatch");
        check(same_bits(field_disk.report.p10_scale, rep_res.p10_scale), "disk p10_scale mismatch");
        check(same_bits(field_disk.report.p90_scale, rep_res.p90_scale), "disk p90_scale mismatch");

        for (std::size_t z = 0; z < sh[0]; ++z)
            for (std::size_t y = 0; y < sh[1]; ++y)
                for (std::size_t x = 0; x < sh[2]; ++x) {
                    const std::size_t i = (z * sh[1] + y) * sh[2] + x;
                    if (obs.mask.data[i] != 0.0) {
                        const double s = field_disk.sample(z, y, x);
                        for (std::size_t c = 0; c < 3; ++c) {
                            const double disk_val = obs.target.data[3 * i + c] * s;
                            check(same_bits(disk_val, obs_res.target.data[3 * i + c]),
                                  "disk prob_peaks target differs from resident");
                        }
                    }
                }
    };

    // Full-width single tile (sx == shape[2], sy == shape[1]): 64 * 19.2 = 1228.8 um < 2048 um.
    verify_case("full_nonmosaic", Shape{16, 20, 64}, false);
    verify_case("full_mosaic", Shape{16, 20, 64}, true);
    // Full-X, sub-Y tiles (sx == shape[2], sy < shape[1]): 128 * 19.2 = 2457.6 um > 2048 um.
    verify_case("fullx_suby_nonmosaic", Shape{12, 128, 64}, false);
    verify_case("fullx_suby_mosaic", Shape{12, 128, 64}, true);
    // Sub-width tiles (sx < shape[2]): 140 * 19.2 = 2688.0 um > 2048 um.
    verify_case("sub_nonmosaic", Shape{12, 16, 140}, false);
    verify_case("sub_mosaic", Shape{12, 16, 140}, true);

    // Mosaic mode must still reject uncovered winding nodes (w_den <= 1e-12).
    {
        const Shape sh{8, 8, 16};
        const auto sub = tmp.path / "uncovered_mosaic";
        std::filesystem::create_directories(sub);
        const std::size_t n = sh[0] * sh[1] * sh[2];
        Array target{{sh[0], sh[1], sh[2], 3}, std::vector<double>(n * 3, 0.0), "<f8"};
        Array mask{{sh[0], sh[1], sh[2]}, std::vector<double>(n, 0.0), "<f8"};
        save_array(sub / "target.npy", target);
        save_array(sub / "observed.npy", mask);
        std::vector<double> recs(8 * n, 0.0);
        std::ofstream rec_out(sub / "records.bin", std::ios::binary | std::ios::trunc);
        rec_out.write(reinterpret_cast<const char*>(recs.data()),
                      static_cast<std::streamsize>(recs.size() * sizeof(double)));
        rec_out.close();
        invalid([&] {
            (void)prep::build_prob_peaks_field_disk(
                sub / "target.npy", sub / "observed.npy", sub / "records.bin",
                true, sh, geo, 1.0, ProbPeaksOptions{}, {});
        });
    }
}

} // namespace

int main() {
    winding_phase();
    winding_overlap();
    winding_confidence();
    winding_robust_sync();
    target_inpainting();
    ct_pitch_correction();
    prob_peaks_correction();
    prob_peaks_bias_regressions();
    prob_peaks_thread_determinism();
    prob_peaks_disk_coalesced_reads();
    planar_ct();
    radial_ct();
}
