#include "wf/prediction.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
using namespace wf::flow;
const Geometry geo{{2,3,4},{1.5,2.75,3.75}};
constexpr auto nan_value = std::numeric_limits<double>::quiet_NaN();

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void close(double actual, double expected, double tolerance = 1.e-7) {
    check(std::abs(actual - expected) <= tolerance, "prediction mismatch");
}

template<class Callable>
void invalid(Callable op) {
    try {
        op();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid prediction accepted");
}

void qual() {
    // Both end axes have extent two. Only the layout can distinguish them.
    Array p{{2,2,2,2}, std::vector<double>(16), "<f4"};
    for (std::size_t i = 0; i < p.data.size(); ++i) p.data[i] = i/16.;
    const auto a = qual_channels(p, "ZYX2");
    check(a.dtype == p.dtype && a.shape == p.shape, "Qual shape or dtype changed");
    for (std::size_t i = 0; i < 8; ++i) {
        close(a.data[i], p.data[2*i]);
        close(a.data[i+8], p.data[2*i+1]);
    }
    check(qual_channels(p, "2ZYX").data == p.data, "transposed prepacked Qual");
    invalid([&] { qual_channels(p, "auto"); });
    p.shape = {1,2,4,2};
    check(qual_channels(p, "ZYX2").shape == std::vector<std::size_t>{2,1,2,4}, "Qual axes");
    invalid([&] { qual_channels(p, "2ZYX"); });
    for (double value : {-0.1,1.01,nan_value}) {
        p.data[0] = value;
        invalid([&] { qual_channels(p, "ZYX2"); });
    }
    p.data.clear();
    invalid([&] { qual_channels(p, "ZYX2"); });
    p.shape[0] = std::numeric_limits<std::size_t>::max();
    invalid([&] { qual_channels(p, "ZYX2"); });
}

void lasagna_maps() {
    auto grid = [](double x) { return Array{{2,3,4}, std::vector<double>(24,x), "|u1"}; };
    auto g = grid(100), x = grid(255), y = grid(128), c = grid(255), v = grid(1);
    v.dtype = "|b1";
    x.data[1] = 177;
    y.data[1] = 64;
    c.data[1] = 91;
    y.data[2] = 255;
    c.data[2] = 0;
    g.data[3] = v.data[4] = 0;
    // Reference from decode_observations, finish_calibration and oriented.
    const auto maps = decode_lasagna(g,x,y,c,v,geo,1000.,2.);
    close(maps.density.data[0], 0.13333334);
    close(maps.density.data[1], 0.07542096);
    close(maps.density.data[2], 0.10739421);
    close(maps.surface_phase.data[0], 1);
    close(maps.surface_phase.data[1], 0.35686275);
    close(maps.surface_phase.data[2], 0);
    const double normals[]{1,0,0, 0.6820859,-0.48593876,0.54646355, 0.8778956,0.47885212,0};
    const double targets[]{0.13333334,0,0, 0.05144357,-0.03664997,0.04121481, 0.09428091,0.05142595,0};
    const auto obs = lasagna(g,x,y,c,v,geo,2.,1000.,2.);
    for (std::size_t i = 0; i < 9; ++i) {
        close(maps.normals.data[i], normals[i]);
        close(obs.target.data[i], 2*targets[i]);
    }
    for (std::size_t i = 0; i < 24; ++i) {
        const bool valid = i != 3 && i != 4;
        check(maps.support.data[i] == valid && obs.mask.data[i] == valid, "Lasagna mask");
        close(obs.weights.data[i], valid ? 1. : 1.e-3f);
        if (!valid) {
            close(maps.density.data[i], 0);
            close(maps.surface_phase.data[i], 0);
            for (int d = 0; d < 3; ++d) close(obs.target.data[3*i+d], 0);
        }
    }
    invalid([&] { lasagna(g,x,y,c,v,geo,1.,0.,2.); });
    invalid([&] { lasagna(g,x,y,c,v,geo,1.,1000.,nan_value); });
    invalid([&] { lasagna(g,x,y,c,x,geo,1.,1000.,2.); });
    auto run = [&] { lasagna(g,x,y,c,v,geo,1.,1000.,2.); };
    for (double bad : {-1.,256.,nan_value}) {
        c.data[0] = bad;
        invalid(run);
    }
    c.data[0] = 255;
    g.data[0] = -1;
    invalid(run);
    g.data[0] = std::numeric_limits<double>::max();
    invalid(run);
    g.data[0] = 1.e-100;
    invalid(run);
    g.data[0] = 100;
    v.data[0] = 2;
    invalid(run);
    std::fill(v.data.begin(), v.data.end(), 0.);
    invalid(run);
    invalid([&] { decode_lasagna(g,x,y,c,v,Geometry{{},{1,0,1}},1.,1.); });
    c.shape = {2,4,3};
    invalid([&] { decode_lasagna(g,x,y,c,v,geo,1.,1.); });
}

void presence() {
    // Historical predict.observations with edge padding, cropped before calibration.
    auto stripes = [](std::size_t z, std::size_t y, std::size_t x) {
        Array p{{z,y,x}, std::vector<double>(z*y*x), "<f4"};
        for (std::size_t i = 0; i < p.data.size(); ++i) p.data[i] = i%4 < 2 ? .5 : .2;
        return p;
    };
    auto p = stripes(6,8,32);
    const auto obs = from_presence(p,geo,1.);
    check(std::count(obs.mask.data.begin(), obs.mask.data.end(), 1.) == 1536, "presence support");
    const double expected[]{0.077792250,0.088874482,0.099803828,0.11028715};
    for (std::size_t i = 0; i < 4; ++i) {
        auto j = (2*8+3)*32+i;
        close(obs.target.data[3*j], expected[i], 3.e-7);
        close(obs.target.data[3*j+1], 0);
        close(obs.target.data[3*j+2], 0);
    }
    p = stripes(2,3,96);
    Array valid{p.shape,std::vector<double>(p.data.size(),1.),"|b1"};
    valid.data[(1*3+1)*96+44] = 0;
    const auto masked = from_presence(p,geo,1.,valid);
    for (std::size_t i = 0; i < p.data.size(); ++i) {
        const bool keep = i%96 < 4 || i%96 > 84;
        check(masked.mask.data[i] == keep, "presence halo");
        close(masked.weights.data[i], keep ? 1. : 1.e-3f);
        if (!keep) close(masked.target.data[3*i], 0);
    }
    invalid([&] { from_presence(p,geo,1.,p); });
    valid.data[0] = .5;
    invalid([&] { from_presence(p,geo,1.,valid); });
    std::fill(valid.data.begin(), valid.data.end(), 0.);
    invalid([&] { from_presence(p,geo,1.,valid); });
    std::fill(p.data.begin(), p.data.end(), .9);
    invalid([&] { from_presence(p,geo,1.); });
    p.data[1] = .1;
    for (double value : {-0.1,1.1,nan_value}) {
        p.data[0] = value;
        invalid([&] { from_presence(p,geo,1.); });
    }
}
} // namespace

int main() {
    qual();
    lasagna_maps();
    presence();
}
