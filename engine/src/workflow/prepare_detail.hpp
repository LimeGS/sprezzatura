#pragma once

#include "wf/observations.hpp"
#include "wf/json.hpp"
#include <functional>
#include <span>

namespace wf::flow::prep {

void validate_sweep_controls(const Json& recipe,Shape grid);

// Physical normals and density for CT, or normalized unsigned normals,
// probability, raw gradients and confidence score for winding maps.
using Record = std::array<double, 8>;
using Records = std::vector<Record>;
// 0 selects directors, +1/-1 select a single winding map, and a
// pre-synchronized mosaic has already applied each tile's own sign.
constexpr int mosaic=2;
struct Summary {
    Vec centre{}, axis{};
    std::array<double, 6> matrix{};
    std::size_t count=0;
    double concentration=0, fallback=0;
    void accumulate(const Record&, Shape, std::size_t node, bool winding);
    void finish(bool winding);
    bool project(Record&, Shape, std::size_t node, const Geometry&, double step, int sign,
                 bool confidence_weights = false, double unobserved_weight = 1.e-3f) const;
};

double threshold(std::vector<double> samples, const std::string& dtype);
Records material(const Array& source, const Array& validity, Shape start, Shape extent,
                 const Geometry& geo, double cut, bool presence);
Records winding_core(const Array& probability, const Array& normal, const Array& phase,
                     Shape start, Shape extent, const Geometry& geo);

// A cached tile stores signed normals, probability, the unsmoothed
// derivative and phase in canonical row order.
using WriteRecord=std::function<void(const Record&)>;
struct Edge { std::size_t i,j; double weight; };
struct Moments {
    double mass=0,alignment=0,avg_a=0,avg_b=0,va=0,vb=0,cov=0;
    void add(const Record& a,const Record& b,double w);
    bool centre();
    void covariance(double a,double b,double w);
    double score() const;
};
void cache_tile(const WindingTile&,const Geometry&,const WriteRecord&);
double feather(Shape at,Shape shape,Shape lo);
// Robust sign synchronisation discards overlap nodes where either tile has a
// surface probability below 0.2 and squares the probability product, so
// confident sheet nodes dominate the agreement score.
double robust_weight(double pa,double pb);
// Probability-weighted sums for the cylindrical outward coherence of one tile
// in the XY plane. Coordinates and normals use the same XY frame.
struct Radial {
    double weight=0,x=0,y=0,nx=0,ny=0,magnitude=0;
    void add(double px,double py,double vx,double vy,double w);
};
// Per-tile coherence in [-1,1] between the summed normal and the outward
// direction from the global weighted centroid. Tiles without mass give zero.
std::vector<double> outward_coherence(std::span<const Radial> tiles);
// When `outward` is not empty, every tile with |coherence| >= 0.6 is tied to a
// virtual gauge node with weight 0.05 times the median absolute edge weight
// times its coherence. Each component keeps its smallest tile index positive.
std::vector<int> sync_tiles(std::size_t count,std::vector<Edge> edges,
                            std::span<const double> outward = {});

/// Coarse trilinear scale field built by CT-guided local pitch estimation.
struct CtPitchField {
    std::array<std::vector<std::size_t>, 3> coords{};
    std::array<std::size_t, 3> stride{};
    Shape p_shape{};
    std::vector<double> scale;
    CtPitchReport report;
    bool stopped = false;

    double sample(std::size_t z, std::size_t y, std::size_t x) const;
};

CtPitchOptions parse_ct_pitch_options(const Json& obj);
CtPitchField build_ct_pitch_field_disk(const Path& target_path, const Path& observed_path,
                                       Shape shape, const Geometry& geo, double sheet_step,
                                       const Path& ct_path, const Geometry& ct_geometry,
                                       const CtPitchOptions& opt,
                                       const std::function<bool()>& stop);

/// Coarse trilinear scale field built by 1D surface_prob peak-density estimation.
struct ProbPeaksField {
    std::array<std::vector<std::size_t>, 3> coords{};
    std::array<std::size_t, 3> stride{};
    Shape p_shape{};
    std::vector<double> scale;
    ProbPeaksReport report;
    bool stopped = false;

    double sample(std::size_t z, std::size_t y, std::size_t x) const;
};

ProbPeaksOptions parse_prob_peaks_options(const Json& value);
ProbPeaksField build_prob_peaks_field_disk(const Path& target_path, const Path& observed_path,
                                           const Path& records_path, bool mosaic,
                                           Shape shape, const Geometry& geo, double sheet_step,
                                           const ProbPeaksOptions& opt,
                                           const std::function<bool()>& stop);

} // namespace wf::flow::prep
