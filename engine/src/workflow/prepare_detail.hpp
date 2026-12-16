#pragma once

#include "wf/observations.hpp"
#include <functional>

namespace wf::flow::prep {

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
                 bool confidence_weights = false) const;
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
std::vector<int> sync_tiles(std::size_t count,std::vector<Edge> edges);

} // namespace wf::flow::prep
