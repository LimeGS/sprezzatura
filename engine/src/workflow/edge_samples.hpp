#pragma once

#include "wf/workflow.hpp"

#include <cmath>

namespace wf::flow::spline_detail {
// The pinned CPU reference uses a scalar dot product for a single edge.
// Arclength uses a separate axis reduction with ordinary products.
inline double squared_norm(Vec a,Vec b) {
    double square=0;
    for (std::size_t k=0;k<3;++k) {
        const auto d=b[k]-a[k];
        square=std::fma(d,d,square);
    }
    return square;
}

// Match the reference linspace branch for an axis with a zero step.
// In that case it divides the sample index first on all three axes.
class EdgeSamples {
    Vec a,b,step;
    std::size_t n;
    bool fractional=false;
public:
    EdgeSamples(Vec start,Vec end,std::size_t count):a(start),b(end),n(count) {
        for (std::size_t k=0;k<3;++k) {
            step[k]=(b[k]-a[k])/n;
            fractional|=step[k]==0;
        }
    }
    Vec operator()(std::size_t j) const {
        if (j==n) return b;
        Vec point;
        for (std::size_t k=0;k<3;++k)
            point[k]=a[k]+(fractional ? (double(j)/n)*(b[k]-a[k]) : j*step[k]);
        return point;
    }
};
} // namespace wf::flow::spline_detail
