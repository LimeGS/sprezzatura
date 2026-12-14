#pragma once
#include "wf/workflow.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace wf::flow::detail {
inline std::pair<Vec,Vec> principal_axes(const std::vector<Vec>& v,Vec mean) {
    using Index=std::size_t;
    std::array<Vec,3> a{},axes{};
    for (auto p:v) {
        Vec x{p[0]-mean[0],p[1]-mean[1],p[2]-mean[2]};
        for (Index i=0;i<3;++i) for (Index j=0;j<3;++j) a[i][j]+=x[i]*x[j];
    }
    for (Index i=0;i<3;++i) axes[i][i]=1;
    const double trace=a[0][0]+a[1][1]+a[2][2];
    if (!std::isfinite(trace)) throw std::invalid_argument("invalid covariance");
    for (int step=0;step<48;++step) {
        Index p=0,q=1;
        for (Index i=0;i<2;++i) if (std::abs(a[i][2])>std::abs(a[p][q])) {p=i;q=2;}
        if (std::abs(a[p][q])<=trace*1e-15) break;
        const auto t=0.5*std::atan2(2*a[p][q],a[p][p]-a[q][q]);
        const auto c=std::cos(t),s=std::sin(t);
        auto rotate=[&](double& x,double& y) {
            const double u=c*x+s*y;
            y=c*y-s*x;
            x=u;
        };
        for (Index i=0;i<3;++i) {
            rotate(a[p][i],a[q][i]);
            rotate(axes[p][i],axes[q][i]);
        }
        for (auto& row:a) rotate(row[p],row[q]);
    }
    std::array<Index,3> order{0,1,2};
    std::stable_sort(order.begin(),order.end(),[&](Index i,Index j){return a[i][i]>a[j][j];});
    Vec u=axes[order[0]],w=axes[order[1]];
    for (auto* axis:{&u,&w}) {
        auto largest=std::max_element(axis->begin(),axis->end(),
            [](double x,double y){return std::abs(x)<std::abs(y);});
        if (*largest<0) for (auto& x:*axis) x=-x;
    }
    return {u,w};
}
}
