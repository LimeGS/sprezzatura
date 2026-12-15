#include "wf/query_checks.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace wf::flow;
using Id=std::size_t;
constexpr auto nan_value=std::numeric_limits<double>::quiet_NaN();
void check(bool ok,const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
template<class F> void reject(F f) {
    try { f(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("accepted invalid query");
}

void intervals() {
    const std::array<double,8> cell{0,1,2,3,4,5,6,7};
    using End=std::array<Interval,3>;
    End a{{{0,0},{0,0},{0,0}}},b{{{1,1},{0,0},{0,0}}};
    auto zero=segment_value_interval(cell,a,b,0,0);
    check(zero.low==0 && zero.high==0,"lost exact endpoint");
    auto z=segment_value_interval(cell,a,b,.25,.75);
    check(z.low<=.25 && z.high>=.25 && z.high-z.low<1e-12,"wrong corner order");
    End c{{{.3,.31},{.4,.41},{.5,.51}}};
    auto varying=segment_value_interval(cell,a,c,.5,.7);
    check(varying.low<=.55 && varying.high>=.585,"lost endpoint uncertainty");
    std::array<double,8> mixed{0,0,0,0,0,0,0,1};
    End one{{{1,1},{1,1},{1,1}}};
    for (int i=0;i<=256;++i) {
        double t=i/256.;
        auto value=segment_value_interval(mixed,a,one,t,.125);
        check(value.low<=t*t*t-.125 && value.high>=t*t*t-.125,"cubic escaped enclosure");
    }
    reject([&]{segment_value_interval(cell,a,b,1.1,0);});
    reject([&]{segment_value_interval(cell,a,b,0,nan_value);});
    mixed[5]=nan_value;
    reject([&]{segment_value_interval(mixed,a,b,.25,0);});
    c[0]={.1,.09};
    reject([&]{segment_value_interval(cell,c,b,.25,0);});
}

void precheck() {
    // Three X samples in micrometres give W=0,1,2 on a shifted field.
    Array field{{2,2,3},{0,1,2, 0,1,2, 0,1,2, 0,1,2}};
    Geometry g{{10,20,30},{2,3,4}};
    constexpr Id w=130,h=2,n=w*h;
    Grid grid{{{h,w,3},{}},{{h,w,3},{}},{{h,w},std::vector<double>(n,1)}};
    for (Id i=0;i<n;++i) {
        grid.xyz.data.insert(grid.xyz.data.end(),{12,21,32});
        grid.normals.data.insert(grid.normals.data.end(),{2,0,0});
    }
    grid.xyz.data[3*(n-1)]=10.25;
    grid.xyz.data[3*129]=13.5;
    auto run=[&](double target){return precheck_projection(field,{},g,grid,1,target,128);};
    auto valid=run(1);
    check(valid.visible_nodes==n && valid.uv_windows==2 && valid.selected_nodes==64 &&
          valid.samples.size()==64 && !valid.failure,"wrong selection count");
    check(valid.samples[0].row==1 && valid.samples[0].column==129 &&
          valid.samples[0].exit_distance_um==.25,"failed nearest exit ranking");
    check(valid.samples[1].row==0 && valid.samples[1].column==129,"failed edge window");
    for (Id i=2;i<64;++i)
        check(valid.samples[i].row==0 && valid.samples[i].column==i-2 &&
              valid.samples[i].result.roots.at(0).xyz_um[0]==12,"unstable tie or wrong root");
    check(valid.tolerance_um==.002 && std::abs(valid.radius_um-2*std::sqrt(29.))<1e-10,
          "incorrect radius or tolerance");
    auto failed=run(3);
    check(failed.failure==0 && failed.samples.size()==8 && failed.samples[0].result.status=="ABSENT",
          "missing rejection witness or wrong batch size");
    Array support{field.shape,std::vector<double>(12,0)};
    auto blocked=precheck_projection(field,support,g,grid,1,1);
    check(blocked.failure==0 && blocked.samples[0].result.status=="UNSUPPORTED","unsupported root");
    reject([&]{precheck_projection(field,{},g,grid,1,1,32);});
    reject([&]{precheck_projection(field,{},g,grid,1,1,128,[]{return true;});});
    std::fill(grid.mask.data.begin(),grid.mask.data.end(),0);
    check(run(1).selected_nodes==0,"invisible samples were queried");
    grid.mask.data[0]=1;
    grid.normals.data[0]=0;
    reject([&]{run(1);});
}

void tiles() {
    std::vector<TileRegion> regions;
    for (Id i=0;i<32;++i)
        regions.push_back({{{100-2.*i,-2,1},{1,4,2}}, {2,2,3}, i%2?-1:1});
    WindingQueryIndex index(regions);
    auto hit=index.query_box({96,-1,3},{96,0,3});
    check(hit==std::vector<Id>{2,3},"lost shared grid endpoint");
    check(index.query_box({96+5e-10,1,3},{96+5e-10,2,3})==hit,"wrong box tolerance");
    check(index.query_box({96,0,3.1},{96,1,4}).empty(),"axis order error");
    check(index.query_box({96,nan_value,1},{96,0,1}).empty(),"nonfinite query");
    reject([&]{index.query_box({2,1,1},{1,1,1});});
    const std::array<Vec,3> points{Vec{95,1,2},Vec{99,1,2},Vec{nan_value,-100,1}};
    std::vector<Id> loads;
    auto read=[&](Id i) {
        loads.push_back(i);
        Array a{{2,2,3},std::vector<double>(12,.75)},v{{2,2,3,3},std::vector<double>(36,.5)};
        return TilePayload{a,v,a,v,a,v};
    };
    auto results=index.query_points(points,read);
    check(loads==std::vector<Id>{1,2,3} && results.size()==3,"query should use finite point envelope");
    for (const auto& r:results) {
        double sign=regions[r.index].sign;
        check(r.data.phase.data.at(0)==sign*.75 && r.data.normal_xyz.data.at(3)==sign*.5 &&
              r.data.gradient_xyz.data.at(35)==sign*.5,"wrong tile synchronization");
        check(r.data.probability.data.at(0)==.75 && r.data.embedding.data.at(3)==.5 &&
              r.data.feather.data.at(11)==.75,"unsigned channels changed");
    }
    check(index.query_points({},read).empty() && loads.size()==3,"empty envelope triggered reads");
    check(index.query_points(std::span(points).last(1),read).empty(),"nonfinite point touched a tile");
    reject([&]{index.query_points(points,[](Id){return TilePayload{};});});
    regions[0].sign=0;
    reject([&]{WindingQueryIndex invalid(regions);});
}
} // namespace

int main() {
    try { intervals(); precheck(); tiles(); }
    catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
