#include "wf/coherence.hpp"
#include "wf/consensus.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>

namespace {
using namespace wf::flow;
using wf::NodePair;
using wf::Vector;
const CoherenceGrid grid{{{4,4,4},{0,0,0},{1,1,1}}};

void check(bool valid,const char* why) {
    if (!valid) throw std::runtime_error(why);
}
void close(double got,double want) {
    check(std::abs(got-want)<1e-12,"unexpected numerical value");
}
template<class F> void reject(F call) {
    try { call(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid observation accepted");
}

void sampling() {
    // Reference ranks from the historical PCG64 selection on 4,999,950,000 pairs.
    Vector s(100000);
    std::iota(s.begin(),s.end(),0.);
    const std::vector<NodePair> expected{{15549,80727},{37003,77099},{46715,53028},{52833,73729},
                                         {62635,90791},{63978,90711},{70910,75247},{71405,86354}};
    check(sample_arclength_pairs(s,9)==expected,"large pair population");
    s={0,.4,std::nextafter(.7,0.),.7,std::nextafter(.7,1.)};
    check(sample_arclength_pairs(s,7)==std::vector<NodePair>{{0,1},{0,2},{0,3},{0,4},{1,4}},
          "subtraction threshold");
    check(sample_arclength_pairs({},0).empty(),"empty input");
    reject([]{sample_arclength_pairs(Vector{0,2,1},0);});
    reject([]{sample_arclength_pairs(Vector{NAN},0);});
}

void fibre_tests() {
    const std::array fibres{FibreTrace{1,{{.1,1,1},{2.1,1,1}}}};
    const auto a=compile_fibres(fibres,grid,1);
    const auto b=compile_fibres(fibres,grid,1,.075);
    // Independent frozen values from coherence_pipeline.compile_fibres.
    check(a.audit.pair_rows==8 && a.audit.samples==15 && a.audit.segments==1,"sample counts");
    close(a.audit.pair_trace_normalization.trace_before,.708204081632653);
    close(a.audit.pair_trace_normalization.scale,1.6944268341882311);
    close(a.pair.trace(),1.2);
    close(a.consensus.trace(),.578265306122449);
    close(a.audit.a_xyz[2][0],.5285714285714286);
    close(a.audit.b_xyz[3][0],1.3857142857142857);
    Vector x(64);
    for (int i=0;i<64;++i) x[i]=i%4;
    auto energy=[&](const CoherenceRows& rows) {
        return wf::ConsensusOperator(rows.nodes,rows.rows,rows.groups).energy(x);
    };
    const double first=energy(a.consensus), second=energy(b.consensus);
    check(std::abs(first-second)<.01*second,"affine energy changed with pitch");

    const std::array cut{FibreTrace{1,{{.1,1,1},{1.1,1,1},{2.1,1,1}},{false,false,true}},
                         FibreTrace{7,{{1,1,1},{1,1,1}}},
                         FibreTrace{9,{{-1,1,1},{-2,1,1}}}};
    const auto clipped=compile_fibres(cut,grid,1);
    check(clipped.audit.max_sample_xyz[0]<=1.1 && clipped.audit.segments==1 &&
          clipped.audit.unusable_fibres==2 && clipped.audit.unsupported_input_points==2 &&
          clipped.audit.pair_fibre_ids==std::vector<std::uint64_t>{1},"incorrect break or audit");
    const std::array shortened{FibreTrace{3,{{.1,1,1},{.2,1,1}}}};
    const auto small=compile_fibres(shortened,grid,1);
    check(small.audit.trace_budget==0 && small.pair.trace()>0,"lost subcell pair");
    auto scaled=a.pair;
    close(match_trace(scaled,2.4).scale,2);
    close(scaled.trace(),2.4);
    reject([&]{ match_trace(scaled,-1); });
    close(scaled.trace(),2.4);
    reject([&]{ compile_fibres(fibres,grid,1,0); });
    reject([&]{ compile_fibres({},grid,1); });
}

void boundaries() {
    const std::array long_edge{FibreTrace{1,{{.1,1,1},{99.9,1,1}}}};
    CoherenceGrid g{{{3,3,111},{},{1,1,1}}};
    std::array<bool,999> supported;
    supported.fill(true);
    std::array<std::int64_t,999> chart{};
    for (int i=51;i<999;i+=111) {
        supported[i]=false;
        chart[i]=1;
    }
    g.support=supported;
    reject([&]{compile_fibres(long_edge,g,.001);});
    g.support={};
    g.charts=chart;
    reject([&]{compile_fibres(long_edge,g,.001);});
    const std::array mixed{FibreTrace{1,{{50.1,1,1},{50.4,1,1}}}};
    reject([&]{compile_fibres(mixed,g,1);});

    const Vec origin{52375.68,34888.32,12985.92};
    auto support=std::make_unique<bool[]>(32768);
    for (int i=0;i<32768;++i) support[i]=i%32!=30;
    CoherenceGrid translated{{{32,32,32},origin,{8.64,8.64,8.64}},{support.get(),32768}};
    std::vector<FibreTrace> fibres;
    for (int x : {31,25,30}) {
        FibreTrace f{std::uint64_t(x),{}};
        for (int y : {2,6})
            f.points_xyz.push_back({origin[0]+x*8.64,origin[1]+y*8.64,origin[2]+2*8.64});
        fibres.push_back(f);
    }
    const auto audit=compile_fibres(fibres,translated,.1,.2).audit;
    check(audit.fibre_ids==std::vector<std::uint64_t>{31,25} &&
          audit.unsupported_input_points==2 && audit.unusable_fibres==1,"translated support");
}

void separation() {
    SeparationRelation r{{.1,1,1},{2.1,1,1},.5,
        "prediction_geometry_not_physical_truth","declared_reference_prior_not_truth"};
    const auto lower=compile_separation({&r,1},grid,2);
    close(lower.rows[0].target,1);
    double result=0;
    for (auto [i,c] : lower.rows[0].terms) result+=c*(i%4);
    close(result,2);
    const std::array fibres{FibreTrace{1,{{.1,1,1},{2.1,1,1}}}};
    auto consensus=compile_fibres(fibres,grid,1).consensus;
    auto packed=coherence_constraints(consensus,lower);
    reject([&]{ coherence_constraints(lower,consensus); });
    consensus.groups.pop_back();
    reject([&]{ coherence_constraints(consensus,lower); });
    check(packed.indptr.shape[0]==16 && packed.lower_indptr.shape[0]==2,"CSR layout");
    packed.fixed={{4,4,4},Vector(64,NAN)};
    packed.fixed.data[0]=0;
    Observations o{{{4,4,4,3},Vector(192)},{{4,4,4},Vector(64,1)},{{4,4,4},Vector(64,1)}};
    SolveOptions options;
    options.method="relations";
    const auto field=solve(o,{},options,packed);
    check(field.converged && verify_field(o,{},field.field,options,packed).converged,"solver handoff");
    auto inverse=r;
    std::swap(inverse.a_xyz,inverse.b_xyz);
    reject([&]{ compile_separation(std::array{r,inverse},grid,2); });
    reject([&]{ compile_separation({&r,1},grid,0); });
    r.authority="unknown";
    reject([&]{ compile_separation({&r,1},grid,2); });
}
}

int main() {
    try {
        sampling();
        fibre_tests();
        boundaries();
        separation();
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
