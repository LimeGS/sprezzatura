#include "wf/topology.hpp"
#include "wf/arrays.hpp"
#include "wf/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
using namespace wf::flow;
using namespace wf::flow::topology;
using Index=std::size_t;
using Bytes=std::vector<std::uint8_t>;
namespace fs=std::filesystem;

void check(bool ok,const char* message) { if (!ok) throw std::runtime_error(message); }
template<class F> void reject(F fn) {
    try { fn(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid topology accepted");
}

void charts() {
    Array p{{3,5,7},std::vector<double>(105)},n{{3,5,7,3},std::vector<double>(315)};
    for (Index i=0;i<105;++i) {
        p.data[i]=(i%7==1 || i%7==5);
        n.data[i*3]=1;
    }
    const Vec h{.02,.02,.02};
    Array level{{3,3,3},std::vector<double>(27,.8)},axis{{3,3,3,3},std::vector<double>(81)};
    for (Index i=0;i<27;++i) axis.data[3*i]=1;
    auto exact=geometry_charts(level,axis,h);
    check(exact.chart_count==3 && exact.candidate_edges==60 && exact.cut_edges==98,
          "threshold midpoint lost a valid neighbour");
    auto a=geometry_charts(p,n,h);
    check(a.chart_count==2 && a.domains[3]==-1 && a.domains[1]==0 && a.domains[5]==1 &&
          a.eligible_nodes==30 && a.interpolation_halo_nodes==60,"layers joined or miscounted");
    for (auto& x:n.data) x=-x;
    check(a.domains==geometry_charts(p,n,h).domains,"director sign changed charts");
    check(geometry_charts(p,n,h,{},.02).chart_count==30,"patch boundary joined");
    Bytes support(105,1);
    support[1]=0;
    auto partial=geometry_charts(p,n,h,support);
    check(partial.unresolved_material_nodes==1 && partial.domains[1]==-1,"missing support ignored");
    std::fill(n.data.begin(),n.data.end(),0);
    auto empty=geometry_charts(p,n,h);
    check(!empty.chart_count && empty.unresolved_material_nodes==30,"zero normals accepted");
    std::vector<Label> labels{-1,INT64_MAX-1,-1,INT64_MAX,-1};
    auto halo=chart_domains({1,1,5},labels);
    check(halo==std::vector<Label>{INT64_MAX-1,INT64_MAX-1,-1,INT64_MAX,INT64_MAX},
          "competing interpolation domains joined");
    labels={-1,-1,7,-1,-1};
    check(chart_domains({1,1,5},labels)==std::vector<Label>{-1,7,7,7,-1},"halo propagated twice");
    n.shape.pop_back();
    reject([&]{geometry_charts(p,n,h);});
}

void curves() {
    const auto parts=split_segments(std::vector<Vec>(7),Bytes{1,1,0,1,1,1,1},
        std::vector<Label>{0,0,0,0,0,1,1},Bytes{0,0,0,0,1,0,0});
    check(parts==std::vector<Pair>{{0,2},{5,7}},"curve crossed break");
    for (Index count:{2,100}) {
        std::vector<Vec> points;
        for (Index i=0;i<count;++i) points.push_back({double(i)/(count-1),0,0});
        auto samples=sample_segment(points,1);
        check(samples.points.size()==8,"wrong curve sampling count");
        double moment=0,total=0;
        for (Index i=0;i<8;++i) {
            total+=samples.weights_mm[i];
            moment+=samples.weights_mm[i]*samples.points[i][0];
        }
        check(std::abs(moment-.5)<1e-14 && std::abs(total-1)<1e-14,"bad arc quadrature");
    }
    reject([]{sample_segment(std::vector<Vec>(2),1);});
    auto offsets=chart_offsets(std::vector<Transition>{{0,1,1},{1,2,1},{0,2,2},{5,6,-1}});
    check(offsets.at(0)==0 && offsets.at(2)==2 && offsets.at(5)==0 && offsets.at(6)==-1,
          "wrong independent chart gauge");
    reject([]{chart_offsets(std::vector<Transition>{{0,1,1},{1,2,1},{2,0,1}});});
}

void profiles() {
    std::vector<double> x(101),p(101);
    for (Index i=0;i<x.size();++i) x[i]=i*.01;
    p[30]=p[33]=1;
    auto run=[&]{return profile_relations(x,p);};
    check(run().ambiguous.size()==1 && run().accepted.empty(),"near faces resolved");
    p[33]=0;
    p[30]=std::nextafter(1.,2.);
    p[48]=p[49]=1;
    check(run().accepted==std::vector<Pair>{{30,48}} && run().roundoff_clipped==1,
          "plateau midpoint or roundoff changed");
    p[40]=NAN;
    check(run().accepted.empty() && run().ambiguous.size()==1,"unknown gap treated as air");
    p[30]=1.01;
    reject(run);
    p[30]=1;
    p[40]=0;
    p[20]=.9;
    p[21]=.85;
    p[22]=1;
    check(run().accepted.size()==1 && run().ambiguous.size()==1,"low prominence retained");
}

struct Fixture {
    Array p{{3,3,101},std::vector<double>(909)},n{{3,3,101,3},std::vector<double>(2727)},ref=p;
    Vec origin{10,20,30},spacing{1,1,1};
    Fixture() {
        for (Index i=0;i<909;++i) {
            const auto x=i%101;
            p.data[i]=(x>=30 && x<=32) || (x>=50 && x<=52);
            n.data[3*i]=1;
            ref.data[i]=x;
        }
    }
};

void inventory() {
    Fixture f;
    auto run=[&](const Array* r,Mask m={},std::optional<double> pitch={}) {
        return build_transversal_inventory(f.p,f.n,f.origin,f.spacing,.0096,r,5,7,m,pitch);
    };
    for (int sign:{1,-1}) {
        for (auto& v:f.ref.data) v=sign*std::abs(v);
        const auto result=run(&f.ref);
        check(result.sampled_profiles==5 && result.relations.size()==5,"missing profile relations");
        std::vector<Index> ids;
        for (const auto& row:result.relations) {
            ids.push_back(row.source_profile_node);
            check(std::abs(row.physical_gap_mm-.192)<1e-12 &&
                  sign*(row.b_xyz[0]-row.a_xyz[0])>0,"incorrect reference order or units");
        }
        check(ids==std::vector<Index>{536,557,759,860,859},"historical random selection changed");
    }
    check(run(nullptr).unresolved_order==5,"invented order without a reference");
    Bytes support(909,1);
    for (Index i=0;i<909;++i) if (i%101>=40 && i%101<=42) support[i]=0;
    check(run(&f.ref,support).ambiguous_profiles==5,"unknown support accepted");
    reject([&]{run(&f.ref,{},0);});
    for (double v:std::array<double,2>{0,NAN}) {
        std::fill(f.ref.data.begin(),f.ref.data.end(),v);
        check(run(&f.ref).unresolved_order==5,"unresolved reference used for ordering");
    }
    f.p.data[0]=1.1;
    reject([&]{run(nullptr);});
}

void cli(const Path& dir) {
    Fixture f;
    save_array(dir/"p.npy",f.p);
    save_array(dir/"n.npy",f.n);
    save_array(dir/"ref.npy",f.ref);
    auto cfg=dir/"recipe.json",out=dir/"out";
    std::ofstream(cfg)<<R"({"schema":"sprezzatura-field-topology-v1",
        "probability":"p.npy","directors":"n.npy","reference":"ref.npy",
        "origin_xyz":[10,20,30],"spacing_xyz":[1,1,1],"voxel_mm":0.01,
        "seed":7,"max_profiles":5,"profile_step_mm":0.01})";
    auto report=parse_json(field_topology(cfg,out));
    check(report.dump()==read_json(out/"TOPOLOGY.json").dump() &&
          !report.at("physical_acceptance").boolean(),"invalid topology report");
    const auto& rows=report.at("transversals").at("relations").array();
    check(rows.size()==5 && std::abs(rows.front().at("physical_gap_mm").number()-.2)<1e-12,
          "explicit pitch ignored");
    check(load_array(out/"charts.npy").shape==f.p.shape,"wrong chart file shape");
    reject([&]{field_topology(cfg,out);});
}
} // namespace

int main() try {
    charts();
    curves();
    profiles();
    inventory();
    auto path=(fs::temp_directory_path()/"wf-topology-XXXXXX").string();
    check(mkdtemp(path.data()),"cannot create topology fixture");
    try { cli(path); } catch (...) { fs::remove_all(path); throw; }
    fs::remove_all(path);
    std::cout<<"Native chart, profile and segment checks passed\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
