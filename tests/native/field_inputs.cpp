#include "wf/afv.hpp"
#include "wf/arrays.hpp"
#include "wf/consensus.hpp"
#include "wf/field_inputs.hpp"
#include "wf/pipeline.hpp"
#include "wf/product_inputs.hpp"
#include "wf/session.hpp"
#include "wf/split_afv.hpp"

#include <algorithm>
#include <cfenv>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <zlib.h>

namespace {
using namespace wf::flow;
using namespace wf::flow::field_inputs;
using wf::PhysicalGrid;
namespace fs=std::filesystem;
using Object=Json::Object;

void expect(bool ok) { if (!ok) throw std::runtime_error("incorrect field input result"); }
template<class F> void reject(F f) {
    try { f(); } catch (const std::exception&) { return; }
    throw std::runtime_error("invalid field input accepted");
}
void write(const Path& file,const std::string& data) {
    std::ofstream out(file,std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<data;
}

void grids() {
    expect(declared_float64(1ULL<<54)==0x1p54);
    expect(declared_float64(INT64_MIN)==-0x1p63);
    expect(declared_float64(.25f)==.25);
    reject([] { declared_float64((1ULL<<54)+1); });
    reject([] { declared_float64(-9007199254740993LL); });
    reject([] { declared_float64(INFINITY); });
    if (std::numeric_limits<long double>::digits>53)
        reject([] { declared_float64(std::nextafter(1.L,2.L)); });
    const Vec spacing{1,2,3};
    Vec hi{4,6,6};
    for (int i=0;i<4;++i) hi[0]=std::nextafter(hi[0],INFINITY);
    const Shape shape{2,3,4};
    expect(grid_shape({},hi,spacing)==shape && grid_shape({},hi,spacing,shape)==shape);
    hi[0]=std::nextafter(hi[0],INFINITY);
    expect(grid_shape({},hi,spacing)==Shape{2,3,5});
    reject([&] { grid_shape({},hi,spacing,shape); });
    reject([&] { grid_shape({},hi,{0,2,3}); });
    PhysicalGrid grid{shape,{10,20,30},spacing};
    auto coarse=endpoint_grid(grid,2.5);
    expect(coarse.shape==Shape{3,3,3} && high_xyz(coarse)==high_xyz(grid));
    expect(high_xyz(grid)==Vec{13,24,33});
    reject([&] { endpoint_grid(grid,0); });
}

void probability() {
    const PhysicalGrid g{{2,2,2},{},{1,1,1}},centre{{1,1,1},{.5,.5,.5},{1,1,1}};
    const Array p{{2,2,2},{0,0,0,0,1,1,1,1}},one{{2,2,2},std::vector<double>(8,1)};
    expect(sample_surface_probability(p,g,centre,.5).data[0]==.25);
    reject([&] { sample_surface_probability(p,g,g,2); });
    const SurfaceTile tiles[]={{p,g,&one},{one,g,&one}};
    expect(sample_surface_probability(tiles,centre).data[0]==.75);
    reject([&] { sample_surface_probability(tiles,{{1,1,1},{2,0,0},{1,1,1}}); });
    auto coarse=centre;
    coarse.spacing={2,2,2};
    expect(sample_surface_probability(tiles,coarse).data[0]==.75);
    const VolumeChannel phase{p,g,"X"},surface{one,g,"X"};
    const Array zero{{2,2,2},std::vector<double>(8,0)};
    const VolumeChannel normals[]={{zero,g,"X"},{zero,g,"X"},{one,g,"X"}};
    const VolumeChannel emb[]={surface,phase};
    auto tile=tiles_from_volume_sources(g,surface,phase,normals,emb);
    expect(tile.phase.data==p.data && tile.probability.data==one.data && tile.feather.data==one.data);
    expect(tile.gradient_xyz.data.at(2)==1 && tile.normal_xyz.data.at(2)==1);
    expect(tile.embedding.data.at(0)==1 && std::abs(tile.embedding.data.at(9)-std::sqrt(.5))<1e-6);
    reject([&] { tiles_from_volume_sources(g,{one,g,"Y"},phase,normals); });
    const SurfaceTile natural[]={{p,g}};
    expect(sample_surface_probability(natural,g).data==p.data);
}

void audit(const Path& dir) {
    const auto line=dir/"line.json";
    write(line,R"({"control_points":[{"x":1,"y":2,"z":3},{"x":3,"y":4,"z":5}]})");
    auto dataset=parse_json(R"({"frame":"A","orientation":{"centerline":{"frame":"A","path":"line.json","sha256":")"+
        file_hash(line)+R"("}}})");
    expect(load_centerline_points(dataset,dir)==std::vector<Vec>{{1,2,3},{3,4,5}});
    expect(load_centerline_points(parse_json("{}"),dir).empty());
    write(line,"{}");
    reject([&] { load_centerline_points(dataset,dir); });
    auto afv=wf::sha256("afv"),split=wf::sha256("split");
    const std::uint64_t direct[]={9,2,2};
    auto descriptor=write_fibre_fit(dir/"parent.json",afv,split,direct);
    const Path parents[]={dir/"metadata.json"};
    write(parents[0],Json(Object{{"fibre_fit",descriptor}}).dump());
    const std::uint64_t more[]={3,9007199254740993ULL};
    auto fit=write_fibre_fit(dir/"fit.json",afv,split,more,parents);
    write(dir/"sub.json",Json(Object{{"fibre_fit",fit}}).dump());
    const auto evidence=read_fibre_fit(dir/"sub.json");
    expect(evidence && evidence->ids==std::vector<std::uint64_t>{2,3,9,9007199254740993ULL});
    expect(evidence->audit.at("parent_metadata_sha256").array().front().str()==file_hash(parents[0]));
    reject([&] { write_fibre_fit(dir/"fit.json",afv,split,more); });
    reject([&] { write_fibre_fit(dir/"other",afv,afv,more,parents); });
    write(dir/"parent.json","{}");
    reject([&] { write_fibre_fit(dir/"other",afv,split,more,parents); });
    expect(!fs::exists(dir/"other"));
}

void presence(const Path& dir,bool compressed) {
    const auto root=dir/(compressed?"compressed":"raw");
    fs::create_directories(root/"0/0");
    const auto block=root/"0/0/0",manifest=root/"presence.json",meta=root/".zarray";
    std::string content="12345678";
    if (compressed) {
        std::string bytes(100,'\0');
        uLongf n=bytes.size();
        expect(compress(reinterpret_cast<Bytef*>(bytes.data()),&n,
                        reinterpret_cast<const Bytef*>(content.data()),content.size())==Z_OK);
        content=bytes.substr(0,n);
    }
    write(block,content);
    write(meta,std::string(R"({"shape":[2,2,5],"chunks":[2,2,2],"zarr_format":2,"dtype":"|u1",
        "fill_value":0,"order":"C","dimension_separator":"/","filters":null,"compressor":)")+
        (compressed?R"({"id":"zlib"})":"null")+"}");
    write(manifest,R"({"schema":"winding-presence-v1","shape_zyx":[2,2,5],"metadata_sha256":")"+file_hash(meta)+
        R"(","coverage_zyx":[[[0,0,0],[2,2,4]]],"chunks":{"0/0/0":")"+file_hash(block)+R"("}})");
    const auto hash=file_hash(manifest);
    auto run=[&] { return read_presence(root,manifest,hash,{0,0,1},{2,2,4}); };
    const auto crop=run();
    expect(crop.values.data==std::vector<double>{50,0,0,52,0,0,54,0,0,56,0,0});
    expect(crop.receipts.at(fs::canonical(root)/"0/0/1")==
        wf::sha256("Zarr-v2-implicit-zero:"+hash+":"+file_hash(meta)+":0/0/1"));
    reject([&] { read_presence(root,manifest,hash,{0,0,3},{2,2,5}); });
    write(root/"0/0/1","00000000");
    reject(run);
    fs::remove(root/"0/0/1");
    fs::create_symlink("missing",root/"0/0/1");
    reject(run);
    fs::remove(root/"0/0/1");
    write(block,"broken");
    reject(run);
    write(block,content);
    write(meta,"{}");
    reject(run);
}

void archive(const Path& dir) {
    Quadratic q{4,{}};
    auto& c=q.rows;
    c.nodes={{4},{0,2,1,3},"<i8"};
    c.indptr={{3},{0,2,4},"<i8"};
    c.coefficients={{4},{1,-1,1,-1}};
    c.weights={{2},{2,3}};
    c.targets={{2},{0,1}};
    c.groups={{2},{-1,0},"<i8"};
    const auto digest=quadratic_digest(q);
    expect(digest=="949eb80c0cb857a420d86d283d4f9fab6db9e443c532681947e5da4c84601533");
    const auto file=dir/"q.npz";
    save_quadratic(file,q);
    expect(quadratic_digest(load_quadratic(file))==digest);
    reject([&] { save_quadratic(file,q); });
    c.indptr.data[1]=5;
    reject([&] { save_quadratic(dir/"invalid.npz",q); });
    expect(!fs::exists(dir/"invalid.npz"));
    c.indptr={};
    c.nodes.shape=c.coefficients.shape={2,2};
    c.nodes.data[1]=0;
    const auto stencil=dir/"stencils.npz";
    save_stencils(stencil,{1,2,2},c);
    expect(load_stencils(stencil,{1,2,2}).nodes.data==c.nodes.data);
    reject([&] { load_stencils(stencil,{2,1,2}); });
    reject([&] { save_stencils(stencil,{1,2,2},c); });
    reject([&] { load_quadratic(stencil); });
    c.nodes.data[0]=4;
    reject([&] { save_stencils(dir/"invalid.npz",{1,2,2},c); });
    expect(!fs::exists(dir/"invalid.npz"));
}
void direct() {
    const PhysicalGrid grid{{2,3,4},{},{1,1,1}};
    const Vec a[]={{.25,0,0},{1,0,0},{3,2,1}},b[]={{.5,0,0},{1,0,0},{0,0,0}};
    const double w[]={.125,2,1},targets[]={.5};
    const std::int64_t g[]={29,7,-1};
    check_pair_resolution(a,b,std::array{false,true,false});
    reject([&] { check_pair_resolution(a,b,std::array{false,true,true}); });
    reject([&] { check_pair_resolution(a,b,std::array{false}); });
    reject([&] { check_pair_resolution(a,{},std::array{false,true,false}); });
    const auto pairs=pair_stencils(grid,a,b,w,targets);
    auto canonical=canonical_rows(grid.shape,pairs);
    expect(pairs.coefficients.data[0]==.75 && canonical.coefficients.data[0]==.25);
    expect(canonical.coefficients.data[4]==-.25 && canonical.coefficients.data[8]==0);
    const auto difference=quadratic_rows(grid.shape,pairs);
    const int mode=std::fegetround();
    expect(mode!=-1 && !std::fesetround(FE_UPWARD));
    reject([&] { pair_stencils(grid,a,b); });
    reject([&] { canonical_rows(grid.shape,pairs); });
    reject([&] { quadratic_rows(grid.shape,pairs); });
    reject([&] { check_pair_resolution(a,b,std::array{false,true,false}); });
    reject([&] { concat_stencil_constraints(std::array{StencilBlock{grid.shape,&pairs}}); });
    reject([&] { with_targets(difference,w); });
    expect(!std::fesetround(mode));
    expect(difference.rows.indptr.data==wf::Vector{0,2,2,4});
    expect(difference.rows.nodes.data==wf::Vector{0,1,0,23});
    expect(difference.rows.targets.data==wf::Vector{.5,.5,.5});
    const auto matrix=sample_matrix(grid,a);
    expect(matrix.rows.nodes.data==wf::Vector{0,1,1,23});
    expect(matrix.rows.coefficients.data==wf::Vector{.75,.25,1,1});
    const auto samples=consensus_stencils(grid,a,g,w,targets);
    expect(samples.groups.data==wf::Vector{29,7,-1});
    expect(samples.weights.data==wf::Vector{.0625,1,.5});
    const auto q=quadratic_rows(grid.shape,samples);
    expect(q.rows.groups.data==wf::Vector{1,0,-1});
    const auto stack=combine_constraints(std::array{q,difference,q});
    expect(stack && stack->rows.groups.data==wf::Vector{1,0,-1,-1,-1,-1,3,2,-1});
    expect(!combine_constraints({}));
    const StencilBlock grouped{grid.shape,&samples},plain{grid.shape,&pairs},none{};
    expect(!concat_stencil_constraints(std::array{none}));
    auto one=concat_stencil_constraints(std::array{none,grouped});
    expect(one && one->groups.data==samples.groups.data);
    auto joined=concat_stencil_constraints(std::array{grouped,none,plain,grouped});
    expect(joined && joined->groups.data==stack->rows.groups.data);
    expect(joined->nodes.shape==std::vector<std::size_t>{9,16});
    expect(joined->nodes.data[15]==0 && joined->coefficients.data[15]==0);
    expect(joined->coefficients.data[48]==.75 && joined->coefficients.data[56]==-.5);
    expect(quadratic_digest(quadratic_rows(grid.shape,*joined))==quadratic_digest(*stack));
    reject([&] { concat_stencil_constraints(std::array{plain,StencilBlock{{4,3,2},&samples}}); });
    auto revised=with_targets(q,targets);
    expect(revised.rows.targets.data==wf::Vector{.5,.5,.5} && q.rows.targets.data==wf::Vector{0,0,0});
    auto moved=with_targets(std::move(revised),w);
    expect(moved.rows.targets.data==wf::Vector{.125,2,1});
    reject([&] { with_targets(q,{}); });
    reject([&] { with_targets(q,std::array{1.,2.}); });
    reject([&] { with_targets(q,std::array{0.,1.,std::numeric_limits<double>::infinity()}); });
    const auto empty=quadratic_rows(grid.shape,pair_stencils(grid,{},{}));
    expect(empty.rows.indptr.data==wf::Vector{0} && empty.columns==24);
    auto bad=q;
    bad.columns=25;
    reject([&] { combine_constraints(std::array{q,bad}); });
    reject([&] { pair_stencils(grid,a,{}); });
    reject([&] { pair_stencils(grid,a,b,w,std::array{1.,2.}); });
    reject([&] { pair_stencils(grid,a,b,std::array{-1.}); });
    reject([&] { consensus_stencils(grid,a,g,std::array{1.},std::array<double,1>{INFINITY}); });
    reject([&] { consensus_stencils(grid,a,g,{}); });
    reject([&] { consensus_stencils(grid,a,g,std::array{-1.},std::array{-1.}); });
    reject([&] { consensus_stencils(grid,a,std::array<std::int64_t,3>{0,-2,0},w); });
    reject([&] { consensus_stencils(grid,a,std::array<std::int64_t,3>{0,9007199254740993LL,0},w); });
    std::array<bool,24> mask;
    mask.fill(true);
    mask[2]=false;
    expect(pair_stencils(grid,a,b,{}, {},mask).weights.data.size()==3);
    mask[1]=false;
    reject([&] { pair_stencils(grid,a,b,{}, {},mask); });
    reject([&] { sample_matrix(grid,a,mask); });
    const Vec near[]={{0x1p-60,0,0}},nearer[]={{0x1p-61,0,0}};
    reject([&] { pair_stencils(grid,near,nearer); });
    auto repeated=samples;
    repeated.nodes.data[0]=repeated.nodes.data[1]=repeated.nodes.data[2]=0;
    repeated.coefficients.data[0]=0x1p54;
    repeated.coefficients.data[1]=1;
    repeated.coefficients.data[2]=-0x1p54;
    expect(canonical_rows(grid.shape,repeated).coefficients.data[0]==1);
    repeated.coefficients.data[2]=0;
    reject([&] { canonical_rows(grid.shape,repeated); });
    reject([&] { quadratic_rows(grid.shape,repeated); });
    reject([&] { concat_stencil_constraints(std::array{StencilBlock{grid.shape,&repeated}}); });

    const std::array<wf::Row,3> rows{{{0,0,{{0,1}}},{0,0,{{1,1}}},{1,1,{{2,1}}}}};
    const wf::ConsensusOperator op(3,rows,std::array<std::int64_t,3>{17,17,-1});
    const wf::Vector field{2,6,10};
    expect(op.residual(field,wf::Vector{1,3,0})==wf::Vector{-3,1,9});
    expect(op.residual(field)==wf::Vector{2,6,9});
    reject([&] { op.residual(field,wf::Vector{1,2}); });
    reject([&] { op.residual(field,wf::Vector{1,-1,2}); });
    reject([&] { op.residual(field,wf::Vector{1,NAN,2}); });
}

// The installed Core test supplies physical endpoints and a synthetic AFV recipe.
// Read the original and folded members separately to catch lost slot identity.
void exchange(const Path& dir) {
    const PhysicalGrid grid{{4,5,7},{10,-2,4},{1,2,.5}};
    auto data=[&](const std::string& name) { return load_array(dir/(name+".npy")); };
    auto points=[&](const std::string& name) {
        const auto p=data(name);
        expect(p.shape.size()==2 && p.shape[1]==3);
        std::vector<Vec> result(p.shape[0]);
        for (std::size_t i=0;i<result.size();++i)
            std::copy_n(p.data.begin()+3*i,3,result[i].begin());
        return result;
    };
    const auto spline=points("spline");
    auto save_points=[&](const std::string& name,const auto& sequences) {
        Array coords,offsets{{},{0}};
        for (const auto& segment:sequences) {
            for (auto p:segment) coords.data.insert(coords.data.end(),p.begin(),p.end());
            offsets.data.push_back(coords.data.size()/3);
        }
        coords.shape={coords.data.size()/3,3};
        offsets.shape={offsets.data.size()};
        save_array(dir/(name+".npy"),coords);
        save_array(dir/(name+"-offsets.npy"),offsets,"<i8");
    };
    for (auto pitch:{.125,1.,172.8}) {
        const auto key=std::to_string(int(pitch));
        Vec low{.1,-.2,.3},high{2,3,4};
        save_points("segments"+key,spline_samples(spline,low,high,pitch));
        save_points("short"+key,spline_pairs(spline,low,high,pitch));
    }
    for (auto scale:{1.,.00864}) {
        const auto arc=curve_arclength(spline,scale);
        save_array(dir/(scale==1?"arc.npy":"arc-mm.npy"),{{arc.size()},arc});
    }
    const auto source=points("trace");
    const auto support=data("support");
    std::array<bool,210> mask;
    expect(support.data.size()==mask.size());
    std::copy(support.data.begin(),support.data.end(),mask.begin());
    std::vector<std::span<const Vec>> pieces;
    for (auto [lo,hi]:supported_pieces(source,{5,6,7},mask))
        pieces.push_back(std::span(source).subspan(lo,hi-lo));
    save_points("pieces",pieces);
    const auto catalog_root=dir/"historical";
    const LongPairs catalog(catalog_root,grid,file_hash(catalog_root/"PAIRS.json"));
    const auto pair_ids=catalog.candidates({0,0,0},grid.shape);
    save_points("long",catalog.read(pair_ids));
    const auto a=points("a"),b=points("b");
    const auto labels=data("groups");
    const std::vector<std::int64_t> groups(labels.data.begin(),labels.data.end());
    const auto weights=data("weights"),targets=data("targets"),lengths=data("lengths");
    const auto empty=data("empty");
    std::array<bool,257> flags;
    expect(empty.data.size()==flags.size());
    std::copy(empty.data.begin(),empty.data.end(),flags.begin());
    check_pair_resolution(a,b,flags);
    flags[1]=true;
    reject([&] { check_pair_resolution(a,b,flags); });
    const auto pairs=pair_stencils(grid,a,b,weights.data,targets.data);
    const auto samples=consensus_stencils(grid,a,groups,lengths.data,weights.data);
    save_quadratic(dir/"matrix.npz",sample_matrix(grid,a));
    export_afv(dir/"recipe.json",dir/"export");
    const auto afv=dir/"export"/"fibres.afv";
    const Geometry geometry{grid.origin,grid.spacing};
    AfvOptions options;
    options.lags_um={1,2.25};
    options.long_weight=.75;
    const auto fibres=afv_constraints(afv,grid.shape,geometry,2,options);
    // Compare the direct, pre-filtered chain API with the physical samples
    // in the AFV. Keep the 64-bit IDs separate from double-valued positions.
    const auto curves=read_fibre_chains(afv,{},"all",2,42);
    expect(curves.size()==2 && curves.front().id==7 && curves.back().id==9007199254740993LL);
    Array endpoints;
    for (const auto& curve:curves) for (auto lag:options.lags_um)
        for (auto pair:chain_pairs(curve.points,lag)) for (auto p:pair)
            endpoints.data.insert(endpoints.data.end(),p.begin(),p.end());
    endpoints.shape={endpoints.data.size()/6,2,3};
    save_array(dir/"endpoints.npy",endpoints);
    auto compare=[&](std::string name,const Constraints& c) {
        save_stencils(dir/(name+".npz"),grid.shape,c);
        save_stencils(dir/(name+"-folded.npz"),grid.shape,canonical_rows(grid.shape,c));
        const auto historical=load_stencils(dir/(name+"-core.npz"),grid.shape);
        const auto q=quadratic_rows(grid.shape,c);
        if (quadratic_digest(quadratic_rows(grid.shape,historical))!=quadratic_digest(q))
            throw std::runtime_error(name+" CSR differs from the installed Core stencil");
        save_quadratic(dir/(name+"-csr.npz"),q);
        return q;
    };
    auto combined=combine_constraints(std::array{compare("pairs",pairs),compare("samples",samples),
                                                 compare("afv",fibres),compare("second",samples)});
    expect(combined.has_value());
    std::cout<<quadratic_digest(*combined)<<'\n';
    save_quadratic(dir/"combined.npz",*combined);
    const StencilBlock direct{grid.shape,&pairs},grouped{grid.shape,&samples},physical{grid.shape,&fibres};
    const auto slots=concat_stencil_constraints(std::array{direct,grouped,StencilBlock{},physical,grouped});
    expect(slots && quadratic_digest(quadratic_rows(grid.shape,*slots))==quadratic_digest(*combined));
    save_stencils(dir/"joined.npz",grid.shape,*slots);
    save_quadratic(dir/"revised.npz",with_targets(*combined,data("replacement").data));
    save_quadratic(dir/"scalar.npz",with_targets(*combined,std::array{-1.25}));
    const auto reference=load_quadratic(dir/"combined-core.npz");
    expect(quadratic_digest(reference)==quadratic_digest(*combined));
    auto& c=combined->rows;
    c.fixed=data("fixed");
    const Observations obs{data("target"),data("confidence"),data("mask")};
    SolveOptions options_cpu;
    options_cpu.rtol=1e-12;
    auto result=solve(obs,geometry,options_cpu,c);
    expect(result.converged && verify_field(obs,geometry,result.field,options_cpu,c).converged);
    save_array(dir/"solution.npy",result.field);
    std::vector<wf::Row> rows;
    for (std::size_t i=0;i<c.weights.data.size();++i) {
        wf::Row row{c.weights.data[i],c.targets.data[i],{}};
        for (std::size_t j=c.indptr.data[i];j<c.indptr.data[i+1];++j)
            row.terms.push_back({std::size_t(c.nodes.data[j]),c.coefficients.data[j]});
        rows.push_back(std::move(row));
    }
    const std::vector<std::int64_t> ids(c.groups.data.begin(),c.groups.data.end());
    const wf::ConsensusOperator op(combined->columns,rows,ids);
    const auto centers=data("centers");
    save_array(dir/"centered.npy",{{rows.size()},op.residual(result.field.data,centers.data)});
    save_array(dir/"residual.npy",{{rows.size()},op.residual(result.field.data)});
}
} // namespace

int main(int argc,char** argv) try {
    if (argc==3 && std::string(argv[1])=="--exchange") {
        exchange(argv[2]);
        return 0;
    }
    expect(argc==1);
    direct();
    grids();
    probability();
    auto tmp=(fs::temp_directory_path()/"wf-inputs-XXXXXX").string();
    expect(mkdtemp(tmp.data()));
    try {
        archive(tmp);
        audit(tmp);
        presence(tmp,false);
        presence(tmp,true);
    } catch (...) { fs::remove_all(tmp); throw; }
    fs::remove_all(tmp);
    std::cout<<"Field input checks passed\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
