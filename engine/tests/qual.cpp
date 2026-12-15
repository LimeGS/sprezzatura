#include "wf/qual.hpp"
#include "../../engine/src/workflow/qual_pages.hpp"
#include "wf/arrays.hpp"
#include "../../engine/src/workflow/qual_storage.hpp"
#include "wf/pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace {
using namespace wf::flow;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Callable>
void rejects(Callable action) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid Qual arguments accepted");
}

const Geometry geo{{1.,2.,3.}, {1.,1.5,2.}};
const Geometry coarse{{5.,8.,15.}, {4.,6.,8.}};
const Shape crop{13,6,6};

double sq(double x) { return x*x; }

Array fixture(std::size_t z, std::size_t y, std::size_t x) {
    return {{2,z,y,x}, std::vector<double>(2*z*y*x), "<f4"};
}

void check_rows(const QualResult& q, std::size_t rows, Shape shape, const Geometry& field) {
    check(q.weights.shape == std::vector<std::size_t>{rows}, "Qual weight shape");
    check(q.nodes.shape == std::vector<std::size_t>{rows,16}, "Qual node shape");
    check(q.nodes.dtype == "<i8" && q.nodes.shape == q.coefficients.shape,
          "Qual constraint descriptors");
    check(q.nodes.data.size() == rows*16 && q.coefficients.data.size() == rows*16 &&
          q.weights.data.size() == rows, "Qual constraint buffer lengths");
    for (std::size_t i = 0; i < rows; ++i) {
        check(q.weights.data[i] == 2.5, "Qual row weight");
        Vec delta{};
        double partition[2]{};
        for (int j = 0; j < 16; ++j) {
            const auto k = i*16+j;
            const double node = q.nodes.data[k];
            check(node >= 0 && node < shape[0]*shape[1]*shape[2] && node == std::trunc(node),
                  "Qual stencil node");
            const auto w = q.coefficients.data[k];
            check(j < 8 ? w >= 0 : w <= 0, "Qual corner sign");
            partition[j/8] += w;
            auto idx = static_cast<std::size_t>(node);
            for (int d = 0; d < 3; ++d) {
                const auto n = shape[2-d];
                delta[d] += w * (idx%n) * field.spacing[d];
                idx /= n;
            }
        }
        check(partition[0] == 1 && partition[1] == -1, "Qual exact constant nullspace");
        const double length = std::hypot(delta[0],delta[1],delta[2]);
        const auto step = *std::min_element(field.spacing.begin(), field.spacing.end());
        check(length > 0 && length <= step+1.e-11, "Qual physical sampling step");
    }
}

void check_rows(const QualResult& q, std::size_t rows, const Array& p) {
    check_rows(q, rows, {p.shape[1],p.shape[2],p.shape[3]}, geo);
}

Array straight_probability() {
    auto p = fixture(64,32,32);
    for (int i = 0; i < 64*32*32; ++i)
        p.data[i] = std::exp(-(sq(i%32-14.5)+sq(i/32%32-14.5))/10.);
    return p;
}

void straight() {
    // A single z-directed fibre. Each trilinear sample is centred in X and Y.
    // All seed, curve and row counts use a frozen reference run.
    const auto p = straight_probability();
    const auto q = qual_constraints(p, geo, 2.5);
    check(q.seeds == 15 && q.curves == 1, "straight fibre coverage");
    check_rows(q, 152, p);
    check(q.nodes.data[0] == 1486 && q.nodes.data.back() == 63983, "ZYX cell centres");
    for (int k = 0; k < 8; ++k) check(q.coefficients.data[k] == .125, "initial midpoint");
    double chord = 0;
    for (std::size_t i = 0; i < q.nodes.data.size(); ++i) {
        const auto node = static_cast<std::size_t>(q.nodes.data[i]);
        check(node%32 >= 14 && node%32 <= 15 && node/32%32 >= 14 && node/32%32 <= 15,
              "straight fibre drift");
        chord -= q.coefficients.data[i] * (node/1024);
    }
    check(std::abs(chord-60) < 1.e-10, "straight fibre support");

    // A factor-four smaller field must still receive the original fibre.
    // Its physical centre (15.5,23.75) maps to (2.625,2.625) on the field.
    const auto r = qual_constraints(p, geo, crop, coarse, 2.5);
    check(r.seeds == q.seeds && r.curves == q.curves, "trace changed at solver resolution");
    check_rows(r, 32, crop, coarse);
    check(r.nodes.data.front() == 14 && r.nodes.data.back() == 453, "clipped field extent");
    double previous = 0;
    for (std::size_t i = 0; i < r.nodes.data.size(); i+=8) {
        Vec xyz{};
        for (int k=0; k<8; ++k) {
            auto node = static_cast<std::size_t>(r.nodes.data[i+k]);
            const double w = std::abs(r.coefficients.data[i+k]);
            for (int d=0; d<3; ++d) {
                xyz[d] += w*(node%crop[2-d]);
                node /= crop[2-d];
            }
        }
        check(std::abs(xyz[0]-2.625)<1e-12 && std::abs(xyz[1]-2.625)<1e-12,
              "Qual field centre drifted during transfer");
        check(i%16 ? xyz[2]>previous : xyz[2]==previous, "Qual field endpoints disconnected");
        previous = xyz[2];
    }
    check(previous == 12, "Qual field must include the upper boundary");
    const auto outside = qual_constraints(p, geo, {16,12,3}, {{1,2,3},{.8,3,8}}, 2.5);
    check(outside.seeds == 15 && outside.curves == 1, "field crop altered original seeds");
    check_rows(outside, 0, {16,12,3}, {{1,2,3},{.8,3,8}});
    // An extreme anisotropy would exceed the explicit row budget.
    auto stretched = geo;
    stretched.spacing[2] = 1.e9;
    try {
        qual_constraints(p, stretched);
        throw std::runtime_error("Qual oversized interpolation accepted");
    } catch (const std::length_error&) {}
}

void crossing() {
    // Odd extents keep a fringe outside the complete pooling cells.
    auto p = fixture(65,33,35);
    constexpr int cells = 65*33*35;
    for (int i = 0; i < cells; ++i) {
        const int z = i/(33*35), y = i/35%33, x = i%35;
        p.data[i] = std::exp(-(sq(y-14.5+2*std::sin(.1*z))+sq(x-14.5+z*.07))/10.);
        p.data[cells+i] = std::exp(-(sq(z-34.2-.1*x)+sq(y-18.5))/10.);
    }
    const auto q = qual_constraints(p, geo, 2.5, 2);
    check(q.seeds == 45 && q.curves == 2, "two-family curved traces");
    check_rows(q, 184, p);
    check(q.nodes.data[0] == 2814 && q.nodes.data.back() == 44586, "curve endpoints");
    check(std::abs(q.coefficients.data[0]-.41827561) < 1.e-7, "curved stencil");
    const auto again = qual_constraints(p, geo, {65,33,35}, geo, 2.5, 2);
    check(q.coefficients.data == again.coefficients.data && q.nodes.data == again.nodes.data,
          "deterministic global seed order");

    // Frozen NumPy/CLI results for a non-integer phase shift and pitch.
    const Shape dims{21,6,6};
    const Geometry shifted{{7.12,14.1,18.7},{2.8,4.1,4.7}};
    const auto r = qual_constraints(p, geo, dims, shifted, 2.5);
    check_rows(r, 68, dims, shifted);
    check(r.seeds == 45 && r.curves == 2 && r.nodes.data.front() == 8 &&
          r.nodes.data.back() == 497, "curved fibre transfer");
    check(std::abs(r.coefficients.data.front()-.027551383078996072)<1e-12,
          "fractional field origin");

    for (int c=0; c<2; ++c)
        std::fill_n(p.data.begin()+c*cells+30*33*35, 5*33*35, 0.);
    const auto interrupted = qual_constraints(p, geo, dims, shifted, 2.5);
    check_rows(interrupted, 62, dims, shifted);
    check(interrupted.seeds == 41 && interrupted.curves == 3 &&
          interrupted.nodes.data.front() == 410 && interrupted.nodes.data.back() == 497,
          "masked native fibre split");
}

void factor_four() {
    auto p = fixture(128,48,48);
    for (int i = 0; i < 128*48*48; ++i)
        p.data[i] = std::exp(-(sq(i%48-17.5)+sq(i/48%48-17.5))/40.);
    const auto q = qual_constraints(p, geo, 2.5, 4);
    check(q.seeds == 15 && q.curves == 1, "quarter-resolution trace");
    check_rows(q, 266, p);
    check(q.nodes.data[0] == 7745, "factor-four centre offset");
    const auto r = qual_constraints(p, geo, crop, coarse, 2.5, 4);
    check_rows(r, 31, crop, coarse);
    check(r.nodes.data.front() == 21 && r.nodes.data.back() == 460 &&
          r.coefficients.data.front() == .390625, "factor-four solver transfer");
}

// Frozen reference from bounded_qual.QualFields with 32/16-cell tiles,
// native global tracing and finish_curves. Each curved fibre crosses
// pooling and tensor boundaries and leaves an incomplete native fringe.
void long_fibre(int factor, int axis, int family, std::size_t seeds,
                std::size_t rows, Vec expected_sum) {
    const auto side = std::size_t(10*factor-1);
    Shape shape{side,side,side};
    shape[axis] = 162*factor-1;
    auto input = fixture(shape[0],shape[1],shape[2]);
    const auto cells = input.data.size()/2;
    for (std::size_t i=0; i<cells; ++i) {
        auto flat = i;
        Vec q{};
        for (int d=2; d>=0; --d) {
            q[d] = (flat%shape[d]-(factor-1)*.5)/factor;
            flat /= shape[d];
        }
        const double a = q[axis], b = q[(axis+1)%3], c = q[(axis+2)%3];
        input.data[family*cells+i] =
            std::exp(-(sq(b-3.7+.6*std::sin(a*.055))+sq(c-3.1-.75*std::cos(a*.07)))/2.5);
    }
    const Geometry unit;
    const auto trace = qual_constraints(input,unit,2.5,factor);
    check(trace.seeds==seeds && trace.curves==1,"long Qual seed or curve mismatch");
    check_rows(trace,rows,shape,unit);
    // Recover both trilinear sample locations for every row. Summing
    // absolute corner weights checks the interior as well as the endpoints.
    Vec sum{};
    for (std::size_t i=0; i<trace.nodes.data.size(); ++i) {
        auto flat = static_cast<std::size_t>(trace.nodes.data[i]);
        for (int d=0; d<3; ++d) {
            sum[d] += (flat%shape[2-d])*std::abs(trace.coefficients.data[i]);
            flat /= shape[2-d];
        }
    }
    for (int d=0; d<3; ++d)
        check(std::abs(sum[d]-expected_sum[d])<1e-7,"long Qual reference mismatch");
}

void validation() {
    check(qual_grid_supported({256,256,256},2) &&
          qual_grid_supported({4,4,1048576},2) &&
          qual_grid_supported({8,262144,8},4),"Qual capacity rejected");
    check(!qual_grid_supported({257,256,256},2) &&
          !qual_grid_supported({4,4,1048577},2) &&
          !qual_grid_supported({8,8,7},4) &&
          !qual_grid_supported({4,4,4},3) &&
          !qual_grid_supported({0,4,4},2) &&
          !qual_grid_supported({4,4,std::numeric_limits<std::size_t>::max()},2),
          "invalid Qual capacity accepted");
    auto p = fixture(5,4,6);
    const auto empty = qual_constraints(p, geo);
    check_rows(empty, 0, p);
    check(!empty.curves && !empty.seeds, "empty field produced fibres");
    rejects([&] { qual_constraints(p, geo, -1); });
    rejects([&] { qual_constraints(p, geo, 1, 3); });
    rejects([&] { qual_constraints(p, geo, 1, 4); });
    rejects([&] { qual_constraints(p, {{0,0,0},{1,0,1}}); });
    rejects([&] { qual_constraints({{2,257,4,4},{}}, geo); });
    rejects([&] { qual_constraints(p, geo, {1,2,2}, geo); });
    rejects([&] { qual_constraints(p, geo, {5,4,7}, geo); });
    rejects([&] { qual_constraints(p, geo, {5,4,6}, {{.99,2,3},{1,1,1}}); });
    rejects([&] { qual_constraints(p, geo, {5,4,6}, {{1,2,3},{0,1,1}}); });
    rejects([&] { qual_constraints(p, geo, {5,4,std::numeric_limits<std::size_t>::max()}, geo); });
    rejects([&] { qual_constraints({}, geo, crop, coarse); });
    p.data.back() = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { qual_constraints(p, geo); });
    p.data.back() = 1.001;
    rejects([&] { qual_constraints(p, geo); });
    p.data.pop_back();
    rejects([&] { qual_constraints(p, geo); });
    p.shape[0] = 3;
    rejects([&] { qual_constraints(p, geo); });
}

struct Scratch {
    Path dir;
    Scratch() {
        auto name = (std::filesystem::temp_directory_path()/"qual-grid-XXXXXX").string();
        check(mkdtemp(name.data()), "cannot create Qual fixture directory");
        dir = name;
    }
    ~Scratch() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
};

// Force two complete seed spills plus a final partial run. The records
// share priorities and centralities across runs, with reverse input order.
void seed_merge() {
    Scratch scratch;
    disk::qual::Seeds order(scratch.dir);
    constexpr int count=600003;
    auto priority=[](int i){return 1+i%2;};
    auto level=[](int i){return static_cast<std::uint16_t>(i%13*5000);};
    for (int i=count-1;i>=0;--i) order.add(i,priority(i),level(i));
    check(order.size()==count,"seed count");
    std::array<int,2> visits{};
    int previous=-1;
    order.each([&](int i,int rank){
        check(i>=0 && i<count && rank==priority(i),"bad seed value");
        if (previous>=0) {
            const auto before=std::tuple(priority(previous),level(previous),-previous);
            check(before>std::tuple(rank,level(i),-i),"seed order");
        }
        previous=i;
        ++visits[rank-1];
    });
    check(visits[0]+visits[1]==count && std::filesystem::is_empty(scratch.dir),"lost or leaked seeds");
}

// A 192 x 256 x 256 pooled lattice previously required 132 MiB before
// the seed vector. A fibre follows a four-tile corner through six Z tiles.
void lattice_capacity() {
    Scratch scratch;
    const auto p=scratch.dir/"fibres.npy",mask=scratch.dir/"mask.npy";
    for (const auto& file:{p,mask}) {
        std::ofstream out(file,std::ios::binary);
        std::string header=file==p
             ? "{'descr':'|u1','fortran_order':False,'shape':(2,384,512,512),}"
             : "{'descr':'|b1','fortran_order':False,'shape':(384,512,512),}";
        header.resize(117,' ');
        out.write("\x93NUMPY\1\0\x76\0",10);
        out<<header<<'\n';
        out.seekp(128+(file==p?2:1)*384*512*512-1);
        out.put(0);
        const std::string row(8,1);
        for (int z=0;z<384;++z) for (int y=252;y<260;++y) {
            out.seekp(128+(z*512+y)*512+252);
            out.write(row.data(),row.size());
        }
        out.close();
        check(bool(out),"sparse Qual fixture");
    }
    std::size_t rows=0;
    disk::trace_qual(p,false,mask,{},{384,512,512},geo,3.,2,[&](QualResult&& page){
        rows+=page.weights.data.size();
    });
    check(rows>0,"missing seam-crossing Qual fibre");
}

void capacity(const Path& dir) {
    check(std::filesystem::create_directory(dir),"new capacity directory required");
    constexpr std::size_t n=257*256*256;
    save_array(dir/"g.npy",{{257,256,256,3},std::vector<double>(n*3)},"|u1");
    save_array(dir/"mask.npy",{{257,256,256},std::vector<double>(n,1)},"|b1");
    save_array(dir/"w.npy",{{257,256,256},std::vector<double>(n,1)},"|u1");
    auto p=fixture(257,256,256);
    for (std::size_t i=0;i<n;++i)
        p.data[i]=std::exp(-(sq(i%256-14.5)+sq(i/256%256-14.5))/10.);
    save_array(dir/"p.npy",p,"<f4");
    std::ofstream out(dir/"grid.json");
    out<<R"({"schema":"sprezzatura-native-v1","frame":"test/large-qual",
      "calibration":"spacing","sheet_step":1,"grid":{"origin_xyz":[1,2,3],
      "spacing_xyz":[1,1.5,48],"shape_zyx":[257,256,256]},
      "observations":{"target":"g.npy","weights":"w.npy","observed":"mask.npy"},
      "fibres":{"qual":"p.npy"},
      "solver":{"method":"schwarz","chunk":32,"local_rtol":1e-12,"maxiter":3,"rtol":1e-8}})";
    out.close();
    check(bool(out),"capacity config write");
}

void count_pages(const Path& dir) {
    std::size_t count=0;
    disk::trace_qual(dir/"p.npy",false,dir/"mask.npy",{},{257,256,256},
                     {{1,2,3},{1,1.5,4400}},3.,2,[&](QualResult&& page) {
        const auto n=page.weights.data.size();
        check(n && n<=4096 && count%4096==0,"invalid Qual page boundary");
        count+=n;
    });
    check(count>1048576,"disk trace retained the resident row limit");
}

// The second page boundary evicts the first cache slot on every axis.
// Cross both families through clipped pages and compare every committed row.
void evictions() {
    Scratch scratch;
    constexpr Shape dims{133,131,129};
    constexpr auto n=dims[0]*dims[1]*dims[2];
    auto p=fixture(dims[0],dims[1],dims[2]);
    for (std::size_t i=0;i<n;++i) {
        const double z=i/129/131,y=i/129%131,x=i%129;
        p.data[i]=float(std::exp(-(sq(y-63.5+2*std::sin(.1*z))+sq(x-68+z*.07))/10.));
        p.data[n+i]=float(std::exp(-(sq(z-61-.1*x)+sq(y-64.5))/10.));
    }
    const auto q=qual_constraints(p,geo,2.5,2);
    check(q.curves>=2 && !q.weights.data.empty(),"crossing fixture");
    save_array(scratch.dir/"p.npy",p,"<f4");
    save_array(scratch.dir/"mask.npy",{{133,131,129},std::vector<double>(n,1)},"|b1");
    std::size_t pages=0;
    disk::trace_qual(scratch.dir/"p.npy",false,scratch.dir/"mask.npy",{},dims,geo,2.5,2,
        [&](QualResult&& page) {
            ++pages;
            check(page.nodes.data==q.nodes.data && page.coefficients.data==q.coefficients.data &&
                  page.weights.data==q.weights.data,"eviction changed Qual constraints");
        },scratch.dir);
    check(pages==1,"missing crossing constraints");
}

void paged() {
    Scratch scratch;
    const auto& dir=scratch.dir;
    constexpr Shape shape{131,35,35};
    constexpr std::size_t n=shape[0]*shape[1]*shape[2];
    check(disk::qual_supported({257,256,256},2),"disk Qual retained resident limit");
    check(!disk::qual_supported({8192,8192,8192},4),"pooled offset overflow");
    check(!disk::qual_supported({16777217,4,4},2),"acquisition offset overflow");
    check(!disk::qual_supported(shape,3),"unknown pooling factor");
    const Geometry stretched{{1,2,3},{1,1.5,48}};
    Array seen{{131,35,35},std::vector<double>(n,1)};
    save_array(dir/"all.npy",seen,"|b1");
    std::fill_n(seen.data.begin()+64*35*35,35*35,0.);
    save_array(dir/"mask.npy",seen,"|b1");
    auto p=fixture(131,35,35);
    Array last{{131,35,35,2},std::vector<double>(2*n)};
    for (std::size_t i=0;i<n;++i)
        last.data[i*2]=p.data[i]=float(std::exp(-(sq(i%35-14.5)+sq(i/35%35-14.5))/10.));
    save_array(dir/"first.npy",p,"<f4");
    save_array(dir/"last.npy",last,"<f4");
    for (int factor:{2,4}) {
        const auto q=qual_constraints(p,stretched,2.5,factor);
        check(q.weights.data.size()>4096,"fixture must generate multiple pages");
        for (bool trailing:{false,true}) {
            std::size_t row=0,pages=0;
            auto skip=[&] {
                while (row<q.weights.data.size()) {
                    int j=0;
                    while (j<16 && (!q.coefficients.data[16*row+j] || seen.data[q.nodes.data[16*row+j]])) ++j;
                    if (j==16) break;
                    ++row;
                }
            };
            disk::trace_qual(dir/(trailing?"last.npy":"first.npy"),trailing,dir/"mask.npy",
                             dir/"all.npy",shape,stretched,2.5,factor,[&](QualResult&& page) {
                ++pages;
                check(!page.weights.data.empty() && page.weights.data.size()<=4096,"bad page size");
                for (std::size_t i=0;i<page.weights.data.size();++i) {
                    skip();
                    check(row<q.weights.data.size() && page.weights.data[i]==q.weights.data[row],"row mismatch");
                    for (int j=0;j<16;++j) {
                        check(page.nodes.data[16*i+j]==q.nodes.data[16*row+j],"node mismatch");
                        check(page.coefficients.data[16*i+j]==q.coefficients.data[16*row+j],"coefficient mismatch");
                    }
                    ++row;
                }
            });
            skip();
            check(row==q.weights.data.size() && pages>1,"incomplete disk trace");
        }
    }
    // Even a masked high fringe omitted by pooling must be validated.
    p.data.back()=-1.;
    seen.data.back()=0;
    save_array(dir/"bad.npy",p,"<f4");
    save_array(dir/"hole.npy",seen,"|b1");
    rejects([&] { disk::trace_qual(dir/"bad.npy",false,dir/"hole.npy",{},shape,geo,3.,2,
                                   [](QualResult&&){throw std::runtime_error("partial trace");}); });
}

void pipeline() {
    const Scratch scratch;
    const auto& base = scratch.dir;
    constexpr std::size_t n = 64*32*32;
    auto p = straight_probability();
    Array last{{64,32,32,2}, std::vector<double>(2*n)};
    Array normal{{64,32,32,3}, std::vector<double>(3*n)};
    Array phase{{64,32,32}, std::vector<double>(n)};
    Array sparse = phase, all = phase;
    save_array(base/"empty.npy", all, "|b1");
    for (std::size_t i=0; i<n; ++i) {
        const auto z=i/1024, y=i/32%32, x=i%32;
        last.data[2*i] = p.data[i];
        normal.data[3*i+2] = 1;
        phase.data[i] = z/4.;
        all.data[i] = 1;
        // Every solver node is observed, even though all other map nodes
        // are missing. Masking after decimation would lose this distinction.
        sparse.data[i] = z>=6 && z<=54 && z%4==2 && y>=4 && y<=24 && y%4==0 &&
                         x>=4 && x<=24 && x%4==0;
    }
    save_array(base/"qual.npy", p, "<f4");
    save_array(base/"last.npy", last, "<f4");
    save_array(base/"normal.npy", normal, "<f4");
    save_array(base/"phase.npy", phase, "<f4");
    save_array(base/"all.npy", all, "|b1");
    save_array(base/"dense.npy", all, "<f4");
    save_array(base/"sparse.npy", sparse, "<f4");
    auto hole = sparse;
    hole.data[(30*32+12)*32+12] = 0;
    save_array(base/"hole.npy", hole, "<f4");
    save_array(base/"coarse.npy", {{13,6,6},std::vector<double>(468,1)}, "|b1");

    auto request = [&](const std::string& probability, const std::string& support) {
        auto doc = parse_json(R"({"schema":"sprezzatura-native-v1","frame":"synthetic/qual",
            "calibration":"Winding and Qual","sheet_step":1,
            "grid":{"shape_zyx":[13,6,6],"origin_xyz":[5,8,15],"spacing_xyz":[4,6,8]},
            "map_grid":{"shape_zyx":[64,32,32],"origin_xyz":[1,2,3],"spacing_xyz":[1,1.5,2]}
        })").object();
        doc["winding"] = Json(Json::Object{{"probability",Json(probability)},
            {"normal",Json(std::string("normal.npy"))}, {"phase",Json(std::string("phase.npy"))}});
        doc["fibres"] = support.empty() ? parse_json(R"({"qual":"qual.npy","weight":2.5})") :
            parse_json(R"({"qual":"last.npy","layout":"ZYX2","weight":2.5,"support":)"+
                       quote_json(support)+"}");
        return Json(std::move(doc));
    };
    auto solve_case = [&](const std::string& probability, const std::string& support,
                          const Array* saved, std::size_t observed, std::size_t rows, double chord) {
        const auto recipe = read_recipe(request(probability,support), base);
        RunOptions options;
        options.output = base/("result-"+probability+support);
        options.binary_sha256 = std::string(64,'b');
        options.until = "prepare";
        const auto paused = parse_json(run(recipe, options));
        check(paused.at("status").str()=="PAUSED", "Qual stage limit");
        const auto& summary = paused.at("result");
        check(summary.at("observed").size_value()==observed, "Qual field support");
        check(summary.at("stencil_rows").size_value()==rows, "Qual pipeline row count");
        const auto mask = options.output/"prepare/data/map_support.npy";
        check(std::filesystem::exists(mask)==bool(saved), "unexpected saved Qual mask");
        if (saved) {
            const auto stored = load_array(mask);
            check(stored.dtype.ends_with("b1") && stored.shape==saved->shape &&
                  stored.data==saved->data, "original Qual support lost at preparation");
        }
        options.until.clear();
        const auto result = parse_json(resume(options));
        check(result.at("status").str()=="COMPLETE", "Qual solve did not resume");
        check(parse_json(verify(options)).at("receipt_sha256").str()==result.at("receipt_sha256").str(),
              "Qual verification changed the receipt");
        const auto field = load_array(options.output/"field/data/field.npy");
        check(field.shape==std::vector<std::size_t>{13,6,6}, "Qual field shape");
        // The surface gradient alone gives 12 turns over the field. The
        // vertical equality rows oppose it, so omitting them changes the solve.
        check(std::abs(field.data[12*36+21]-field.data[21]-chord)<1e-6, "Qual field chord");
        // One invocation that prepares and solves reuses the prepared rows.
        // The resumed solve above rebuilt them. Both fields must be equal.
        RunOptions direct = options;
        direct.output = base/("direct-"+probability+support);
        check(parse_json(run(recipe, direct)).at("status").str()=="COMPLETE", "Qual direct solve");
        check(load_array(direct.output/"field/data/field.npy").data==field.data,
              "reused rows changed the Qual field");
    };
    solve_case("dense.npy", "", &all, 468, 32, 11.46831046);
    solve_case("sparse.npy", "", &sparse, 468, 0, 12.);
    solve_case("hole.npy", "all.npy", nullptr, 467, 32, 11.45242286);
    solve_case("dense.npy", "empty.npy", nullptr, 468, 0, 12.);

    for (const auto bad : {"coarse.npy", "dense.npy"}) {
        const auto recipe = read_recipe(request("dense.npy",bad), base);
        rejects([&] { constraints_for(recipe, load_array(base/"coarse.npy")); });
    }
    auto bad = request("dense.npy","").object();
    bad["grid"] = parse_json(R"({"shape_zyx":[13,6,6],"origin_xyz":[0,8,15],"spacing_xyz":[4,6,8]})");
    rejects([&] { read_recipe(Json(bad), base); });
}

} // namespace

// Alternating layers: channel 1 runs along X at z 8, 24, 40 and channel 0
// along Y at z 16, 32. With a relay, one X fibre of the top layer comes down
// onto the fibre below it and ends, and the layer between them is missing.
const Geometry iso{{0.,0.,0.}, {8.,8.,8.}};

Array layered(bool relay, int nx = 128) {
    const int nz = 48, ny = 64;
    auto p = fixture(nz,ny,nx);
    const auto tube = [](double lateral, double normal) {
        return .9*std::exp(-sq(lateral)/8.-sq(normal)/5.12);
    };
    const auto ramp = [](double x) { // height of the descending fibre above z 24
        const double u = std::clamp((x-30.)/26., 0., 1.);
        return 2.+14.*(.5+.5*std::cos(3.14159265358979323846*u));
    };
    for (int z = 0; z < nz; ++z)
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) {
                double v = 0, h = 0;
                for (int layer : {16,32})
                    for (int lane = 8; lane < nx; lane += 12) v = std::max(v, tube(x-lane, z-layer));
                for (int layer : {8,24,40})
                    for (int lane = 8; lane < ny; lane += 12) {
                        if (relay && lane == 32 && layer == 40) {
                            if (x <= 72) h = std::max(h, tube(y-lane, z-24-ramp(x)));
                        } else if (relay && lane == 32 && layer == 24) {
                            if (x >= 56) h = std::max(h, tube(y-lane, z-layer));
                        } else h = std::max(h, tube(y-lane, z-layer));
                    }
                if (relay) {
                    const double along = std::clamp(double(x), 30., 80.)-x;
                    v *= 1-std::exp(-(sq(along)+sq(y-32.)+sq(z-32.))/162.);
                }
                const auto i = (std::size_t(z)*ny+y)*nx+x;
                p.data[i] = v;
                p.data[i+std::size_t(nz)*ny*nx] = h;
            }
    return p;
}

double span_z(const QualCurve& c) {
    double lo = c.points[0][2], hi = lo;
    for (const auto& q : c.points) {
        lo = std::min(lo, q[2]);
        hi = std::max(hi, q[2]);
    }
    return hi-lo;
}

double length(const std::vector<QualCurve>& curves) {
    double sum = 0;
    for (const auto& c : curves)
        for (std::size_t i = 1; i < c.points.size(); ++i)
            sum += std::hypot(c.points[i][0]-c.points[i-1][0], c.points[i][1]-c.points[i-1][1],
                              c.points[i][2]-c.points[i-1][2]);
    return sum;
}

void sheet_lock() {
    SheetLock lock;
    lock.enabled = true;
    // Regular layers: the lock keeps the fibres and no curve leaves its layer.
    {
        const auto p = layered(false);
        const auto plain = qual_curves(p, iso);
        auto fine = lock;
        fine.normal_step = 1;
        const auto locked = qual_curves(p, iso, 2, fine);
        check(plain.no_normal+plain.off_plane+plain.drift+plain.consensus == 0 &&
              plain.normal_coverage == 0, "disabled sheet lock reported cuts");
        check(locked.seeds == plain.seeds && plain.curves.size() == 35, "layered fixture trace");
        check(locked.off_plane+locked.drift+locked.consensus == 0, "sheet lock cut a regular layer");
        check(locked.normal_coverage > .7 && length(locked.curves) > .8*length(plain.curves),
              "sheet lock removed regular fibres");
        // The default lattice has one normal per two tracing cells. It keeps
        // every layer except the one that lies 3.5 tracing cells from the
        // upper face, which loses its normal.
        const auto coarse = qual_curves(p, iso, 2, lock);
        check(coarse.off_plane+coarse.drift+coarse.consensus == 0, "coarse normals cut a regular layer");
        check(coarse.normal_coverage > .7 && coarse.curves.size() == 30 &&
              length(coarse.curves) > .75*length(plain.curves), "coarse normals removed regular fibres");
        for (const auto& c : coarse.curves) check(c.points.front()[2] < 300, "upper layer kept");
    }
    // Relay: without the lock one curve changes layer (16 voxels of 8 units).
    {
        const auto p = layered(true);
        const auto plain = qual_curves(p, iso);
        const auto locked = qual_curves(p, iso, 2, lock);
        double widest = 0;
        for (const auto& c : plain.curves) widest = std::max(widest, span_z(c));
        check(widest > 96, "relay fixture no longer changes layer");
        check(!locked.curves.empty() && locked.no_normal > 0, "sheet lock did not act on the relay");
        for (const auto& c : locked.curves) {
            check(c.family == 0 || c.family == 1, "curve family");
            check(span_z(c) < 16, "locked curve changed layer");
        }
        // The same curves become field rows.
        const Shape shape{p.shape[1],p.shape[2],p.shape[3]};
        const auto rows = qual_constraints(p, iso, shape, iso, 2.5, 2, lock);
        check(rows.curves == locked.curves.size() && rows.seeds == locked.seeds, "locked row counts");
        check_rows(rows, rows.weights.data.size(), shape, iso);
        check(!rows.weights.data.empty(), "locked rows missing");
    }
    // One family alone has no layering: nothing can be placed on a sheet.
    {
        const auto p = straight_probability();
        check(qual_curves(p, geo).curves.size() == 1, "straight curve");
        const auto locked = qual_curves(p, geo, 2, lock);
        check(locked.curves.empty() && locked.skipped_seeds > 0 && locked.normal_coverage == 0,
              "sheet lock traced without a normal");
        // A disabled lock leaves the rows unchanged.
        const Shape shape{p.shape[1],p.shape[2],p.shape[3]};
        const auto a = qual_constraints(p, geo, shape, geo, 2.5, 2);
        const auto b = qual_constraints(p, geo, shape, geo, 2.5, 2, SheetLock{});
        check(a.curves == b.curves && a.seeds == b.seeds && a.nodes.data == b.nodes.data &&
              a.coefficients.data == b.coefficients.data && a.weights.data == b.weights.data,
              "disabled sheet lock changed the rows");
    }
    // Neighbour consensus on five parallel fibres 100 apart. The middle one
    // climbs 80 along the normal near x 1000. Only that fibre is cut there.
    {
        std::vector<QualCurve> curves(5);
        for (int k = 0; k < 5; ++k)
            for (int i = 0; i <= 200; ++i) {
                const double x = 10.*i;
                const double step = k == 2 ? 80.*std::clamp((x-950.)/100., 0., 1.) : 0.;
                curves[k].points.push_back({x, 100.*k, step});
            }
        const auto up = [](const Vec&, Vec& n) {
            n = {0,0,1};
            return true;
        };
        std::size_t cuts = 0;
        const auto out = sheet_neighbour_cut(curves, up, lock, &cuts);
        check(cuts == 1 && out.size() == 6, "consensus cut count");
        std::size_t whole = 0;
        for (const auto& c : out) {
            if (c.points.size() == 201) {
                ++whole;
                continue;
            }
            check(c.points.front()[1] == 200 && span_z(c) == 0, "consensus kept the shifted stretch");
            check(c.points.back()[0] < 950 || c.points.front()[0] > 1050, "consensus cut position");
        }
        check(whole == 4, "consensus cut a neighbour");
        // Without a normal the curves pass unchanged.
        const auto none = [](const Vec&, Vec&) { return false; };
        check(sheet_neighbour_cut(curves, none, lock, &cuts).size() == 5 && cuts == 0,
              "consensus cut without a normal");
        auto bad = lock;
        bad.shift = 0;
        rejects([&] { sheet_neighbour_cut(curves, up, bad); });
        bad = lock;
        bad.min_points = 1;
        rejects([&] { qual_curves(straight_probability(), geo, 2, bad); });
        bad = lock;
        bad.normal_step = 0;
        rejects([&] { qual_curves(straight_probability(), geo, 2, bad); });
        bad.normal_step = 9;
        rejects([&] { qual_curves(straight_probability(), geo, 2, bad); });
    }
    // One normal per tracing cell gives the same guarantee on the relay.
    {
        auto fine = lock;
        fine.normal_step = 1;
        fine.seed_normal = false;
        const auto locked = qual_curves(layered(true), iso, 2, fine);
        check(!locked.curves.empty() && locked.no_normal > 0, "fine normals did not act on the relay");
        for (const auto& c : locked.curves) check(span_z(c) < 16, "fine normals changed layer");
    }
    // Worker lanes: the same curves and rows for any count. The wide fixture
    // has more than 128 tracing cells on X, so its tensors run in blocks.
    {
        const auto same = [](const QualCurves& a, const QualCurves& b) {
            if (a.curves.size() != b.curves.size() || a.seeds != b.seeds ||
                a.no_normal != b.no_normal || a.off_plane != b.off_plane || a.drift != b.drift ||
                a.consensus != b.consensus || a.skipped_seeds != b.skipped_seeds ||
                a.normal_coverage != b.normal_coverage)
                return false;
            for (std::size_t i = 0; i < a.curves.size(); ++i)
                if (a.curves[i].family != b.curves[i].family || a.curves[i].points != b.curves[i].points)
                    return false;
            return true;
        };
        for (const int nx : {128, 280}) {
            const auto p = layered(true, nx);
            for (const bool enabled : {false, true}) {
                auto rules = lock;
                rules.enabled = enabled;
                const auto one = qual_curves(p, iso, 2, rules);
                check(!one.curves.empty(), "worker fixture has no curve");
                for (const std::size_t workers : {2, 3, 8})
                    check(same(one, qual_curves(p, iso, 2, rules, workers)),
                          "worker count changed the curves");
            }
        }
        const auto p = layered(true);
        const Shape shape{p.shape[1],p.shape[2],p.shape[3]};
        const auto a = qual_constraints(p, iso, shape, iso, 2.5, 2);
        const auto b = qual_constraints(p, iso, shape, iso, 2.5, 2, SheetLock{}, 4);
        check(a.curves == b.curves && a.seeds == b.seeds && a.nodes.data == b.nodes.data &&
              a.coefficients.data == b.coefficients.data && a.weights.data == b.weights.data,
              "worker count changed the rows");
        rejects([&] { qual_curves(p, iso, 2, lock, 0); });
        rejects([&] { qual_curves(p, iso, 2, lock, 65); });
    }
}

int main(int argc,char** argv) {

    if (argc==2 && std::string_view(argv[1])=="--lattice") { lattice_capacity(); return 0; }
    if (argc==3 && std::string_view(argv[1])=="--capacity") { capacity(argv[2]); return 0; }
    if (argc==3 && std::string_view(argv[1])=="--count-pages") { count_pages(argv[2]); return 0; }
    check(argc==1,"invalid Qual fixture command");
    seed_merge();
    evictions();
    paged();
    validation();
    straight();
    crossing();
    factor_four();
    sheet_lock();
    long_fibre(2,0,0,163,398,{5220.630797386169,6096.398676872253,128079.11188149452});
    long_fibre(2,1,1,162,398,{6100.431319236755,128117.27253890038,5221.075345993042});
    long_fibre(4,2,1,162,796,{511755.1411848068,21691.035194396973,25205.56623840332});
    pipeline();
}
