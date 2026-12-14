#include "wf/spiral_quality.hpp"
#include "wf/arrays.hpp"
#include "wf/pipeline.hpp"
#include "wf/render.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <fstream>
#include <map>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <zlib.h>

namespace wf::flow {
namespace {
namespace fs=std::filesystem;
using Count=std::size_t;
using Object=Json::Object;
using List=Json::List;
using Values=std::vector<double>;
using Byte=unsigned char;
using Flags=std::vector<Byte>;
using Axis=std::vector<Vec>;
constexpr auto hole=std::numeric_limits<double>::quiet_NaN();

void check(bool valid,const char* message) {
    if (!valid) throw std::invalid_argument(message);
}
void keys(const Json& input,std::initializer_list<std::string_view> names) {
    for (auto& [key,value]:input.object())
        check(std::find(names.begin(),names.end(),key)!=names.end(),"unknown spiral quality option");
}
Json number(double x, int places=0) {
    check(std::isfinite(x),"nonfinite statistic");
    char buf[384];
    auto [end,ec]=std::to_chars(buf,buf+sizeof buf,x,std::chars_format::fixed,places);
    check(ec==std::errc{},"number out of range");
    return Json(Json::Number{std::string(buf,end)});
}
Vec xyz(const Json& item) {
    auto& v=item.array();
    check(v.size()==3,"expected XYZ triple");
    Vec result{v[0].number(),v[1].number(),v[2].number()};
    for (double x:result) check(std::isfinite(x),"nonfinite position");
    return result;
}

// Linear order statistic on a sorted sequence. Match the two interpolation
// branches of the original percentile operation near an endpoint.
double quantile(const Values& values,double q) {
    double pos=(values.size()-1)*q;
    Count i=Count(pos);
    double t=pos-i;
    if (!t) return values.at(i);
    double a=values.at(i),b=values.at(i+1);
    return t<.5?a+(b-a)*t:b-(b-a)*(1-t);
}
Json percentiles(Values& v,std::initializer_list<double> fractions,int digits) {
    if (v.empty()) return {};
    std::sort(v.begin(),v.end());
    List list;
    double scale=digits==3?1000.:10.;
    for (double fraction:fractions)
        list.push_back(number(std::nearbyint(quantile(v,fraction)*scale)/scale,digits));
    return Json(std::move(list));
}

struct GridData {
    Count rows=0,cols=0,first=0;
    Values points;
    Flags valid,recovered;

    void dimensions(Count y,Count x,Count row) {
        check(x>=3 && y>0 && x<=65536 && y<=65536 && x*y<=16777216 &&
              row<=2147483647,"invalid turn dimensions");
        rows=y;cols=x;first=row;
    }
    void mask(const Array& a,Flags& out) const {
        check(a.shape==std::vector<Count>{rows,cols},"inconsistent support size");
        for (double v:a.data) {
            check(v==0 || v==1,"nonbinary support");
            out.push_back(v!=0);
        }
    }
};

// The pinned legacy writer emits little-endian classic TIFF, one channel,
// 256x256 deflate tiles. Reject other formats and encodings before decoding.
// Native TIFXYZ instead goes through its complete verified reader below.
template<class Visit>
void historical_plane(const Path& file,Count h,Count w,bool floating,Visit visit) {
    const Count side=256, nx=(w+side-1)/side, count=nx*((h+side-1)/side);
    check(count<=4096,"too many historical TIFF tiles");
    std::ifstream stream(file,std::ios::binary);
    const auto bytes=fs::file_size(file);
    auto read=[&](Count pos,Byte* data,Count n) {
        check(pos<=bytes && n<=bytes-pos && stream.seekg(pos) &&
              stream.read(reinterpret_cast<char*>(data),n),"truncated historical TIFF");
    };
    auto u32=[](const Byte* p) {
        return std::uint32_t(p[0]) | (std::uint32_t(p[1])<<8) |
               (std::uint32_t(p[2])<<16) | (std::uint32_t(p[3])<<24);
    };
    auto u16=[](const Byte* p) {return unsigned(p[0]) | (unsigned(p[1])<<8);};
    Byte header[10];
    read(0,header,sizeof header);
    const Count entries=u16(header+8);
    check(u32(header)==0x002a4949 && u32(header+4)==8 && entries==(floating?14U:13U),
          "expected historical tiled TIFF");
    Flags directory(entries*12+4);
    read(10,directory.data(),directory.size());
    check(u32(directory.data()+entries*12)==0,"unexpected TIFF page");
    const Count table=10+directory.size()+16; // two resolution fractions
    Count next=table+(count>1?count*8:0);
    std::vector<Count> offsets(count),sizes(count);
    const std::array<unsigned,14> tags{256,257,258,259,262,277,282,283,296,322,323,324,325,339};
    const std::array<Count,14> expected{w,h,floating?32U:8U,32946,1,1,0,0,1,256,256,0,0,3};
    for (Count i=0;i<entries;++i) {
        const auto* p=directory.data()+12*i;
        auto tag=u16(p),type=u16(p+2);
        Count n=u32(p+4),value=u32(p+8);
        check(tag==tags[i],"unexpected TIFF tag");
        if (tag==324 || tag==325) {
            check(type==4 && n==count,"invalid TIFF tile table");
            auto& output=tag==324?offsets:sizes;
            if (count==1) output[0]=value;
            else {
                check(value==table+(tag==324?0:4*count),"invalid TIFF tile index");
                Flags records(4*count);
                read(value,records.data(),records.size());
                for (Count j=0;j<count;++j) output[j]=u32(records.data()+4*j);
            }
        } else if (tag==282 || tag==283) {
            check(type==5 && n==1,"invalid TIFF resolution");
        } else {
            check(type==(tag==256 || tag==257 || tag==322 || tag==323?4U:3U)
                  && n==1 && value==expected[i],"unsupported historical TIFF layout");
        }
    }
    Flags raw(side*side*(floating?4:1));
    for (Count i=0;i<count;++i) {
        check((i?offsets[i]==next:offsets[i]>=next) && sizes[i] && sizes[i]<=compressBound(raw.size()),
              "invalid historical tile extent");
        Flags compressed(sizes[i]);
        read(offsets[i],compressed.data(),sizes[i]);
        next=offsets[i]+sizes[i];
        uLong n=raw.size(),m=compressed.size();
        check(uncompress2(raw.data(),&n,compressed.data(),&m)==Z_OK && n==raw.size() &&
              m==compressed.size(),"invalid historical deflate stream");
        for (Count j=0;j<side*side;++j) {
            const Count y=i/nx*side+j/side,x=i%nx*side+j%side;
            const double v=floating?std::bit_cast<float>(u32(raw.data()+4*j)):double(raw[j]);
            if (y<h && x<w) visit(y,x,v);
            else check(v==(floating?-1.:0.),"invalid TIFF padding");
        }
    }
    check(next==bytes,"untracked TIFF payload");
}

GridData legacy(const Path& path,const Json& meta,int k,double pitch) {
    check(meta.at("format").str()=="tifxyz" && meta.at("type").str()=="seg" &&
          meta.at("dtype").str()=="float32" && meta.at("turn").integer()==k &&
          meta.at("invalid_xyz_sentinel").number()==-1,"unexpected spiral turn");
    const auto& grid=meta.at("grid");
    const auto& rows=grid.at("rows").array();
    const auto& shape=meta.at("shape_yx").array();
    check(rows.size()==2 && shape.size()==2,"invalid legacy turn size");
    GridData out;
    out.dimensions(shape[0].size_value(),shape[1].size_value(),rows[0].size_value());
    check(rows[1].size_value()==out.rows+out.first && grid.at("columns").size_value()==out.cols,
          "inconsistent legacy grid");
    const auto& units=meta.at("coordinate_units").str();
    constexpr std::string_view prefix="output voxels of ";
    check(units.starts_with(prefix) && units.ends_with(" um") && units.size()>prefix.size()+3,
          "missing output calibration");
    auto last=units.data()+units.size()-3;
    double step=0;
    auto parsed=std::from_chars(units.data()+prefix.size(),last,step);
    check(parsed.ptr==last && parsed.ec==std::errc{} && std::isfinite(step) && step>0,
          "invalid legacy voxel size");
    const auto& scale=meta.at("scale").array();
    check(scale.size()==2 && std::abs(scale[1].number()*pitch/step-1)<1e-8,"inconsistent row pitch");
    Vec origin=xyz(meta.at("output_origin_xyz_um"));
    bool ry=false,rx=false;
    if (meta.has("grid_orientation")) {
        auto& flip=meta.at("grid_orientation");
        rx=flip.at("reverse_columns").boolean();
        ry=flip.at("reverse_rows").boolean();
    }
    auto index=[&](Count y,Count x){return (ry?out.rows-1-y:y)*out.cols+(rx?out.cols-1-x:x);};
    out.valid.resize(out.rows*out.cols);
    out.recovered.resize(out.valid.size());
    out.points.resize(3*out.valid.size(),hole);
    historical_plane(path/"mask.tif",out.rows,out.cols,false,[&](Count y,Count x,double v) {
        check(v==0 || v==255,"invalid historical mask");
        out.valid[index(y,x)]=v!=0;
    });
    historical_plane(path/"cut_recovered.tif",out.rows,out.cols,false,[&](Count y,Count x,double v) {
        check(v==0 || v==1,"invalid recovery mask");
        out.recovered[index(y,x)]=v!=0;
    });
    for (Count a=0;a<3;++a)
        historical_plane(path/(std::string(1,"xyz"[a])+".tif"),out.rows,out.cols,true,
            [&](Count y,Count x,double v) {
                auto i=index(y,x);
                if (out.valid[i]) out.points[3*i+a]=v*step+origin[a];
                else check(v==-1,"legacy hole value mismatch");
            });
    return out;
}

struct Inputs {
    Path base,output;
    std::map<Path,std::string> hashes;
    Path resolve(const Json& source) {
        if (!source.is_string()) keys(source,{"path","sha256"});
        const auto& name=(source.is_string()?source:source.at("path")).str();
        check(!name.empty() && name.find('\0')==std::string::npos,"invalid spiral source");
        auto path=fs::canonical(base/name);
        auto rel=output.lexically_relative(path);
        check(!rel.empty() && *rel.begin()=="..","output inside input");
        if (!hashes.contains(path)) hashes.emplace(path,artifact_hash(path));
        if (!source.is_string()) check(source.at("sha256").str()==hashes.at(path),"turn hash mismatch");
        return path;
    }
    GridData read(const Json& src,int k,double pitch) {
        GridData g;
        auto row=src.has("first_row")?src.at("first_row").size_value():0;
        if (src.has("tifxyz")) {
            keys(src,{"turn","tifxyz","first_row","recovered"});
            auto path=resolve(src.at("tifxyz"));
            auto meta=read_json(path/"meta.json");
            if (!meta.has("schema")) {
                check(!src.has("first_row") && !src.has("recovered"),"cannot override legacy row or mask");
                return legacy(path,meta,k,pitch);
            }
            auto decoded=read_tifxyz(path);
            g.dimensions(decoded.mask.shape[0],decoded.mask.shape[1],row);
            g.points=std::move(decoded.xyz.data);
            g.mask(decoded.mask,g.valid);
        } else {
            keys(src,{"turn","xyz","mask","first_row","recovered"});
            auto path=resolve(src.at("xyz"));
            auto shape=array_shape(path);
            check(shape.size()==3 && shape[2]==3,"invalid XYZ shape");
            g.dimensions(shape[0],shape[1],row);
            g.points=load_array(path).data;
            g.mask(load_array(resolve(src.at("mask"))),g.valid);
        }
        if (src.has("recovered")) g.mask(load_array(resolve(src.at("recovered"))),g.recovered);
        return g;
    }
};

Vec radial(const Axis& axis,const double* point) {
    double z=point[2];
    const auto it=std::upper_bound(axis.begin(),axis.end(),z,[](double h,const Vec& p){return h<p[2];});
    auto centre=it==axis.end()?axis.back():*it;
    if (it!=axis.begin() && it!=axis.end()) {
        auto& p=*(it-1);
        double t=(z-p[2])/(centre[2]-p[2]);
        for (Count i=0;i<2;++i) centre[i]=std::lerp(p[i],centre[i],t);
    }
    return {point[0]-centre[0],point[1]-centre[1],0};
}

struct Radii {
    Count first,cols;
    Values data;
};

std::pair<Count,Count> components(Flags remaining,Count h,Count w) {
    std::vector<std::uint32_t> stack;
    Count pieces=0,largest=0;
    for (Count start=0;start<remaining.size();++start) {
        if (!remaining[start]) continue;
        ++pieces;
        Count count=0;
        stack.push_back(start);
        remaining[start]=0;
        while (!stack.empty()) {
            ++count;
            const Count r=stack.back()/w,c=stack.back()%w;
            stack.pop_back();
            // No angular wrap. The other side of the cut belongs to a different turn.
            for (Count y=r-(r>0);y<=r+1 && y<h;++y)
                for (Count x=c-(c>0);x<=c+1 && x<w;++x)
                    if (remaining[y*w+x]) {
                        remaining[y*w+x]=0;
                        stack.push_back(y*w+x);
                    }
        }
        largest=std::max(largest,count);
    }
    return {pieces,largest};
}

Json measure(const GridData& g,const Axis& axis,double pitch,Radii& r) {
    const Count n=g.rows*g.cols,w=g.cols;
    check(g.valid.size()==n && g.points.size()==3*n && (g.recovered.empty() || g.recovered.size()==n),
          "inconsistent geometry");
    r.first=g.first;
    r.cols=w;
    r.data.assign(n,hole);
    auto [pieces,largest]=components(g.valid,g.rows,w);
    Values occupancy(g.rows),theta,vertical;
    Count observed=0,repaired=0,quads=0,flips=0,extreme=0,empty=0;
    for (Count i=0;i<n;++i) {
        if (!g.recovered.empty() && g.recovered[i]) {
            check(g.valid[i],"recovered pixel outside coverage");
            ++repaired;
        }
        if (!g.valid[i]) continue;
        ++observed;
        ++occupancy[i/w];
        auto p=g.points.data()+3*i;
        for (int d=0;d<3;++d) check(std::isfinite(p[d]),"nonfinite covered point");
        Vec radial_xy=radial(axis,p);
        double radius=std::hypot(radial_xy[0],radial_xy[1]);
        check(std::isfinite(radius),"nonfinite radius");
        r.data[i]=radius;
        bool right=i%w+1<w && g.valid[i+1],down=i+w<n && g.valid[i+w];
        auto vector_to=[&](Count j) {
            auto q=g.points.data()+3*j;
            return Vec{q[0]-p[0],q[1]-p[1],q[2]-p[2]};
        };
        auto add=[&](Values& out,Vec delta,double length) {
            double ratio=std::hypot(delta[0],delta[1],delta[2])/length;
            check(std::isfinite(ratio) && std::isfinite(length),"invalid stretch");
            out.push_back(ratio);
            extreme+=(ratio>5 || ratio<.2);
        };
        if (right) add(theta,vector_to(i+1),std::max(2*std::numbers::pi*radius/w,1e-12));
        if (down) add(vertical,vector_to(i+w),pitch);
        if (right && down && g.valid[i+w+1]) {
            auto u=vector_to(i+1),v=vector_to(i+w);
            double det=(u[1]*v[2]-u[2]*v[1])*radial_xy[0]+(u[2]*v[0]-u[0]*v[2])*radial_xy[1];
            check(std::isfinite(det),"invalid orientation");
            flips+=det<0;
            ++quads;
        }
    }
    for (auto& fraction:occupancy) fraction/=w;
    for (Count i=1;i+1<g.rows;++i)
        empty+=(occupancy[i]<.02 && occupancy[i-1]>.2 && occupancy[i+1]>.2);
    const Count edges=theta.size()+vertical.size();
    Object out{
        {"fill",number(double(observed)/n,4)},{"pieces",number(pieces)},
        {"largest_piece_share",number(observed?double(largest)/observed:0,4)},
        {"degenerate_edge_share",edges?number(double(extreme)/edges,5):Json{}},
        {"flipped_quad_share",number(quads?double(flips)/quads:0,5)},
        {"empty_interior_rows",number(empty)},
        {"stretch_theta_p50_p99",percentiles(theta,{.5,.99},3)},
        {"stretch_z_p50_p99",percentiles(vertical,{.5,.99},3)}
    };
    Values().swap(vertical);
    theta.clear();
    for (Count i=0;i<n;++i) if (g.valid[i] && (!repaired || !g.recovered[i])) theta.push_back(r.data[i]);
    auto median=[&] {
        if (theta.empty()) return Json{};
        std::sort(theta.begin(),theta.end());
        return number(quantile(theta,.5),1);
    };
    out["pre_recovery_radius_um_p50"]=median();
    if (repaired) {
        for (Count i=0;i<n;++i) if (g.recovered[i]) theta.push_back(r.data[i]);
        out["radius_um_p50"]=median();
    } else out["radius_um_p50"]=out.at("pre_recovery_radius_um_p50");
    return Json(std::move(out));
}

void compare(List& pairs,const Radii& a,const Radii& b,int k) {
    check(a.cols==b.cols,"turn widths differ");
    Count lo=std::max(a.first,b.first),hi=std::min(a.first+a.data.size()/a.cols,b.first+b.data.size()/b.cols);
    if (hi<=lo) return;
    Values gaps;
    for (Count i=0;i<(hi-lo)*a.cols;++i) {
        double left=a.data[(lo-a.first)*a.cols+i],right=b.data[(lo-b.first)*a.cols+i];
        if (std::isfinite(left) && std::isfinite(right)) gaps.push_back(right-left);
    }
    if (gaps.empty()) return;
    auto pct=percentiles(gaps,{.1,.5,.9},1);
    bool reverse=quantile(gaps,.5)<0;
    Count crossings=std::count_if(gaps.begin(),gaps.end(),[&](double v){return reverse?v>=0:v<=0;});
    pairs.emplace_back(Object{{"turns",Json(List{number(k-1),number(k)})},{"nodes",number(gaps.size())},
        {"gap_um_p10_p50_p90",pct},{"crossing_share",number(double(crossings)/gaps.size(),5)}});
}
} // namespace

std::string spiral_quality(const Path& config,const Path& output) {
    auto file=fs::canonical(config);
    auto out=fs::canonical(fs::absolute(output).parent_path())/output.filename();
    check(out.has_filename() && !fs::exists(fs::symlink_status(out)),"expected a new output directory");
    auto hash=file_hash(file);
    auto job=read_json(file);
    keys(job,{"schema","umbilicus","z_step_um","turns"});
    check(!job.has("schema") || job.at("schema").str()=="sprezzatura-spiral-quality-v1","invalid QC schema");
    double pitch=job.at("z_step_um").number();
    check(pitch>0 && std::isfinite(pitch),"expected positive row pitch");
    Axis axis;
    for (auto& value:job.at("umbilicus").array()) {
        auto point=xyz(value);
        check(axis.empty() || (point[2]>axis.back()[2] && std::isfinite(point[2]-axis.back()[2])),
              "expected increasing Z axis");
        axis.push_back(point);
    }
    check(axis.size()>=2,"axis needs two samples");
    const auto& requests=job.at("turns").array();
    check(!requests.empty() && requests.size()<=32768,"invalid number of turns");
    std::map<int,const Json*> turns;
    for (auto& item:requests) {
        auto k=item.at("turn").integer();
        check(k>=-2147483647 && k<=2147483647 && turns.emplace(int(k),&item).second,"invalid or duplicate turn");
    }
    Inputs inputs{file.parent_path(),out,{}};
    List per_turn,pairs;
    std::optional<Radii> last;
    std::int64_t previous=0;
    for (const auto& [k,item]:turns) {
        Radii radii{};
        auto grid=inputs.read(*item,k,pitch);
        auto qc=measure(grid,axis,pitch,radii);
        per_turn.emplace_back(Object{{"turn",number(k)},{"rows",Json(List{number(grid.first),number(grid.first+grid.rows)})},
            {"cut_recovered_nodes",number(std::count(grid.recovered.begin(),grid.recovered.end(),1))},{"qc",qc}});
        if (last && previous+1==k) compare(pairs,*last,radii,k);
        last=std::move(radii);
        previous=k;
    }
    check(file_hash(file)==hash,"recipe changed");
    Object sources;
    for (auto& [path,digest]:inputs.hashes) {
        check(artifact_hash(path)==digest,"source changed");
        sources.emplace(path.string(),Json(digest));
    }
    auto result=Json(Object{{"schema",Json(std::string("sprezzatura-spiral-quality-v1"))},
        {"physical_acceptance",Json(false)},{"config_sha256",Json(hash)},{"sources",Json(std::move(sources))},
        {"per_turn",Json(std::move(per_turn))},{"pairs",Json(std::move(pairs))}}).dump();
    check(result.size()<=16*1024*1024,"report too large, process fewer turns");
    transaction::Staging stage(out.parent_path());
    transaction::save_json(stage.path()/"SPIRAL-QUALITY.json",result);
    stage.publish(out);
    return result;
}
} // namespace wf::flow
