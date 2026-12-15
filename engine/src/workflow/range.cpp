#include "wf/range.hpp"
#include "wf/arrays.hpp"
#include "wf/pipeline.hpp"
#include "wf/session.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numbers>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace wf::flow {
namespace {
namespace fs=std::filesystem;
using Tick=std::int64_t;
using Size=std::size_t;
using Object=Json::Object;
using List=Json::List;
using Counts=std::map<std::string,Size>;
constexpr Tick max_tick=Tick(1)<<50;
constexpr auto schema="sprezzatura.range.v1";
constexpr double eps=128*std::numeric_limits<double>::epsilon();

void check(bool ok,const char* why) {
    if (!ok) throw std::invalid_argument(why);
}
void keys(const Json& input,std::initializer_list<std::string_view> names) {
    for (auto& [key,value]:input.object())
        check(std::find(names.begin(),names.end(),key)!=names.end(),"unknown range option");
}
Json word(const std::string& s) { return Json(s); }
template<class T> Json num(T x) {
    check(std::isfinite(x),"nonfinite range result");
    char buffer[64];
    auto [end,err]=std::to_chars(buffer,buffer+sizeof buffer,x);
    check(err==std::errc{},"range result overflow");
    return Json(Json::Number{std::string(buffer,end)});
}
Json counts(const Counts& levels) {
    Object result;
    for (auto& [state,n]:levels) result[state]=num(n);
    return Json(std::move(result));
}
Vec xyz(const Json& item) {
    auto& v=item.array();
    check(v.size()==3,"expected XYZ triple");
    Vec result{v[0].number(),v[1].number(),v[2].number()};
    for (double x:result) check(std::isfinite(x),"nonfinite position");
    return result;
}
Json position(const Vec& v) { return Json(List{num(v[0]),num(v[1]),num(v[2])}); }

// Keep all decimal digits until after multiplication. A binary double can
// round an off-lattice endpoint onto an integer tick, even near W = -60.
Tick tick(const Json& value,Tick samples) {
    auto s=value.is_number()?value.dump():value.str();
    check(!s.empty() && s.size()<=256,"invalid decimal bound");
    Size i=(s[0]=='-' || s[0]=='+');
    std::string digits;
    bool dot=false;
    int power=0;
    for (;i<s.size() && s[i]!='e' && s[i]!='E';++i) {
        if (!dot && s[i]=='.') { dot=true; continue; }
        check(s[i]>='0' && s[i]<='9',"invalid decimal digit");
        digits+=s[i];
        power-=dot;
    }
    check(!digits.empty(),"missing decimal digits");
    if (i<s.size()) {
        ++i;
        bool negative=i<s.size() && s[i]=='-';
        if (i<s.size() && (negative || s[i]=='+')) ++i;
        check(i<s.size(),"invalid decimal exponent");
        int exponent=0;
        for (;i<s.size();++i) {
            check(s[i]>='0' && s[i]<='9' && exponent<1000,"invalid decimal exponent");
            exponent=exponent*10+s[i]-'0';
        }
        power+=negative?-exponent:exponent;
    }
    Tick carry=0;
    for (auto p=digits.rbegin();p!=digits.rend();++p) {
        carry+=(*p-'0')*samples;
        *p=char('0'+carry%10);
        carry/=10;
    }
    digits=std::to_string(carry)+digits;
    digits.erase(0,digits.find_first_not_of('0'));
    if (digits.empty()) return 0;
    while (power<0 && digits.back()=='0') { digits.pop_back(); ++power; }
    check(power>=0 && power<=16 && digits.size()+power<=16,"W bound off lattice or out of range");
    digits.append(power,'0');
    auto result=std::stoll(digits);
    check(result<=max_tick,"tick out of range");
    return s[0]=='-'?-result:result;
}
struct Span {
    Tick low,high;
    Json json() const { return Json(List{num(low),num(high)}); }
};
Span interval(const Json& values,Tick samples) {
    auto& v=values.array();
    check(v.size()==2,"two endpoints required");
    Span span{tick(v[0],samples),tick(v[1],samples)};
    check(span.low<span.high,"expected increasing interval");
    return span;
}

struct Request {
    Path output,base;
    std::map<Path,std::string> hashes;
    Json config;
    Request(const Path& path,const Path& out)
        : output(fs::absolute(out)),base(path.parent_path()) {
        check(out.has_filename() && out.filename()!="." && out.filename()!=".." &&
              out.native().find('\0')==std::string::npos,"invalid range output");
        output=fs::canonical(output.parent_path())/out.filename();
        check(!fs::exists(fs::symlink_status(output)),"output already exists");
        pin(path);
        config=read_json(path);
    }
    std::string pin(const Path& path) {
        check(!path.empty() && path.native().find('\0')==std::string::npos,"invalid range input");
        auto rel=output.lexically_relative(fs::canonical(path));
        check(!rel.empty() && *rel.begin()=="..","output under input");
        auto [it,inserted]=hashes.try_emplace(path);
        if (inserted) it->second=artifact_hash(path);
        return it->second;
    }
    std::pair<Path,std::string> source(const Json& spec) {
        if (spec.is_object()) keys(spec,{"path","sha256"});
        auto& name=spec.is_object()?spec.at("path").str():spec.str();
        check(!name.empty(),"empty range input path");
        Path path=base/name;
        auto digest=pin(path);
        if (spec.is_object()) check(spec.at("sha256").str()==digest,"range input checksum mismatch");
        return {path,digest};
    }
    std::string finish(transaction::Staging& stage,const char* name,const Json& receipt) const {
        auto result=receipt.dump();
        transaction::save_json(stage.path()/name,result);
        for (auto& [p,digest]:hashes) check(artifact_hash(p)==digest,"range input changed");
        stage.publish(output);
        return result;
    }
};

struct RangeRecipe {
    Vec origin,spacing;
    std::vector<Vec> axis;
    Tick h,samples;
    double step,edge;
    bool allow_gaps;
    Shape dims;
    explicit RangeRecipe(const Json& r) : origin(xyz(r.at("origin_xyz"))),spacing(xyz(r.at("spacing_xyz"))),
        h(r.at("h").integer()),samples(r.has("samples_per_w")?r.at("samples_per_w").integer():1000),
        step(r.at("sheet_step").number()),edge(r.has("max_edge_world") && !r.at("max_edge_world").is_null()?
        r.at("max_edge_world").number():std::numeric_limits<double>::infinity()),allow_gaps(false) {
        check(h==1 || h==-1,"invalid handedness");
        check(samples>=4 && samples<=1000000,"invalid samples_per_w");
        check(step>0 && std::isfinite(step) && edge>0,"invalid range scale");
        for (auto d:spacing) check(d>0 && std::isfinite(1/d),"invalid spacing");
        if (r.has("ray_support")) {
            allow_gaps=r.at("ray_support").str()=="root";
            check(allow_gaps || r.at("ray_support").str()=="all","invalid ray support");
        }
        for (auto& point:r.at("umbilicus").array()) {
            auto p=xyz(point);
            check(axis.empty() || p[2]>axis.back()[2],"umbilicus Z must increase");
            axis.push_back(p);
        }
        check(axis.size()>=2,"incomplete umbilicus");
    }
    Json identity(const std::string& field,const std::string& mask) const {
        List points;
        for (auto& p:axis) points.push_back(position(p));
        return Json(Object{{"algorithm",word("radial-cell-quadratic-v1")},{"field_sha256",word(field)},
            {"mask_sha256",mask.empty()?Json():word(mask)},{"origin_xyz",position(origin)},
            {"spacing_xyz",position(spacing)},{"shape_zyx",Json(List{num(dims[0]),num(dims[1]),num(dims[2])})},
            {"sheet_step",num(step)},{"h",num(h)},{"samples_per_w",num(samples)},
            {"max_edge_world",std::isfinite(edge)?num(edge):Json()},{"ray_support",word(allow_gaps?"root":"all")},
            {"umbilicus",Json(std::move(points))}});
    }
};

// Cache a full plane if it fits. Otherwise read only the active cell.
struct Plane {
    const ArrayReader& field;
    const std::optional<ArrayReader>& mask;
    Size z,nx;
    Array values,valid;
    Plane(const ArrayReader& f,const std::optional<ArrayReader>& m,Size iz,Size bytes)
        : field(f),mask(m),z(iz),nx(field.shape()[2]) {
        auto ny=f.shape()[1];
        if (bytes/sizeof(double)/(mask?2:1)/nx>=ny && 67108864/nx>=ny) {
            values=field.crop({z,0,0},{z+1,ny,nx});
            if (mask) valid=mask->crop({z,0,0},{z+1,ny,nx});
        }
    }
    bool cell(Size x,Size y,std::array<double,4>& out) const {
        bool cached=!values.data.empty();
        Array a,b;
        if (!cached) {
            a=field.crop({z,y,x},{z+1,y+2,x+2});
            if (mask) b=mask->crop({z,y,x},{z+1,y+2,x+2});
        }
        for (Size i=0;i<4;++i) {
            Size j=cached?(y+i/2)*nx+x+i%2:i;
            if (mask) {
                double v=(cached?valid:b).data.at(j);
                check(v==0 || v==1,"range mask must be binary");
                if (!v) return false;
            }
            out[i]=(cached?values:a).data.at(j);
            if (!std::isfinite(out[i])) return false;
        }
        return true;
    }
};

struct Roots {
    std::array<double,2> values{};
    int size=0;
    bool bad=false;
    void add(double u) {
        if (u>=-eps && u<=1+eps) values[size++]=std::clamp(u,0.,1.);
    }
};
Roots quadratic(double a,double b,double c) {
    check(std::isfinite(a) && std::isfinite(b) && std::isfinite(c),"radial polynomial overflow");
    double scale=std::max({std::abs(a),std::abs(b),std::abs(c)});
    Roots roots;
    if (scale==0) { roots.bad=true; return roots; }
    a/=scale; b/=scale; c/=scale;
    if (std::abs(a)<=eps) {
        if (std::abs(b)<=eps) roots.bad=std::abs(c)<=eps;
        else roots.add(-c/b);
    } else {
        double d=b*b-4*a*c, tolerance=eps*(b*b+std::abs(4*a*c));
        if (std::abs(d)<=tolerance) {
            roots.add(-b/(2*a));
            roots.bad=roots.size>0;
        } else if (d>0) {
            double q=-.5*(b+std::copysign(std::sqrt(d),b));
            roots.add(std::min(q/a,c/q));
            roots.add(std::max(q/a,c/q));
        }
    }
    return roots;
}

using XY=std::array<double,2>;
XY direction(Tick t,const RangeRecipe& r) {
    // W_ref = -60 is an integer. Its contribution vanishes modulo one turn.
    Tick phase=((r.h*t)%r.samples+r.samples)%r.samples;
    if (4*phase%r.samples==0) {
        constexpr XY axes[]={{1,0},{0,1},{-1,0},{0,-1}};
        return axes[4*phase/r.samples];
    }
    double angle=2*std::numbers::pi*(double(phase)/r.samples);
    return {std::cos(angle),std::sin(angle)};
}
struct Node {
    std::string state="center_unsupported";
    Size gaps=0;
    Vec point{};
    std::vector<double> roots;
};
Node ray(const Plane& plane,const RangeRecipe& r,Tick t) {
    Node node;
    double z=r.origin[2]+plane.z*r.spacing[2];
    check(std::isfinite(z),"Z coordinate overflow");
    auto& axis=r.axis;
    if (z<axis.front()[2] || z>axis.back()[2]) return node;
    auto right=std::lower_bound(axis.begin()+1,axis.end(),z,
                                [](auto& p,double x){ return p[2]<x; });
    auto& left=*(right-1);
    XY center,p,v,dir=direction(t,r);
    Size n[]={r.dims[2]-1,r.dims[1]-1};
    double far=std::numeric_limits<double>::infinity();
    for (int i=0;i<2;++i) {
        center[i]=z==(*right)[2]?(*right)[i]:
            left[i]+((*right)[i]-left[i])/((*right)[2]-left[2])*(z-left[2]);
        p[i]=(center[i]-r.origin[i])/r.spacing[i];
        check(std::isfinite(p[i]),"umbilicus interpolation overflow");
        if (p[i]<0 || p[i]>n[i]) return node;
        v[i]=dir[i]/r.spacing[i];
        if (v[i]) far=std::min(far,((v[i]>0?n[i]:0)-p[i])/v[i]);
    }
    check(std::isfinite(far),"ray length overflow");
    if (far<=0) { node.state="no_root"; return node; }
    std::vector<double> cuts{0,far};
    for (int i=0;i<2;++i) if (v[i]) {
        for (Size j=0;j<=n[i];++j) {
            double d=(j-p[i])/v[i];
            if (d>0 && d<far) cuts.push_back(d);
        }
    }
    std::sort(cuts.begin(),cuts.end());
    cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
    bool supported=false,bad=false,after_gap=false;
    double tolerance=1e-10*std::max(1.,far),last_slope=0,target=(double(t)/r.samples)*r.step;
    auto& roots=node.roots;
    for (Size j=1;j<cuts.size();++j) {
        double lo=cuts[j-1],hi=cuts[j];
        auto index=[&](int i) {
            auto mid=p[i]+v[i]*((lo+hi)/2);
            check(std::isfinite(mid),"ray midpoint overflow");
            return Size(std::clamp(std::floor(mid),0.,double(n[i]-1)));
        };
        Size ix=index(0),iy=index(1);
        std::array<double,4> f;
        if (!plane.cell(ix,iy,f)) {
            ++node.gaps;
            bad|=!roots.empty() && lo-roots.back()<=tolerance;
            after_gap=true;
            continue;
        }
        supported=true;
        double x=p[0]+v[0]*lo-ix,y=p[1]+v[1]*lo-iy,dx=v[0]*(hi-lo),dy=v[1]*(hi-lo);
        double cross=f[3]-f[1]-f[2]+f[0];
        double a=cross*dx*dy;
        double b=(f[1]-f[0])*dx+(f[2]-f[0])*dy+cross*(x*dy+y*dx);
        double c=f[0]+(f[1]-f[0])*x+(f[2]-f[0])*y+cross*x*y-target;
        auto candidates=quadratic(a,b,c);
        bad|=candidates.bad;
        for (int k=0;k<candidates.size;++k) {
            double u=candidates.values[k],radius=lo+u*(hi-lo),slope=2*a*u+b;
            bad|=after_gap && radius-lo<=tolerance;
            if (!roots.empty() && std::abs(radius-roots.back())<=tolerance) {
                // Deduplicate an exact shared endpoint. A slope reversal
                // is a touch, and two nearby distinct roots are ambiguous.
                if (radius==lo && roots.back()==lo) {
                    bad|=slope==0 || last_slope==0 || (slope>0)!=(last_slope>0);
                    last_slope=slope;
                    continue;
                }
                bad=true;
            }
            roots.push_back(radius);
            last_slope=slope;
        }
        after_gap=false;
    }
    if (node.gaps && (!supported || !r.allow_gaps)) node.state="unsupported";
    else if (bad || (!roots.empty() && roots.front()<=tolerance)) node.state="degenerate";
    else if (roots.empty()) node.state="no_root";
    else if (roots.size()>1) node.state="multiple";
    else {
        node.state="unique";
        node.point={center[0]+dir[0]*roots[0],center[1]+dir[1]*roots[0],z};
        for (double value:node.point) check(std::isfinite(value),"range coordinate overflow");
    }
    return node;
}

Path column_path(const Path& data,Tick t) { return data/"nodes"/(std::to_string(t)+".tsv"); }
std::ofstream writer(const Path& path) {
    std::ofstream out(path,std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    return out;
}
void compute_block(const Path& data,Tick start,Tick stop,const RangeRecipe& r,Size cache,
                   const ArrayReader& field,const std::optional<ArrayReader>& mask) {
    std::vector<std::ofstream> files;
    for (auto t=start;t<stop;++t) files.push_back(writer(column_path(data,t)));
    for (Size z=0;z<r.dims[0];++z) {
        Plane plane(field,mask,z,cache);
        for (auto t=start;t<stop;++t) {
            auto node=ray(plane,r,t);
            auto& out=files[t-start];
            out<<t<<'\t'<<z<<'\t'<<node.state<<'\t'<<node.gaps<<'\t'<<node.roots.size();
            for (auto x:node.roots) out<<'\t'<<x;
            if (node.state=="unique") for (auto x:node.point) out<<'\t'<<x;
            out<<'\n';
        }
    }
    for (auto& file:files) file.close();
}

// Reuse complete groups only. The request binds source content and block
// boundaries. Plane caching is a local performance choice.
void checkpoint_block(const Path& part,const Path& data,Tick start,Tick stop,
                      const RangeRecipe& recipe,Size cache,const ArrayReader& field,
                      const std::optional<ArrayReader>& mask) {
    if (!fs::exists(fs::symlink_status(part))) {
        transaction::Staging stage(part.parent_path());
        fs::create_directory(stage.path()/"nodes");
        compute_block(stage.path(),start,stop,recipe,cache,field,mask);
        transaction::save_json(stage.path()/"BLOCK.json",Json(Object{
            {"start",num(start)},{"stop",num(stop)},
            {"sha256",word(artifact_hash(stage.path()/"nodes"))}}).dump());
        stage.publish(part);
    }
    check(fs::is_directory(fs::symlink_status(part)) &&
          fs::is_directory(fs::symlink_status(part/"nodes")) &&
          fs::is_regular_file(fs::symlink_status(part/"BLOCK.json")),"invalid range checkpoint");
    auto receipt=read_json(part/"BLOCK.json");
    check(receipt.at("start").integer()==start && receipt.at("stop").integer()==stop &&
          receipt.at("sha256").str()==artifact_hash(part/"nodes"),"damaged range checkpoint");
    for (auto t=start;t<stop;++t) fs::copy_file(column_path(part,t),column_path(data,t));
}

struct Sample {
    Vec xyz{};
    bool unique=false;
    Size id=0;
};
using Column=std::vector<Sample>;
Column read_column(const Path& data,Tick t,Span z,Counts& states) {
    std::ifstream input(column_path(data,t));
    input.imbue(std::locale::classic());
    input.exceptions(std::ios::badbit|std::ios::failbit);
    Column samples(z.high-z.low+1);
    std::string line;
    for (Tick i=0;i<=z.high;++i) {
        std::getline(input,line);
        if (i<z.low) continue;
        std::istringstream record(line);
        record.imbue(std::locale::classic());
        record.exceptions(std::ios::badbit|std::ios::failbit);
        Tick col,row;
        Size gaps,count;
        std::string state;
        record>>col>>row>>state>>gaps>>count;
        check(col==t && row==i,"damaged range column");
        check(state=="unique" || state=="center_unsupported" || state=="degenerate" ||
              state=="unsupported" || state=="no_root" || state=="multiple","unknown range state");
        ++states[state];
        for (Size j=0;j<count;++j) {
            double radius;
            record>>radius;
            check(radius>=0 && std::isfinite(radius),"invalid radius");
        }
        if (state=="unique") {
            check(count==1,"invalid unique node");
            auto& sample=samples[i-z.low];
            sample.unique=true;
            for (double& x:sample.xyz) {
                record>>x;
                check(std::isfinite(x),"invalid node");
            }
        }
        check(record.eof(),"unexpected node data");
    }
    return samples;
}
Vec diff(const Vec& u,const Vec& v) { return {u[0]-v[0],u[1]-v[1],u[2]-v[2]}; }
double norm(const Vec& v) {
    return std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
}
double area(const Vec& u,const Vec& v) {
    return norm({u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]})/2;
}
struct Cell {
    const char* state;
    double area;
};
Cell evaluate(const std::array<Sample*,4>& corners,double edge) {
    for (auto p:corners) if (!p->unique) return {"node_rejected",0};
    auto a=corners[0]->xyz,b=corners[1]->xyz,c=corners[2]->xyz,d=corners[3]->xyz;
    Vec ab=diff(b,a),ac=diff(c,a),ad=diff(d,a);
    if (norm(ab)>edge || norm(diff(c,b))>edge || norm(diff(d,c))>edge || norm(ad)>edge ||
        norm(ac)>edge) return {"long_edge",0};
    double first=area(ab,ac),second=area(ac,ad);
    check(std::isfinite(first+second),"area overflow");
    if (first==0 || second==0) return {"degenerate",0};
    return {"accepted",first+second};
}

// Keep the preceding and current columns only. Assign a vertex ID on
// first use so rejected cells cannot create isolated OBJ vertices.
Json mesh(const Path& data,const Path& out,Span bounds,Span z,Span core,double edge) {
    auto obj=writer(out/"mesh.obj"),trace=writer(out/"vertices.csv"),audit=writer(out/"cells.csv");
    trace<<"vertex,tick,z\n";
    audit<<"tick,z,state,core,first_face\n";
    Size vertices=0,faces=0,owned=0;
    double total=0;
    Counts nodes,cells;
    auto left=read_column(data,bounds.low,z,nodes);
    for (Tick t=bounds.low;t<bounds.high;++t) {
        auto right=read_column(data,t+1,z,nodes);
        bool owner=t>=core.low && t<core.high;
        for (Size j=0;j+1<left.size();++j) {
            std::array<Sample*,4> corners{&left[j],&right[j],&right[j+1],&left[j+1]};
            auto cell=evaluate(corners,edge);
            ++cells[cell.state];
            audit<<t<<','<<(z.low+Tick(j))<<','<<cell.state<<','<<owner<<',';
            if (!cell.area) { audit<<"0\n"; continue; }
            audit<<(faces+1)<<'\n';
            for (Size k=0;k<4;++k) if (!corners[k]->id) {
                auto& sample=*corners[k];
                sample.id=++vertices;
                trace<<vertices<<','<<(t+(k==1 || k==2))<<','<<(z.low+Tick(j)+(k>=2))<<'\n';
                obj<<"v "<<sample.xyz[0]<<' '<<sample.xyz[1]<<' '<<sample.xyz[2]<<'\n';
            }
            obj<<"f "<<corners[0]->id<<' '<<corners[1]->id<<' '<<corners[2]->id<<'\n'
               <<"f "<<corners[0]->id<<' '<<corners[2]->id<<' '<<corners[3]->id<<'\n';
            faces+=2;
            if (owner) owned+=2;
            total+=cell.area;
        }
        left=std::move(right);
    }
    obj.close(); trace.close(); audit.close();
    if (!faces) fs::remove(out/"mesh.obj");
    return Json(Object{{"ticks",bounds.json()},{"z",z.json()},{"core_ticks",core.json()},
        {"status",word(faces?"RANGE_READY":"EMPTY")},
        {"vertices",num(nodes.contains("unique")?nodes.at("unique"):0)},
        {"mesh_vertices",num(vertices)},{"faces",num(faces)},
        {"core_faces",num(owned)},{"area_world2",num(total)},{"node_states",counts(nodes)},
        {"cell_states",counts(cells)}});
}

std::string publish_range(Request& req,transaction::Staging& stage,const Json& id,Span bounds) {
    Path data=stage.path()/"data";
    auto nz=id.at("shape_zyx").array().at(0).integer();
    auto edge=id.at("max_edge_world");
    auto report=mesh(data,data,bounds,{0,nz-1},bounds,
                     edge.is_null()?std::numeric_limits<double>::infinity():edge.number()).object();
    report["schema"]=word(schema);
    report["recipe"]=id;
    report["recipe_sha256"]=word(wf::sha256(id.dump()));
    report["payload_sha256"]=word(artifact_hash(data));
    report["physical_acceptance"]=Json(false);
    report["self_intersection"]=word("UNMEASURED");
    return req.finish(stage,"RANGE.json",Json(std::move(report)));
}

struct Range {
    Path data;
    Json id;
    Span bounds;
    Tick nz,samples;
    std::string digest;
    Range(Request& req,const Json& path) {
        auto [dir,hash]=req.source(path);
        digest=hash;
        data=dir/"data";
        auto report=read_json(dir/"RANGE.json");
        check(report.at("schema").str()==schema,"unknown range format");
        id=report.at("recipe");
        check(report.at("recipe_sha256").str()==wf::sha256(id.dump()) &&
              report.at("payload_sha256").str()==artifact_hash(data),"range checksum mismatch");
        bounds=interval(report.at("ticks"),1);
        nz=id.at("shape_zyx").array().at(0).integer();
        samples=id.at("samples_per_w").integer();
        check(id.at("algorithm").str()=="radial-cell-quadratic-v1","unknown range algorithm");
        check(nz>=2 && nz<=max_tick && samples>=4 && samples<=1000000,"invalid range dimensions");
        check(report.at("z").dump()==Span{0,nz-1}.json().dump() &&
              report.at("core_ticks").dump()==bounds.json().dump(),"inconsistent range bounds");
        check(Size(bounds.high-bounds.low+1)==Size(std::distance(fs::directory_iterator(data/"nodes"),
              fs::directory_iterator())),"range node count mismatch");
    }
};
} // namespace

std::string extract_range(const Path& config,const Path& output) {
    Request req(config,output);
    auto& r=req.config;
    keys(r,{"schema","field","mask","origin_xyz","spacing_xyz","umbilicus","h","w_range","samples_per_w",
            "sheet_step","max_edge_world","ray_support","block_ticks","cache_bytes"});
    check(!r.has("schema") || r.at("schema").str()=="sprezzatura-extract-range-v1","unknown extract schema");
    RangeRecipe recipe(r);
    auto bounds=interval(r.at("w_range"),recipe.samples);
    auto block=r.has("block_ticks")?r.at("block_ticks").size_value():16;
    auto cache=r.has("cache_bytes")?r.at("cache_bytes").size_value():32*1024*1024;
    check(block>=1 && block<=128 && cache<=(1ull<<30),"invalid range workspace");
    check(bounds.high-bounds.low<=1999996,"split large range into smaller intervals");
    auto [path,field_hash]=req.source(r.at("field"));
    ArrayReader field(path);
    check(field.shape().size()==3,"expected ZYX range field");
    for (Size i=0;i<3;++i) {
        recipe.dims[i]=field.shape()[i];
        check(recipe.dims[i]>=2 && recipe.dims[i]<=Size(max_tick),"invalid range field shape");
    }
    std::optional<ArrayReader> mask;
    std::string mask_hash;
    if (r.has("mask")) {
        auto [p,hash]=req.source(r.at("mask"));
        mask_hash=hash;
        mask.emplace(p);
        check(mask->shape()==field.shape(),"range mask shape mismatch");
    }
    auto id=recipe.identity(field_hash,mask_hash);
    auto request=Json(Object{{"schema",word(schema)},{"recipe",id},{"ticks",bounds.json()},
                             {"block_ticks",num(block)}}).dump();
    Path partial=req.output.string()+".partial";
    for (auto& [input,hash]:req.hashes) {
        auto path=fs::canonical(input);
        auto rel=path.lexically_relative(partial);
        check(!rel.empty() && *rel.begin()=="..","input under range checkpoint");
    }
    if (!fs::exists(fs::symlink_status(partial))) {
        transaction::Staging init(req.output.parent_path());
        transaction::save_json(init.path()/"REQUEST.json",request);
        init.publish(partial);
    }
    transaction::Lease lock(partial,false);
    check(!fs::exists(fs::symlink_status(req.output)),"output already exists");
    check(fs::is_regular_file(fs::symlink_status(partial/"REQUEST.json")) &&
          read_json(partial/"REQUEST.json").dump()==request,"range checkpoint request mismatch");
    transaction::Staging stage(req.output.parent_path());
    Path data=stage.path()/"data";
    fs::create_directories(data/"nodes");
    for (Tick start=bounds.low;start<=bounds.high;start+=Tick(block)) {
        Tick stop=std::min(bounds.high+1,start+Tick(block));
        checkpoint_block(partial/std::to_string(start),data,start,stop,recipe,cache,field,mask);
    }
    auto result=publish_range(req,stage,id,bounds);
    // Remove only files that were consumed. A stale temporary folder
    // from an interrupted writer cannot cause unrelated data loss.
    std::error_code ec;
    for (Tick start=bounds.low;start<=bounds.high;start+=Tick(block)) {
        auto part=partial/std::to_string(start);
        for (Tick t=start;t<std::min(bounds.high+1,start+Tick(block));++t)
            fs::remove(column_path(part,t),ec);
        fs::remove(part/"nodes",ec);
        fs::remove(part/"BLOCK.json",ec);
        fs::remove(part,ec);
    }
    fs::remove(partial/"REQUEST.json",ec);
    fs::remove(partial,ec);
    return result;
}

std::string join_ranges(const Path& config,const Path& output) {
    Request req(config,output);
    keys(req.config,{"schema","inputs"});
    check(!req.config.has("schema") || req.config.at("schema").str()=="sprezzatura-join-ranges-v1",
          "unknown join schema");
    std::vector<Range> ranges;
    for (auto& path:req.config.at("inputs").array()) ranges.emplace_back(req,path);
    check(ranges.size()>=2,"join requires two or more ranges");
    std::sort(ranges.begin(),ranges.end(),[](auto& a,auto& b){return a.bounds.low<b.bounds.low;});
    auto bounds=ranges.front().bounds;
    auto& id=ranges.front().id;
    transaction::Staging stage(req.output.parent_path());
    Path data=stage.path()/"data";
    fs::create_directories(data/"nodes");
    for (auto& range:ranges) {
        check(range.id.dump()==id.dump(),"incompatible range recipes");
        check(range.bounds.low<=bounds.high,"ranges must share an endpoint or overlap");
        bounds.high=std::max(bounds.high,range.bounds.high);
        check(bounds.high-bounds.low<=1999996,"joined range too large");
        for (Tick t=range.bounds.low;t<=range.bounds.high;++t) {
            auto source=column_path(range.data,t),dest=column_path(data,t);
            if (fs::exists(dest)) check(file_hash(source)==file_hash(dest),"range overlap mismatch");
            else fs::copy_file(source,dest);
        }
    }
    return publish_range(req,stage,id,bounds);
}

namespace {
std::vector<Span> split(Span full,Tick limit) {
    auto length=full.high-full.low;
    auto count=(length-1)/limit+1;
    check(count<=10000,"too many range pieces");
    std::vector<Span> parts;
    Tick edge=full.low;
    for (Tick i=1;i<=count;++i) {
        Tick next=full.low+i*(length/count)+i*(length%count)/count;
        parts.push_back({edge,next});
        edge=next;
    }
    return parts;
}
} // namespace

std::string cut_range(const Path& config,const Path& output) {
    Request req(config,output);
    auto& r=req.config;
    keys(r,{"schema","input","max_turns","z_samples","overlap_ticks","columns"});
    check(!r.has("schema") || r.at("schema").str()=="sprezzatura-cut-range-v1","unknown cut schema");
    Range range(req,r.at("input"));
    Tick width=r.has("max_turns")?tick(r.at("max_turns"),range.samples):3*range.samples;
    Tick pad=r.has("overlap_ticks")?r.at("overlap_ticks").integer():0;
    Tick depth=r.has("z_samples")?r.at("z_samples").integer():range.nz;
    check(width>0 && pad>=0 && pad<=(width-1)/2 && depth>=2,"invalid range piece limits");
    std::vector<Span> columns;
    if (r.has("columns")) {
        Tick start=range.bounds.low;
        for (auto& pair:r.at("columns").array()) {
            auto col=interval(pair,range.samples);
            check(col.low>=start && col.high<=range.bounds.high,"invalid range column order or bounds");
            columns.push_back(col);
            start=col.high;
        }
        check(!columns.empty(),"empty range columns");
    } else columns.push_back(range.bounds);
    auto z_parts=split({0,range.nz-1},depth-1);
    auto& edge=range.id.at("max_edge_world");
    transaction::Staging stage(req.output.parent_path());
    List pieces;
    Size core_faces=0;
    for (Size i=0;i<columns.size();++i) {
        auto parts=split(columns[i],width-2*pad);
        check(parts.size()*z_parts.size()<=10000-pieces.size(),"too many range pieces");
        for (auto core:parts) {
            Span bounds{std::max(range.bounds.low,core.low-pad),std::min(range.bounds.high,core.high+pad)};
            for (auto z:z_parts) {
                auto name="piece-"+std::to_string(pieces.size());
                auto dir=stage.path()/name;
                fs::create_directory(dir);
                auto item=mesh(range.data,dir,bounds,z,core,edge.is_null()?
                               std::numeric_limits<double>::infinity():edge.number()).object();
                core_faces+=item.at("core_faces").size_value();
                item["column"]=num(i);
                item["directory"]=word(name);
                item["payload_sha256"]=word(artifact_hash(dir));
                pieces.emplace_back(std::move(item));
            }
        }
    }
    return req.finish(stage,"PIECES.json",Json(Object{{"schema",word("sprezzatura.range-pieces.v1")},
        {"range_sha256",word(range.digest)},{"core_faces",num(core_faces)},
        {"physical_acceptance",Json(false)},{"pieces",Json(std::move(pieces))}}));
}

} // namespace wf::flow
