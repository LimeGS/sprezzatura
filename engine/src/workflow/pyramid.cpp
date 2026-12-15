#include "wf/pyramid.hpp"
#include "wf/mesh.hpp"
#include "transactions.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <set>
#include <sstream>
#include <zlib.h>

namespace wf::flow {
namespace {
using transaction::require;
namespace fs = std::filesystem;
using Index = std::size_t;
using Bytes = std::vector<unsigned char>;
using Pair = std::pair<Index,Index>;
using std::to_string;

const Bytes signature{137,80,78,71,13,10,26,10};

void append(Bytes& bytes, unsigned v) {
    for (int i = 24; i >= 0; i -= 8) bytes.push_back((v >> i) & 255);
}
unsigned read32(const unsigned char* p) {
    return (unsigned(p[0])<<24) | (p[1]<<16) | (p[2]<<8) | p[3];
}
void chunk(Bytes& bytes, const char* name, const Bytes& data) {
    append(bytes,data.size());
    auto offset = bytes.size();
    bytes.insert(bytes.end(),name,name+4);
    bytes.insert(bytes.end(),data.begin(),data.end());
    append(bytes,crc32(0,bytes.data()+offset,4+data.size()));
}
void write_tile(const Path& path, Index w, Index h, const Bytes& rows) {
    Bytes header;
    header.reserve(13);
    append(header,w);
    append(header,h);
    for (unsigned char b : {8,4,0,0,0}) header.push_back(b);
    uLongf n = compressBound(rows.size());
    Bytes payload(n);
    require(compress2(payload.data(),&n,rows.data(),rows.size(),6)==Z_OK,"cannot encode tile");
    payload.resize(n);
    Bytes file = signature;
    chunk(file,"IHDR",header);
    chunk(file,"IDAT",payload);
    chunk(file,"IEND",{});
    std::ofstream stream(path,std::ios::binary);
    stream.exceptions(std::ios::failbit|std::ios::badbit);
    stream.write(reinterpret_cast<const char*>(file.data()),file.size());
    stream.close();
}

int paeth(int a,int b,int c) {
    int x=std::abs(b-c), y=std::abs(a-c), z=std::abs(a+b-2*c);
    return x<=y && x<=z ? a : y<=z ? b : c;
}

// Restrict input to the non-interlaced 8-bit formats emitted by the renderer.
Bytes read_tile(const Path& path, Index w, Index h) {
    require(fs::is_regular_file(fs::symlink_status(path)),"invalid PNG file");
    auto length=fs::file_size(path);
    require(length>=57 && length<=5*w*h+65536,"invalid PNG size");
    Bytes bytes(length),payload;
    std::ifstream in(path,std::ios::binary);
    in.exceptions(std::ios::badbit|std::ios::failbit);
    in.read(reinterpret_cast<char*>(bytes.data()),length);
    require(std::equal(signature.begin(),signature.end(),bytes.begin()),"invalid PNG signature");
    Index channels=0;
    bool ended=false,started=false,closed=false;
    for (Index offset=8; offset<length;) {
        require(!ended && length-offset>=12,"truncated PNG");
        auto p=bytes.data()+offset;
        Index n=read32(p);
        require(n<=length-offset-12 && crc32(0,p+4,n+4)==read32(p+8+n),"invalid PNG chunk");
        std::string_view type(reinterpret_cast<const char*>(p+4),4);
        p+=8;
        if (started && type!="IDAT") closed=true;
        if (type=="IHDR") {
            require(offset==8 && n==13 && read32(p)==w && read32(p+4)==h && p[8]==8 &&
                    !p[10] && !p[11] && !p[12],"unsupported PNG header or wrong tile size");
            channels=p[9]==0 ? 1 : p[9]==4 ? 2 : p[9]==2 ? 3 : p[9]==6 ? 4 : 0;
            require(channels,"unsupported PNG color type");
        } else if (type=="IDAT") {
            require(!closed,"nonconsecutive PNG data");
            started=true;
            payload.insert(payload.end(),p,p+n);
        }
        else if (type=="IEND") { require(n==0,"invalid PNG end"); ended=true; }
        else require((type[0]&32) && type!="tRNS","unsupported PNG chunk");
        offset+=n+12;
    }
    require(ended && channels && !payload.empty(),"incomplete PNG");
    Index stride=1+w*channels;
    Bytes raw(h*stride),pixels(w*h*2);
    uLongf n=raw.size();
    uLong consumed=payload.size();
    require(uncompress2(raw.data(),&n,payload.data(),&consumed)==Z_OK && n==raw.size() &&
            consumed==payload.size(),"invalid PNG stream");
    for (Index y=0;y<h;++y) {
        auto row=raw.data()+stride*y;
        int filter=*row++;
        require(filter<=4,"invalid PNG filter");
        for (Index i=0;i<w*channels;++i) {
            int a=i>=channels ? row[i-channels] : 0;
            int b=y ? (row-stride)[i] : 0;
            int c=y && i>=channels ? (row-stride)[i-channels] : 0;
            row[i]+=filter==1 ? a : filter==2 ? b : filter==3 ? (a+b)/2 : filter==4 ? paeth(a,b,c) : 0;
        }
        for (Index x=0;x<w;++x) {
            auto p=row+x*channels;
            Index j=2*(y*w+x);
            pixels[j]=channels<=2 ? p[0] : (19595*p[0]+38470*p[1]+7471*p[2]+32768)>>16;
            pixels[j+1]=channels%2 ? 255 : p[channels-1];
        }
    }
    return pixels;
}

Index coordinate(std::string_view s) {
    Index n=0;
    auto [end,ec]=std::from_chars(s.data(),s.data()+s.size(),n);
    require(ec==std::errc{} && end==s.data()+s.size(),"invalid tile offset");
    return n;
}
Path tile(const Path& dir, Index x, Index y) {
    return dir/(to_string(x)+"_"+to_string(y)+".png");
}

// Match Pillow LA BOX: premultiply, round each separable pass, then unpremultiply.
int box(const unsigned char* a, const unsigned char* b, int channel) {
    auto pixel=[channel](const unsigned char* p) {
        int t=p[0]*p[1]+128;
        return channel ? int(p[1]) : (t+(t>>8))>>8;
    };
    auto horizontal=[&](const unsigned char* p) { return (pixel(p)+pixel(p+2)+1)/2; };
    return (horizontal(a)+horizontal(b)+1)/2;
}
void halve(const Path& from,const Path& to,Index col,Index row,Index w,Index h,Index size) {
    Index x=2*col*size,y=2*row*size;
    Index width=std::min(size,(w-x+1)/2),height=std::min(size,(h-y+1)/2);
    Index stride=4*width;
    Bytes canvas(stride*2*height);
    for (Index i=0;i<2;++i) for (Index j=0;j<2;++j) {
        Path child=tile(from,2*col+i,2*row+j);
        if (!fs::exists(child)) continue;
        Index cw=std::min(size,w-x-i*size),ch=std::min(size,h-y-j*size);
        auto pixels=read_tile(child,cw,ch);
        for (Index r=0;r<ch;++r)
            std::copy_n(pixels.data()+r*2*cw,2*cw,canvas.data()+(j*size+r)*stride+i*size*2);
    }
    Bytes rows(height*(1+2*width));
    for (Index r=0;r<height;++r) for (Index c=0;c<width;++c) {
        auto a=canvas.data()+2*r*stride+4*c;
        int alpha=box(a,a+stride,1),value=box(a,a+stride,0);
        Index k=r*(1+2*width)+2*c+1;
        rows[k]=alpha ? std::min(255,255*value/alpha) : 0;
        rows[k+1]=alpha;
    }
    write_tile(tile(to,col,row),width,height,rows);
}
Path parent(const Path& output) {
    require(!output.filename().empty() && !fs::exists(fs::symlink_status(output)),"new output directory required");
    auto dir=fs::absolute(output).parent_path();
    fs::create_directories(dir);
    return dir;
}
} // namespace

std::string build_pyramid(const Path& component,const Path& output) {
    auto grid=read_json(component/"RENDER.json").at("grid");
    auto shape=grid.at("shape_yx").array();
    Index size=grid.at("tile_pixels").size_value();
    require(shape.size()==2 && size && size<=4096,"invalid render grid");
    Index h=shape[0].size_value(),w=shape[1].size_value();
    require(w && h && std::max(w,h)<=2147483647,"invalid image shape");
    require(fs::is_directory(fs::symlink_status(component/"png")),"invalid PNG directory");
    auto input=fs::canonical(component);
    auto destination=fs::weakly_canonical(fs::absolute(output));
    auto relative=destination.lexically_relative(input);
    require(!relative.empty() && *relative.begin()=="..","output must be outside the render component");
    Index level=std::bit_width(std::max(w,h)-1);
    transaction::Staging stage(parent(output));
    auto files=stage.path()/"w_files";
    auto source=files/to_string(level);
    fs::create_directories(source);
    std::set<Pair> tiles;
    for (auto& entry:fs::directory_iterator(component/"png")) {
        if (entry.path().extension()!=".png") continue;
        auto stem=entry.path().stem().string();
        auto dash=stem.find('-');
        require(dash!=std::string::npos,"expected Y-X.png");
        auto y=coordinate(stem.substr(0,dash)),x=coordinate(stem.substr(dash+1));
        require(x<w && y<h && x%size==0 && y%size==0 && tiles.emplace(x/size,y/size).second,
                "duplicate or misplaced tile");
        require(fs::is_regular_file(entry.symlink_status()) && fs::file_size(entry.path())<=5*size*size+65536,
                "invalid source tile");
        fs::copy_file(entry.path(),tile(source,x/size,y/size));
    }
    require(!tiles.empty(),"missing source tiles");
    if (!level) read_tile(tile(source,0,0),1,1);
    std::ofstream xml(stage.path()/"w.dzi");
    xml.exceptions(std::ios::badbit|std::ios::failbit);
    xml << R"(<?xml version="1.0" encoding="UTF-8"?>)" << '\n'
        << R"(<Image xmlns="http://schemas.microsoft.com/deepzoom/2008" TileSize=")" << size
        << R"(" Overlap="0" Format="png"><Size Width=")" << w << R"(" Height=")" << h << "\"/></Image>\n";
    xml.close();
    auto result=R"({"dzi":"w.dzi","width":)"+to_string(w)+",\"height\":"+to_string(h)+",\"tile\":"+to_string(size)+"}";
    while (level) {
        auto target=files/to_string(--level);
        fs::create_directory(target);
        std::set<Pair> parents;
        for (auto [x,y]:tiles) parents.emplace(x/2,y/2);
        for (auto [x,y]:parents) halve(source,target,x,y,w,h,size);
        tiles.swap(parents);
        source=target;
        w=(w+1)/2;
        h=(h+1)/2;
    }
    transaction::save_json(stage.path()/"PYRAMID.json",result);
    stage.publish(fs::absolute(output));
    return result;
}

namespace {
using Face = std::array<Index,3>;
constexpr Index absent=std::numeric_limits<Index>::max();

Vec minus(Vec x,const Vec& y) {
    for (Index k=0;k<3;++k) x[k]-=y[k];
    return x;
}
Vec scaled(Vec x,double scale) {
    for (double& v:x) v*=scale;
    return x;
}
Vec cross(Vec a,Vec b) {
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
double dot(Vec a,Vec b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
double squared(Vec a) { return dot(a,a); }
Vec normal(const Mesh& mesh,const Face& f) {
    auto& p=mesh.vertices;
    return cross(minus(p[f[1]],p[f[0]]),minus(p[f[2]],p[f[0]]));
}
double percentile(const std::vector<double>& sorted,double p) {
    double index=p*(sorted.size()-1);
    auto i=Index(index);
    return std::lerp(sorted[i],sorted[std::min(i+1,sorted.size()-1)],index-i);
}

// An edge joins the incident face corners at both ends. Disconnected sets
// of corners at the same vertex represent different sheets.
Index repair(Mesh& mesh) {
    for (auto p:mesh.vertices) require(std::isfinite(squared(p)),"invalid vertex");
    std::vector<double> areas;
    for (auto f:mesh.faces) {
        for (auto v:f) require(v<mesh.vertices.size(),"invalid face index");
        double area=std::sqrt(squared(normal(mesh,f)));
        require(std::isfinite(area),"invalid face area");
        areas.push_back(area);
    }
    std::sort(areas.begin(),areas.end());
    double cutoff=percentile(areas,0.5)*1e-6;
    std::erase_if(mesh.faces,[&](Face f){return std::sqrt(squared(normal(mesh,f)))<=cutoff;});
    require(!mesh.faces.empty(),"no nondegenerate triangles");
    std::vector<Index> parent(3*mesh.faces.size());
    std::iota(parent.begin(),parent.end(),0);
    auto root=[&](Index i) {
        while (parent[i]!=i) i=parent[i]=parent[parent[i]];
        return i;
    };
    auto next=[](Index i){return 3*(i/3)+(i+1)%3;};
    auto vertex=[&](Index i)->Index& {return mesh.faces[i/3][i%3];};
    std::map<Pair,Index> edges;
    for (Index i=0;i<parent.size();++i) {
        auto a=vertex(i),b=vertex(next(i));
        auto [it,inserted]=edges.emplace(std::minmax(a,b),i);
        if (inserted) continue;
        Index j=it->second;
        require(j!=absent && vertex(j)==b && vertex(next(next(j)))!=vertex(next(next(i))),
                "nonmanifold edge, duplicate triangle or mixed orientation");
        parent[root(i)]=root(next(j));
        parent[root(next(i))]=root(j);
        it->second=absent;
    }
    Index original=mesh.vertices.size();
    std::vector<bool> seen(original);
    std::vector<Index> assigned(parent.size(),absent);
    for (Index i=0;i<parent.size();++i) {
        auto& id=assigned[root(i)];
        Index key=vertex(i);
        if (id==absent) {
            id=seen[key] ? mesh.vertices.size() : key;
            if (seen[key]) mesh.vertices.push_back(mesh.vertices[key]);
            seen[key]=true;
        }
        vertex(i)=id;
    }
    return mesh.vertices.size()-original;
}

// Symmetric homogeneous quadric. Keep the original incident planes after
// a contraction so that later rounds still account for lost geometry.
struct Quadric {
    std::array<double,10> q{};
    void plane(Vec n,Vec p) {
        n=scaled(n,1/std::sqrt(squared(n)));
        std::array<double,4> v{n[0],n[1],n[2],-dot(n,p)};
        Index k=0;
        for (Index i=0;i<4;++i) for (Index j=i;j<4;++j)
            q[k++]+=v[i]*v[j]*(i==j ? 1 : 2);
    }
    double cost(Vec p) const {
        std::array<double,4> v{p[0],p[1],p[2],1};
        double sum=0;
        Index k=0;
        for (Index i=0;i<4;++i) for (Index j=i;j<4;++j)
            sum+=v[i]*v[j]*q[k++];
        require(std::isfinite(sum),"invalid contraction cost");
        return std::max(0.0,sum);
    }
    // Minimize x' A x + 2 b' x + c. Flat patches make A singular.
    // Reject ill-conditioned or distant solutions and fall back to the edge.
    bool minimum(Vec& point) const {
        const Vec a{q[0],q[1]/2,q[2]/2}, b{q[1]/2,q[4],q[5]/2}, c{q[2]/2,q[5]/2,q[7]};
        const Vec rhs{-q[3]/2,-q[6]/2,-q[8]/2};
        double det=dot(a,cross(b,c));
        double trace=q[0]+q[4]+q[7];
        if (!(det>1e-14*trace*trace*trace)) return false;
        point={dot(rhs,cross(b,c))/det,dot(a,cross(rhs,c))/det,dot(a,cross(b,rhs))/det};
        return true;
    }
    void merge(const Quadric& other) {
        for (Index i=0;i<q.size();++i) q[i]+=other.q[i];
    }
};

struct Candidate {
    double cost,length;
    Index a,b;
    Vec point;
    auto operator<=>(const Candidate&) const = default;
};

bool contract_round(Mesh& mesh,std::vector<Quadric>& metrics,Index target,bool initial) {
    const Index count=mesh.vertices.size();
    auto& vertices=mesh.vertices;
    std::vector<std::vector<Index>> incident(count);
    std::map<Pair,Index> edges;
    for (Index i=0;i<mesh.faces.size();++i) {
        auto f=mesh.faces[i];
        for (Index j=0;j<3;++j) {
            Index a=f[j],b=f[(j+1)%3];
            incident[a].push_back(i);
            auto [it,added]=edges.emplace(std::minmax(a,b),i);
            if (!added) it->second=absent;
            if (initial) metrics[a].plane(normal(mesh,f),vertices[a]);
        }
    }
    std::vector<bool> boundary(count);
    for (auto [edge,face]:edges) if (face!=absent) {
        auto [a,b]=edge;
        boundary[a]=boundary[b]=true;
        if (initial) {
            Vec n=cross(normal(mesh,mesh.faces[face]),minus(vertices[b],vertices[a]));
            metrics[a].plane(n,vertices[a]);
            metrics[b].plane(n,vertices[a]);
        }
    }
    std::vector<Candidate> queue;
    queue.reserve(edges.size());
    for (auto [edge,face]:edges) {
        auto [a,b]=edge;
        if (boundary[a] && boundary[b] && face==absent) continue;
        auto cost=[&](Vec p){return metrics[a].cost(p)+metrics[b].cost(p);};
        auto p=vertices[a],q=vertices[b];
        Vec mid=minus(p,scaled(minus(p,q),0.5));
        Vec best=boundary[a] ? p : q;
        if (boundary[a]==boundary[b]) {
            best=cost(p)<cost(q) ? p : q;
            if (cost(mid)<=cost(best)) best=mid;
            Quadric sum=metrics[a];
            sum.merge(metrics[b]);
            Vec optimum;
            if (sum.minimum(optimum) && squared(minus(mid,optimum))<=squared(minus(p,q)) &&
                cost(optimum)<cost(best)) best=optimum;
        }
        queue.push_back({cost(best),squared(minus(p,q)),a,b,best});
    }
    std::sort(queue.begin(),queue.end());
    Index remaining=mesh.faces.size();
    std::vector<bool> locked(count);
    for (auto& candidate:queue) {
        if (remaining<=target) break;
        // Re-evaluate neighbors before spending high error on distant edges.
        if (remaining<mesh.faces.size() && candidate.cost>queue[queue.size()/3].cost) break;
        auto a=candidate.a,b=candidate.b;
        if (locked[a] || locked[b]) continue;
        // Preserve the link of each edge. Disjoint one-rings make the
        // decisions in this pass independent of earlier accepted moves.
        std::set<Index> left,right;
        std::set<Pair> links;
        bool valid=true;
        Index shared=0;
        for (auto v:{a,b}) for (auto i:incident[v]) {
            auto f=mesh.faces[i];
            Index others[2]{},n=0;
            for (auto x:f) {
                if (locked[x]) valid=false;
                if (x!=a && x!=b) {
                    (v==a ? left : right).insert(x);
                    others[n++]=x;
                }
            }
            if (n==1) { if (v==a) ++shared; continue; }
            if (!links.emplace(std::minmax(others[0],others[1])).second) valid=false;
            Vec old=normal(mesh,f),saved=vertices[v];
            vertices[v]=candidate.point;
            Vec changed=normal(mesh,f);
            vertices[v]=saved;
            if (!(dot(old,changed)>0 && squared(changed)>1e-20*squared(old))) valid=false;
        }
        Index common=0;
        for (auto x:left) common+=right.contains(x);
        if (!valid || !shared || common!=shared || links.empty() || shared>=remaining) continue;
        for (auto v:{a,b}) for (auto i:incident[v]) {
            auto& f=mesh.faces[i];
            for (auto& x:f) {
                locked[x]=true;
                if (x==b) x=a;
            }
        }
        remaining-=shared;
        vertices[a]=candidate.point;
        metrics[a].merge(metrics[b]);
    }
    bool changed=remaining<mesh.faces.size();
    std::erase_if(mesh.faces,[](Face f){return f[0]==f[1] || f[1]==f[2] || f[0]==f[2];});
    require(remaining==mesh.faces.size(),"face accounting mismatch");
    return changed;
}

double triangle_distance(Vec p,Vec a,Vec b,Vec c) {
    Vec n=cross(minus(b,a),minus(c,a));
    bool inside=true;
    double best=std::numeric_limits<double>::infinity();
    for (auto [start,stop]:{std::pair{a,b},std::pair{b,c},std::pair{c,a}}) {
        auto edge=minus(stop,start),v=minus(p,start);
        if (dot(cross(edge,v),n)<0) inside=false;
        auto t=std::clamp(dot(v,edge)/squared(edge),0.0,1.0);
        best=std::min(best,squared(minus(v,scaled(edge,t))));
    }
    double h=dot(n,minus(p,a));
    return inside ? h*h/squared(n) : best;
}

// Query closest triangles with a bounding-volume hierarchy. Never build
// the Cartesian product of sampled vertices and surviving faces.
struct Tree {
    struct Node {
        Vec low,high;
        Index begin,end,left=0,right=0;
        double bound(Vec p) const {
            for (Index k=0;k<3;++k) p[k]-=std::clamp(p[k],low[k],high[k]);
            return squared(p);
        }
    };
    const Mesh& mesh;
    std::vector<Node> nodes;
    std::vector<Index> order;
    explicit Tree(const Mesh& m):mesh(m),order(m.faces.size()) {
        std::iota(order.begin(),order.end(),0);
        build(0,order.size());
    }
    Index build(Index begin,Index end) {
        auto p=mesh.vertices[mesh.faces[order[begin]][0]];
        Node node{p,p,begin,end};
        for (Index i=begin;i<end;++i) for (auto v:mesh.faces[order[i]])
            for (Index k=0;k<3;++k) {
                node.low[k]=std::min(node.low[k],mesh.vertices[v][k]);
                node.high[k]=std::max(node.high[k],mesh.vertices[v][k]);
            }
        Index id=nodes.size();
        nodes.push_back(node);
        if (end-begin>8) {
            auto span=minus(node.high,node.low);
            Index k=std::max_element(span.begin(),span.end())-span.begin();
            auto center=[&](Index i) {
                auto f=mesh.faces[i];
                return mesh.vertices[f[0]][k]+mesh.vertices[f[1]][k]+mesh.vertices[f[2]][k];
            };
            Index middle=(begin+end)/2;
            std::nth_element(order.begin()+begin,order.begin()+middle,order.begin()+end,
                             [&](Index i,Index j){return center(i)<center(j);});
            nodes[id].left=build(begin,middle);
            nodes[id].right=build(middle,end);
        }
        return id;
    }
    double nearest(Vec point,Index id=0,double best=std::numeric_limits<double>::infinity()) const {
        auto& node=nodes[id];
        if (node.bound(point)>=best) return best;
        if (node.left) {
            auto a=node.left,b=node.right;
            if (nodes[a].bound(point)>nodes[b].bound(point)) std::swap(a,b);
            return nearest(point,b,nearest(point,a,best));
        }
        auto& p=mesh.vertices;
        for (Index i=node.begin;i<node.end;++i) {
            auto f=mesh.faces[order[i]];
            best=std::min(best,triangle_distance(point,p[f[0]],p[f[1]],p[f[2]]));
        }
        return best;
    }
};
} // namespace

DecimatedMesh decimate_mesh(const Mesh& source,Index factor) {
    require(factor && !source.faces.empty() && source.uv.empty(),"need a positive factor and untextured mesh");
    Mesh mesh=source;
    auto split=repair(mesh),dropped=source.faces.size()-mesh.faces.size();
    Index target=std::max<Index>(1,source.faces.size()/factor);
    std::vector<Quadric> metrics(mesh.vertices.size());
    bool initial=true;
    while (mesh.faces.size()>target) {
        require(contract_round(mesh,metrics,target,initial),"target would violate mesh topology");
        initial=false;
    }
    std::vector<Index> compact(mesh.vertices.size(),absent);
    std::vector<Vec> vertices;
    for (auto& face:mesh.faces) for (auto& id:face) {
        if (compact[id]==absent) {
            compact[id]=vertices.size();
            vertices.push_back(mesh.vertices[id]);
        }
        id=compact[id];
    }
    mesh.vertices.swap(vertices);
    Tree tree(mesh);
    Index count=std::min<Index>(source.vertices.size(),200000);
    std::vector<double> distance(count);
    for (Index i=0;i<count;++i) {
        distance[i]=std::sqrt(tree.nearest(source.vertices[i*source.vertices.size()/count]));
        require(std::isfinite(distance[i]),"invalid deviation");
    }
    std::sort(distance.begin(),distance.end());
    std::ostringstream receipt;
    receipt.imbue(std::locale::classic());
    receipt<<std::setprecision(17)<<R"({"method":"quadric-link-v1","factor":)"<<factor
           <<R"(,"source_faces":)"<<source.faces.size()<<R"(,"faces":)"<<mesh.faces.size()
           <<R"(,"dropped_degenerate_faces":)"<<dropped<<R"(,"split_vertex_fans":)"<<split
           <<R"(,"sampled_vertices":)"<<count<<R"(,"deviation_um":{"p50":)"<<percentile(distance,0.5)
           <<R"(,"p99":)"<<percentile(distance,0.99)<<R"(,"max":)"<<distance.back()<<"}}";
    return {std::move(mesh),receipt.str()};
}

std::string decimate_obj(const Path& input,const Path& output,Index factor) {
    auto result=decimate_mesh(read_obj(input),factor);
    transaction::Staging stage(parent(output));
    write_obj(stage.path()/"mesh.obj",result.mesh);
    transaction::save_json(stage.path()/"DECIMATION.json",result.receipt);
    stage.publish(fs::absolute(output));
    return result.receipt;
}
} // namespace wf::flow
