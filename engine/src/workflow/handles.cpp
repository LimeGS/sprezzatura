#include "wf/handles.hpp"
#include "wf/arrays.hpp"
#include "wf/mesh.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <queue>
#include <set>

namespace wf::flow {
namespace {
using transaction::require;
using Id = std::size_t;
using Edge = std::array<Id,2>;
using Heap = std::priority_queue<std::pair<double,Id>,std::vector<std::pair<double,Id>>,std::greater<>>;
constexpr auto none = std::numeric_limits<Id>::max();
constexpr auto inf = std::numeric_limits<double>::infinity();

struct Sets {
    std::vector<Id> parent;
    explicit Sets(Id count):parent(count) { std::iota(parent.begin(),parent.end(),0); }
    Id root(Id i) {
        while (parent[i]!=i) i=parent[i]=parent[parent[i]];
        return i;
    }
    bool merge(Id a,Id b) {
        a=root(a);
        b=root(b);
        parent[std::max(a,b)]=std::min(a,b);
        return a!=b;
    }
};

double distance(Vec a,Vec b) {
    return std::hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]);
}
Id next(Id i) { return i/3*3+(i+1)%3; }
struct Link {
    Edge edge;
    Id left,right;
    double length;
};
void glue(Sets& fans,const Link& e) {
    fans.merge(e.left,next(e.right));
    fans.merge(next(e.left),e.right);
}

// Collapse each rim to its own node. A primitive nonseparating cycle in
// this quotient can use the rim for free, but cannot wind around a hole.
struct Surface {
    Id genus;
    std::vector<Link> edges;
    std::vector<Id> node;
    std::vector<std::vector<Id>> graph;

    explicit Surface(const Mesh& m):node(m.vertices.size()),graph(node.size()) {
        const auto n=node.size(),faces=m.faces.size();
        require(n && faces && faces<=none/3 && m.uv.empty(),"expected untextured handle mesh");
        std::map<Edge,Id> owners;
        auto vertex=[&](Id i){return m.faces[i/3][i%3];};
        Sets fans(3*faces),pieces(faces),rims(n);
        for (Id i=0;i<3*faces;++i) {
            auto a=vertex(i),b=vertex(next(i));
            require(a<n && b<n && a!=b,"invalid handle face");
            Edge key{std::min(a,b),std::max(a,b)};
            auto [it,fresh]=owners.emplace(key,edges.size());
            if (fresh) {
                double length=distance(m.vertices[a],m.vertices[b]);
                require(length>0 && std::isfinite(length),"invalid handle edge");
                edges.push_back({key,i,none,length});
            } else {
                auto& e=edges[it->second];
                require(e.right==none && vertex(e.left)==b,"nonmanifold or misoriented handle edge");
                e.right=i;
                glue(fans,e);
                pieces.merge(i/3,e.left/3);
            }
        }
        for (const auto& f:m.faces) {
            auto a=m.vertices[f[0]],b=m.vertices[f[1]],c=m.vertices[f[2]];
            double ab=distance(a,b),ac=distance(a,c);
            for (Id k=0;k<3;++k) {
                b[k]=(b[k]-a[k])/ab;
                c[k]=(c[k]-a[k])/ac;
            }
            require(std::hypot(b[1]*c[2]-b[2]*c[1],b[2]*c[0]-b[0]*c[2],
                               b[0]*c[1]-b[1]*c[0])>0,"degenerate handle face");
        }
        std::vector<Id> degree(n),fan(n,none);
        for (Id i=0;i<3*faces;++i) {
            require(pieces.root(i/3)==0,"handle mesh needs one connected component");
            auto& owner=fan[vertex(i)];
            require(owner==none || owner==fans.root(i),"disconnected vertex fan");
            owner=fans.root(i);
        }
        for (const auto& e:edges) if (e.right==none) {
            auto [a,b]=e.edge;
            rims.merge(a,b);
            ++degree[a];
            ++degree[b];
        }
        Id boundaries=0;
        for (Id i=0;i<n;++i) {
            require(fan[i]!=none && (!degree[i] || degree[i]==2),"invalid boundary or unused vertex");
            node[i]=rims.root(i);
            if (degree[i] && node[i]==i) ++boundaries;
        }
        const auto rhs=n+faces+boundaries;
        require(edges.size()+2>=rhs && (edges.size()+2-rhs)%2==0,"invalid Euler characteristic");
        genus=(edges.size()+2-rhs)/2;
        for (Id i=0;i<edges.size();++i)
            if (edges[i].right!=none)
                for (auto v:edges[i].edge) graph[node[v]].push_back(i);
    }

    // Keep a shortest primal tree and a maximum dual cotree. Every edge
    // left over closes a cycle whose removal leaves the dual connected.
    std::vector<Id> seam(const Mesh& m,Id start) const {
        std::vector<double> dist(node.size(),inf);
        std::vector<Id> parent(node.size(),none),incoming(node.size(),none);
        Heap heap;
        dist[start]=0;
        heap.emplace(0,start);
        while (!heap.empty()) {
            auto [cost,v]=heap.top();
            heap.pop();
            if (cost!=dist[v]) continue;
            for (auto id:graph[v]) {
                auto [x,y]=edges[id].edge;
                Id u=node[x]==v?node[y]:node[x];
                double w=cost+edges[id].length;
                if (w<dist[u]) {
                    dist[u]=w;
                    parent[u]=v;
                    incoming[u]=id;
                    heap.emplace(w,u);
                }
            }
        }
        std::vector<std::pair<double,Id>> pool;
        for (Id i=0;i<edges.size();++i) {
            const auto& e=edges[i];
            Id a=node[e.edge[0]],b=node[e.edge[1]];
            if (e.right==none || incoming[a]==i || incoming[b]==i) continue;
            double length=dist[a]+dist[b]+e.length;
            require(std::isfinite(length),"unreachable handle edge");
            pool.emplace_back(length,i);
        }
        std::sort(pool.rbegin(),pool.rend());
        Sets dual(m.faces.size());
        double best=inf;
        std::vector<Id> result;
        Id rank=0;
        for (auto [estimate,i]:pool) {
            const auto& e=edges[i];
            if (dual.merge(e.left/3,e.right/3)) continue;
            ++rank;
            Id a=node[e.edge[0]],b=node[e.edge[1]];
            std::vector<Id> loop{i};
            double length=e.length;
            // Stop at the lowest common ancestor to remove the shared stem.
            while (a!=b) {
                if (dist[a]<dist[b]) std::swap(a,b);
                require(incoming[a]!=none,"invalid handle path");
                loop.push_back(incoming[a]);
                length+=edges[incoming[a]].length;
                a=parent[a];
            }
            if (length<best) {best=length;result=std::move(loop);}
        }
        require(rank==2*genus && !result.empty(),"handle basis incomplete");
        return result;
    }
};

std::vector<bool> collars(const Mesh& m,const HandleCuts& cuts,double fraction) {
    require(fraction>=0 && std::isfinite(fraction),"invalid collar fraction");
    std::vector<std::vector<Id>> graph(m.vertices.size());
    for (auto f:m.faces) for (Id i=0;i<3;++i) {
        auto a=f[i],b=f[(i+1)%3];
        graph[a].push_back(b);
        graph[b].push_back(a);
    }
    std::vector<double> d(m.vertices.size(),inf);
    std::vector<bool> rim(m.vertices.size());
    Heap heap;
    for (Id i=0;i<cuts.seams.size();++i) {
        double reach=cuts.lengths[i]*fraction;
        require(std::isfinite(reach),"invalid collar reach");
        for (auto edge:cuts.seams[i]) for (auto v:edge) {
            rim[v]=true;
            if (-reach<d[v]) {
                d[v]=-reach;
                heap.emplace(d[v],v);
            }
        }
    }
    while (!heap.empty()) {
        auto [cost,v]=heap.top();
        heap.pop();
        if (cost!=d[v]) continue;
        for (auto u:graph[v]) {
            double w=cost+distance(m.vertices[u],m.vertices[v]);
            if (w<=0 && w<d[u]) {
                d[u]=w;
                heap.emplace(w,u);
            }
        }
    }
    std::vector<bool> aside;
    for (auto f:m.faces)
        aside.push_back(std::ranges::any_of(f,[&](Id i){return rim[i];}) ||
                        std::ranges::all_of(f,[&](Id i){return d[i]<=0;}));
    return aside;
}
} // namespace

HandleCuts cut_handles(const Mesh& m) {
    HandleCuts out{m,std::vector<Id>(m.vertices.size()),{},{}};
    std::iota(out.parent.begin(),out.parent.end(),0);
    Surface surface(m);
    while (surface.genus) {
        auto seam=surface.seam(out.mesh,surface.node[0]);
        std::set<Id> cut(seam.begin(),seam.end());
        double length=0;
        auto& original=out.seams.emplace_back();
        for (auto id:seam) {
            const auto& e=surface.edges[id];
            length+=e.length;
            original.push_back({out.parent[e.edge[0]],out.parent[e.edge[1]]});
        }
        out.lengths.push_back(length);
        Sets fans(3*m.faces.size());
        for (Id i=0;i<surface.edges.size();++i) {
            const auto& e=surface.edges[i];
            if (e.right!=none && !cut.contains(i)) glue(fans,e);
        }
        Mesh next_mesh;
        std::vector<Id> parent,index(3*m.faces.size(),none);
        for (Id i=0;i<m.faces.size();++i) {
            Shape face;
            for (Id k=0;k<3;++k) {
                Id& id=index[fans.root(3*i+k)];
                if (id==none) {
                    id=parent.size();
                    parent.push_back(m.faces[i][k]);
                    next_mesh.vertices.push_back(m.vertices[parent.back()]);
                }
                face[k]=id;
            }
            next_mesh.faces.push_back(face);
        }
        Surface after(next_mesh);
        require(after.genus+1==surface.genus,"handle cut failed Euler check");
        surface=std::move(after);
        out.mesh=std::move(next_mesh);
        out.parent=std::move(parent);
    }
    return out;
}

std::vector<bool> handle_collars(const Mesh& m,double fraction) {
    return collars(m,cut_handles(m),fraction);
}

std::string prepare_handles(const Path& input,const Path& output,double fraction) {
    auto m=read_obj(input);
    auto cuts=cut_handles(m);
    auto aside=collars(m,cuts,fraction);
    auto root=std::filesystem::absolute(output);
    require(!output.empty() && !std::filesystem::exists(root),"need new handle output");
    std::filesystem::create_directories(root.parent_path());
    transaction::Staging stage(root.parent_path());
    write_obj(stage.path()/"mesh.obj",cuts.mesh);
    auto save=[&](const char* name,const auto& values,const char* type) {
        Array a{{values.size()},{}};
        a.data.assign(values.begin(),values.end());
        save_array(stage.path()/name,a,type);
    };
    save("parent.npy",cuts.parent,"<i8");
    save("aside.npy",aside,"|b1");
    if (!cuts.lengths.empty()) {
        save("lengths.npy",cuts.lengths,"<f8");
        std::vector<Id> offsets{0};
        Array edges{{0,2},{}};
        for (const auto& seam:cuts.seams) {
            for (auto edge:seam) edges.data.insert(edges.data.end(),edge.begin(),edge.end());
            offsets.push_back(edges.data.size()/2);
        }
        edges.shape[0]=offsets.back();
        save_array(stage.path()/"edges.npy",edges,"<i8");
        save("offsets.npy",offsets,"<i8");
    }
    auto result=R"({"method":"tree-cotree-v1","genus":)"+std::to_string(cuts.seams.size())+
        R"(,"genus_left":0,"collar_faces":)"+std::to_string(std::count(aside.begin(),aside.end(),true))+"}";
    transaction::save_json(stage.path()/"HANDLES.json",result);
    stage.publish(root);
    return result;
}
} // namespace wf::flow
