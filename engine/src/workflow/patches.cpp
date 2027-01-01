#include "wf/patches.hpp"
#include "surface_solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>

namespace wf::flow {
namespace {
using Index=std::size_t;
using UV=PatchUV;
using Edge=std::array<Index,2>;
using Values=std::vector<double>;
using Charts=std::span<const PatchChart>;
using Links=std::span<const PatchLink>;
constexpr Index absent=std::numeric_limits<Index>::max();
constexpr Index kDirectSolveLimit=1'000'000;
constexpr Index kMaxDirectEntries=45'000'000;

struct CsrMatrix {
    Index n=0;
    Values diag;
    std::vector<Index> row_ptr;
    std::vector<Index> col_idx;
    Values values;

    void apply(const Values& v,Values& out) const {
        for (Index i=0;i<n;++i) {
            double sum=diag[i]*v[i];
            for (Index k=row_ptr[i],end=row_ptr[i+1];k<end;++k)
                sum+=values[k]*v[col_idx[k]];
            out[i]=sum;
        }
    }
    std::vector<Edge> upper_edges() const {
        std::vector<Edge> edges;
        edges.reserve(col_idx.size()/2);
        for (Index i=0;i<n;++i) {
            for (Index k=row_ptr[i],end=row_ptr[i+1];k<end;++k) {
                if (col_idx[k]>i) edges.push_back({i,col_idx[k]});
            }
        }
        return edges;
    }
};

struct SparseBuilder {
    struct Entry {
        Index u;
        Index v;
        double w;
    };
    Index n=0;
    Values diag;
    std::vector<Entry> off;

    explicit SparseBuilder(Index size=0):n(size),diag(size,0.) {}

    void add_diag(Index i,double w) { diag[i]+=w; }
    void add_symmetric(Index i,Index j,double w) {
        if (i==j) { diag[i]+=w; return; }
        if (i>j) std::swap(i,j);
        off.push_back({i,j,w});
    }
    void add_laplace(Index i,Index j,double w) {
        diag[i]+=w;
        diag[j]+=w;
        if (i==j) return;
        if (i>j) std::swap(i,j);
        off.push_back({i,j,-w});
    }

    CsrMatrix build() const {
        CsrMatrix m;
        m.n=n;
        m.diag=diag;
        m.row_ptr.assign(n+1,0);
        if (n==0 || off.empty()) return m;

        for (const auto& e:off) {
            ++m.row_ptr[e.u+1];
            ++m.row_ptr[e.v+1];
        }
        for (Index i=0;i<n;++i) m.row_ptr[i+1]+=m.row_ptr[i];

        struct Pair { Index col; double val; };
        std::vector<Pair> work(m.row_ptr[n]);
        std::vector<Index> cur(m.row_ptr.begin(),m.row_ptr.begin()+static_cast<std::ptrdiff_t>(n));
        for (const auto& e:off) {
            work[cur[e.u]++]={e.v,e.w};
            work[cur[e.v]++]={e.u,e.w};
        }

        m.col_idx.reserve(work.size());
        m.values.reserve(work.size());
        Index write_pos=0;
        for (Index i=0;i<n;++i) {
            Index b=m.row_ptr[i],e=m.row_ptr[i+1];
            m.row_ptr[i]=write_pos;
            if (e-b>1) {
                std::sort(work.begin()+static_cast<std::ptrdiff_t>(b),
                          work.begin()+static_cast<std::ptrdiff_t>(e),
                          [](const Pair& a,const Pair& b_item) { return a.col<b_item.col; });
            }
            for (Index k=b;k<e;) {
                Index col=work[k].col;
                double sum=work[k].val;
                ++k;
                while (k<e && work[k].col==col) {
                    sum+=work[k].val;
                    ++k;
                }
                m.col_idx.push_back(col);
                m.values.push_back(sum);
                ++write_pos;
            }
        }
        m.row_ptr[n]=write_pos;
        return m;
    }
};

void check(bool ok,const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
template<class T> bool finite(const T& a) {
    return std::all_of(a.begin(),a.end(),[](double x){return std::isfinite(x);});
}
UV sub(UV a,UV b) {return {a[0]-b[0],a[1]-b[1]};}
UV rotate(UV p,double angle) {
    double c=std::cos(angle),s=std::sin(angle);
    return {c*p[0]-s*p[1],s*p[0]+c*p[1]};
}
UV place(UV p,const Vec& pose) {
    auto a=rotate(p,pose[0]);
    return {a[0]+pose[1],a[1]+pose[2]};
}
double dot(UV a,UV b) {return a[0]*b[0]+a[1]*b[1];}
double det(UV a,UV b) {return a[0]*b[1]-a[1]*b[0];}
double distance(Vec a,Vec b) {return std::hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]);}
Edge key(Index i,Index j) {return {std::min(i,j),std::max(i,j)};}

void validate(const Mesh& m) {
    check(!m.uv.empty() && m.uv.size()==m.vertices.size(),"need per-vertex patch UV");
    for (auto& v:m.vertices) check(finite(v),"nonfinite patch vertex");
    for (auto& uv:m.uv) check(finite(uv),"nonfinite patch UV");
    for (auto& f:m.faces) for (auto i:f) check(i<m.uv.size(),"invalid patch face");
}
std::vector<Edge> boundary(const Mesh& m) {
    std::map<Edge,Index> counts;
    for (auto& f:m.faces) for (Index k=0;k<3;++k) {
        auto a=f[k],b=f[(k+1)%3];
        check(a!=b && ++counts[key(a,b)]<=2,"nonmanifold patch edge");
    }
    std::vector<Edge> out;
    for (Index k=0;k<3;++k) for (auto& f:m.faces) {
        auto a=f[k],b=f[(k+1)%3];
        if (counts.at(key(a,b))==1) out.push_back({a,b});
    }
    return out;
}
bool selected(Charts charts,const PatchFit& fit,const PatchLink& e) {
    if (!fit.poses.contains(e.i) || !fit.poses.contains(e.j)) return false;
    check(e.i!=e.j && std::isfinite(e.length) && e.length>0 && e.vertices.size()>=2,"invalid patch link");
    auto& a=charts[e.i].mesh;
    auto& b=charts[e.j].mesh;
    const auto& x=charts[e.i].source_ids;
    const auto& y=charts[e.j].source_ids;
    check(x.size()==a.uv.size() && y.size()==b.uv.size(),"missing seam identifiers");
    for (auto [i,j]:e.vertices)
        check(i<a.uv.size() && j<b.uv.size() && x[i]==y[j] && a.vertices[i]==b.vertices[j],
              "inconsistent seam vertices");
    return true;
}

struct Groups {
    std::vector<Index> parent;
    explicit Groups(Index n):parent(n) {std::iota(parent.begin(),parent.end(),0);}
    Index find(Index i) {
        while (parent[i]!=i) {
            parent[i]=parent[parent[i]];
            i=parent[i];
        }
        return i;
    }
    void join(Index a,Index b){ parent[find(b)]=find(a); }
};

double dot_vec(const Values& u,const Values& v) {
    return std::inner_product(u.begin(),u.end(),v.begin(),0.);
}

bool try_analyze_direct(detail::SymbolicCholesky& sym,Index n,
                        const std::vector<Edge>& edges) {
    if (n==0 || n>kDirectSolveLimit) return false;
    try {
        sym.analyze(n,edges);
    } catch (const std::invalid_argument&) {
        sym=detail::SymbolicCholesky{};
        return false;
    }
    if (sym.entry_count>kMaxDirectEntries) {
        sym=detail::SymbolicCholesky{};
        return false;
    }
    return true;
}

Values solve_cg_csr(const CsrMatrix& a,const Values& rhs) {
    Index n=a.n;
    Values x(n),r=rhs,p(n),ap(n),inv(n);
    for (Index i=0;i<n;++i) {
        double d=a.diag[i];
        check(d>0 && std::isfinite(d),"invalid patch diagonal");
        inv[i]=1./d;
    }
    double norm=dot_vec(r,r),last=0;
    check(std::isfinite(norm),"invalid patch residual");
    if (!norm) return x;
    for (Index k=0;k<std::min<Index>(4*n,20000);++k) {
        double rho=0;
        for (Index i=0;i<n;++i) rho+=r[i]*r[i]*inv[i];
        for (Index i=0;i<n;++i) p[i]=r[i]*inv[i]+(last?rho/last:0.)*p[i];
        last=rho;
        a.apply(p,ap);
        double denom=dot_vec(p,ap);
        check(denom>0 && std::isfinite(denom),"patch CG failed");
        double step=rho/denom;
        for (Index i=0;i<n;++i) { x[i]+=step*p[i]; r[i]-=step*ap[i]; }
        if (dot_vec(r,r)<=1e-24*norm) {
            a.apply(x,ap);
            for (Index i=0;i<n;++i) r[i]=rhs[i]-ap[i];
            if (dot_vec(r,r)<=1e-20*norm && finite(x)) return x;
            last=0;
        }
    }
    throw std::runtime_error("patch CG did not converge");
}

bool refine_and_verify(const CsrMatrix& a,const detail::RealCholesky& chol,
                       const Values& rhs,double norm,Values& x,
                       Values& ax,Values& r,Values& dx) {
    Index n=a.n;
    if (!norm) {
        std::fill(x.begin(),x.end(),0.);
        return true;
    }
    if (!finite(x)) return false;
    a.apply(x,ax);
    double rr=0;
    for (Index i=0;i<n;++i) {
        r[i]=rhs[i]-ax[i];
        rr+=r[i]*r[i];
    }
    for (int ref=0;ref<2;++ref) {
        if (rr<=1e-20*norm && std::isfinite(rr) && finite(x)) return true;
        chol.solve_into(r,dx);
        if (!finite(dx)) return false;
        for (Index i=0;i<n;++i) x[i]+=dx[i];
        a.apply(x,ax);
        rr=0;
        for (Index i=0;i<n;++i) {
            r[i]=rhs[i]-ax[i];
            rr+=r[i]*r[i];
        }
    }
    return rr<=1e-20*norm && std::isfinite(rr) && finite(x);
}

Values factor_dense_cholesky(const CsrMatrix& a) {
    Index n=a.n;
    Values l(n*n);
    for (Index i=0;i<n;++i) {
        l[i*n+i]=a.diag[i];
        for (Index k=a.row_ptr[i],end=a.row_ptr[i+1];k<end;++k) {
            if (a.col_idx[k]<i) l[i*n+a.col_idx[k]]=a.values[k];
        }
        for (Index j=0;j<=i;++j) {
            double& s=l[i*n+j];
            for (Index k=0;k<j;++k) s-=l[i*n+k]*l[j*n+k];
            if (i==j) {
                check(s>0 && std::isfinite(s),"singular patch system");
                s=std::sqrt(s);
            } else s/=l[j*n+j];
        }
    }
    return l;
}

Values backsolve_dense_cholesky(const Values& l,Index n,const Values& rhs) {
    Values x=rhs;
    for (Index i=0;i<n;++i) {
        for (Index j=0;j<i;++j) x[i]-=l[i*n+j]*x[j];
        x[i]/=l[i*n+i];
    }
    for (Index i=n;i-->0;) {
        for (Index j=i+1;j<n;++j) x[i]-=l[j*n+i]*x[j];
        x[i]/=l[i*n+i];
    }
    check(finite(x),"nonfinite patch solution");
    return x;
}

bool factor_sparse_cholesky(const CsrMatrix& a,detail::SymbolicCholesky& sym,
                            detail::RealCholesky& chol) {
    auto edges=a.upper_edges();
    if (!try_analyze_direct(sym,a.n,edges)) return false;
    chol.prepare(sym);
    for (Index i=0;i<a.n;++i) chol.add_diagonal(i,a.diag[i]);
    for (Index i=0;i<a.n;++i) {
        for (Index k=a.row_ptr[i],end=a.row_ptr[i+1];k<end;++k) {
            if (a.col_idx[k]>i) chol.scatter_symmetric(i,a.col_idx[k],a.values[k]);
        }
    }
    return chol.factor();
}

// Small systems use dense Cholesky. Large systems factor once with sparse
// RealCholesky, apply iterative refinement and residual verification, and
// fall back to CSR Jacobi-preconditioned conjugate gradients if needed.
Values solve(const CsrMatrix& a,const Values& rhs) {
    Index n=a.n;
    check(finite(rhs),"nonfinite patch right-hand side");
    if (n==0) return {};
    if (n<=192) {
        Values l=factor_dense_cholesky(a);
        return backsolve_dense_cholesky(l,n,rhs);
    }
    double norm=dot_vec(rhs,rhs);
    check(std::isfinite(norm),"invalid patch residual");
    if (!norm) return Values(n);

    detail::SymbolicCholesky sym;
    detail::RealCholesky chol;
    if (factor_sparse_cholesky(a,sym,chol)) {
        Values x(n),ax(n),r(n),dx(n);
        chol.solve_into(rhs,x);
        if (refine_and_verify(a,chol,rhs,norm,x,ax,r,dx)) return x;
    }
    return solve_cg_csr(a,rhs);
}

std::array<Values,2> solve2(const CsrMatrix& a,const Values& rhs0,const Values& rhs1) {
    Index n=a.n;
    check(finite(rhs0),"nonfinite patch right-hand side");
    check(finite(rhs1),"nonfinite patch right-hand side");
    if (n==0) return {Values{},Values{}};
    if (n<=192) {
        Values l=factor_dense_cholesky(a);
        return {backsolve_dense_cholesky(l,n,rhs0),backsolve_dense_cholesky(l,n,rhs1)};
    }
    double norm0=dot_vec(rhs0,rhs0);
    double norm1=dot_vec(rhs1,rhs1);
    check(std::isfinite(norm0) && std::isfinite(norm1),"invalid patch residual");
    if (!norm0 && !norm1) return {Values(n),Values(n)};

    detail::SymbolicCholesky sym;
    detail::RealCholesky chol;
    if (factor_sparse_cholesky(a,sym,chol)) {
        Values x0(n),x1(n),ax(n),r(n),dx(n);
        chol.solve2_into(rhs0,rhs1,x0,x1);
        bool ok0=refine_and_verify(a,chol,rhs0,norm0,x0,ax,r,dx);
        bool ok1=refine_and_verify(a,chol,rhs1,norm1,x1,ax,r,dx);
        if (!ok0) x0=solve_cg_csr(a,rhs0);
        if (!ok1) x1=solve_cg_csr(a,rhs1);
        return {std::move(x0),std::move(x1)};
    }
    return {solve_cg_csr(a,rhs0),solve_cg_csr(a,rhs1)};
}

Vec relative_pose(Charts charts,const PatchLink& e,Index known,const Vec& parent) {
    UV ac{},bc{};
    auto points=[&](Edge indices) {
        auto a=charts[e.i].mesh.uv[indices[0]],b=charts[e.j].mesh.uv[indices[1]];
        if (known==e.i) std::swap(a,b);
        return std::pair{a,b};
    };
    for (auto indices:e.vertices) {
        auto [a,b]=points(indices);
        for (int d=0;d<2;++d) {ac[d]+=a[d];bc[d]+=b[d];}
    }
    for (int d=0;d<2;++d) {ac[d]/=e.vertices.size();bc[d]/=e.vertices.size();}
    double cosine=0,sine=0,norm=0;
    for (auto indices:e.vertices) {
        auto [a,b]=points(indices);
        a=sub(a,ac);b=sub(b,bc);
        norm+=dot(a,a);
        cosine+=dot(a,b);sine+=det(a,b);
    }
    check(norm>1e-20 && std::hypot(cosine,sine)>0,"unresolved seam rotation");
    auto theta=std::atan2(sine,cosine);
    auto t=place(sub(bc,rotate(ac,theta)),parent);
    return {parent[0]+theta,t[0],t[1]};
}
} // namespace

PatchLinks seam_links(Charts charts) {
    struct Owner {Index chart,a,b;bool forward;};
    std::map<Edge,std::vector<Owner>> owners;
    std::vector<Edge> order;
    for (Index i=0;i<charts.size();++i) {
        auto& c=charts[i];
        validate(c.mesh);
        check(c.source_ids.size()==c.mesh.vertices.size(),"missing patch source IDs");
        for (auto [a,b]:boundary(c.mesh)) {
            auto ka=c.source_ids[a],kb=c.source_ids[b];
            check(ka!=kb,"collapsed source edge");
            auto id=key(ka,kb);
            if (!owners.contains(id)) order.push_back(id);
            owners[id].push_back({i,a,b,ka<kb});
        }
    }
    PatchLinks result;
    std::map<Edge,Index> pairs;
    std::vector<std::map<Index,Index>> mappings;
    for (auto id:order) {
        const auto& list=owners.at(id);
        if (list.size()==1) { ++result.unmatched_edges;continue; }
        auto a=list[0],b=list[1];
        if (list.size()!=2 || a.chart==b.chart || a.forward==b.forward) {
            ++result.ambiguous_edges;continue;
        }
        auto [it,added]=pairs.try_emplace({a.chart,b.chart},result.links.size());
        if (added) {
            result.links.push_back({a.chart,b.chart,0,{}});
            mappings.emplace_back();
        }
        auto& va=charts[a.chart].mesh.vertices;
        auto& vb=charts[b.chart].mesh.vertices;
        for (auto [i,j]:{Edge{a.a,b.b},Edge{a.b,b.a}}) {
            check(va[i]==vb[j],"source seam XYZ differs");
            auto item=mappings[it->second].emplace(i,j);
            check(item.first->second==j,"ambiguous seam ID");
        }
        result.links[it->second].length+=distance(va[a.a],va[a.b]);
        ++result.shared_edges;
    }
    for (Index i=0;i<mappings.size();++i)
        for (auto [a,b]:mappings[i]) result.links[i].vertices.push_back({a,b});
    return result;
}

PatchFit fit_poses(Charts charts,Links links,std::span<const Index> component) {
    PatchFit result;
    auto& poses=result.poses;
    for (auto i:component) {
        check(i<charts.size() && poses.emplace(i,Vec{}).second,"invalid patch component");
        validate(charts[i].mesh);
    }
    check(!poses.empty(),"empty patch component");
    auto root=poses.begin()->first;
    std::map<Index,std::vector<const PatchLink*>> adjacent;
    struct Sample {Index i,j; UV a,b; double weight;};
    std::vector<Sample> samples;
    for (const auto& e:links) if (selected(charts,result,e)) {
        adjacent[e.i].push_back(&e);
        adjacent[e.j].push_back(&e);
        auto n=e.vertices.size(),count=std::min<Index>(n,48);
        for (Index k=0;k<count;++k) {
            auto index=k+1==count?n-1:Index(k*(double(n-1)/(count-1)));
            auto [a,b]=e.vertices[index];
            samples.push_back({e.i,e.j,charts[e.i].mesh.uv[a],charts[e.j].mesh.uv[b],e.length/count});
        }
    }
    // Initialize along a maximum-length spanning tree with stable ties.
    struct Candidate {
        double length;
        Index serial,known,other;
        const PatchLink* link;
        bool operator<(const Candidate& b) const {
            return length==b.length?serial>b.serial:length<b.length;
        }
    };
    std::priority_queue<Candidate> queue;
    std::set<Index> seen;
    Index serial=0;
    auto add=[&](Index i) {
        seen.insert(i);
        for (auto e:adjacent[i]) {
            Index j=e->i==i?e->j:e->i;
            if (!seen.contains(j)) queue.push({e->length,serial++,i,j,e});
        }
    };
    add(root);
    while (!queue.empty()) {
        auto c=queue.top();
        queue.pop();
        if (seen.contains(c.other)) continue;
        poses[c.other]=relative_pose(charts,*c.link,c.known,poses.at(c.known));
        add(c.other);
    }
    check(seen.size()==poses.size(),"disconnected seam graph");

    std::map<Index,Index> offset;
    for (const auto& item:poses) if (item.first!=root) offset.emplace(item.first,3*offset.size());
    Index n=3*offset.size();
    auto score=[&](const auto& state,SparseBuilder* h,Values* rhs) {
        double cost=0;
        for (auto& s:samples) {
            auto& pi=state.at(s.i);
            auto& pj=state.at(s.j);
            UV r=sub(place(s.a,pi),place(s.b,pj));
            cost+=s.weight*dot(r,r);
            if (!h) continue;
            UV a=rotate(s.a,pi[0]),b=rotate(s.b,pj[0]);
            for (Index d=0;d<2;++d) {
                std::array<std::pair<Index,double>,4> row;
                Index used=0;
                auto append=[&](Index i,UV p,double sign) {
                    if (i==root) return;
                    auto base=offset.at(i);
                    row[used++]={base,.01*sign*(d?p[0]:-p[1])};
                    row[used++]={base+1+d,sign};
                };
                append(s.i,a,1); append(s.j,b,-1);
                for (Index i=0;i<used;++i) {
                    auto [u,x]=row[i];
                    (*rhs)[u]-=s.weight*x*r[d];
                    for (Index j=i;j<used;++j) {
                        auto [v,y]=row[j];
                        h->add_symmetric(u,v,s.weight*x*y);
                    }
                }
            }
        }
        return cost;
    };
    result.initial_cost=result.cost=score(poses,nullptr,nullptr);
    check(std::isfinite(result.cost),"invalid patch registration cost");
    result.converged=result.cost<1e-20;
    for (Index iter=0;iter<200 && !result.converged;++iter) {
        SparseBuilder h(n);
        Values rhs(n);
        score(poses,&h,&rhs);
        for (Index i=0;i<n;++i) h.diag[i]+=1e-12*std::max(h.diag[i],1.);
        auto mat=h.build();
        auto step=solve(mat,rhs);
        double largest=0;
        for (Index i=0;i<n;++i) {
            if (!(i%3)) step[i]*=.01;
            largest=std::max(largest,std::abs(step[i]));
        }
        bool accepted=false;
        double fraction=1;
        for (int k=0;k<24;++k,fraction*=.5) {
            auto next=poses;
            for (auto [i,base]:offset)
                for (Index d=0;d<3;++d) next[i][d]+=fraction*step[base+d];
            double cost=score(next,nullptr,nullptr);
            if (!(cost<=result.cost+1e-14)) continue;
            accepted=true;
            result.converged=std::abs(result.cost-cost)<=1e-10*std::max(1.,result.cost) ||
                             fraction*largest<1e-8;
            result.cost=cost;
            result.iterations=iter+1;
            poses=std::move(next);
            break;
        }
        check(accepted,"patch registration did not descend");
    }
    return result;
}

std::map<Index,PatchTargets> seam_targets(Charts charts,Links links,const PatchFit& fit,double world_unit_um) {
    check(world_unit_um>0 && std::isfinite(world_unit_um),"invalid patch scale");
    for (auto& [i,pose]:fit.poses) {
        check(i<charts.size() && finite(pose),"invalid patch pose");
        validate(charts[i].mesh);
    }
    Groups groups(0);
    std::map<Edge,Index> ids;
    auto add=[&](Edge p) {
        auto [it,fresh]=ids.emplace(p,ids.size());
        if (fresh) groups.parent.push_back(it->second);
        return it->second;
    };
    for (auto& e:links) if (selected(charts,fit,e))
        for (auto [i,j]:e.vertices) {
            auto u=add({e.i,i});
            auto v=add({e.j,j});
            groups.join(u,v);
        }
    std::map<Index,Index> compact;
    for (auto& [p,i]:ids) {
        auto root=groups.find(i);
        i=compact.emplace(root,compact.size()).first->second;
    }
    Index n=compact.size();
    SparseBuilder a(n);
    std::vector<UV> base(n);
    for (auto& [p,i]:ids) {
        auto uv=place(charts[p[0]].mesh.uv[p[1]],fit.poses.at(p[0]));
        a.add_diag(i,1.);
        for (int d=0;d<2;++d) base[i][d]+=uv[d];
    }
    for (Index i=0;i<n;++i) for (auto& x:base[i]) x/=a.diag[i];
    Values rhs[]={Values(n),Values(n)};
    for (const auto& [i,pose]:fit.poses) {
        auto& m=charts[i].mesh;
        for (auto [u,v]:boundary(m)) {
            auto first=ids.find({i,u}),second=ids.find({i,v});
            if (first==ids.end() || second==ids.end()) continue;
            auto s=first->second,t=second->second;
            check(s!=t,"collapsed seam edge");
            double length=distance(m.vertices[u],m.vertices[v])*world_unit_um/9.6;
            double l=std::max(length,1e-4),weight=256/(l*l);
            auto error=sub(rotate(sub(m.uv[v],m.uv[u]),pose[0]),sub(base[t],base[s]));
            a.add_laplace(s,t,weight);
            for (Index d=0;d<2;++d) {
                rhs[d][s]-=weight*error[d];
                rhs[d][t]+=weight*error[d];
            }
        }
    }
    auto mat=a.build();
    auto sol=solve2(mat,rhs[0],rhs[1]);
    for (int d=0;d<2;++d) {
        for (Index i=0;i<n;++i) base[i][d]+=sol[d][i];
    }
    std::map<Index,PatchTargets> result;
    for (auto& [p,i]:ids) {
        check(finite(base[i]),"invalid seam target");
        result[p[0]][p[1]]=base[i];
    }
    return result;
}

std::vector<PatchUV> weld_chart(const Mesh& chart,const Vec& pose,const PatchTargets& targets) {
    validate(chart);
    check(finite(pose),"invalid patch pose");
    auto result=chart.uv;
    for (auto& p:result) {
        p=place(p,pose);
        check(finite(p),"invalid placed UV");
    }
    if (targets.empty()) return result;
    Index n=result.size();
    std::vector<std::uint8_t> is_target(n,0);
    std::vector<UV> target_delta(n);
    for (auto& [i,p]:targets) {
        check(i<n && finite(p),"invalid fixed patch vertex");
        is_target[i]=1;
        target_delta[i]=sub(p,result[i]);
    }
    std::vector<std::uint8_t> active(n,0);
    Groups components(n);
    for (auto& f:chart.faces) {
        auto area=det(sub(result[f[1]],result[f[0]]),sub(result[f[2]],result[f[0]]));
        if (!area) continue;
        active[f[0]]=active[f[1]]=active[f[2]]=1;
        components.join(f[0],f[1]);
        components.join(f[1],f[2]);
    }
    std::vector<std::uint8_t> fixed_root(n,0);
    for (auto& pair:targets) fixed_root[components.find(pair.first)]=1;
    std::vector<Index> index(n,absent),free;
    free.reserve(n);
    for (Index i=0;i<n;++i) if (active[i] && !is_target[i]) {
        check(fixed_root[components.find(i)],"unanchored patch component");
        index[i]=free.size();
        free.push_back(i);
    }
    SparseBuilder reduced(free.size());
    reduced.off.reserve(chart.faces.size()*3);
    Values rhs[]={Values(free.size()),Values(free.size())};
    for (auto& f:chart.faces) {
        auto area=det(sub(result[f[1]],result[f[0]]),sub(result[f[2]],result[f[0]]));
        if (!area) continue;
        for (Index k=0;k<3;++k) {
            auto i=f[k],j=f[(k+1)%3],v=f[(k+2)%3];
            auto x=sub(result[i],result[v]),y=sub(result[j],result[v]);
            double weight=.5*dot(x,y)/std::abs(det(x,y));
            check(std::isfinite(weight),"invalid UV cotangent");
            Index fi=index[i],fj=index[j];
            if (fi!=absent && fj!=absent) {
                reduced.add_laplace(fi,fj,weight);
            } else if (fi!=absent) {
                reduced.add_diag(fi,weight);
                rhs[0][fi]+=weight*target_delta[j][0];
                rhs[1][fi]+=weight*target_delta[j][1];
            } else if (fj!=absent) {
                reduced.add_diag(fj,weight);
                rhs[0][fj]+=weight*target_delta[i][0];
                rhs[1][fj]+=weight*target_delta[i][1];
            }
        }
    }
    auto mat=reduced.build();
    auto sol=solve2(mat,rhs[0],rhs[1]);
    for (int d=0;d<2;++d) {
        for (Index i=0;i<free.size();++i) result[free[i]][d]+=sol[d][i];
    }
    for (auto& [i,p]:targets) result[i]=p;
    for (auto& p:result) check(finite(p),"nonfinite seam extension");
    return result;
}

PatchAssembly assemble_patches(Charts charts,double world_unit_um) {
    check(!charts.empty(),"empty patch assembly");
    PatchAssembly result;
    result.seams=seam_links(charts);
    result.uv.resize(charts.size());
    Groups groups(charts.size());
    for (auto& e:result.seams.links) groups.join(e.i,e.j);
    std::map<Index,Index> component;
    std::vector<std::vector<Index>> members;
    for (Index i=0;i<charts.size();++i) {
        auto [it,added]=component.emplace(groups.find(i),members.size());
        if (added) members.emplace_back();
        members[it->second].push_back(i);
    }
    std::vector<std::vector<PatchLink>> edges(members.size());
    for (auto& e:result.seams.links) edges[component.at(groups.find(e.i))].push_back(e);
    double offset=0;
    for (Index k=0;k<members.size();++k) {
        auto fit=fit_poses(charts,edges[k],members[k]);
        check(fit.converged,"patch registration did not converge");
        auto targets=seam_targets(charts,edges[k],fit,world_unit_um);
        UV low,high;
        low.fill(std::numeric_limits<double>::infinity());
        high.fill(-std::numeric_limits<double>::infinity());
        for (auto i:members[k]) {
            auto& uv=result.uv[i];
            uv=weld_chart(charts[i].mesh,fit.poses.at(i),targets[i]);
            for (auto p:uv) for (int d=0;d<2;++d) {
                low[d]=std::min(low[d],p[d]);
                high[d]=std::max(high[d],p[d]);
            }
        }
        UV shift{offset-low[0],-low[1]};
        for (auto i:members[k]) for (auto& p:result.uv[i]) {
            p[0]+=shift[0];
            p[1]+=shift[1];
            check(finite(p),"unrepresentable patch placement");
        }
        offset+=high[0]-low[0]+std::max(1.,.05*std::max(high[0]-low[0],high[1]-low[1]));
        result.registrations.push_back(std::move(fit));
        result.translations.push_back(shift);
    }
    return result;
}
} // namespace wf::flow
