// E27. Strict overlap of two open UV triangles. Endpoints may touch.
// Fast orient2d filter with exact rational fallback for uncertain signs.
#include <algorithm>
#include <array>
#include <boost/multiprecision/cpp_int.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace {
using Point = std::array<double, 2>;
using Face = std::array<Point, 3>;
using Pair = std::array<int, 2>;

int orient(Point a, Point b, Point c) {
    if (a == c || b == c) return 0;
    double u = (a[0]-c[0]) * (b[1]-c[1]);
    double v = (a[1]-c[1]) * (b[0]-c[0]);
    if (std::abs(u-v) > 8*std::numeric_limits<double>::epsilon() *
                          (std::abs(u) + std::abs(v)) && std::isnormal(u-v))
        return u>v ? 1 : -1;
    using Exact = boost::multiprecision::cpp_rational;
    Exact q = (Exact(a[0])-c[0]) * (Exact(b[1])-c[1])
            - (Exact(a[1])-c[1]) * (Exact(b[0])-c[0]);
    return (q>0) - (q<0);
}

bool separates(const Face &a, const Face &b, int sign) {
    for (int k=0; k<3; ++k) {
        Point p=a[k], q=a[(k+1)%3];
        if (orient(p,q,b[0])*sign<=0 && orient(p,q,b[1])*sign<=0 &&
            orient(p,q,b[2])*sign<=0) return true;
    }
    return false;
}

struct Box {
    double x0,y0,x1,y1;
    int left,top;
};
int cell(double x) { return int(std::floor(x/4)); }
}

// Return the total number even if capacity was insufficient. First common
// grid cell owns the pair. Test both triangles' edge normals.
extern "C" int collisions(int n, const Face *tri, int cap, Pair *out) {
    std::unordered_map<uint64_t, std::vector<int>> bins;
    std::vector<Box> box(n);
    std::vector<int> sign(n);
    int count=0;
    for (int i=0; i<n; ++i) {
        const auto &t=tri[i];
        sign[i]=orient(t[0],t[1],t[2]);
        if (!sign[i]) return -1;
        Box b{t[0][0],t[0][1],t[0][0],t[0][1],0,0};
        for (auto p:t) {
            b.x0=std::min(b.x0,p[0]); b.y0=std::min(b.y0,p[1]);
            b.x1=std::max(b.x1,p[0]); b.y1=std::max(b.y1,p[1]);
        }
        b.left=cell(b.x0); b.top=cell(b.y0);
        box[i]=b;
        if (int64_t(cell(b.x1)-b.left+1)*(cell(b.y1)-b.top+1)>1000000) return -2;
        for (int x=b.left; x<=cell(b.x1); ++x)
            for (int y=b.top; y<=cell(b.y1); ++y) {
                auto &bin=bins[(uint64_t(uint32_t(y))<<32)|uint32_t(x)];
                for (int j:bin) {
                    const auto &a=box[j];
                    if (std::max(a.left,b.left)!=x || std::max(a.top,b.top)!=y ||
                        a.x0>=b.x1 || b.x0>=a.x1 || a.y0>=b.y1 || b.y0>=a.y1) continue;
                    if (separates(t,tri[j],sign[i]) || separates(tri[j],t,sign[j])) continue;
                    if (count==std::numeric_limits<int>::max()) return -3;
                    if (count<cap) out[count]={j,i};
                    ++count;
                }
                bin.push_back(i);
            }
    }
    return count;
}

// Advance across original mesh edges, never across nearby pixels.
// A face vetoes all its UV conflicts for the lifetime of its chart.
extern "C" int grow(int n, int ne, const Pair *adj, int np, const Pair *pairs,
                    const int *order, int *labels) {
    std::vector<std::vector<int>> links(n), conflicts(n);
    for (int i=0; i<ne; ++i) {
        auto [a,b]=adj[i];
        links[a].push_back(b); links[b].push_back(a);
    }
    for (int i=0; i<np; ++i) {
        auto [a,b]=pairs[i];
        conflicts[a].push_back(b); conflicts[b].push_back(a);
    }
    std::vector<int> excluded(n,-1), queue;
    std::fill_n(labels,n,-1);
    int id=0;
    for (int k=0; k<n; ++k) {
        int seed=order[k];
        if (labels[seed]!=-1) continue;
        queue.clear();
        auto visit=[&](int f) {
            if (labels[f]!=-1 || excluded[f]==id) return;
            labels[f]=id;
            for (int g:conflicts[f]) excluded[g]=id;
            queue.push_back(f);
        };
        visit(seed);
        for (size_t j=0; j<queue.size(); ++j)
            for (int g:links[queue[j]]) visit(g);
        ++id;
    }
    return id;
}
