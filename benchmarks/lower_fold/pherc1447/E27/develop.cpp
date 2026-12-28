// Auxiliary intrinsic development of a stitched OBJ. Work only in texture space.
#include "charts27.cpp"

namespace {
using Vec = std::array<double,3>;
using Ids = std::array<int,3>;
using Bins = std::unordered_map<uint64_t, std::vector<int>>;

Vec sub(Vec a, Vec b) {return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
double dot(Vec a,Vec b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
Vec cross(Vec a,Vec b){
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
double norm(Vec a){return std::sqrt(dot(a,a));}

bool acceptable(const Face &t, double len, double along, double height) {
    // Forward Jacobian from an orthonormal tangent basis.
    double a=(t[1][0]-t[0][0])/len, c=(t[1][1]-t[0][1])/len;
    double b=(t[2][0]-t[0][0]-a*along)/height;
    double d=(t[2][1]-t[0][1]-c*along)/height;
    double u=std::hypot(a+d,c-b), v=std::hypot(a-d,c+b);
    return a*d-b*c>0 && (u+v)*0.5<1.00999 && (u-v)*0.5>0.99001;
}

bool insert(Bins &bins, const Face *all, int id, const Face &t) {
    int x0=cell(t[0][0]), x1=x0, y0=cell(t[0][1]), y1=y0;
    for(auto p:t) {
        int x=cell(p[0]),y=cell(p[1]);
        x0=std::min(x0,x); x1=std::max(x1,x);
        y0=std::min(y0,y); y1=std::max(y1,y);
    }
    std::vector<uint64_t> keys;
    for(int x=x0;x<=x1;++x) for(int y=y0;y<=y1;++y) {
        uint64_t key=(uint64_t(uint32_t(y))<<32)|uint32_t(x);
        keys.push_back(key);
        for(int j:bins[key])
            if(!separates(t,all[j],1) && !separates(all[j],t,1)) return false;
    }
    for(auto key:keys) bins[key].push_back(id);
    return true;
}
}

// Incident edge k links corners k and (k+1)%3. Disjoint charts may reuse vertices.
extern "C" int develop(int n,int nv,const Vec *p,const Ids *t,const Ids *adj,
                       const int *order, Face *out,int *label) {
    std::vector<Point> uv(nv);
    std::vector<int> seen(nv,-1), tried(n,-1);
    std::fill_n(label,n,-1);
    int chart=0;
    std::vector<Pair> queue;
    Bins bins;
    for(int i=0;i<n;++i){
        int seed=order[i];
        if(label[seed]!=-1) continue;
        bins.clear();
        queue.clear();
        queue.push_back({seed,0});
        for(size_t j=0;j<queue.size();++j) {
            auto [f,k]=queue[j];
            if(label[f]!=-1 || tried[f]==chart) continue;
            tried[f]=chart;
            int a=t[f][k],b=t[f][(k+1)%3],c=t[f][(k+2)%3];
            Vec e=sub(p[b],p[a]), g=sub(p[c],p[a]);
            double len=norm(e), along=dot(e,g)/len, height=norm(cross(e,g))/len;
            if(!(len>0 && height>0)) return -1;
            if(f==seed){uv[a]={0,0}; uv[b]={len,0}; seen[a]=seen[b]=chart;}
            if(seen[a]!=chart || seen[b]!=chart) return -2;
            double dx=uv[b][0]-uv[a][0],dy=uv[b][1]-uv[a][1];
            double scale=std::hypot(dx,dy);
            dx/=scale;dy/=scale;
            Point w=seen[c]==chart ? uv[c] :
                Point{uv[a][0]+dx*along-dy*height,uv[a][1]+dy*along+dx*height};
            Face local={uv[a],uv[b],w};
            if(!acceptable(local,len,along,height)) continue;
            if(!insert(bins,out,f,local)) continue;
            seen[c]=chart; uv[c]=w;
            for(int h=0;h<3;++h) {
                out[f][h]=uv[t[f][h]];
                int d=adj[f][h];
                if(d>=0) queue.push_back({d/3,d%3});
            }
            label[f]=chart;
        }
        if(label[seed]!=chart) return -3;
        ++chart;
    }
    return chart;
}
