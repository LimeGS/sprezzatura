// XYZ to UV area-weighted material error on complete NE-SW cells.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <new>

namespace {
using U = std::uint64_t;
constexpr int N = 1 << 18;
enum Counts {Cells, Owned, Flipped, Collapsed, Above1, Above5, Above10, Above20, Length};
struct Pt { double x,y,z; };
struct UV { double x,y; };
Pt sub(Pt a, Pt b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
UV sub(UV a, UV b){return {a.x-b.x,a.y-b.y};}
double dot(Pt a,Pt b){return a.x*b.x+a.y*b.y+a.z*b.z;}
Pt cross(Pt a,Pt b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}

struct Acc {
  std::array<U,Length> count{};
  double peak{};
  long double mass{},rss{},mean{},over[4]{};
  long double bins[N]{};
  bool selected[N]{};
  std::map<double,long double> refined;
  int pass{};

  int index(double e) const {
    return std::min(N-1,static_cast<int>(N*(e/(1.+e))));
  }
  bool add(double e, double weight, double det) {
    if (!std::isfinite(e*e) || !std::isfinite(det)) return false;
    int b=index(e);
    if (pass) {
      if (selected[b]) {
        refined[e] += weight;
        if (refined.size() > 600000) return false;
      }
      return true;
    }
    bins[b]+=weight;
    peak=std::max(peak,e);
    mass+=weight;
    rss+=weight*e*e;
    mean+=weight*e;
    count[Flipped]+=det<0;
    count[Collapsed]+=det==0;
    constexpr double thresholds[]={.01,.05,.10,.20};
    for (int k=0;k<4;++k) if (e>thresholds[k]) {
      over[k]+=weight;
      ++count[Above1+k];
    }
    return true;
  }
  template<bool mapped>
  bool face(Pt u, Pt v, UV s, UV t) {
    Pt w=cross(u,v);
    double a=dot(u,u), b=dot(u,v), c=dot(v,v), twice=std::sqrt(dot(w,w));
    if (!(a>0 && twice>0 && std::isfinite(twice))) return false;
    double high,low,det=1;
    if constexpr(!mapped) {
      // Inverse singular values of the 3x2 matrix [u,v].
      double h=std::sqrt(.5*(a+c+std::sqrt((a-c)*(a-c)+4*b*b)));
      low=1./h;
      high=h/twice;
    } else {
      double scale=std::sqrt(a);
      UV m{s.x/scale,s.y/scale};
      UV n{(t.x*scale-b*m.x)/twice,(t.y*scale-b*m.y)/twice};
      det=s.x*t.y-s.y*t.x;
      double i=m.x*m.x+m.y*m.y,j=m.x*n.x+m.y*n.y,k=n.x*n.x+n.y*n.y;
      high=std::sqrt(.5*(i+k+std::sqrt((i-k)*(i-k)+4*j*j)));
      low=high>0 ? std::abs(det)/twice/high : 0.;
    }
    return add(std::max(std::abs(low-1),std::abs(high-1)),.5*twice,det);
  }
};

template<bool mapped>
int measure(Acc &acc,int w,int h,int start,const float *xyz,const unsigned char *mask,const double *uv) {
  auto point=[&](int i)->Pt{return {xyz[i],xyz[w*h+i],xyz[2*w*h+i]};};
  auto plane=[&](int i)->UV{
    if constexpr(mapped) return {uv[i*2],uv[i*2+1]};
    return {0,0};
  };
  auto valid=[&](int i){return mask[i]&&mask[i+1]&&mask[i+w]&&mask[i+w+1];};
  for(int y=start;y<h-1;++y)for(int x=0;x<w-1;++x) {
    int i=y*w+x;
    if(!valid(i))continue;
    if(!acc.pass) {
      bool left=x&&valid(i-1), above=y&&valid(i-w);
      bool nw=x&&y&&valid(i-w-1),ne=y&&x+2<w&&valid(i-w+1);
      ++acc.count[Cells];
      acc.count[Owned]+=1+(!left)+(!above&&!ne)+(!above&&!left&&!nw);
    }
    Pt a=point(i),b=point(i+1),c=point(i+w),d=point(i+w+1);
    UV p=plane(i),q=plane(i+1),r=plane(i+w),s=plane(i+w+1);
    if(!acc.face<mapped>(sub(b,a),sub(c,a),sub(q,p),sub(r,p)) ||
       !acc.face<mapped>(sub(c,d),sub(b,d),sub(r,s),sub(q,s))) return 1;
  }
  return 0;
}
}
extern "C" void *create_grid(){return new(std::nothrow) Acc();}
extern "C" void free_grid(Acc *a){delete a;}
extern "C" int add_grid(Acc *a,int w,int h,int start,const float *xyz,
                          const unsigned char *mask,const double *uv) {
  try {
    return uv ? measure<true>(*a,w,h,start,xyz,mask,uv)
              : measure<false>(*a,w,h,start,xyz,mask,uv);
  } catch(...) {return 2;}
}
extern "C" int cuts_grid(Acc *a,int n,const double *q,double *out) {
  for(int k=0;k<n;++k){
    long double target=q[k]*a->mass, below=0;
    int b=0;
    while(b<N && below+a->bins[b]<target)below+=a->bins[b++];
    if(b==N || !a->bins[b])return 1;
    if(!a->pass){a->selected[b]=true;continue;}
    bool found=false;
    for(auto [value,mass]:a->refined)if(a->index(value)==b){
      below+=mass;
      if(below>=target){out[k]=value;found=true;break;}
    }
    if(!found)return 2;
  }
  ++a->pass;
  return 0;
}
extern "C" void results_grid(Acc *a,U *counts,double *state){
  std::copy(a->count.begin(),a->count.end(),counts);
  state[0]=a->mass;
  state[1]=a->peak;
  state[2]=std::sqrt(a->rss/a->mass);
  state[3]=a->mean/a->mass;
  for(int k=0;k<4;++k)state[4+k]=a->over[k]/a->mass;
}
