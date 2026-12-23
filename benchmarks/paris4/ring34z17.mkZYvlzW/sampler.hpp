#include "data.hpp"
#include <sstream>
using namespace paris;
using R=long double;
using P=std::array<R,3>;
using List=std::vector<R>;
R kernel(R t) {
    t=std::abs(t);
    if(t<.5L) return .75L-t*t;
    return t>=1.5L?0:(1.5L-t)*(1.5L-t)/2;
}
R field(P p,const Vector& x) {
    R a=1+p[0]/307.2L,b=1+p[1]/307.2L,c=(p[2]-8064*9.6L)/307.2L,w=0;
    for(int k=int(c);k<=int(c)+1;k++) for(int j=int(b)-1;j<=int(b)+2;j++)
        for(int i=int(a)-1;i<=int(a)+2;i++) {
            R weight=kernel(a-i)*kernel(b-j)*(1-std::abs(c-k));
            if(weight) w+=weight*x.at((k*258+j)*258+i);
        }
    return w;
}
R sample(const Trace& t,const List& u,int h,R v,const Vector& x) {
    if(v==0) return field({t.front()[0],t.front()[1],t.front()[2]},x);
    size_t i=1;
    while(h*u.at(i)<v) ++i;
    const R a=(v*h-u[i-1])/(u[i]-u[i-1]);
    P p;
    for(int l=0;l<3;++l) p[l]=t[i-1][l]*(1-a)+t[i][l]*a;
    return field(p,x);
}
