#include "wf/slabs.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace wf::flow {
namespace {
using Index = std::size_t;
using Face = std::array<Index,3>;
constexpr double tau = 2*std::numbers::pi;

void check(bool ok,const char* why) {
    if (!ok) throw std::invalid_argument(std::string("stitch turns: ")+why);
}

Vec load(const Array& a,Index i) {
    return {a.data[3*i],a.data[3*i+1],a.data[3*i+2]};
}

Vec difference(const Vec& a,const Vec& b) {
    return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};
}

double length(const Vec& a) { return std::sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]); }
double dot(const Vec& a,const Vec& b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }

std::vector<Vec> axis_rows(const SpiralOptions& p) {
    std::vector<Vec> axis(p.rows);
    Index j=1;
    for (Index i=0;i<p.rows;++i) {
        const double z=p.z_start+i*p.z_step;
        while (p.umbilicus[j][2]<z) ++j; // validate_spiral requires full coverage
        const auto& a=p.umbilicus[j-1];
        const auto& b=p.umbilicus[j];
        const double t=(z-a[2])/(b[2]-a[2]);
        axis[i]={std::lerp(a[0],b[0],t),std::lerp(a[1],b[1],t),z};
    }
    return axis;
}

void check_inputs(const Grid& grid,const SpiralOptions& p) {
    const auto h=p.rows,w=p.columns;
    check(grid.mask.shape==std::vector<Index>{h,w} && grid.mask.data.size()==h*w &&
          grid.xyz.shape==std::vector<Index>{h,w,3} && grid.xyz.data.size()==3*h*w &&
          grid.normals.shape==grid.xyz.shape && grid.normals.data.size()==3*h*w,"grid shape mismatch");
    for (Index i=0;i<h*w;++i) {
        const auto m=grid.mask.data[i];
        check(m==0 || m==1,"nonbinary support");
        if (!m) continue;
        check(i%w!=0 && i%w!=w-1,"expected an open projection before cut recovery");
    }
}

Grid combine(const std::vector<Grid>& grids,const SpiralOptions& p,const std::vector<Vec>& axis) {
    const auto width=p.columns*grids.size(),n=width*p.rows;
    Grid out;
    out.mask={{p.rows,width},std::vector<double>(n),"|b1"};
    out.xyz={{p.rows,width,3},std::vector<double>(3*n,NAN)};
    out.normals=out.xyz;
    int gap_sign=0;
    for (Index j=0;j<grids.size();++j) {
        const auto& src=grids[j];
        Index shared=0;
        for (Index i=0;i<p.rows*p.columns;++i) {
            if (!src.mask.data[i]) continue;
            const auto r=i/p.columns,c=i%p.columns,idx=r*width+j*p.columns+c;
            const auto point=load(src.xyz,i),normal=load(src.normals,i);
            auto radial=difference(point,axis[r]);
            check(std::abs(radial[2])<=1e-7*p.z_step,"wrong projection row");
            radial[2]=0;
            const auto radius=std::hypot(radial[0],radial[1]);
            check(radius>0 && std::isfinite(radius),"invalid radius");
            const auto theta=(c+0.5)*tau/p.columns;
            const auto error=std::remainder(std::atan2(radial[1],radial[0])-theta,tau);
            check(std::abs(error)<tau/(2*p.columns),"wrong projection column");
            check(std::abs(length(normal)-1)<1e-5 && dot(normal,radial)>0,"invalid outward normal");
            if (j && out.mask.data[idx-p.columns]) {
                const auto previous=difference(load(out.xyz,idx-p.columns),axis[r]);
                const double gap=radius-std::hypot(previous[0],previous[1]);
                if (!gap_sign) gap_sign=gap>0?1:-1;
                check(gap_sign*gap>0,"turns cross or coincide");
                ++shared;
            }
            out.mask.data[idx]=1;
            std::copy(point.begin(),point.end(),out.xyz.data.begin()+3*idx);
            std::copy(normal.begin(),normal.end(),out.normals.data.begin()+3*idx);
        }
        check(!j || shared,"no common angular samples");
    }
    return out;
}

double median(std::vector<double>& values) {
    check(!values.empty(),"no supported quad");
    const auto middle=values.begin()+values.size()/2;
    std::nth_element(values.begin(),middle,values.end());
    if (values.size()%2) return *middle;
    return 0.5*(*middle+*std::max_element(values.begin(),middle));
}

Mesh surface(const Grid& grid,const SpiralOptions& p,const std::vector<Vec>& axis,Index& seam_faces) {
    const auto width=grid.mask.shape[1],n=grid.mask.data.size();
    auto dist=[&](Index a,Index b){ return length(difference(load(grid.xyz,a),load(grid.xyz,b))); };
    // As in the historical grid_mesh, measure each axis on complete cells.
    std::vector<double> angular,vertical;
    std::vector<unsigned char> cells(n),fans(n);
    Index quads=0;
    std::vector<Index> seams(width/p.columns-1);
    for (Index r=0;r+1<p.rows;++r) for (Index col=0;col+1<width;++col) {
        const auto a=r*width+col,b=a+1,c=a+width,d=c+1;
        if (!(grid.mask.data[a] && grid.mask.data[b] && grid.mask.data[c] && grid.mask.data[d])) continue;
        check(++quads<=1'000'000,"OBJ face limit exceeded");
        if ((col+1)%p.columns==0) ++seams[(col+1)/p.columns-1];
        cells[a]=1;
        fans[a]|=1; fans[b]|=2; fans[d]|=4; fans[c]|=8;
        angular.push_back(dist(a,b)); angular.push_back(dist(c,d));
        vertical.push_back(dist(a,c)); vertical.push_back(dist(b,d));
    }
    for (auto count:seams) {
        check(count>0,"no observed seam quad between consecutive turns");
        seam_faces+=2*count;
    }
    auto smooth=[](std::vector<double>& values){
        const auto threshold=5*std::max(1e-9,median(values));
        for (const auto x:values) check(x>0 && x<=threshold && std::isfinite(x),"discontinuous cell edge");
    };
    smooth(angular);
    smooth(vertical);

    // Adjacent cells share indices by construction. Opposite quadrants alone
    // give two distinct vertex fans touching at one point (a bow tie).
    Mesh mesh;
    std::vector<Index> ids(n);
    for (Index i=0;i<n;++i) if (fans[i]) {
        check(fans[i]!=5 && fans[i]!=10,"nonmanifold vertex fan");
        check(mesh.vertices.size()<1'000'000,"OBJ vertex limit exceeded");
        ids[i]=mesh.vertices.size();
        mesh.vertices.push_back(load(grid.xyz,i));
    }
    // A valid seam elsewhere in the raster cannot connect an isolated patch.
    std::vector<Index> visit{static_cast<Index>(std::find(cells.begin(),cells.end(),1)-cells.begin())};
    cells[visit.front()]=2;
    auto add=[&](Index i){ if (cells[i]==1) { cells[i]=2; visit.push_back(i); } };
    for (Index k=0;k<visit.size();++k) {
        const auto i=visit[k];
        if (i%width) add(i-1);
        add(i+1);
        if (i>=width) add(i-width);
        add(i+width);
    }
    check(visit.size()==quads,"disconnected surface");

    mesh.faces.resize(2*quads);
    Index index=0;
    auto triangle=[&](Index i,Index j,Index k) -> Face {
        const auto a=load(grid.xyz,i);
        const auto u=difference(load(grid.xyz,j),a),v=difference(load(grid.xyz,k),a);
        const Vec normal{u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]};
        const auto area=length(normal);
        check(area>0 && std::isfinite(area),"degenerate face");
        for (auto q:{i,j,k}) {
            auto radial=difference(load(grid.xyz,q),axis[q/width]);
            radial[2]=0;
            check(dot(normal,radial)>0 && dot(normal,load(grid.normals,q))>0,"flipped face or normal");
        }
        return {ids[i],ids[j],ids[k]};
    };
    for (Index a=0;a<n;++a) if (cells[a]) {
        const auto b=a+1,c=a+width,d=c+1;
        if (dist(b,c)<=dist(a,d)) {
            mesh.faces[index]=triangle(a,b,c);
            mesh.faces[index+quads]=triangle(b,d,c);
        } else {
            mesh.faces[index]=triangle(a,b,d);
            mesh.faces[index+quads]=triangle(a,d,c);
        }
        ++index;
    }
    return mesh;
}
template<class Volume>
StitchedSheet stitch(std::vector<Grid> grids,const std::vector<double>& levels,
                     const Volume& field,const Volume& mask,const Geometry& g,
                     double step,const TurnOptions& o,const SpiralOptions& p,double tolerance_um,
                     const SlabGuardOptions& guard={}) {
    check(grids.size()>=2 && grids.size()==levels.size(),"need matching turns and levels");
    validate_spiral(p);
    check(grids.size()<=65536/p.columns && grids.size()<=16'777'216/(p.columns*p.rows),
          "combined TIFXYZ grid exceeds size limits");
    const int direction=levels[1]>levels[0]?1:-1;
    for (Index j=0;j<levels.size();++j) {
        turn_level(levels[j],o);
        if (j) check(levels[j]-levels[j-1]==direction,"need consecutive turn indices");
        check_inputs(grids[j],p);
    }
    if (direction!=o.h) std::reverse(grids.begin(),grids.end());
    StitchedSheet out;
    for (Index j=1;j<grids.size();++j) {
        const auto head=levels[direction==o.h?j:levels.size()-1-j];
        if constexpr (std::is_same_v<Volume,Path>)
            out.recovered_nodes+=recover_turn_cut(grids[j-1],grids[j],field,mask,g,step,head,o,p,tolerance_um,guard);
        else {
            (void)guard;
            out.recovered_nodes+=recover_turn_cut(grids[j-1],grids[j],field,mask,g,step,head,o,p,tolerance_um);
        }
    }
    const auto axis=axis_rows(p);
    out.grid=combine(grids,p,axis);
    out.mesh=surface(out.grid,p,axis,out.seam_faces);
    return out;
}
} // namespace

StitchedSheet stitch_turns(std::vector<Grid> grids,const std::vector<double>& levels,
                           const Array& field,const Array& mask,const Geometry& g,
                           double step,const TurnOptions& o,const SpiralOptions& p,double tolerance_um) {
    return stitch(std::move(grids),levels,field,mask,g,step,o,p,tolerance_um);
}

StitchedSheet stitch_turns(std::vector<Grid> grids,const std::vector<double>& levels,
                           const Path& field,const Path& mask,const Geometry& g,
                           double step,const TurnOptions& o,const SpiralOptions& p,double tolerance_um,
                           const SlabGuardOptions& guard) {
    return stitch(std::move(grids),levels,field,mask,g,step,o,p,tolerance_um,guard);
}
} // namespace wf::flow
