#pragma once

#include "field_team.hpp"
#include "wf/field.hpp"

#include <cfenv>
#if defined(__SSE2__)
#include <xmmintrin.h>
#endif

namespace wf::detail {
// Use the owned Z,Y,X conductances of the validated reduced system. No
// copies of the six neighbour arrays, crop data or caller pointers survive.
class GridPCG {
    const FieldSystem& system;
    const std::size_t nx, ny, plane, rows;
    const double *wz, *wy, *wx;
    Vector direction, product;
    struct Sums { double rr{}, rz{}; };
    std::vector<Sums> partial;
    FieldTeam team;
    static constexpr std::size_t batch = 2048;

    // With masked SSE exceptions FTZ raises underflow even for exact
    // subnormal results. Never publish the speculative flushed value.
    // Re-run the checked scalar recurrence if hardware detects an arithmetic
    // exception. Restore the caller's flags even for the participating lane.
    template<class F> bool parallel(std::size_t count, F task) {
        std::atomic<bool> retry{false};
        team.run(count, [&](std::size_t begin, std::size_t end) {
            std::fenv_t state;
            if (std::feholdexcept(&state)) { retry = true; return; }
#if defined(__SSE2__)
            _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
#endif
            task(begin,end);
            const int flags = std::fetestexcept(FE_INVALID | FE_OVERFLOW | FE_UNDERFLOW | FE_DIVBYZERO);
            std::fesetenv(&state);
            if (flags) retry = true;
        });
        return !retry;
    }

    // Fold identical lanes in the same order for every thread count.
    template<class F> static Sums reduce(std::size_t begin, std::size_t end, F term) {
        double a[8]{}, b[8]{};
        for (; begin + 8 <= end; begin += 8)
            for (std::size_t k=0; k<8; ++k) {
                const auto v = term(begin+k);
                a[k] += v.rr;
                b[k] += v.rz;
            }
        Sums sum{};
        for (std::size_t k=0; k<8; ++k) { sum.rr += a[k]; sum.rz += b[k]; }
        for (; begin<end; ++begin) {
            const auto v = term(begin);
            sum.rr += v.rr;
            sum.rz += v.rz;
        }
        return sum;
    }

    void apply_row(std::size_t row) {
        const std::size_t base=row*nx, y=row%ny;
        const auto* p=direction.data()+base;
        double* __restrict ap=product.data()+base;
        const auto* fixed=system.fixed.data()+base;
        const auto* xw=wx+row*(nx-1);
        const auto wy_base=(row-row/ny)*nx;
        const auto value = [&](std::size_t x) {
            const auto i=base+x;
            const auto v=p[x];
            double a=0;
            if (base+plane<direction.size()) a+=wz[i]*(v-direction[i+plane]);
            if (base>=plane) {
                a+=wz[i-plane]*(v-direction[i-plane]);
            }
            if (y+1<ny) a+=wy[wy_base+x]*(v-direction[i+nx]);
            if (y) a+=wy[wy_base+x-nx]*(v-direction[i-nx]);
            if (x+1<nx) a+=xw[x]*(v-p[x+1]);
            if (x) a+=xw[x-1]*(v-p[x-1]);
            ap[x]=fixed[x] ? 0. : a;
            return Sums{v*a,0};
        };
        // Keep all boundary branches out of the interior vector loop.
        if (base>=plane && base+plane<direction.size() && y && y+1<ny) {
            const auto* z0=wz+base-plane;
            const auto* z1=wz+base;
            const auto* y0=wy+wy_base-nx;
            const auto* y1=wy+wy_base;
            const auto* below=p-plane;
            const auto* above=p+plane;
            const auto* left=p-nx;
            const auto* right=p+nx;
            value(0);
            value(nx-1);
            for (std::size_t i=1;i<nx-1;++i) {
                const double v=p[i];
                const double a=z1[i]*(v-above[i])+z0[i]*(v-below[i])
                              +y1[i]*(v-right[i])+y0[i]*(v-left[i])
                              +xw[i]*(v-p[i+1])+xw[i-1]*(v-p[i-1]);
                ap[i]=a*(1.0-fixed[i]);
            }
            partial[row]=reduce(0,nx,[&](auto i) { return Sums{p[i]*ap[i],0}; });
        } else partial[row]=reduce(0,nx,value);
    }
public:
    static bool supported() {
#if defined(__SSE2__) && defined(__FLT_EVAL_METHOD__) && __FLT_EVAL_METHOD__ == 0
        return std::fegetround()==FE_TONEAREST;
#else
        return false;
#endif
    }
    GridPCG(const wf_field_input_v1& in,const FieldSystem& s)
        : system(s), nx(in.shape_zyx[2]), ny(in.shape_zyx[1]), plane(nx*ny), rows(in.nodes/nx),
          wz(s.grid.edge_weights().data()), wy(wz+(in.nodes-plane)), wx(wy+(in.nodes-in.nodes/ny)),
          direction(in.nodes), product(in.nodes), partial(std::max(rows,(in.nodes+batch-1)/batch)),
          team(in.nodes) {}

    // An empty result asks the caller to restart from the original initial
    // vector with scaled reductions and checked products.
    template<class Refresh>
    std::optional<wf_field_report_v1> solve(Vector& x,Vector& r,double scale,double threshold,
                                          std::size_t limit,Refresh refresh) {
        const auto n=x.size(), blocks=(n+batch-1)/batch;
        const auto* inv=system.inverse.data();
        double beta=0,rz=0,length=0;
        for (std::size_t step=0; step<limit; ++step) {
            if (beta==0) {
                rz=0;
                for (std::size_t i=0;i<n;++i) rz+=r[i]*(r[i]*inv[i]);
            }
            if (!std::isnormal(rz) || rz<=0) return {};
            if (!parallel(n,[&](auto lo,auto hi) {
                double* __restrict p=direction.data();
                const double* residual=r.data();
                for(auto i=lo;i<hi;++i) p[i]=residual[i]*inv[i]+beta*p[i];
            })) return {};
            if (!parallel(rows,[&](auto lo,auto hi) {
                for(auto row=lo;row<hi;++row) apply_row(row);
            })) return {};
            double pap=0;
            for(std::size_t row=0;row<rows;++row) pap+=partial[row].rr;
            if (!std::isnormal(pap) || pap<=0) return {};
            const double alpha=rz/pap;
            if (!std::isnormal(alpha)) return {};
            if (!parallel(blocks,[&](auto lo,auto hi) {
                double* __restrict values=x.data();
                double* __restrict errors=r.data();
                const double* p=direction.data();
                const double* ap=product.data();
                for(auto j=lo;j<hi;++j)
                    partial[j]=reduce(j*batch,std::min(n,(j+1)*batch),[&](auto i) {
                        values[i]+=alpha*p[i];
                        const double v=errors[i]-alpha*ap[i];
                        errors[i]=v;
                        return Sums{v*v,v*(v*inv[i])};
                    });
            })) return {};
            double rr=0,next=0;
            for(std::size_t j=0;j<blocks;++j) { rr+=partial[j].rr; next+=partial[j].rz; }
            length=std::sqrt(rr);
            if (!std::isfinite(length)) return {};
            if (length<=threshold || step+1==limit) {
                length=refresh();
                if (length<=threshold || step+1==limit)
                    return wf_field_report_v1{step+1,length,scale,length<=threshold};
                beta=0;
            } else {
                beta=next/rz;
                if (!std::isnormal(beta) || beta<=0) return {};
                rz=next;
            }
        }
        return {};
    }
};
} // namespace wf::detail
