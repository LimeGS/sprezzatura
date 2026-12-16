#pragma once

#include "wf/error.h"
#include "wf/arrays.hpp"
#include "wf/field.h"
#include "wf/pipeline.hpp"
#include "../solvers/restrict_page.hpp"
#include "row_replay.hpp"
#include "stencil_fold.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <tuple>
#include <stdexcept>

namespace wf::flow::disk {
using Index=std::size_t;
using Label=std::int64_t;
using Values=std::vector<double>;
using Dims=std::vector<Index>;

inline void check(bool ok,const char* message) {
    if (!ok) throw std::invalid_argument(std::string("sweep constraints: ")+message);
}

inline Index node(double value,Index count) {
    check(value>=0 && value<=0x1p53 && std::trunc(value)==value &&
          static_cast<Index>(value)<count,"node outside grid");
    return static_cast<Index>(value);
}

// One page, or one restriction. Keep original support and reduced coefficients for
// the Core restriction API, including rows that cancel to zero.
struct Archive {
    std::vector<Label> nodes,groups;
    Values original,coefficients,weights,targets;
    Index width=0;

    void decode(Constraints c,bool qual,Index count) {
        // A valid probability map may yield no supported fibre. For a
        // nonempty trace, make the resident defaults explicit for the
        // restriction API, which requires one target and group per row.
        if (qual && c.nodes.data.empty()) return;
        check(c.nodes.shape.size()==2 && c.nodes.shape[1] && c.coefficients.shape==c.nodes.shape,
              "expected [rows,slots] node and coefficient arrays");
        const auto rows=c.nodes.shape.front();
        width=c.nodes.shape.back();
        check(qual || c.groups.shape==Dims{rows},"invalid group shape");
        auto expand=[rows](Array a) {
            if (a.shape.empty() || a.shape==Dims{1}) return Values(rows,a.data.at(0));
            check(a.shape==Dims{rows},"expected scalar or one value per row");
            return std::move(a.data);
        };
        weights=expand(std::move(c.weights));
        targets=qual ? Values(rows,0) : expand(std::move(c.targets));
        original=std::move(c.coefficients.data);
        coefficients.resize(original.size());
        nodes.reserve(original.size());
        for (auto i:c.nodes.data) nodes.push_back(static_cast<Label>(node(i,count)));
        for (Index i=0;i<rows;++i) {
            const auto label=qual ? -1. : c.groups.data[i];
            check(label>=-1 && label<=0x1p53 && label==std::trunc(label),"invalid group");
            check(std::isfinite(weights[i]) && weights[i]>=0 && std::isfinite(targets[i]),
                  "invalid stencil weight or target");
            groups.push_back(static_cast<Label>(label));
            stencil_detail::fold(nodes,original,i*width,width,
                [&](Index,Index first,double sum) { coefficients[first]=sum; });
        }
    }

    // The resident CSR sums in ascending column order. Preserve original
    // slot order for target shifts, but match the CSR gauge envelope here.
    Values gauge_values() const {
        Values ordered(coefficients.size());
        std::vector<std::pair<Label,double>> slots;
        for (Index start=0;start<ordered.size();start+=width) {
            slots.clear();
            for (Index j=start;j<start+width;++j)
                if (coefficients[j]) slots.emplace_back(nodes[j],coefficients[j]);
            std::sort(slots.begin(),slots.end());
            for (Index j=0;j<slots.size();++j) ordered[start+j]=slots[j].second;
        }
        return ordered;
    }

    bool absolute(bool fp32) const {
        if (groups.empty()) return false;
        int anchored=0;
        char error[256]{};
        const auto ordered=gauge_values();
        const auto gauge=fp32 ? wf_constraint_gauge_fp32_v1 : wf_constraint_gauge_v1;
        const auto status_code=gauge(groups.size(),width,ordered.size(),nullptr,ordered.data(),
                     weights.data(),groups.data(),&anchored,error);
        check(!status_code,wf::error_text(error).c_str());
        return anchored!=0;
    }
};

struct Crop {
    Shape shape,lo,hi;
    ArrayReader field;
    const ArrayReader* fixed;
    Shape fixed_origin{};

    Crop(Shape dims,Shape lower,Shape upper,const Path& file,const ArrayReader* pins)
      :shape(dims),lo(lower),hi(upper),field(file),fixed(pins){}

    Shape point(Index i) const {
        return {i/shape[2]/shape[1],i/shape[2]%shape[1],i%shape[2]};
    }
    Index local(Index flat) const {
        const auto q=point(flat);
        Index i=0;
        for (Index d=0;d<3;++d) {
            if (q[d]<lo[d] || q[d]>=hi[d]) return SIZE_MAX;
            i=i*(hi[d]-lo[d])+(q[d]-lo[d]);
        }
        return i;
    }
    // Outside the crop, x is live during a multiplicative sweep. For b
    // only fixed values survive. An implicit anchor is always zero.
    std::pair<double,double> outside(Index flat) const {
        const auto q=point(flat);
        Shape end{q[0]+1,q[1]+1,q[2]+1};
        const auto x=field.crop(q,end).data.at(0);
        double pin=0;
        if (fixed) {
            Shape start=q;
            for (Index d=0;d<3;++d) {
                start[d]+=fixed_origin[d];
                end[d]+=fixed_origin[d];
            }
            pin=fixed->crop(start,end).data.at(0);
        }
        check(std::isfinite(x) && !std::isinf(pin),"invalid exterior value");
        return {x,std::isnan(pin) ? 0 : pin};
    }
};

// Two target vectors share a local CSR. This is essential when a pair or
// consensus row touches a free node beyond the one-node gradient halo.
struct Rows : RowPage {
    Values rhs_weights;
    std::unique_ptr<RowReplay> replay,rhs_replay;
    double robust_delta=0;
    // A streamed audit can start in memory. Allocate scratch only when
    // the first page fills or the recipe explicitly requires row replay.
    Index audit_nodes=0;
    void stream_audit(Index nodes,bool force) {
        audit_nodes=nodes;
        if (force) replay=std::make_unique<RowReplay>(std::filesystem::temp_directory_path(),nodes);
    }

    void flush_replays() {
        if (!replay || weights.empty()) return;
        if (rhs_replay) {
            RowPage rhs_page;
            rhs_page.starts=starts;
            rhs_page.columns=columns;
            rhs_page.coefficients=coefficients;
            rhs_page.weights=rhs_weights;
            rhs_page.current=current;
            rhs_page.rhs=rhs;
            rhs_page.groups=groups;
            rhs_replay->append(rhs_page);
        }
        replay->append(*this);
        rhs_weights.clear();
    }

    void finish_dual(double w_cur,double w_rhs,double target,double origin,Label label=-1) {
        starts.push_back(columns.size());
        weights.push_back(w_cur);
        rhs_weights.push_back(w_rhs);
        current.push_back(target);
        rhs.push_back(origin);
        groups.push_back(label);
        if ((replay || audit_nodes) && (weights.size()==4096 || columns.size()>=65536)) {
            if (!replay) stream_audit(audit_nodes,true);
            flush_replays();
        }
    }

    void finish(double weight,double target,double origin,Label label=-1) {
        finish_dual(weight,weight,target,origin,label);
    }

    void add(Index a,double weight,double target,double origin,Index b=SIZE_MAX) {
        columns.push_back(a);
        coefficients.push_back(1);
        if (b!=SIZE_MAX) {
            columns.push_back(b);
            coefficients.push_back(-1);
        }
        finish(weight,target,origin);
    }

    void pairs(const Crop& crop,const Path& path,Index count,Index nodes,double weight) {
        auto scan=[&](auto accept) {
            for (Index start=0;start<count;) {
                const auto end=start+std::min<Index>(count-start,4096);
                const auto list=load_crop(path,Dims{start,0},Dims{end,2});
                check(list.dtype.find_first_of("iu")!=std::string::npos,"integer pair indices required");
                for (Index i=0;i<list.data.size();i+=2) {
                    const auto u=node(list.data[i],nodes),v=node(list.data[i+1],nodes);
                    const auto a=crop.local(u),b=crop.local(v);
                    if (a==b || !weight) continue;
                    accept(std::min(a,b),std::max(a,b),a==SIZE_MAX ? u : v);
                }
                start=end;
            }
        };
        // Large tables can be sparse in this crop. Reserve only the touching
        // rows and avoid doubling seven buffers as a dense crop grows.
        if (!replay && !audit_nodes && count>65536 && weight) {
            Index rows=0,slots=0;
            scan([&](Index,Index b,Index) {
                const Index width=b==SIZE_MAX ? 1 : 2;
                check(rows<starts.max_size()-starts.size() &&
                      width<=columns.max_size()-columns.size()-slots,"pair CSR size overflow");
                ++rows;
                slots+=width;
            });
            starts.reserve(starts.size()+rows);
            columns.reserve(columns.size()+slots);
            coefficients.reserve(coefficients.size()+slots);
            weights.reserve(weights.size()+rows);
            rhs_weights.reserve(rhs_weights.size()+rows);
            current.reserve(current.size()+rows);
            rhs.reserve(rhs.size()+rows);
            groups.reserve(groups.size()+rows);
        }
        // The exterior is immutable during restriction of this one crop.
        // Reuse its last point read, never fold or reorder duplicate terms.
        Index previous=SIZE_MAX;
        double x=0,pin=0;
        scan([&](Index a,Index b,Index exterior) {
            if (b!=SIZE_MAX) add(a,weight,0,0,b);
            else {
                if (previous!=exterior) {
                    std::tie(x,pin)=crop.outside(exterior);
                    previous=exterior;
                }
                add(a,weight,x,pin);
            }
        });
    }

    void stencils(const Crop& crop,const Archive& a,const wf::StencilLabels* labels=nullptr,
                  std::span<const double> local_x={},std::span<const double> local_fixed={}) {
        if (a.groups.empty()) return;
        check(local_fixed.empty() || local_fixed.size()==local_x.size(),"mismatched robust fixed buffer");
        wf_stencils_v1 archive{};
        Label low[3],high[3];
        for (Index i=0;i<3;++i) {
            archive.shape[i]=static_cast<Label>(crop.shape[i]);
            low[i]=static_cast<Label>(crop.lo[i]);
            high[i]=static_cast<Label>(crop.hi[i]);
        }
        archive.rows=a.groups.size();
        archive.width=a.width;
        archive.nodes=a.nodes.data();
        archive.original=a.original.data();
        archive.coefficients=a.coefficients.data();
        archive.weights=a.weights.data();
        archive.targets=a.targets.data();
        archive.groups=a.groups.data();
        wf_stencil_plan_v1* plan=nullptr;
        wf_stencil_view_v1 view{};
        char error[256]{};
        const auto status_code=wf::restrict_page(&archive,low,high,labels,&plan,&view,error);
        check(!status_code,wf::error_text(error).c_str());
        std::unique_ptr<wf_stencil_plan_v1,decltype(&wf_stencil_plan_free_v1)>
            hold(plan,wf_stencil_plan_free_v1);
        if (!view.rows) return;
        Values live(view.exterior),fixed(view.exterior);
        for (Index i=0;i<view.exterior;++i)
            std::tie(live[i],fixed[i])=crop.outside(view.outside_nodes[i]);
        auto shifted=[&](const Values& exterior) {
            Values adjusted(view.rows);
            check(!wf_stencil_targets_v1(view.rows,a.width,view.targets,view.exterior,
                                          view.outside_slots,view.outside_coefficients,
                                          exterior.data(),adjusted.data(),error),error);
            return adjusted;
        };
        const auto targets=shifted(live),anchors=shifted(fixed);
        for (Index r=0;r<view.rows;++r) {
            double dot_cur=0,dot_rhs=0;
            for (Label j=view.indptr[r];j<view.indptr[r+1];++j) {
                const auto col=static_cast<Index>(view.indices[j]);
                const double coeff=view.data[j];
                columns.push_back(col);
                coefficients.push_back(coeff);
                if (robust_delta>0 && !local_x.empty()) {
                    check(col<local_x.size(),"robust crop column out of range");
                    dot_cur=arithmetic::checked(dot_cur+arithmetic::multiply(coeff,local_x[col]));
                    if (!local_fixed.empty()) {
                        const double fx=std::isnan(local_fixed[col]) ? 0.0 : local_fixed[col];
                        dot_rhs=arithmetic::checked(dot_rhs+arithmetic::multiply(coeff,fx));
                    }
                }
            }
            if (robust_delta>0 && !local_x.empty()) {
                check(view.groups[r]<0,"robust sweeps require ungrouped rows");
                const double d_cur=std::abs(arithmetic::checked(dot_cur-targets[r]));
                const double w_cur=arithmetic::multiply(view.weights[r],
                    arithmetic::divide(robust_delta,std::max(d_cur,robust_delta)));
                double w_rhs=w_cur;
                if (!local_fixed.empty()) {
                    const double d_rhs=std::abs(arithmetic::checked(dot_rhs-anchors[r]));
                    w_rhs=arithmetic::multiply(view.weights[r],
                        arithmetic::divide(robust_delta,std::max(d_rhs,robust_delta)));
                }
                finish_dual(w_cur,w_rhs,targets[r],anchors[r],view.groups[r]);
            } else {
                finish(view.weights[r],targets[r],anchors[r],view.groups[r]);
            }
        }
    }

    // Smooth-hinge monotonicity along each lattice axis. For an observed node
    // pair (i, j=i+e_d) whose lower node lies in the core and whose mean
    // target t has |t_d| >= 0.5|t|, the signed difference s(u_j-u_i) with
    // s=sign(t_d) should reach tau=min_rate*|t_d|*h_d. Rows with target tau
    // carry weight 4*mean(w)*f, where f is 1 at or below tau and falls to 0
    // with a C1 smoothstep over max(0.25*tau,1e-12) above tau. Unobserved
    // nodes and pairs with two fixed nodes add no row.
    void monotonicity(Shape extent,Shape core_lo,Shape core_hi,Shape origin,const Vec& spacing,
                      double min_rate,std::span<const double> target,std::span<const double> weights,
                      std::span<const uint8_t> support,std::span<const double> x,
                      std::span<const double> fixed) {
        if (!(min_rate>0) || x.empty()) return;
        double mean=0;
        for (double w:weights) mean+=w;
        mean/=double(weights.size());
        const double w_max=4*mean;
        const Index stride[3]{extent[1]*extent[2],extent[2],1};
        Index i=0;
        for (Index z=0;z<extent[0];++z)
            for (Index y=0;y<extent[1];++y)
                for (Index a=0;a<extent[2];++a,++i) {
                    const Index at[3]{z,y,a};
                    bool core=true;
                    for (Index d=0;d<3;++d)
                        core=core && origin[d]+at[d]>=core_lo[d] && origin[d]+at[d]<core_hi[d];
                    if (!core || !support[i]) continue;
                    for (Index d=0;d<3;++d) {
                        if (at[d]+1>=extent[d]) continue;
                        const Index j=i+stride[d];
                        if (!support[j] || (!std::isnan(fixed[i]) && !std::isnan(fixed[j]))) continue;
                        double t[3],norm=0;
                        for (Index k=0;k<3;++k) {
                            t[k]=0.5*(target[3*i+k]+target[3*j+k]);
                            norm+=t[k]*t[k];
                        }
                        norm=std::sqrt(norm);
                        const double component=t[2-d];
                        if (!(norm>0) || std::abs(component)<0.5*norm) continue;
                        const double sign=component>0 ? 1. : -1.;
                        const double tau=min_rate*std::abs(component)*spacing[2-d];
                        const double band=std::max(0.25*tau,1e-12);
                        const double diff=sign*(x[j]-x[i]);
                        double factor=1;
                        if (diff>tau) {
                            const double s=std::min((diff-tau)/band,1.);
                            factor=1-s*s*(3-2*s);
                        }
                        const double w=w_max*factor;
                        if (!(w>0)) continue;
                        columns.push_back(i);
                        coefficients.push_back(-sign);
                        columns.push_back(j);
                        coefficients.push_back(sign);
                        finish_dual(w,w,tau,tau);
                    }
                }
    }

    void bind(wf_field_input_v1& in,bool fixed_only) const {
        in.rows=weights.size();
        in.nnz=columns.size();
        in.indptr=starts.data();
        in.indices=columns.data();
        in.data=coefficients.data();
        in.targets=fixed_only ? rhs.data() : current.data();
        in.row_weights=(fixed_only && !rhs_weights.empty()) ? rhs_weights.data() : weights.data();
        in.groups=groups.data();
    }
};
} // namespace wf::flow::disk
