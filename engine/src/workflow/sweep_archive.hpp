#pragma once

#include "arrays_detail.hpp"
#include "sweep_constraints.hpp"
#include "sweep_scratch.hpp"
#include "qual_pages.hpp"
#include "fibre_pair_pages.hpp"
#include "afv_recipe.hpp"
#include "../solvers/gauge.hpp"

#include <memory>

namespace wf::flow::disk {

// Keep the validated NPY members on disk. A page synopsis lets each crop
// skip distant rows without assuming that input nodes or labels are sorted.
class StencilStore {
    struct Page {
        Index first,end;
        Shape lo{SIZE_MAX,SIZE_MAX,SIZE_MAX},hi{};
        Label minimum=INT64_MAX,maximum=-1;

        bool intersects(const Crop& crop) const {
            for (Index d=0;d<3;++d)
                if (lo[d]>=crop.hi[d] || hi[d]<=crop.lo[d]) return false;
            return true;
        }
        bool contains(const wf::StencilLabels& groups) const {
            const auto it=groups.lower_bound(minimum);
            return it!=groups.end() && it->first<=maximum;
        }
    };

    arrays::PagedArchive members;
    std::unique_ptr<Scratch> fibres;
    Archive resident;
    std::vector<Page> pages;
    Index nodes=0,rows=0,width=0;
    bool weight_scalar=false,target_scalar=false;

    bool weighted_fibres=false;
    double qual_weight=0;
    // Each generated page holds the original binary64 slots in source order.
    // A single unlinked file bounds the descriptor count even for many pages.
    void transfer_fibres(bool write,Index first,Array& indices,Array& coefficients,Array& weights) const {
        // At most 2^53 rows of 16 indices, 16 coefficients and one weight.
        static_assert(sizeof(off_t)>=8);
        off_t offset=first*(2*width+weighted_fibres)*sizeof(double);
        auto transfer=[&](Values& values) {
            const auto bytes=values.size()*sizeof(double);
            fibres->transfer(write,offset,values.data(),bytes);
            offset+=bytes;
        };
        transfer(indices.data);
        transfer(coefficients.data);
        if (weighted_fibres) transfer(weights.data);
    }
    void save_fibres(Array& indices,Array& coefficients,Array& weights,Shape shape) {
        const auto n=weights.data.size();
        check(n && n<=4096 && n<=(Index{1}<<53)-rows,"invalid fibre row count");
        check(indices.shape==Dims{n,width} && coefficients.shape==indices.shape &&
              indices.data.size()==n*width && coefficients.data.size()==n*width &&
              weights.shape==Dims{n},"invalid fibre page");
        transfer_fibres(true,rows,indices,coefficients,weights);
        record(Page{rows,rows+n},shape); // Decode and validate all slots, including integral node IDs.
        rows+=n;
    }
    // Expand one bounded CSR page for the existing fixed-width restriction kernel.
    void csr_page(const Page& page,Constraints& c) const {
        const auto ptr=members.at("indptr_v1").crop(Dims{page.first},Dims{page.end+1});
        const auto first=static_cast<Index>(ptr.data.front()),last=static_cast<Index>(ptr.data.back());
        const auto n=page.end-page.first;
        const auto columns=members.at("nodes").crop(Dims{first},Dims{last});
        const auto values=members.at("coefficients").crop(Dims{first},Dims{last});
        c.nodes={{n,width},Values(n*width),columns.dtype};
        c.coefficients={{n,width},Values(n*width),values.dtype};
        for (Index i=0;i<n;++i) {
            const auto begin=static_cast<Index>(ptr.data[i])-first;
            const auto end=static_cast<Index>(ptr.data[i+1])-first;
            for (Index k=begin;k<end;++k) {
                check(k==begin || columns.data[k-1]<columns.data[k],"CSR columns must be sorted and distinct");
                c.nodes.data[i*width+k-begin]=columns.data[k];
                c.coefficients.data[i*width+k-begin]=values.data[k];
            }
        }
    }
    Archive load(const Page& page) const {
        if (fibres) {
            const auto n=page.end-page.first;
            Constraints c;
            c.nodes={{n,width},Values(n*width)};
            c.coefficients={{n,width},Values(n*width)};
            c.weights=weighted_fibres ? Array{{n},Values(n)} : Array{{},{qual_weight}};
            transfer_fibres(false,page.first,c.nodes,c.coefficients,c.weights);
            Archive a;
            a.decode(std::move(c),true,nodes);
            return a;
        }
        const Dims start{page.first},end{page.end};
        const Dims lower{page.first,0},upper{page.end,width};
        Constraints c;
        if (members.contains("indptr_v1")) csr_page(page,c);
        else {
            c.nodes=members.at("nodes").crop(lower,upper);
            c.coefficients=members.at("coefficients").crop(lower,upper);
        }
        c.groups=members.at("groups").crop(start,end);
        const auto& weights=members.at("weights");
        const auto& targets=members.at("targets");
        c.weights=weight_scalar ? weights.crop({},{}) : weights.crop(start,end);
        c.targets=target_scalar ? targets.crop({},{}) : targets.crop(start,end);
        for (auto a:{&c.nodes,&c.groups})
            check(a->dtype.find_first_of("iu")!=std::string::npos,"constraint indices must use integer dtypes");
        for (auto a:{&c.weights,&c.coefficients,&c.targets})
            check(!a->dtype.ends_with("b1"),"expected numeric constraint values");
        Archive a;
        a.decode(std::move(c),false,nodes);
        return a;
    }

    // Match the resident two-stage test: seek a resolved absolute witness
    // before requiring exact shift invariance. A label can recur in any page.
    // If too many groups are live, retry disjoint label ranges in file order.
    template<class Precision> bool scan_gauge(bool exact) const {
        std::vector<std::pair<Label,Label>> ranges{{-1,INT64_MAX}};
        const Index limit=std::max<Index>(1,std::min<Index>(4096,65536/width));
        while (!ranges.empty()) {
            const auto [low,high]=ranges.back();
            ranges.pop_back();
            wf::AbsoluteWitness<Precision> witness;
            std::map<Label,Values> first;
            Label smallest=INT64_MAX,largest=-1;
            bool split=false;
            for (const auto& page:pages) {
                if (page.maximum<low || (low>=0 && page.minimum>high)) continue;
                const auto a=load(page);
                const auto ordered=a.gauge_values();
                for (Index i=0;i<a.groups.size();++i) {
                    const auto label=a.groups[i];
                    if (!a.weights[i] || label<low || label>high) continue;
                    const auto row=std::span(ordered).subspan(i*width,width);
                    if (exact) {
                        std::span<const double> reference;
                        if (label>=0) {
                            const auto [it,added]=first.try_emplace(label,row.begin(),row.end());
                            if (!added) reference=it->second;
                        }
                        check((label>=0 && reference.empty()) || wf::exact_same(row,reference),
                              "the absolute constraint gauge is not representable reliably in the selected dtype");
                    } else if (witness.observe(a.weights[i],label,row,true)) return true;
                    if (label<0) continue;
                    smallest=std::min(smallest,label);
                    largest=std::max(largest,label);
                    if (first.size()+witness.group_count()>limit) {
                        const auto middle=smallest+(largest-smallest)/2;
                        ranges.emplace_back(middle+1,high);
                        ranges.emplace_back(low,middle);
                        split=true;
                        break;
                    }
                }
                if (split) break;
            }
            if (!split && witness.group_anchor()) return true;
        }
        return false;
    }

    void record(Page page,Shape shape) {
        const auto a=load(page);  // Validate even rows outside every crop.
        for (auto group:a.groups) if (group>=0) {
            page.minimum=std::min(page.minimum,group);
            page.maximum=std::max(page.maximum,group);
        }
        for (Index i=0;i<a.nodes.size();++i) if (a.original[i]) {
            Index n=a.nodes[i];
            for (Index d=3;d--;) {
                const auto x=n%shape[d];
                n/=shape[d];
                page.lo[d]=std::min(page.lo[d],x);
                page.hi[d]=std::max(page.hi[d],x+1);
            }
        }
        pages.push_back(page);
    }

public:
    StencilStore()=default;
    StencilStore(const StencilStore&)=delete;
    StencilStore& operator=(const StencilStore&)=delete;
    Index size() const { return rows; }
    void validate_loss(bool robust) const {
        if (!robust) return;
        const bool grouped=pages.empty() ?
            std::any_of(resident.groups.begin(),resident.groups.end(),[](Label label){return label>=0;}) :
            std::any_of(pages.begin(),pages.end(),[](const Page& p){return p.maximum>=0;});
        check(!grouped,"robust sweeps do not support consensus groups");
    }
    bool absolute(bool fp32=false) const {
        if (pages.empty()) return resident.absolute(fp32);
        if (fp32) {
            // Validate every row before accepting an early absolute witness.
            for (const auto& page:pages) {
                const auto a=load(page);
                for (auto v:a.weights) check(wf::gauge_fp32_range(v),"gauge weight outside normal FP32 range");
                for (auto v:a.coefficients)
                    check(wf::gauge_fp32_range(v),"gauge coefficient outside normal FP32 range");
            }
            if (scan_gauge<float>(false)) return true;
        } else if (scan_gauge<double>(false)) return true;
        scan_gauge<double>(true);
        return false;
    }

    void read(const Recipe& r,const Path& observed,Index count,const Path& parent,Index* cuts=nullptr) {
        if (r.afv || r.fibre_pairs || r.qual) {
            fibres=std::make_unique<Scratch>(parent);
            width=16;
            nodes=count;
        }
        if (r.afv || r.fibre_pairs) {
            weighted_fibres=true;
            ArrayReader mask(observed);
            check(mask.shape()==Dims(r.shape.begin(),r.shape.end()),"observation shape mismatch");
            Shape lo{},hi{};
            Array tile;
            // Cache a neighbourhood around the most recent miss. Adjacent
            // stencil corners should not thrash at regular tile boundaries.
            auto support_at=[&](Shape p) {
                for (Index d=0;d<3;++d) if (p[d]<lo[d] || p[d]>=hi[d]) {
                    for (Index k=0;k<3;++k) {
                        lo[k]=p[k]>16 ? p[k]-16 : 0;
                        hi[k]=std::min(r.shape[k],lo[k]+32);
                    }
                    tile=mask.crop(lo,hi);
                    break;
                }
                auto y=(p[0]-lo[0])*(hi[1]-lo[1])+p[1]-lo[1];
                double x=tile.data[y*(hi[2]-lo[2])+p[2]-lo[2]];
                check(x==0 || x==1,"nonbinary observed mask");
                return x!=0;
            };
            auto emit=[&](Constraints&& c) {
                save_fibres(c.nodes,c.coefficients,c.weights,r.shape);
            };
            if (r.fibre_pairs) {
                fibre_pair_pages(r,support_at,emit);
                return;
            }
            AfvOptions options;
            options.support_at=support_at;
            options.cuts=cuts;
            afv_recipe_pages(r,options,emit);
            return;
        }
        if (r.qual) {
            qual_weight=r.fibre_weight;
            trace_qual(r.qual.path,r.qual_layout=="ZYX2",observed,r.qual_support.path,r.shape,
                       r.geometry,qual_weight,r.downsample,[&](QualResult&& q) {
                save_fibres(q.nodes,q.coefficients,q.weights,r.shape);
            },parent);
            return;
        }
        const auto keys=npz_keys(r.constraints.path);
        const bool csr=std::find(keys.begin(),keys.end(),"indptr_v1")!=keys.end();
        members=csr ? arrays::unpack_npz(r.constraints.path,parent,
                            {"nodes","coefficients","groups","weights","targets","shape_zyx","indptr_v1"})
                    : arrays::unpack_npz(r.constraints.path,parent,
                            {"nodes","coefficients","groups","weights","targets","shape_zyx"});
        check(members.at("shape_zyx").shape==Dims{3},"invalid constraint grid");
        const auto dims=members.at("shape_zyx").crop({},{});
        check(dims.dtype.find_first_of("iu")!=std::string::npos &&
              std::equal(dims.data.begin(),dims.data.end(),r.shape.begin()),"constraint grid differs");
        const auto extent=members.at("nodes").shape;
        check(members.at("coefficients").shape==extent,"coefficient/stencil shape mismatch");
        if (csr) {
            const auto& offsets=members.at("indptr_v1");
            check(extent.size()==1 && offsets.shape.size()==1 && offsets.shape[0],"expected flat CSR arrays");
            rows=offsets.shape[0]-1;
            width=1;
            Index previous=0;
            for (Index i=0;i<=rows;i+=4096) {
                const auto ptr=offsets.crop(Dims{i},Dims{std::min(i+4096,rows+1)});
                check(ptr.dtype.find_first_of("iu")!=std::string::npos,"integer CSR offsets required");
                check(i || ptr.data.front()==0,"invalid first CSR offset");
                for (double v:ptr.data) {
                    check(v>=previous && v<=extent[0] && std::trunc(v)==v,"invalid CSR offsets");
                    const auto next=static_cast<Index>(v);
                    width=std::max(width,next-previous);
                    previous=next;
                }
            }
            check(previous==extent[0] && width<=65536,"invalid CSR endpoint or oversize row");
        } else {
            check(extent.size()==2 && extent[1],"expected [rows,slots] node and coefficient arrays");
            rows=extent[0];
            width=extent[1];
        }
        nodes=count;
        check(members.at("groups").shape==Dims{rows},"invalid group shape");
        auto scalar=[&](const Dims& shape) {
            if (shape.empty() || shape==Dims{1}) return true;
            check(shape==Dims{rows},"expected scalar or one value per row");
            return false;
        };
        weight_scalar=scalar(members.at("weights").shape);
        target_scalar=scalar(members.at("targets").shape);
        const Index batch=std::max<Index>(1,std::min<Index>(4096,65536/width));
        if (rows<=batch) {
            resident=load(Page{0,rows});
            members.clear();
            return;
        }
        for (Index start=0;start<rows;start+=batch) {
            Page page{start,std::min(rows,start+batch)};
            record(page,r.shape);
        }
    }

    void restrict_to(const Crop& crop,Rows& output,std::span<const double> local_x={},
                     std::span<const double> local_fixed={}) const {
        if (pages.empty()) return output.stencils(crop,resident,nullptr,local_x,local_fixed);
        auto touches=[&](const Archive& a,Index i) {
            for (Index j=i*width;j<(i+1)*width;++j)
                if (a.original[j] && crop.local(a.nodes[j])!=SIZE_MAX) return true;
            return false;
        };
        // Determine one dense mapping for the whole window. This also keeps
        // exterior-only members on pages with no overlap with the crop.
        wf::StencilLabels groups;
        for (const auto& page:pages) if (page.maximum>=0 && page.intersects(crop)) {
            const auto a=load(page);
            for (Index i=0;i<a.groups.size();++i)
                if (a.groups[i]>=0 && touches(a,i)) groups.emplace(a.groups[i],0);
        }
        Label next=0;
        for (auto& entry:groups) entry.second=next++;
        // Append directly to the local CSR in source order. Never accumulate
        // the original fixed-width rows or exterior buffers across pages.
        for (const auto& page:pages) if (page.intersects(crop) || page.contains(groups))
            output.stencils(crop,load(page),&groups,local_x,local_fixed);
    }
};

} // namespace wf::flow::disk
