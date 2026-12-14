// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "field_replay.hpp"
#include "arithmetic.hpp"
#include <algorithm>
#include <cstdio>

// Private FP64 plugin ABI. The caller owns the immutable window until
// return. Only plain buffers cross the shared library boundary. Each
// synchronous visit writes n doubles, or one Boolean double for ANCHOR.
// The input is present for MATVEC only. A failed visit invalidates the solve.
extern "C" {
enum { WF_REPLAY_RHS=1, WF_REPLAY_DIAGONAL, WF_REPLAY_MATVEC, WF_REPLAY_ANCHOR };
using wf_replay_visit_v1 = int (*)(const void*,int,size_t,const double*,double*,char[256]);
int wf_field_solve_replay_v1(const wf_field_input_v1*,const void*,wf_replay_visit_v1,
                             double*,size_t,wf_field_report_v1*,char[256]);
}

namespace wf::detail {
struct ReplaySource {
    const FieldReplay& rows;
    std::size_t nodes;

    static int visit(const void* source,int op,std::size_t n,const double* x,double* out,
                     char error[256]) noexcept {
        if (error) error[0]=0;
        try {
            arithmetic::require(source && out && n && (op==WF_REPLAY_MATVEC)==bool(x),
                                "invalid replay callback");
            const auto& ref=*static_cast<const ReplaySource*>(source);
            arithmetic::require(n==ref.nodes,"wrong replay callback extent");
            Vector values;
            switch (op) {
                case WF_REPLAY_RHS: values=ref.rows.rhs(false); break;
                case WF_REPLAY_DIAGONAL: values=ref.rows.diagonal(); break;
                case WF_REPLAY_MATVEC: values=ref.rows.matvec({x,n}); break;
                case WF_REPLAY_ANCHOR: *out=ref.rows.anchor() ? 1. : 0.; return 0;
                default: throw std::invalid_argument("unknown CUDA replay operation");
            }
            arithmetic::require(values.size()==n,"wrong replay output extent");
            std::copy(values.begin(),values.end(),out);
            return 0;
        } catch (const std::exception& e) {
            if (error) std::snprintf(error,256,"%s",e.what());
        } catch (...) {
            if (error) std::snprintf(error,256,"unknown replay callback failure");
        }
        return 1;
    }
};

class PluginReplay final : public FieldReplay {
    const void* source;
    wf_replay_visit_v1 visit;
    std::size_t nodes;

    Vector call(int op,const double* x=nullptr) const {
        Vector values(op==WF_REPLAY_ANCHOR ? 1 : nodes);
        char error[256]{};
        if (visit(source,op,nodes,x,values.data(),error)) {
            error[255]=0;
            throw std::runtime_error(error);
        }
        for (auto v:values) arithmetic::checked(v);
        return values;
    }
public:
    PluginReplay(const void* data,wf_replay_visit_v1 callback,std::size_t count)
        :source(data),visit(callback),nodes(count) {
        arithmetic::require(source && visit && nodes,"missing CUDA replay source");
    }
    Vector rhs(bool fixed_only) const override {
        arithmetic::require(!fixed_only,"CUDA replay requires live targets");
        return call(WF_REPLAY_RHS);
    }
    Vector matvec(std::span<const double> x) const override {
        arithmetic::require(x.size()==nodes,"wrong CUDA replay vector extent");
        return call(WF_REPLAY_MATVEC,x.data());
    }
    Vector diagonal() const override { return call(WF_REPLAY_DIAGONAL); }
    bool anchor() const override {
        const double value=call(WF_REPLAY_ANCHOR).front();
        arithmetic::require(value==0 || value==1,"invalid CUDA replay anchor");
        return value!=0;
    }
};
} // namespace wf::detail
