// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "wf/field.hpp"
#include "wf/global.h"

namespace wf::detail {
// An immutable independent-row operator for one CPU window. It owns both
// target vectors, one for the current iterate and one for the fixed RHS.
struct FieldReplay {
    virtual Vector rhs(bool fixed_only) const=0;
    virtual Vector matvec(std::span<const double> x) const=0;
    virtual Vector diagonal() const=0;
    virtual bool anchor() const=0;
    virtual ~FieldReplay()=default;

    FieldSystem prepare(const wf_field_input_v1& input) const { return FieldSystem(input,this); }
    Vector apply(const FieldSystem& system,std::span<const double> x) const {
        return system.matvec(x,this);
    }
};

Vector replay_residual(const wf_field_input_v1&,std::span<const double>,const FieldReplay*,bool);
wf_field_report_v1 replay_solve(const wf_field_input_v1&,double*,const FieldReplay&);
void replay_global(wf_global_v1&,const wf_field_input_v1&,const uint8_t*,std::size_t,
                   wf_global_norm_v1&,const FieldReplay&);
}
