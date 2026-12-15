#pragma once
#include "wf/arrays.hpp"
#include "wf/json.hpp"

#include <limits>

namespace wf::flow::turn_input {
using Count=std::size_t;
using Object=Json::Object;
using List=Json::List;
using Values=std::vector<double>;
using Byte=unsigned char;
using Flags=std::vector<Byte>;
using Axis=std::vector<Vec>;
constexpr auto hole=std::numeric_limits<double>::quiet_NaN();

void check(bool valid,const char* message);
void keys(const Json&,std::initializer_list<std::string_view>);
Json number(double x,int places=0);
Vec xyz(const Json& item);
Vec radial(const Axis& axis,const double* point);
double quantile(const Values& values,double q);

struct GridData {
    Count rows=0,cols=0,first=0;
    Values points;
    Flags valid,recovered;

    void dimensions(Count y,Count x,Count row,bool patch=false) {
        check(x>=(patch?2U:3U) && y>0 && x<=65536 && y<=65536 && x*y<=16777216 &&
              row<=2147483647,"invalid turn dimensions");
        rows=y;cols=x;first=row;
    }
    void mask(const Array& a,Flags& out) const {
        check(a.shape==std::vector<Count>{rows,cols},"inconsistent support size");
        for (double v:a.data) {
            check(v==0 || v==1,"nonbinary support");
            out.push_back(v!=0);
        }
    }
};

struct Inputs {
    Path base,output;
    std::map<Path,std::string> hashes;
    Path resolve(const Json& source);
    GridData read(const Json& src,int k,double pitch,bool patch=false);
};
} // namespace wf::flow::turn_input
