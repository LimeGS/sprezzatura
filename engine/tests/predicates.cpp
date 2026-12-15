#include "wf/predicates.hpp"
#include <array>
#include <cfenv>

namespace {
using namespace wf::flow;
void check(bool ok) {
    if (!ok) throw std::runtime_error("unexpected predicate classification");
}
template<class F> void reject(F f) {
    try {f();}
    catch (const std::exception&) {return;}
    throw std::runtime_error("invalid predicate request succeeded");
}
}
int main() {
    std::array<double,72> coverage{};
    coverage[6]=coverage[15]=1;
    coverage[24+6]=coverage[24+15]=1;
    coverage[24+7]=coverage[24+10]=4;
    using Codes=std::vector<std::int8_t>;
    check(classify_predicates(Predicate::coverage,coverage)==Codes{1,0,-1});
    std::array<double,24> face{0,0,0, 1,0,0, 0,1,0, 1, 1,1,1, 0,0,0,0, 1,1,1,1};
    check(classify_predicates(Predicate::orientation,face)==Codes{1});
    face[3]=-1;
    check(classify_predicates(Predicate::orientation,face)==Codes{0});
    std::array<double,24> pair{0,0,0, 1,0,0, 0,1,0, 0,0,1, 1,0,1, 0,1,1};
    check(classify_predicates(Predicate::contact,pair)==Codes{0});
    pair[18]=1; // The declared common vertex does not occur in triangle two.
    check(classify_predicates(Predicate::contact,pair)==Codes{-1});
    reject([&]{classify_predicates(static_cast<Predicate>(3),pair);});
    reject([&]{classify_predicates(Predicate::contact,{});});
    reject([&]{classify_predicates(Predicate::contact,std::span(pair).first(23));});
    reject([&]{classify_predicates(Predicate::coverage,std::vector<double>(65537*24));});
    if (std::fesetround(FE_DOWNWARD)==0) {
        reject([&]{classify_predicates(Predicate::contact,pair);});
        check(std::fesetround(FE_TONEAREST)==0);
    }
}
