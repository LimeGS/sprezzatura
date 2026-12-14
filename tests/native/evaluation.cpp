#include "wf/evaluation.hpp"
#include <stdexcept>
using namespace wf::flow;
int main() {
    const auto geo=build_split(parse_json(R"({
      "schema":"sprezzatura-geometry-split-v1","frame":"test","buffer_voxels":1,
      "collections":{"a":[[0,0,0]],"b":[[2,0,0]],"c":[[90,0,0]],"d":[[100,0,0]]},
      "surface_ids":{"b":["line"],"c":["line"]},"development_ids":["a"]})"));
    if (geo.at("groups").array().size()!=2 ||
        geo.at("collections").array().at(2).at("split").str()!="development" ||
        geo.at("collections").array().at(3).at("split").str()=="development")
        throw std::runtime_error("geometry leakage");
    const auto request=parse_json(R"({
      "schema":"sprezzatura-fibre-split-v1",
      "afv_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "calibration_ids":[2],"reserved_fraction":0.5,
      "records":[
        {"fibre_id":4,"length_mm":7.5,"source_lineage":[["a","c"]]},
        {"fibre_id":2,"length_mm":1.2,"source_lineage":[["a","b"]]},
        {"fibre_id":3,"length_mm":1.3,"source_lineage":[["a","b"],["a","c"]]},
        {"fibre_id":5,"length_mm":8.0,"source_lineage":[]},
        {"fibre_id":6,"length_mm":8,"source_lineage":[["b","d"]]}
      ]})");
    auto result=build_fibre_split(request);
    validate_fibre_split(request,result);
    const auto& rows=result.at("fibres").array();
    if (result.at("groups").array().size()!=3 || rows.at(4).at("split").str()!="reserved" ||
        result.at("strata").array().at(3).at("fibres").size_value()!=5)
        throw std::runtime_error("incorrect family split");
    for (std::size_t i=0;i<4;++i)
        if (rows.at(i).at("split").str()!="train") throw std::runtime_error("leak");
    auto changed=result.object();
    changed.erase("groups");
    try {validate_fibre_split(request,Json(changed));}
    catch (const std::invalid_argument&) {return 0;}
    throw std::runtime_error("accepted modified split");
}
