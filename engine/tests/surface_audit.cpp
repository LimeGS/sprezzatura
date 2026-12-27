#include "wf/surface_audit.hpp"
#include "wf/arrays.hpp"
#include "wf/pipeline.hpp"
#include "wf/render.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace wf::flow;
namespace fs=std::filesystem;

void check(bool ok,const char* why) {
    if (!ok) throw std::runtime_error(why);
}

struct Scratch {
    Path root;
    Scratch() {
        auto pattern=(fs::temp_directory_path()/"audit-XXXXXX").string();
        check(mkdtemp(pattern.data()),"scratch");
        root=pattern;
    }
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(root,ec);
    }
};

void exercise(const Path& dir) {
    // Each node lies halfway through a CT cell along Z. Sample three
    // supported depths and one outside the CT. Cross a brick boundary.
    Geometry geo{{-30,20,7},{2,3,4}};
    Array ct{{4,5,36},{}},field=ct,mask=ct;
    for (int z=0;z<4;++z) for (int y=0;y<5;++y) for (int x=0;x<36;++x) {
        ct.data.push_back(x+10*y+100*z);
        field.data.push_back(2*z);
        mask.data.push_back(1);
    }
    save_array(dir/"scan.npy",ct);
    save_array(dir/"field.npy",field);
    save_array(dir/"mask.npy",mask,"|b1");
    Grid chart;
    chart.xyz.shape=chart.normals.shape={4,5,3};
    chart.mask.shape={4,5};
    for (int y=0;y<4;++y) for (int x=0;x<5;++x) {
        chart.xyz.data.insert(chart.xyz.data.end(),{30.+2*x,20.+2*y,13.});
        chart.normals.data.insert(chart.normals.data.end(),{0,0,1});
        chart.mask.data.push_back(1);
    }
    auto publish=[&](const std::string& name,const Grid& g) {
        export_tifxyz(dir/name,g,geo,ct,{-4,0,3,7});
    };
    publish("plane",chart);
    auto request=parse_json(R"({
      "schema":"sprezzatura-surface-audit-v1","tifxyz":"plane","ct":"scan.npy",
      "field":"field.npy","mask":"mask.npy","sheet_step":2,"level":3,
      "grid":{"origin_xyz":[-30,20,7],"spacing_xyz":[2,3,4],"shape_zyx":[4,5,36]},
      "pitch_um":2,"max_stretch":1.01,"max_error_sheets":0.000001
    })").object();
    const Path config=dir/"input.json";
    auto run=[&](const std::string& name) {
        std::ofstream(config)<<Json(request).dump();
        const auto value=parse_json(audit_surface(config,dir/name));
        check(read_json(dir/name/"AUDIT.json").dump()==value.dump(),"receipt");
        return value;
    };
    auto reject=[&](const std::string& expected) {
        try { run("bad"); }
        catch (const std::exception& e) {
            check(!fs::exists(dir/"bad"),"failed request left output");
            if (std::string(e.what()).find(expected)==std::string::npos) throw;
            return;
        }
        throw std::runtime_error("accepted invalid audit: "+expected);
    };
    const auto plane=run("pass");
    check(plane.at("geometry_pixels").size_value()==20 && plane.at("triangles").size_value()==24 &&
          plane.at("projection_samples").size_value()==44 && plane.at("area_um2").number()==48 &&
          plane.at("ct_pixels").dump()=="[20,20,20,0]" && plane.at("max_stretch").number()==1 &&
          plane.at("unobserved_centers").number()==0 && plane.at("orientation").number()==1 &&
          plane.at("nonlocal_box_overlaps").size_value()>0 &&
          !plane.at("physical_acceptance").boolean(),"analytic plane");

    // A fresh receipt alone cannot detect a valid but unrelated CT.
    auto altered=ct;
    altered.data[30]+=1;
    save_array(dir/"changed.npy",altered);
    request["ct"]=Json(std::string("changed.npy"));
    reject("intensity");
    request["ct"]=parse_json(R"({"path":"scan.npy","sha256":"bad"})");
    reject("digest");
    request["ct"]=Json(Json::Object{{"path",Json(std::string("scan.npy"))},
                                    {"sha256",Json(file_hash(dir/"scan.npy"))}});
    request["level"]=parse_json("4");
    reject("projection error");
    request["level"]=parse_json("3");
    request["pitch_um"]=parse_json("3");
    reject("distortion");
    request["pitch_um"]=parse_json("2");
    request["max_error_sheets"]=parse_json("0.5");
    reject("tolerance");
    request["max_error_sheets"]=parse_json("0.000001");
    request["wrong"]=Json(false);
    reject("unknown option");
    request.erase("wrong");

    mask.data[5*36+30]=0;
    save_array(dir/"hole.npy",mask,"|b1");
    request["mask"]=Json(std::string("hole.npy"));
    reject("insufficient observed");
    request["max_unobserved"]=parse_json("5");
    auto partial=run("partial");
    check(partial.at("unobserved_vertices").number()==2 &&
          partial.at("unobserved_centers").number()==3,"mask coverage counts");
    request.erase("max_unobserved");
    request["mask"]=Json(std::string("mask.npy"));

    auto flipped=chart;
    flipped.normals.data[5]=-1;
    publish("flipped",flipped);
    request["tifxyz"]=Json(std::string("flipped"));
    reject("inconsistent normal");
    auto fold=chart;
    for (int row=0;row<4;++row) fold.xyz.data[3*(row*5+4)]-=4;
    publish("fold",fold);
    request["tifxyz"]=Json(std::string("fold"));
    reject("folded UV cell");
    auto missing=chart;
    missing.mask.data[0]=0;
    publish("missing",missing);
    request["tifxyz"]=Json(std::string("missing"));
    check(run("corner").at("triangles").number()==23,"missing corner triangulation");

    auto isolated=chart;
    for (int i:{1,5,6}) isolated.mask.data[i]=0;
    publish("isolated",isolated);
    request["tifxyz"]=Json(std::string("isolated"));
    reject("outside the triangulation");

    // A mask gap separates two aligned strips in UV. Both strips have
    // unit stretch and consistent normals even when they coincide in XYZ.
    auto strips=chart;
    for (int row=0;row<4;++row) strips.mask.data[5*row+2]=0;
    publish("strips",strips);
    request["tifxyz"]=Json(std::string("strips"));
    check(run("separate").at("triangles").number()==12,"separate strips");
    for (int row=0;row<4;++row) for (int col:{3,4})
        strips.xyz.data[3*(row*5+col)]-=4;
    publish("touch",strips);
    request["tifxyz"]=Json(std::string("touch"));
    reject("nonlocal triangle contact");
    for (int row=0;row<4;++row) for (int col:{3,4})
        strips.xyz.data[3*(row*5+col)]-=2;
    publish("overlap",strips);
    request["tifxyz"]=Json(std::string("overlap"));
    reject("nonlocal triangle contact");

    // A horizontal ray from the negative X side subtends exactly half
    // a revolution. The raw constant W is 2*(1.0+0.5+0.5) on this ray.
    auto radial=chart;
    for (int y=0;y<4;++y) for (int x=0;x<5;++x) {
        int i=3*(5*y+x);
        radial.xyz.data[i+1]=20;
        radial.xyz.data[i+2]=7+2*y;
        radial.normals.data[i+1]=-1;
        radial.normals.data[i+2]=0;
    }
    std::fill(field.data.begin(),field.data.end(),4);
    save_array(dir/"constant.npy",field);
    publish("radial",radial);
    request["field"]=Json(std::string("constant.npy"));
    request["level"]=parse_json("4");
    for (int row=0;row<4;++row) for (int col:{3,4}) {
        const auto i=3*(row*5+col);
        strips.xyz.data[i]=31;
        strips.xyz.data[i+2]=12+2*(col-3);
        strips.normals.data[i]=-1;
        strips.normals.data[i+2]=0;
    }
    publish("transverse",strips);
    request["tifxyz"]=Json(std::string("transverse"));
    reject("nonlocal triangle contact");

    request["tifxyz"]=Json(std::string("radial"));
    request["turn"]=parse_json(R"({"umbilicus":[[100,20,7],[99,20,19]],"h":1})");
    request["level"]=parse_json("1");
    check(run("angular").at("max_error_sheets").number()<1e-12,"angular reprojection");
    request["turn"]=parse_json(R"({"umbilicus":[[39,20,7],[39,20,19]],"h":1})");
    reject("excluded turn core");
    request["turn"]=parse_json(R"({"umbilicus":[[0,20,7],[0,20,19]],"h":1})");
    reject("excluded turn seam");
    request["turn"]=parse_json(R"({"umbilicus":[[100,20,7],[99,20,19]],"h":-1})");
    reject("projection error");

    // The same continuous sheet changes label at +X. An open-turn audit
    // rejects the crossing. Both signed joint charts must retain the cut.
    request["tifxyz"]=Json(std::string("plane"));
    request["turn"]=parse_json(R"({"umbilicus":[[0,23,7],[1,23,19]],"h":1,"phase":0})");
    request["max_error_sheets"]=parse_json("0.02");
    reject("excluded turn seam");
    request["turn_end"]=parse_json("2");
    const auto forward=run("forward");
    const auto owners=load_array(dir/"forward/turn_index.npy");
    check(owners.data.front()==1 && owners.data.back()==2 &&
          forward.at("distortion_p95").number()==0,"signed positive-X crossing");
    request["mask"]=Json(std::string("hole.npy"));
    reject("insufficient observed");
    request["diagnostic_maps"]=Json(true);
    const auto review=run("review");
    const auto support=load_array(dir/"review/support.npy");
    check(review.at("status").str()=="REVIEW_REQUIRED" && !review.at("physical_acceptance").boolean() &&
          support.data.front()==.5 && support.data.back()==1,"partial stencil support");
    request["mask"]=Json(std::string("mask.npy"));
    request.erase("diagnostic_maps");
    request["turn_end"]=parse_json("1");
    reject("increasing turn interval");
    request["turn_end"]=parse_json("3");
    request["level"]=parse_json("2");
    reject("outside requested interval");
    request["diagnostic_maps"]=Json(true);
    const auto outside=run("outside");
    check(outside.at("status").str()=="REVIEW_REQUIRED" && outside.at("outside_interval").size_value()>0 &&
          outside.at("projection_violations").size_value()>0,"invalid display owner passed");
    request.erase("diagnostic_maps");
    request["turn"]=parse_json(R"({"umbilicus":[[0,23,7],[1,23,19]],"h":-1,"phase":0})");
    run("reverse");
    const auto reverse=load_array(dir/"reverse/turn_index.npy");
    check(reverse.data.front()==3 && reverse.data.back()==2,"negative winding");
    request.erase("turn");
    reject("turn_end requires turn");
}
} // namespace

int main() try {
    Scratch tmp;
    exercise(tmp.root);
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
