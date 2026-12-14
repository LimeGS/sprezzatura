#include "wf/lasagna_export.hpp"
#include "wf/arrays.hpp"
#include "wf/pipeline.hpp"
#include "transactions.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <zlib.h>

namespace wf::flow {
namespace {
using Index=std::size_t;
using Dims=std::vector<Index>;
using Object=Json::Object;
using Bytes=std::vector<unsigned char>;
namespace fs=std::filesystem;
using transaction::require;
Json dims(const Dims& shape) {
    Json::List values;
    for (auto n:shape) values.emplace_back(Json::Number{std::to_string(n)});
    return Json(std::move(values));
}
Json reverse3(const Json& value) {
    auto v=value.array();
    require(v.size()==3,"expected XYZ");
    for (auto& x:v) require(std::isfinite(x.number()),"invalid coordinate");
    std::reverse(v.begin(),v.end());
    return Json(std::move(v));
}
void write_chunk(const Path& path,const Bytes& bytes) {
    uLongf n=compressBound(bytes.size());
    Bytes payload(n);
    require(compress2(payload.data(),&n,bytes.data(),bytes.size(),5)==Z_OK,"failed to compress tile");
    std::ofstream output(path,std::ios::binary);
    output.exceptions(std::ios::failbit|std::ios::badbit);
    output.write(reinterpret_cast<const char*>(payload.data()),static_cast<std::streamsize>(n));
    output.close();
    transaction::sync_path(path);
}
unsigned char byte(double v) {
    require(std::isfinite(v),"nonfinite prediction");
    auto x=std::clamp(v,0.,255.);
    auto lo=static_cast<unsigned>(x);
    return static_cast<unsigned char>(lo+((x-lo)>0.5 || ((x-lo)==0.5 && (lo&1))));
}
}
std::string export_lasagna(const Path& config,const Path& output) {
    const auto digest=file_hash(config);
    const auto q=read_json(config);
    require(q.at("schema").str()=="sprezzatura-lasagna-export-v1","invalid Lasagna schema");
    const auto side=q.has("chunk")?q.at("chunk").size_value():32;
    require(side>=1 && side<=64,"unsupported chunk size");
    const auto scale=reverse3(q.at("spacing_xyz")),origin=reverse3(q.at("origin_xyz"));
    Vec spacing{};
    for (Index k=0;k<3;++k) {
        spacing[k]=q.at("spacing_xyz").array()[k].number();
        require(spacing[k]>0,"invalid spacing");
    }
    const auto dest=fs::absolute(output);
    std::map<std::string,Path> inputs;
    Object hashes;
    for (const auto& [name,value]:q.object()) {
        if (name=="schema" || name=="origin_xyz" || name=="spacing_xyz" || name=="chunk") continue;
        require(name=="normals" || name=="density" || name=="support" || name=="surface_phase" ||
                name=="tangents" || name=="presence","unknown input");
        const auto& path=value.str();
        require(!path.empty() && path.find('\0')==std::string::npos,"invalid array path");
        auto file=fs::canonical(config.parent_path()/path);
        auto rel=fs::weakly_canonical(dest).lexically_relative(file);
        require(!rel.empty() && *rel.begin()=="..","output inside input");
        inputs[name]=file;
        hashes[name]=Json(artifact_hash(file));
    }
    require(inputs.contains("density") && inputs.contains("normals") && inputs.contains("support") &&
            inputs.contains("tangents")==inputs.contains("presence"),"missing Lasagna inputs");
    auto shape=array_shape(inputs.at("density"));
    require(shape.size()==3,"expected ZYX");
    for (auto n:shape) require(n>0 && n<=2147483647,"invalid channel extent");
    for (const auto& [name,file]:inputs) {
        auto expected=shape;
        if (name=="normals" || name=="tangents") expected.push_back(3);
        require(expected==array_shape(file),"channel shape mismatch");
    }
    Json transforms(Json::List{
        Json(Object{{"type",Json(std::string("scale"))},{"scale",scale}}),
        Json(Object{{"type",Json(std::string("translation"))},{"translation",origin}})});
    auto axes=parse_json(R"([{"name":"z","type":"space","unit":"micrometer"},{"name":"y","type":"space","unit":"micrometer"},{"name":"x","type":"space","unit":"micrometer"}])");
    auto dataset=Json(Object{{"path",Json(std::string("0"))},{"coordinateTransformations",transforms}});
    auto multiscale=Json(Object{{"version",Json(std::string("0.4"))},{"axes",axes},{"datasets",Json(Json::List{dataset})}});
    auto attrs=Json(Object{{"multiscales",Json(Json::List{multiscale})}}).dump();
    transaction::Staging stage(dest.parent_path());
    std::map<std::string,Path> channels;
    auto create=[&](const std::string& name) {
        auto group=stage.path()/(name+".ome.zarr"),array=group/"0";
        fs::create_directories(array);
        transaction::save_json(group/".zgroup",R"({"zarr_format":2})");
        transaction::save_json(group/".zattrs",attrs);
        auto meta=parse_json(R"({"zarr_format":2,"order":"C","compressor":{"id":"zlib","level":5},"filters":null,"fill_value":0,"dimension_separator":"."})").object();
        meta["shape"]=dims(shape);
        meta["chunks"]=dims({side,side,side});
        meta["dtype"]=Json(std::string(name=="surface_grad_mag"?"<f4":"|u1"));
        transaction::save_json(array/".zarray",Json(std::move(meta)).dump());
        channels[name]=array;
    };
    for (auto name:{"surface_nx","surface_ny","surface_presence","surface_grad_mag"}) create(name);
    if (inputs.contains("presence")) for (auto name:{"presence","nx","ny"}) create(name);
    if (inputs.contains("surface_phase")) create("surface_cos");
    for (Index z=0;z<shape[0];z+=side) for (Index y=0;y<shape[1];y+=side) for (Index x=0;x<shape[2];x+=side) {
        Dims lo{z,y,x},hi;
        for (Index k=0;k<3;++k) hi.push_back(std::min(shape[k],lo[k]+side));
        auto crop=[&](const std::string& name,bool vector=false) {
            auto begin=lo,end=hi;
            if (vector) {begin.push_back(0);end.push_back(3);}
            return load_crop(inputs.at(name),begin,end).data;
        };
        auto n=crop("normals",true),density=crop("density"),support=crop("support");
        const bool fibres=inputs.contains("presence"),phase=inputs.contains("surface_phase");
        auto tangent=fibres?crop("tangents",true):std::vector<double>{};
        auto presence=fibres?crop("presence"):std::vector<double>{};
        auto cosine=phase?crop("surface_phase"):std::vector<double>{};
        std::map<std::string,Bytes> data;
        for (const auto& [key,_]:channels) data[key].resize(side*side*side*(key=="surface_grad_mag"?4:1));
        Index p=0;
        for (Index k=0;k<hi[0]-z;++k) for (Index j=0;j<hi[1]-y;++j) for (Index i=0;i<hi[2]-x;++i,++p) {
            auto offset=(k*side+j)*side+i;
            auto encode=[&](const auto& v,bool normal) {
                Vec a{};
                for (Index d=0;d<3;++d) a[d]=normal?v[3*p+d]*spacing[d]:v[3*p+d]/spacing[d];
                auto mag=std::hypot(a[0],a[1],a[2]);
                require(std::isfinite(mag),"nonfinite prediction vector");
                auto sign=a[2]<0?-1.:1.;
                data.at(normal?"surface_nx":"nx")[offset]=byte(a[0]/std::max(mag,1e-12)*sign*127+128);
                data.at(normal?"surface_ny":"ny")[offset]=byte(a[1]/std::max(mag,1e-12)*sign*127+128);
                return mag;
            };
            auto magnitude=encode(n,true);
            data.at("surface_presence")[offset]=byte(support[p]*255);
            const auto grad=density[p]*magnitude*1000;
            require(std::isfinite(grad) && grad>=0 && grad<=std::numeric_limits<float>::max(),"invalid gradient");
            auto bits=std::bit_cast<std::uint32_t>(static_cast<float>(grad));
            for (Index b=0;b<4;++b) data.at("surface_grad_mag")[offset*4+b]=static_cast<unsigned char>(bits>>(8*b));
            if (fibres) {
                encode(tangent,false);
                data.at("presence")[offset]=byte(presence[p]*255);
            }
            if (phase) data.at("surface_cos")[offset]=byte(cosine[p]*255);
        }
        auto key=std::to_string(z/side)+"."+std::to_string(y/side)+"."+std::to_string(x/side);
        for (const auto& [name,path]:channels) write_chunk(path/key,data.at(name));
    }
    Object products;
    for (auto& [name,path]:channels) {
        transaction::sync_path(path);
        transaction::sync_path(path.parent_path());
        products[name]=Json(artifact_hash(path.parent_path()));
    }
    for (auto& [key,path]:inputs) require(artifact_hash(path)==hashes.at(key).str(),"array changed");
    require(file_hash(config)==digest,"Lasagna recipe changed");
    auto report=Json(Object{{"schema",Json(std::string("sprezzatura-lasagna-receipt-v1"))},{"config_sha256",Json(digest)},
        {"inputs",Json(std::move(hashes))},{"channels",Json(std::move(products))}}).dump();
    transaction::save_json(stage.path()/"EXPORT.json",report);
    stage.publish(dest);
    return report;
}
}
