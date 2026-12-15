#include "wf/winding_import.hpp"
#include "wf/arrays.hpp"
#include "arrays_detail.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace wf::flow {
namespace {
namespace fs = std::filesystem;
using Error = std::invalid_argument;

void keys(const Json& j, std::initializer_list<std::string_view> allowed) {
    for (const auto& [key,value] : j.object())
        if (std::find(allowed.begin(),allowed.end(),key)==allowed.end())
            throw Error("unknown winding manifest key: " + key);
}

const Json::List& triple(const Json& value) {
    if (value.array().size()!=3) throw Error("expected three winding coordinates");
    return value.array();
}

void spacing(const Json& j, const Geometry& grid) {
    const auto& values = triple(j.at("spacing_xyz"));
    for (int i=0; i<3; ++i) {
        const double v = values[i].number();
        if (!(v>0) || std::abs(v-grid.spacing[i])>1e-12*grid.spacing[i])
            throw Error("winding tile spacing differs from grid");
    }
}

Path tile_path(Path root, const std::string& name) {
    const Path path(name);
    if (name.empty() || name.find('\0')!=std::string::npos || path.has_root_path())
        throw Error("expected a relative winding tile path");
    for (const auto& part : path) {
        if (part=="..") throw Error("winding tile escapes manifest directory");
        root /= part;
        if (fs::is_symlink(root)) throw Error("symlink in winding tile path");
    }
    if (!fs::is_regular_file(root)) throw Error("expected regular winding tile file");
    return root.lexically_normal();
}

void normalize_embedding(std::span<double> values) {
    if (values.size()<2) throw Error("expected at least two embedding channels");
    double norm=0;
    for (auto& v : values) {
        v=static_cast<float>(v);
        norm+=v*v;
    }
    norm=std::sqrt(norm);
    if (!std::isfinite(norm)) throw Error("invalid winding embedding");
    for (auto& v : values) v=norm>1e-6 ? static_cast<float>(v/norm) : 0;
}

Array feather(Shape shape) {
    Array result{{shape.begin(),shape.end()}, {}, "<f4"};
    result.data.resize(shape[0]*shape[1]*shape[2]);
    for (std::size_t i=0; i<result.data.size(); ++i) {
        std::size_t index=i;
        double weight=1;
        for (int d=2; d>=0; --d) {
            const auto local=index%shape[d];
            index/=shape[d];
            const double span=std::clamp(shape[d]/4.,1.,16.);
            weight*=std::clamp((.5+std::min(local,shape[d]-1-local))/span,1e-3,1.);
        }
        result.data[i]=static_cast<float>(weight);
    }
    return result;
}
} // namespace

std::function<std::vector<double>(std::size_t)> winding_embedding(const Source& source) {
    auto read=arrays::npz_vectors(source.path,source.key,source.winding_shape);
    auto first=read(0);
    normalize_embedding(first);
    return [read=std::move(read)](std::size_t index) {
        auto values=read(index);
        normalize_embedding(values);
        return values;
    };
}

Array read_winding_member(const Source& source) {
    const auto& shape=source.winding_shape;
    const auto& key=source.key;
    std::size_t count=1;
    for (auto n : shape) {
        if (n<2 || n>arrays::resident_values()/3/count) throw Error("invalid winding member shape");
        count*=n;
    }
    if (key.empty()) return feather(shape);
    Array a=load_npz(source.path,key);
    const auto invalid=[&]{ return Error("invalid winding member " + key + " in " + source.path.string()); };
    for (auto v : a.data) if (!std::isfinite(v)) throw invalid();
    const std::vector<std::size_t> spatial(shape.begin(),shape.end());
    if (key=="embedding" || key=="normal_xyz" || key=="normal") {
        if (a.shape.size()!=4 || a.data.empty()) throw invalid();
        if (!std::equal(shape.begin(),shape.end(),a.shape.begin())) {
            if (!std::equal(shape.begin(),shape.end(),a.shape.begin()+1)) throw invalid();
            const auto channels=a.shape.front(), voxels=a.data.size()/channels;
            auto original=std::move(a.data);
            a.data.resize(original.size());
            for (std::size_t c=0; c<channels; ++c)
                for (std::size_t i=0; i<voxels; ++i)
                    a.data[i*channels+c]=original[c*voxels+i];
            a.shape=spatial;
            a.shape.push_back(channels);
        }
        const auto channels=a.shape.back();
        if (key!="embedding") {
            if (channels!=3) throw invalid();
        } else {
            for (std::size_t i=0; i<a.data.size(); i+=channels)
                normalize_embedding(std::span(a.data).subspan(i,channels));
            a.dtype="<f4";
        }
    } else {
        if (a.shape.size()==4 && a.shape.front()==1) a.shape.erase(a.shape.begin());
        if (a.shape!=spatial) throw invalid();
        if (key!="phase") {
            for (auto& v : a.data) {
                if (v < -1e-6 || v > 1+1e-6) throw invalid();
                v=static_cast<float>(std::clamp(v,0.,1.));
            }
            a.dtype="<f4";
        }
    }
    return a;
}

namespace {
void parse_winding(Recipe& r, const Path& manifest, bool resident) {
    if (!r.predictions.empty()) throw Error("multiple winding prediction sources");
    const auto path=fs::canonical(manifest);
    auto inputs=r.inputs;
    auto ordered=r.ordered_sources;
    const auto pin=[&](const Path& p, const std::string& digest) {
        auto [it,inserted]=inputs.emplace(p,digest);
        if (inserted) ordered.push_back(p);
        else if (it->second!=digest) throw Error("winding input changed: " + p.string());
    };
    pin(path,file_hash(path));
    const auto j=read_json(path);
    keys(j,{"schema","frame","voxel_um","spacing_xyz","tiles","model","checkpoint_sha256","ct_sha256"});
    if (j.at("schema").str()!="winding-tiles-v1" || j.at("frame").str()!=r.frame ||
        !(j.at("voxel_um").number()>0)) throw Error("invalid winding manifest schema, frame or voxel size");
    spacing(j,r.source_geometry());
    if (j.has("model")) (void)j.at("model").str();
    for (auto name : {"checkpoint_sha256","ct_sha256"}) {
        if (!j.has(name)) continue;
        const auto& digest=j.at(name).str();
        if (digest.size()!=64 || digest.find_first_not_of("0123456789abcdef")!=std::string::npos)
            throw Error("invalid winding provenance hash");
    }
    std::size_t count=1;
    for (auto n : r.source_shape()) {
        if (n<2 || n>(resident ? arrays::resident_values()/3 : std::size_t(INT64_MAX)/64)/count)
            throw Error("invalid winding grid");
        count*=n;
    }
    std::vector<bool> covered(resident ? count : 0);
    std::set<std::string> ids;
    std::vector<Predictions> predictions;
    for (const auto& tile : j.at("tiles").array()) {
        keys(tile,{"id","path","sha256","origin_xyz","shape_zyx","spacing_xyz"});
        const auto& id=tile.at("id").str();
        if (id.find_first_not_of(" \t\r\n")==std::string::npos || !ids.insert(id).second)
            throw Error("empty or duplicate winding tile id");
        if (tile.has("spacing_xyz")) spacing(tile,r.source_geometry());
        const auto& origin=triple(tile.at("origin_xyz"));
        const auto& dims=triple(tile.at("shape_zyx"));
        Shape shape{};
        Predictions p;
        for (int d=0; d<3; ++d) {
            shape[d]=dims[d].size_value();
            const int a=2-d;
            const double local=(origin[a].number()-r.source_geometry().origin[a])/r.source_geometry().spacing[a];
            const double offset=std::round(local);
            if (shape[d]<2 || shape[d]>r.source_shape()[d] || !std::isfinite(local) ||
                std::abs(local-offset)>1e-8 || offset<0 || offset>r.source_shape()[d]-shape[d])
                throw Error("winding tile outside or misaligned with grid: " + id);
            p.offset[d]=static_cast<std::size_t>(offset);
        }
        const auto file=tile_path(path.parent_path(),tile.at("path").str());
        const auto hash=file_hash(file);
        if (tile.at("sha256").str()!=hash) throw Error("winding tile checksum mismatch: " + id);
        pin(file,hash);
        const auto names=npz_keys(file);
        const auto has=[&](std::string_view key){return std::find(names.begin(),names.end(),key)!=names.end();};
        const auto member=[&](const std::string& key){
            if (!key.empty() && !has(key)) throw Error("missing winding member " + key + " in " + id);
            Source source{file,hash,key,{},{},shape};
            // A 192³ × 32 FP16 embedding can exceed the resident scalar limit.
            // Its bytes are pinned now, but only AFV winding cuts need to decode it.
            if (resident && !key.empty() && key!="embedding") (void)read_winding_member(source);
            return source;
        };
        p.probability=member(has("surface_prob") ? "surface_prob" : "band_p");
        p.normal=member(has("normal_xyz") ? "normal_xyz" : "normal");
        p.phase=member("phase");
        if (has("embedding")) p.embedding=member("embedding");
        p.feather=member(has("feather") ? "feather" : "");
        if (resident) for (std::size_t z=0; z<shape[0]; ++z)
            for (std::size_t y=0; y<shape[1]; ++y) {
                const auto start=((z+p.offset[0])*r.source_shape()[1]+y+p.offset[1])*r.source_shape()[2]+p.offset[2];
                std::fill_n(covered.begin()+start,shape[2],true);
            }
        predictions.push_back(std::move(p));
    }
    if (predictions.empty() || std::find(covered.begin(),covered.end(),false)!=covered.end())
        throw Error("winding manifest does not cover the grid");
    r.predictions=std::move(predictions);
    r.inputs=std::move(inputs);
    r.ordered_sources=std::move(ordered);
}
} // namespace
void import_winding(Recipe& recipe,const Path& path) { parse_winding(recipe,path,true); }
void index_winding(Recipe& recipe,const Path& path) { parse_winding(recipe,path,false); }
} // namespace wf::flow
