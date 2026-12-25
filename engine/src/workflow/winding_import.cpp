#include "winding_pages.hpp"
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
    const bool cropped=!source.lo.empty();
    const Shape full=cropped ? Shape{source.hi[0],source.hi[1],source.hi[2]} : source.winding_shape;
    auto read=arrays::npz_vectors(source.path,source.key,full);
    // A crop maps its flat index to the flat index of the stored tile.
    auto map=[cropped,full,lo=source.lo,shape=source.winding_shape](std::size_t index) {
        if (!cropped) return index;
        const auto x=index%shape[2], y=index/shape[2]%shape[1], z=index/shape[2]/shape[1];
        return ((z+lo[0])*full[1]+y+lo[1])*full[2]+x+lo[2];
    };
    auto first=read(map(0));
    normalize_embedding(first);
    return [read=std::move(read),map](std::size_t index) {
        auto values=read(map(index));
        normalize_embedding(values);
        return values;
    };
}

namespace {
// The crop [lo, lo+shape) of a C-order array whose leading axes are `full`.
Array crop(const Array& a, const Shape& full, const std::vector<std::size_t>& lo, const Shape& shape) {
    const std::size_t channels=a.data.size()/(full[0]*full[1]*full[2]);
    Array out{{shape[0],shape[1],shape[2]},{},a.dtype};
    if (a.shape.size()==4) out.shape.push_back(channels);
    out.data.resize(shape[0]*shape[1]*shape[2]*channels);
    std::size_t o=0;
    for (std::size_t z=0; z<shape[0]; ++z)
        for (std::size_t y=0; y<shape[1]; ++y) {
            const auto start=(((z+lo[0])*full[1]+y+lo[1])*full[2]+lo[2])*channels;
            std::copy_n(a.data.begin()+static_cast<std::ptrdiff_t>(start),shape[2]*channels,
                        out.data.begin()+static_cast<std::ptrdiff_t>(o));
            o+=shape[2]*channels;
        }
    return out;
}
} // namespace

Array read_winding_member(const Source& source) {
    if (!source.lo.empty()) {
        if (source.lo.size()!=3 || source.hi.size()!=3) throw Error("invalid winding crop");
        Source whole=source;
        whole.lo.clear();
        whole.hi.clear();
        const Shape full{source.hi[0],source.hi[1],source.hi[2]};
        for (int d=0; d<3; ++d)
            if (source.winding_shape[d]<1 || source.lo[d]+source.winding_shape[d]>full[d])
                throw Error("winding crop outside its tile");
        whole.winding_shape=full;
        return crop(read_winding_member(whole),full,source.lo,source.winding_shape);
    }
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
    if (key=="embedding" || key=="normal_xyz" || key=="normal" || key=="grad_phi_xyz") {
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
// Between consecutive tile boundaries the set of covering boxes is constant.
// Sweep those slabs without allocating a mask the size of the scroll.
bool covers_grid(const std::vector<Predictions>& tiles, const Shape& shape,
                 const std::set<std::size_t>& indices, int axis) {
    struct Boundary { std::size_t at, index; bool start; };
    std::vector<Boundary> bounds;
    bounds.reserve(2*indices.size());
    for (auto i:indices) {
        const auto lo=tiles[i].offset[axis];
        bounds.push_back({lo,i,true});
        bounds.push_back({lo+tiles[i].probability.winding_shape[axis],i,false});
    }
    std::sort(bounds.begin(),bounds.end(),[](auto a,auto b){return a.at<b.at;});
    std::set<std::size_t> active;
    std::size_t previous=0;
    for (auto [at,i,start]:bounds) {
        if (at>previous && (active.empty() || (axis<2 && !covers_grid(tiles,shape,active,axis+1))))
            return false;
        if (start) active.insert(i);
        else active.erase(i);
        previous=at;
    }
    return previous==shape[axis];
}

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
    const bool paged=j.at("schema").str()=="winding-tiles-paged-v1";
    if (paged) keys(j,{"schema","frame","voxel_um","spacing_xyz","count","pages","model",
                       "checkpoint_sha256","ct_sha256","sync"});
    else keys(j,{"schema","frame","voxel_um","spacing_xyz","tiles","model","checkpoint_sha256","ct_sha256",
            "tile_signs","sync"});
    // A whole-scroll manifest carries global signs. Its tiles may extend past
    // the grid: tiles outside it are skipped and the rest are cropped to it.
    const bool global=paged || j.has("tile_signs");
    std::vector<int> global_signs;
    if (global && !paged) {
        for (const auto& v : j.at("tile_signs").array()) {
            const double sign=v.number();
            if (sign!=1 && sign!=-1) throw Error("winding tile signs must be +1 or -1");
            global_signs.push_back(static_cast<int>(sign));
        }
        if (global_signs.size()!=j.at("tiles").array().size())
            throw Error("one winding tile sign per tile is required");
    }
    if ((!paged && j.at("schema").str()!="winding-tiles-v1") || j.at("frame").str()!=r.frame ||
        !(j.at("voxel_um").number()>0)) throw Error("invalid winding manifest schema, frame or voxel size");
    spacing(j,r.source_geometry());
    if (j.has("model")) (void)j.at("model").str();
    if (j.has("sync") && !j.at("sync").is_object())
        throw Error("winding_manifest.sync: expected JSON object");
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
    std::set<std::string> ids;
    std::vector<Predictions> predictions;
    const auto append=[&](const Json& tile,int global_sign) {
        keys(tile,{"id","path","sha256","origin_xyz","shape_zyx","spacing_xyz","air"});
        const auto& id=tile.at("id").str();
        if (id.find_first_not_of(" \t\r\n")==std::string::npos || !ids.insert(id).second)
            throw Error("empty or duplicate winding tile id");
        if (tile.has("spacing_xyz")) spacing(tile,r.source_geometry());
        const bool is_air=tile.has("air") && tile.at("air").boolean();
        const auto& origin=triple(tile.at("origin_xyz"));
        const auto& dims=triple(tile.at("shape_zyx"));
        Shape shape{}, full{};
        std::vector<std::size_t> crop_lo(3,0);
        bool cropped=false, outside=false;
        Predictions p;
        for (int d=0; d<3; ++d) {
            shape[d]=dims[d].size_value();
            full[d]=shape[d];
            const int a=2-d;
            const double local=(origin[a].number()-r.source_geometry().origin[a])/r.source_geometry().spacing[a];
            const double offset=std::round(local);
            if (shape[d]<2 || !std::isfinite(local) || std::abs(local-offset)>1e-8)
                throw Error("winding tile outside or misaligned with grid: " + id);
            const double extent=static_cast<double>(r.source_shape()[d]);
            if (global) {
                const double lo=std::max(offset,0.), hi=std::min(offset+static_cast<double>(shape[d]),extent);
                if (hi<=lo) { outside=true; continue; }
                crop_lo[d]=static_cast<std::size_t>(lo-offset);
                shape[d]=static_cast<std::size_t>(hi-lo);
                cropped=cropped || shape[d]!=full[d];
                p.offset[d]=static_cast<std::size_t>(lo);
                continue;
            }
            if (shape[d]>r.source_shape()[d] || offset<0 || offset>r.source_shape()[d]-shape[d])
                throw Error("winding tile outside or misaligned with grid: " + id);
            p.offset[d]=static_cast<std::size_t>(offset);
        }
        if (is_air) {
            if (!global) throw Error("sparse air tile requires global tile_signs or paged manifest: " + id);
            (void)tile.at("path").str();
            if (!tile.at("sha256").str().empty())
                throw Error("sparse air tile must carry empty sha256: " + id);
        }
        if (outside) return;
        if (is_air) {
            auto empty_member=[&](const std::string& key){
                Source source{{},std::string(64,'0'),key,{},{},shape};
                if (cropped) {
                    source.lo=crop_lo;
                    source.hi={full[0],full[1],full[2]};
                }
                return source;
            };
            p.air=true;
            p.sign=global_sign;
            p.probability=empty_member("surface_prob");
            p.normal=empty_member("normal_xyz");
            p.phase=empty_member("phase");
            p.gradient=empty_member("grad_phi_xyz");
            p.feather=empty_member("");
            predictions.push_back(std::move(p));
            return;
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
            if (cropped) {
                source.lo=crop_lo;
                source.hi={full[0],full[1],full[2]};
            }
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
        if (has("grad_phi_xyz")) {
            if (!has("feather")) throw Error("reduced winding tile without feather: " + id);
            p.gradient=member("grad_phi_xyz");
        }
        p.sign=global_sign;
        if (global && !p.gradient) throw Error("globally signed winding tile without gradient: " + id);
        predictions.push_back(std::move(p));
    };
    if (paged) {
        winding_pages::visit(j,path.parent_path(),false,
            [&](const Path& page,const std::string& hash,const Json::List& entries) {
                pin(page,hash);
                for (const auto& entry:entries) {
                    const auto& pair=entry.array();
                    if (pair.size()!=2) throw Error("expected a tile and sign");
                    const auto sign=pair[1].number();
                    if (sign!=1 && sign!=-1) throw Error("invalid page sign");
                    append(pair[0],static_cast<int>(sign));
                }
            });
    } else {
        std::size_t index=0;
        for (const auto& tile:j.at("tiles").array())
            append(tile,global ? global_signs[index++] : 0);
    }
    std::set<std::size_t> indices;
    for (std::size_t i=0;i<predictions.size();++i) indices.emplace_hint(indices.end(),i);
    if (!covers_grid(predictions,r.source_shape(),indices,0))
        throw Error("winding manifest does not cover the grid");
    r.predictions=std::move(predictions);
    r.inputs=std::move(inputs);
    r.ordered_sources=std::move(ordered);
}
} // namespace
void import_winding(Recipe& recipe,const Path& path) { parse_winding(recipe,path,true); }
void index_winding(Recipe& recipe,const Path& path) { parse_winding(recipe,path,false); }
} // namespace wf::flow
