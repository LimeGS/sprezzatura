#include "wf/field_inputs.hpp"
#include "wf/pipeline.hpp"
#include "wf/session.hpp"
#include "arrays_detail.hpp"
#include "prepare_detail.hpp"
#include "../solvers/stencil_fold.hpp"
#include "../solvers/gauge.hpp"
#include "transactions.hpp"

#include <charconv>
#include <map>
#include <memory>
#include <openssl/evp.h>
#include <set>
#include <zlib.h>

namespace wf::flow::field_inputs {
namespace {
using Index=std::size_t;
namespace fs=std::filesystem;
using Object=Json::Object;
using Values=std::vector<double>;
using Dims=std::vector<Index>;
void check(bool ok,const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
bool digest(const std::string& s) {
    return s.size()==64 && s.find_first_not_of("0123456789abcdef")==std::string::npos;
}
bool positive(double x) { return std::isfinite(x) && x>0; }
double ulp(double x) { return std::nextafter(x,INFINITY)-x; }
Index size(double x) {
    check(positive(x) && x<0x1p53 && x==std::floor(x),"unsupported grid extent");
    return static_cast<Index>(x);
}
Index volume(Shape shape) {
    const auto n=arrays::product(shape,arrays::resident_values());
    check(n>0,"empty field grid");
    return n;
}
void validate(const Array& a,Shape shape) {
    check(a.shape==Dims(shape.begin(),shape.end()) && a.data.size()==volume(shape),"incorrect field shape");
}
Vec position(const PhysicalGrid& g,Index i) {
    Vec xyz{};
    for (Index d=0;d<3;++d) {
        const auto n=g.shape[2-d];
        xyz[d]=g.origin[d]+(i%n)*g.spacing[d];
        i/=n;
    }
    return xyz;
}
void publish(const Path& from,const Path& path) {
    transaction::sync_path(from);
    wf::sys::require_io(!::link(from.c_str(),path.c_str()),"cannot publish field input",path);
    transaction::sync_path(fs::absolute(path).parent_path());
}
std::string pinned_bytes(const Path& path,const std::string& expected,Index limit=16U<<20) {
    const arrays::File file(path);
    check(file.size() && file.size()<=limit,"invalid pinned input size");
    const auto bytes=file.read(0,file.size());
    std::string text(bytes.begin(),bytes.end());
    check(wf::sha256(text)==expected,"field input digest differs");
    return text;
}
Path child(const Path& base,const std::string& name) {
    const Path relative(name);
    check(!name.empty() && name.find('\0')==std::string::npos && relative==relative.filename() &&
          name!="." && name!="..","expected sibling audit file");
    return base/relative;
}
} // namespace

Shape grid_shape(Vec lo,Vec hi,Vec spacing,std::optional<Shape> declared) {
    Shape result{};
    for (Index d=0;d<3;++d) {
        check(std::isfinite(lo[d]) && std::isfinite(hi[d]) && hi[d]>lo[d] && positive(spacing[d]),
              "invalid physical bounds");
        if (declared) {
            const auto n=(*declared)[2-d];
            const auto upper=lo[d]+n*spacing[d];
            check(n && n<0x1p53 && std::isfinite(upper) &&
                  std::abs(upper-hi[d])<=4*ulp(std::max(std::abs(hi[d]),std::abs(upper))),
                  "declared grid disagrees with bounds");
            result[2-d]=n;
        } else {
            const double extent=(hi[d]-lo[d])/spacing[d],nearest=std::round(extent);
            result[2-d]=size(nearest>=1 && std::abs(extent-nearest)<=4*ulp(nearest)
                             ? nearest : std::ceil(extent));
        }
    }
    return result;
}

Vec high_xyz(const PhysicalGrid& grid) {
    Vec high{};
    for (Index d=0;d<3;++d) {
        const auto n=grid.shape[2-d];
        check(n && n<0x1p53 && positive(grid.spacing[d]) && std::isfinite(grid.origin[d]),"invalid field grid");
        high[d]=grid.origin[d]+(n-1)*grid.spacing[d];
        check(std::isfinite(high[d]) && (n==1 || high[d]>grid.origin[d]),"invalid high coordinate");
    }
    return high;
}

PhysicalGrid endpoint_grid(const PhysicalGrid& grid,double pitch) {
    check(positive(pitch),"invalid coarse pitch");
    high_xyz(grid);
    auto out=grid;
    for (Index d=0;d<3;++d) {
        const double extent=(grid.shape[2-d]-1)*grid.spacing[d];
        check(positive(extent),"nonpositive grid extent");
        const auto intervals=size(std::max(1.,std::ceil(extent/pitch)));
        out.shape[2-d]=intervals+1;
        out.spacing[d]=extent/intervals;
    }
    high_xyz(out);
    return out;
}

std::vector<Vec> load_centerline_points(const Json& dataset,const Path& base) {
    if (!dataset.has("orientation")) return {};
    const auto& orientation=dataset.at("orientation");
    orientation.object();
    if (!orientation.has("centerline")) return {};
    const auto& line=orientation.at("centerline");
    const auto& name=line.at("path").str();
    check(!name.empty() && name.find('\0')==std::string::npos &&
          line.at("frame").str()==dataset.at("frame").str(),"invalid centerline or frame");
    const auto path=base/name;
    const auto doc=line.has("sha256")?parse_json(pinned_bytes(path,line.at("sha256").str())):read_json(path);
    std::vector<Vec> result;
    for (const auto& p:doc.at("control_points").array())
        result.push_back({p.at("x").number(),p.at("y").number(),p.at("z").number()});
    check(result.size()>=2,"insufficient centerline points");
    return result;
}

namespace {
// The tile blend prefilters the numerator and denominator separately
// when downsampling. Extend the nearest edge sample on each axis.
void blur(Values& values,Shape shape,const Vec& ratio) {
    Values scratch(values.size());
    for (Index d=0;d<3;++d) {
        const auto r=ratio[2-d];
        if (r<=1.05) continue;
        const double sigma=.45*r;
        check(positive(sigma) && sigma<=262144,"unsupported tile blur radius");
        const auto radius=static_cast<Index>(4*sigma+.5);
        Values kernel(radius+1);
        double total=0;
        for (Index k=0;k<=radius;++k) {
            kernel[k]=std::exp(-.5*double(k)*k/(sigma*sigma));
            total+=kernel[k]*(k?2:1);
        }
        for (auto& x:kernel) x/=total;
        const auto stride=d==0?shape[1]*shape[2]:d==1?shape[2]:1;
        for (Index i=0;i<values.size();++i) {
            double x=kernel[0]*values[i];
            const auto at=(i/stride)%shape[d];
            for (Index k=1;k<=radius;++k)
                x+=kernel[k]*(values[i-std::min(k,at)*stride]+values[i+std::min(k,shape[d]-1-at)*stride]);
            scratch[i]=x;
        }
        values.swap(scratch);
    }
}
Array blank(const PhysicalGrid& output) {
    high_xyz(output);
    return {Dims(output.shape.begin(),output.shape.end()),Values(volume(output.shape)),"<f4"};
}
} // namespace

Array sample_surface_probability(const Array& source,const PhysicalGrid& grid,
                                 const PhysicalGrid& output,double scale) {
    validate(source,grid.shape);
    high_xyz(grid);
    check(std::isfinite(scale),"invalid surface scale");
    auto result=blank(output);
    for (Index i=0;i<result.data.size();++i) {
        const auto v=grid.interpolate(source.data,position(output,i));
        check(v && *v*scale>=0 && *v*scale<=1,"surface probability outside coverage or range");
        result.data[i]=static_cast<float>(*v*scale);
    }
    return result;
}

Array sample_surface_probability(std::span<const SurfaceTile> tiles,const PhysicalGrid& output) {
    auto result=blank(output);
    Values mass(result.data.size());
    for (const auto& tile:tiles) {
        const auto& g=tile.grid;
        const auto shape=g.shape;
        high_xyz(g);
        validate(tile.probability,shape);
        if (tile.feather) validate(*tile.feather,shape);
        Values wp(tile.probability.data.size()),w(wp.size());
        for (Index i=0;i<w.size();++i) {
            const Shape at{i/shape[1]/shape[2],i/shape[2]%shape[1],i%shape[2]};
            w[i]=tile.feather?tile.feather->data[i]:prep::feather(at,shape,{});
            const auto p=tile.probability.data[i];
            check(std::isfinite(w[i]) && w[i]>=0 && std::isfinite(p),"invalid tile values");
            wp[i]=w[i]*std::clamp(p,0.,1.);
        }
        Vec ratio{};
        for (Index k=0;k<3;++k) ratio[k]=output.spacing[k]/g.spacing[k];
        blur(wp,shape,ratio);
        blur(w,shape,ratio);
        for (Index i=0;i<mass.size();++i) {
            auto xyz=position(output,i);
            const auto weight=g.interpolate(w,xyz);
            if (!weight) continue;
            mass[i]+=std::max(*weight,0.);
            result.data[i]+=std::max(g.interpolate(wp,xyz).value(),0.);
        }
    }
    for (Index i=0;i<mass.size();++i) {
        check(mass[i]>1e-12 && std::isfinite(mass[i]) && std::isfinite(result.data[i]),"invalid tile coverage");
        result.data[i]=static_cast<float>(std::clamp(result.data[i]/mass[i],0.,1.));
    }
    return result;
}

VolumeTile tiles_from_volume_sources(const PhysicalGrid& request,const VolumeChannel& surface,
        const VolumeChannel& phase,std::span<const VolumeChannel> normals,
        std::span<const VolumeChannel> embedding,double scale) {
    check(normals.size()==3 && !phase.frame.empty() && std::isfinite(scale),"invalid winding channels");
    auto grid=phase.grid;
    const auto high=high_xyz(request),last=high_xyz(grid);
    for (Index d=0;d<3;++d) {
        const auto pitch=grid.spacing[d];
        check(request.origin[d]>=grid.origin[d] && high[d]<=last[d],"phase crop outside source");
        const double lo=std::max(0.,std::floor((request.origin[d]-grid.origin[d])/pitch)-2);
        const double end=std::min(double(grid.shape[2-d]),std::ceil((high[d]-grid.origin[d])/pitch)+3);
        check(end-lo>=2,"insufficient phase coverage");
        grid.shape[2-d]=size(end-lo);
        grid.origin[d]+=lo*pitch;
    }
    auto grab=[&](const VolumeChannel& channel) {
        check(channel.frame==phase.frame,"mixed winding frames");
        validate(channel.values,channel.grid.shape);
        high_xyz(channel.grid);
        auto a=blank(grid);
        a.dtype="<f8";
        for (Index i=0;i<a.data.size();++i) {
            auto x=channel.grid.interpolate(channel.values.data,position(grid,i));
            check(x && std::isfinite(*x),"missing or nonfinite winding sample");
            a.data[i]=*x;
        }
        return a;
    };
    VolumeTile out{};
    out.grid=grid;
    out.phase=grab(phase);
    out.probability=grab(surface);
    out.probability.dtype="<f4";
    for (auto& p:out.probability.data) p=static_cast<float>(std::clamp(p*scale,0.,1.));
    out.feather=blank(grid);
    std::fill(out.feather.data.begin(),out.feather.data.end(),1.);
    auto channels=[&](std::span<const VolumeChannel> inputs,bool narrow) {
        Array a;
        a.shape=out.phase.shape;
        a.shape.push_back(inputs.size());
        a.data.resize(arrays::product(a.shape,arrays::resident_values()));
        if (narrow) a.dtype="<f4";
        for (Index k=0;k<inputs.size();++k) {
            auto field=grab(inputs[k]);
            for (Index i=0;i<field.data.size();++i) {
                double x=field.data[i];
                if (narrow) {
                    check(std::abs(x)<=std::numeric_limits<float>::max(),"embedding outside float range");
                    x=static_cast<float>(x);
                }
                a.data[i*inputs.size()+k]=x;
            }
        }
        return a;
    };
    auto raw=channels(normals,false);
    out.normal_xyz.shape=out.gradient_xyz.shape=raw.shape;
    out.normal_xyz.dtype="<f4";
    prep::cache_tile({out.probability,raw,out.phase,{}},{grid.origin,grid.spacing},[&](const prep::Record& row){
        for (Index k=0;k<3;++k) {
            out.normal_xyz.data.push_back(row[k]);
            out.gradient_xyz.data.push_back(row[4+k]);
        }
    });
    if (!embedding.empty()) {
        out.embedding=channels(embedding,true);
        const auto width=embedding.size();
        for (Index first=0;first<out.embedding.data.size();first+=width) {
            auto row=std::span(out.embedding.data).subspan(first,width);
            double norm=0;
            for (auto x:row) norm+=x*x;
            norm=std::sqrt(norm);
            for (auto& x:row) x=norm>1e-6?static_cast<float>(x/norm):0.;
        }
    }
    return out;
}

std::optional<FibreFit> read_fibre_fit(const Path& sidecar) {
    const auto metadata=read_json(sidecar);
    metadata.object();
    if (!metadata.has("fibre_fit") || metadata.at("fibre_fit").is_null()) return {};
    const auto& fit=metadata.at("fibre_fit");
    const auto audit_path=child(sidecar.parent_path(),fit.at("audit").str());
    const auto& key=fit.at("ids_key").str();
    check(key=="pair_fibre_ids" || key=="fibre_ids" || key=="used_fibre_ids","invalid fibre population");
    const auto audit=parse_json(pinned_bytes(audit_path,fit.at("sha256").str()));
    std::set<std::uint64_t> ids;
    for (const auto& id:audit.at(key).array()) ids.insert(id.size_value());
    return FibreFit{audit,{ids.begin(),ids.end()}};
}

Json write_fibre_fit(const Path& path,const std::string& afv,const std::string& split,
                     std::span<const std::uint64_t> direct,std::span<const Path> parents) {
    check(digest(afv) && digest(split),"invalid fibre source or assignment digest");
    std::set<std::uint64_t> ids(direct.begin(),direct.end());
    Json::List hashes,inventory;
    for (const auto& parent:parents) {
        const auto hash=file_hash(parent);
        const auto metadata=read_json(parent);
        const auto evidence=read_fibre_fit(parent);
        check(evidence && (!metadata.has("production") || !metadata.at("production").boolean()) &&
              !evidence->audit.at("production").boolean() && evidence->audit.at("afv_sha256").str()==afv &&
              evidence->audit.at("split_assignment_sha256").str()==split &&
              file_hash(parent)==hash,"incompatible or unverifiable fibre parent");
        ids.insert(evidence->ids.begin(),evidence->ids.end());
        hashes.emplace_back(hash);
    }
    for (auto id:ids) inventory.emplace_back(Json::Number{std::to_string(id)});
    const Json audit(Object{{"production",Json(false)},{"afv_sha256",Json(afv)},
                            {"split_assignment_sha256",Json(split)},{"fibre_ids",Json(std::move(inventory))},
                            {"parent_metadata_sha256",Json(std::move(hashes))}});
    transaction::Staging stage(fs::absolute(path).parent_path());
    const auto file=stage.path()/"audit.json";
    transaction::save_json(file,audit.dump());
    Json result(Object{{"audit",Json(path.filename().string())},{"sha256",Json(file_hash(file))},
                        {"ids_key",Json(std::string("fibre_ids"))}});
    publish(file,path);
    return result;
}

namespace {
Shape triple(const Json& value) {
    const auto& a=value.array();
    check(a.size()==3,"invalid presence coordinates");
    return {a[0].size_value(),a[1].size_value(),a[2].size_value()};
}
std::string key_of(Shape v) {
    return std::to_string(v[0])+"/"+std::to_string(v[1])+"/"+std::to_string(v[2]);
}
Shape chunk_index(const std::string& key) {
    Shape v{};
    const auto* p=key.data();
    const auto* end=p+key.size();
    for (Index i=0;i<3;++i) {
        auto [next,error]=std::from_chars(p,end,v[i]);
        check(error==std::errc{} && (i==2 || (next!=end && *next=='/')),"invalid presence key");
        p=i==2?next:next+1;
    }
    check(key_of(v)==key,"noncanonical presence key");
    return v;
}
void save_bytes(const Path& file,const std::string& bytes) {
    std::ofstream out(file,std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out.write(bytes.data(),static_cast<std::streamsize>(bytes.size()));
    out.close();
}
} // namespace

PresenceCrop read_presence(const Path& dir,const Path& file,const std::string& hash,Shape lo,Shape hi) {
    check(fs::is_directory(fs::symlink_status(dir)) && fs::is_regular_file(fs::symlink_status(file)),
          "invalid presence inputs");
    const auto root=fs::canonical(dir),manifest=fs::canonical(file);
    const auto doc=parse_json(pinned_bytes(manifest,hash));
    check(doc.object().size()==5 && doc.at("schema").str()=="winding-presence-v1","invalid presence manifest");
    const auto& metadata_hash=doc.at("metadata_sha256").str();
    const auto meta_bytes=pinned_bytes(root/".zarray",metadata_hash,1U<<20);
    const auto meta=parse_json(meta_bytes);
    const auto shape=triple(doc.at("shape_zyx")),chunk=triple(meta.at("chunks"));
    check(shape==triple(meta.at("shape")) && meta.at("dtype").str()=="|u1" &&
          meta.at("fill_value").number()==0 && meta.at("order").str()=="C" &&
          meta.at("dimension_separator").str()=="/" && arrays::product(chunk,16U<<20),
          "invalid presence metadata");
    Shape extent{};
    auto bounds=[&](Shape a,Shape b) {
        for (Index i=0;i<3;++i) check(a[i]<b[i] && b[i]<=shape[i],"invalid presence bounds");
    };
    bounds(lo,hi);
    for (Index i=0;i<3;++i) extent[i]=hi[i]-lo[i];
    std::vector<std::pair<Shape,Shape>> coverage;
    for (const auto& pair:doc.at("coverage_zyx").array()) {
        check(pair.array().size()==2,"invalid coverage box");
        const auto a=triple(pair.array()[0]),b=triple(pair.array()[1]);
        bounds(a,b);
        for (Index i=0;i<3;++i)
            check(!(a[i]%chunk[i]) && (b[i]==shape[i] || !(b[i]%chunk[i])),"partial coverage chunk");
        coverage.emplace_back(a,b);
    }
    auto origin=[&](Shape key) {
        Shape first{};
        for (Index i=0;i<3;++i) {
            check(key[i]<=(shape[i]-1)/chunk[i],"invalid presence chunk index");
            first[i]=key[i]*chunk[i];
        }
        for (auto [a,b]:coverage) {
            bool covered=true;
            for (Index i=0;i<3;++i) covered&=first[i]>=a[i] && first[i]<b[i];
            if (covered) return first;
        }
        throw std::invalid_argument("chunk outside certified presence coverage");
    };
    const auto& entries=doc.at("chunks").object();
    for (const auto& [key,value]:entries) {
        check(digest(value.str()),"invalid presence digest");
        origin(chunk_index(key));
    }
    // Decode the precise byte string whose hash passed. Stage only one
    // compressed chunk at a time and reuse the native Zarr codec checks.
    transaction::Staging scratch(fs::temp_directory_path());
    save_bytes(scratch.path()/".zarray",meta_bytes);
    ArrayReader reader(scratch.path());
    PresenceCrop out{{Dims(extent.begin(),extent.end()),Values(volume(extent)),"|u1"},
                     {{manifest,hash},{root/".zarray",metadata_hash}}};
    for (Index z=lo[0]/chunk[0];z<=(hi[0]-1)/chunk[0];++z)
        for (Index y=lo[1]/chunk[1];y<=(hi[1]-1)/chunk[1];++y)
            for (Index x=lo[2]/chunk[2];x<=(hi[2]-1)/chunk[2];++x) {
                const Shape index{z,y,x};
                const auto key=key_of(index);
                const auto first=origin(index);
                auto original=root;
                for (auto k:index) {
                    original/=std::to_string(k);
                    check(!fs::is_symlink(fs::symlink_status(original)),"symlink in presence path");
                }
                if (!entries.contains(key)) {
                    check(!fs::exists(fs::symlink_status(original)),"unlisted presence chunk appeared");
                    out.receipts[original]=wf::sha256("Zarr-v2-implicit-zero:"+hash+":"+metadata_hash+":"+key);
                    continue;
                }
                const auto& sha=entries.at(key).str();
                auto local=scratch.path()/key;
                fs::create_directories(local.parent_path());
                save_bytes(local,pinned_bytes(original,sha,32U<<20));
                Shape begin{},end{};
                for (Index i=0;i<3;++i) {
                    begin[i]=std::max(first[i],lo[i]);
                    end[i]=std::min(first[i]+chunk[i],hi[i]);
                }
                const auto block=reader.crop(begin,end);
                Index at=0;
                for (Index k=begin[0];k<end[0];++k)
                    for (Index j=begin[1];j<end[1];++j)
                        for (Index i=begin[2];i<end[2];++i)
                            out.values.data[((k-lo[0])*extent[1]+j-lo[1])*extent[2]+i-lo[2]]=block.data[at++];
                out.receipts[original]=sha;
                fs::remove(local);
            }
    return out;
}

namespace {
struct Member { std::string name; const Array& values; bool integer; };
std::string little(Index x,Index width) {
    check(width==2?x<=UINT16_MAX:x<=UINT32_MAX,"field archive exceeds ZIP32");
    std::string s;
    for (Index i=0;i<width;++i) s+=static_cast<char>(x>>(8*i));
    return s;
}

// Write one raw DEFLATE stream per NPY file. Patch its header after the
// final CRC and size are known. Only the temporary file is seekable here.
std::pair<Index,Index> compress_member(const arrays::File& file,std::ofstream& zip) {
    z_stream stream{};
    check(deflateInit2(&stream,6,Z_DEFLATED,-15,8,Z_DEFAULT_STRATEGY)==Z_OK,"cannot start ZIP compression");
    struct Finish {
        z_stream& s;
        ~Finish() { deflateEnd(&s); }
    } finish{stream};
    std::array<unsigned char,65536> output;
    uLong checksum=0;
    for (Index i=0;i<file.size();) {
        auto input=file.read(i,std::min(file.size()-i,output.size()));
        i+=input.size();
        checksum=crc32(checksum,input.data(),static_cast<uInt>(input.size()));
        stream.next_in=input.data();
        stream.avail_in=static_cast<uInt>(input.size());
        do {
            stream.next_out=output.data();
            stream.avail_out=static_cast<uInt>(output.size());
            const int rc=deflate(&stream,i==file.size()?Z_FINISH:Z_NO_FLUSH);
            check(rc==Z_OK || rc==Z_STREAM_END,"field archive compression failed");
            zip.write(reinterpret_cast<char*>(output.data()),output.size()-stream.avail_out);
            if (rc==Z_STREAM_END) return {checksum,stream.total_out};
        } while (stream.avail_in || i==file.size());
    }
    throw std::runtime_error("incomplete NPZ member");
}

void save_archive(const Path& path,std::initializer_list<Member> members) {
    transaction::Staging stage(fs::absolute(path).parent_path());
    const auto tmp=stage.path()/"rows.npz";
    std::ofstream zip(tmp,std::ios::binary);
    zip.exceptions(std::ios::badbit|std::ios::failbit);
    std::string directory;
    for (const auto& member:members) {
        const auto name=member.name+".npy";
        const auto src=stage.path()/name;
        save_array(src,member.values,member.integer?"<i8":"<f8");
        const arrays::File file(src);
        const auto start=zip.tellp();
        zip<<std::string(30+name.size(),'\0');
        const auto [crc,size]=compress_member(file,zip);
        const auto end=zip.tellp();
        const auto fields=little(20,2)+little(0,2)+little(8,2)+little(0,2)+little(33,2)+
            little(crc,4)+little(size,4)+little(file.size(),4)+little(name.size(),2)+little(0,2);
        zip.seekp(start);
        zip<<little(0x04034b50,4)<<fields<<name;
        zip.seekp(end);
        directory+=little(0x02014b50,4)+little(20,2)+fields+std::string(10,'\0')+little(start,4)+name;
        fs::remove(src);
    }
    const auto offset=zip.tellp();
    zip<<directory<<little(0x06054b50,4)<<little(0,4)<<little(members.size(),2)<<little(members.size(),2)
       <<little(directory.size(),4)<<little(offset,4)<<little(0,2);
    check(zip.tellp()<=std::streamoff(UINT32_MAX),"field archive exceeds ZIP32");
    zip.close();
    check(npz_keys(tmp).size()==members.size(),"invalid NPZ directory");
    publish(tmp,path);
}

void shape_of(const Array& a,const Dims& dims) {
    check(a.shape==dims && a.data.size()==arrays::product(dims,arrays::resident_values()),"invalid row dimensions");
}
void validate_rows(const Constraints& c,Index rows,Index columns) {
    for (const auto* v:{&c.weights,&c.targets,&c.groups}) shape_of(*v,{rows});
    shape_of(c.coefficients,c.nodes.shape);
    for (const auto* a:{&c.fixed,&c.pairs,&c.reference,&c.reference_weight,&c.initial,
                        &c.lower_nodes,&c.lower_coefficients,&c.lower_weights,&c.lower_targets,&c.lower_indptr})
        check(a->data.empty() && a->shape.empty(),"unrelated terms in row archive");
    for (Index i=0;i<rows;++i) {
        const double g=c.groups.data[i];
        check(std::isfinite(c.weights.data[i]) && c.weights.data[i]>=0 && std::isfinite(c.targets.data[i]) &&
              g>=-1 && g<=0x1p53 && std::trunc(g)==g,"invalid row metadata");
    }
    for (Index j=0;j<c.nodes.data.size();++j) {
        const double i=c.nodes.data[j];
        check(std::isfinite(c.coefficients.data[j]) && i>=0 && i<columns && std::trunc(i)==i,
              "invalid row coefficient or node");
    }
}
void validate_csr(const Quadratic& data) {
    const auto& c=data.rows;
    check(!c.indptr.data.empty() && !c.indptr.data.front() && data.columns<=0x1p53,
          "invalid CSR domain or offset origin");
    shape_of(c.indptr,{c.indptr.data.size()});
    shape_of(c.nodes,{c.nodes.data.size()});
    const auto rows=c.indptr.data.size()-1;
    validate_rows(c,rows,data.columns);
    Index first=0;
    std::set<Index> groups;
    for (Index i=0;i<rows;++i) {
        const auto high=c.indptr.data[i+1];
        check(high>=first && high<=c.nodes.data.size() && std::trunc(high)==high,"invalid CSR offsets");
        for (Index k=first;k<high;++k)
            check((k==first || c.nodes.data[k]>c.nodes.data[k-1]) && c.coefficients.data[k]!=0,
                  "expected sorted unique nonzero CSR terms");
        first=static_cast<Index>(high);
        if (c.groups.data[i]>=0) groups.insert(static_cast<Index>(c.groups.data[i]));
    }
    check(first==c.nodes.data.size() && (groups.empty() || *groups.rbegin()==groups.size()-1),
          "invalid CSR endpoint or noncompact groups");
}
void validate_stencils(Shape shape,const Constraints& c) {
    check(c.nodes.shape.size()==2 && c.nodes.shape[1] && c.indptr.data.empty() && c.indptr.shape.empty(),
          "expected fixed-width stencils");
    shape_of(c.nodes,c.nodes.shape);
    const auto size=arrays::product(shape,1ULL<<53);
    check(size,"empty stencil domain");
    validate_rows(c,c.nodes.shape[0],size);
}
Array load_member(const Path& file,const char* name,bool integer) {
    auto a=load_npz(file,name);
    const auto kind=arrays::Type(a.dtype).kind;
    check(kind=='i' || kind=='u' || (!integer && kind=='f'),"incorrect field archive member dtype");
    return a;
}
Constraints members(const Path& file,bool csr) {
    check(npz_keys(file).size()==(csr?7:6),"unexpected field archive members");
    Constraints c;
    c.nodes=load_member(file,csr?"indices":"nodes",true);
    c.coefficients=load_member(file,csr?"data":"coefficients",false);
    c.weights=load_member(file,"weights",false);
    c.targets=load_member(file,"targets",false);
    c.groups=load_member(file,"groups",true);
    if (csr) c.indptr=load_member(file,"indptr",true);
    return c;
}
Array matrix_shape(const Quadratic& q) {
    return {{2},{double(q.rows.indptr.data.size()-1),double(q.columns)},"<i8"};
}
} // namespace

namespace {
using RealSpan=std::span<const double>;
using PointSpan=std::span<const Vec>;
using Labels=std::span<const std::int64_t>;

Array broadcast(RealSpan source,Index rows,double fallback) {
    check(source.empty() || source.size()==1 || source.size()==rows,"wrong constraint vector length");
    if (source.size()==rows) return {{rows},Values(source.begin(),source.end())};
    return {{rows},Values(rows,source.empty()?fallback:source.front())};
}

void require_resolution(const Vec& a,const Vec& b,bool empty) {
    check(!empty || a==b,"indistinguishable interpolation weights");
}

void append_groups(Values& out,RealSpan source,Index& next) {
    std::map<double,Index> labels;
    for (auto label:source) if (label>=0) labels.emplace(label,0);
    for (auto& entry:labels) entry.second=next++;
    for (auto label:source) out.push_back(label<0 ? -1 : double(labels.at(label)));
}

Constraints make_stencils(const PhysicalGrid& grid,PointSpan a,PointSpan b,bool pairs,
                          Labels groups,RealSpan lengths,RealSpan weights,RealSpan targets,
                          std::span<const bool> support) {
    require_constraint_arithmetic();
    const Index rows=a.size(),width=pairs?16:8;
    check(rows<=arrays::resident_values()/width,"stencils exceed array limit");
    for (Index d=0;d<3;++d)
        check(grid.shape[2-d]>=2 && std::isfinite(grid.origin[d]) && positive(grid.spacing[d]) &&
              std::isfinite(grid.origin[d]+(grid.shape[2-d]-1)*grid.spacing[d]),"invalid stencil grid");
    const auto nodes=arrays::product(grid.shape,1ULL<<53);
    check(support.empty() || support.size()==nodes,"wrong support size");
    if (pairs) check(b.size()==rows,"pair endpoints differ");
    else check(groups.size()==rows && (lengths.size()==rows || lengths.size()==1),
               "wrong segment or length count");
    Constraints c;
    c.nodes={{rows,width},{},"<i8"};
    c.coefficients.shape=c.nodes.shape;
    c.nodes.data.reserve(rows*width);
    c.coefficients.data.reserve(rows*width);
    c.weights=broadcast(weights,rows,1);
    c.targets=broadcast(targets,rows,0);
    c.groups={{rows},Values(rows,-1),"<i8"};
    auto append=[&](Vec point,double sign) {
        const auto stencil=grid.constraint_stencil(point,support);
        check(stencil.has_value(),"constraint outside valid support");
        for (auto [node,value]:*stencil) {
            c.nodes.data.push_back(node);
            c.coefficients.data.push_back(sign*value);
        }
        return *stencil;
    };
    for (Index i=0;i<rows;++i) {
        const auto left=append(a[i],1);
        if (pairs) {
            const auto right=append(b[i],-1);
            require_resolution(a[i],b[i],stencil_detail::same_weights(left,right));
        } else {
            const double length=lengths[lengths.size()==1?0:i];
            check(length>=0 && c.weights.data[i]>=0,"negative length or multiplier");
            c.weights.data[i]*=length;
            c.groups.data[i]=declared_float64(groups[i]);
        }
    }
    validate_stencils(grid.shape,c);
    return c;
}

void finish_csr(Quadratic& q) {
    auto& c=q.rows;
    for (auto a:{&c.nodes,&c.coefficients,&c.indptr,&c.groups,&c.weights,&c.targets})
        a->shape={a->data.size()};
    c.nodes.dtype=c.indptr.dtype=c.groups.dtype="<i8";
    validate_csr(q);
}
} // namespace

Quadratic sample_matrix(const PhysicalGrid& grid,PointSpan points,std::span<const bool> support) {
    check(points.size()<=arrays::resident_values()/8,"sample matrix exceeds array limit");
    const std::vector<std::int64_t> independent(points.size(),-1);
    constexpr std::array unit{1.};
    return quadratic_rows(grid.shape,consensus_stencils(grid,points,independent,unit,{},support));
}

void check_pair_resolution(PointSpan a,PointSpan b,std::span<const bool> empty) {
    require_constraint_arithmetic();
    check(a.size()==b.size() && b.size()==empty.size(),"wrong pair resolution dimensions");
    for (Index i=0;i<a.size();++i) {
        for (Index k=0;k<3;++k)
            check(std::isfinite(a[i][k]) && std::isfinite(b[i][k]),"invalid pair endpoint");
        require_resolution(a[i],b[i],empty[i]);
    }
}

Constraints pair_stencils(const PhysicalGrid& grid,PointSpan a,PointSpan b,
                          RealSpan weights,RealSpan targets,std::span<const bool> support) {
    return make_stencils(grid,a,b,true,{},{},weights,targets,support);
}

Constraints consensus_stencils(const PhysicalGrid& grid,PointSpan points,Labels groups,
                               RealSpan lengths,RealSpan weights,std::span<const bool> support) {
    return make_stencils(grid,points,{},false,groups,lengths,weights,{},support);
}

Constraints canonical_rows(Shape shape,const Constraints& c) {
    require_constraint_arithmetic();
    validate_stencils(shape,c);
    Constraints result=c;
    auto& values=result.coefficients.data;
    std::fill(values.begin(),values.end(),0.);
    const auto width=c.nodes.shape[1];
    for (Index start=0;start<values.size();start+=width)
        stencil_detail::fold(c.nodes.data,c.coefficients.data,start,width,
            [&](Index,Index first,double sum) { values[first]=sum; });
    return result;
}

std::optional<Constraints> concat_stencil_constraints(std::span<const StencilBlock> blocks) {
    require_constraint_arithmetic();
    const StencilBlock* first=nullptr;
    Index rows=0,width=0,active=0;
    for (const auto& block:blocks) if (block.rows) {
        const auto& c=*block.rows;
        if (!first) first=&block;
        check(block.shape==first->shape,"incompatible stencil grid shapes");
        validate_stencils(block.shape,c);
        check(c.nodes.shape[0]<=arrays::resident_values()-rows,"too many stencil rows");
        rows+=c.nodes.shape[0];
        width=std::max(width,c.nodes.shape[1]);
        check(rows<=arrays::resident_values()/width,"padded stencils exceed array limit");
        ++active;
        // A raw archive can contain repeated nodes. Require an exact reduction
        // even though the returned slots must retain the original coefficients.
        for (Index i=0;i<c.nodes.data.size();i+=c.nodes.shape[1])
            stencil_detail::fold(c.nodes.data,c.coefficients.data,i,c.nodes.shape[1],
                                 [](Index,Index,double) {});
    }
    if (!first) return {};
    if (active==1) return *first->rows;
    Constraints out;
    out.nodes={{rows,width},Values(rows*width),"<i8"};
    out.coefficients={{rows,width},Values(rows*width)};
    out.groups={{rows},{},"<i8"};
    out.weights.shape=out.targets.shape={rows};
    for (auto a:{&out.groups,&out.weights,&out.targets}) a->data.reserve(rows);
    Index next=0,start=0;
    for (const auto& block:blocks) if (block.rows) {
        const auto& c=*block.rows;
        append_groups(out.groups.data,c.groups.data,next);
        for (auto member:{&Constraints::weights,&Constraints::targets}) {
            auto& dst=(out.*member).data;
            const auto& src=(c.*member).data;
            dst.insert(dst.end(),src.begin(),src.end());
        }
        const Index n=c.nodes.shape[1];
        for (Index i=0;i<c.nodes.data.size();i+=n,start+=width) {
            std::copy_n(c.nodes.data.begin()+i,n,out.nodes.data.begin()+start);
            std::copy_n(c.coefficients.data.begin()+i,n,out.coefficients.data.begin()+start);
        }
    }
    return out;
}

Quadratic quadratic_rows(Shape shape,const Constraints& c) {
    require_constraint_arithmetic();
    validate_stencils(shape,c);
    Quadratic q{arrays::product(shape,1ULL<<53),{}};
    auto& out=q.rows;
    out.weights=c.weights;
    out.targets=c.targets;
    Index next=0;
    out.groups.data.reserve(c.groups.data.size());
    append_groups(out.groups.data,c.groups.data,next);
    out.indptr.data.push_back(0);
    const auto width=c.nodes.shape[1];
    for (Index start=0;start<c.nodes.data.size();start+=width) {
        stencil_detail::fold(c.nodes.data,c.coefficients.data,start,width,
            [&](Index node,Index,double sum) {
                if (sum) {
                    out.nodes.data.push_back(node);
                    out.coefficients.data.push_back(sum);
                }
            });
        out.indptr.data.push_back(out.nodes.data.size());
    }
    finish_csr(q);
    return q;
}

std::optional<Quadratic> combine_constraints(std::span<const Quadratic> blocks) {
    if (blocks.empty()) return {};
    Quadratic result{blocks.front().columns,{}};
    auto& out=result.rows;
    out.indptr.data.push_back(0);
    Index offset=0;
    for (const auto& block:blocks) {
        validate_csr(block);
        check(block.columns==result.columns,"incompatible constraint domains");
        const auto& c=block.rows;
        check(c.nodes.data.size()<=arrays::resident_values()-out.nodes.data.size() &&
              c.weights.data.size()<=arrays::resident_values()-out.indptr.data.size(),"combined rows exceed array limit");
        Index groups=0;
        for (Index i=0;i<c.weights.data.size();++i) {
            out.indptr.data.push_back(out.nodes.data.size()+c.indptr.data[i+1]);
            const auto g=c.groups.data[i];
            out.groups.data.push_back(g<0 ? -1 : offset+g);
            if (g>=0) groups=std::max(groups,Index(g)+1);
        }
        offset+=groups;
        for (auto member:{&Constraints::nodes,&Constraints::coefficients,&Constraints::weights,&Constraints::targets}) {
            auto& dst=(out.*member).data;
            const auto& src=(c.*member).data;
            dst.insert(dst.end(),src.begin(),src.end());
        }
    }
    finish_csr(result);
    return result;
}

Quadratic with_targets(Quadratic source,RealSpan targets) {
    require_constraint_arithmetic();
    validate_csr(source);
    const auto rows=source.rows.weights.data.size();
    check(targets.size()==1 || targets.size()==rows,"wrong replacement target count");
    for (auto value:targets) check(std::isfinite(value),"invalid replacement target");
    source.rows.targets=broadcast(targets,rows,0);
    return source;
}

std::string quadratic_digest(const Quadratic& q) {
    validate_csr(q);
    const auto& c=q.rows;
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),EVP_MD_CTX_free);
    check(ctx && EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr)==1,"cannot start CSR digest");
    auto feed=[&](const Array& a,const char* dtype) {
        const arrays::Type type(dtype);
        std::array<unsigned char,65536> bytes;
        Index used=0;
        auto flush=[&] {
            check(EVP_DigestUpdate(ctx.get(),bytes.data(),used)==1,"cannot update CSR digest");
            used=0;
        };
        for (double value:a.data) {
            type.encode(value,bytes.data()+used);
            used+=8;
            if (used==bytes.size()) flush();
        }
        if (used) flush();
    };
    feed(matrix_shape(q),"<i8");
    feed(c.indptr,"<i8");
    feed(c.nodes,"<i8");
    feed(c.coefficients,"<f8");
    feed(c.weights,"<f8");
    feed(c.targets,"<f8");
    feed(c.groups,"<i8");
    std::array<unsigned char,32> result{};
    unsigned n=0;
    check(EVP_DigestFinal_ex(ctx.get(),result.data(),&n)==1 && n==32,"cannot finish CSR digest");
    constexpr char digits[]="0123456789abcdef";
    std::string hex;
    for (auto byte:result) { hex+=digits[byte>>4]; hex+=digits[byte&15]; }
    return hex;
}

void save_quadratic(const Path& file,const Quadratic& q) {
    validate_csr(q);
    const auto& c=q.rows;
    const auto dims=matrix_shape(q);
    save_archive(file,{{"shape",dims,true},{"indices",c.nodes,true},{"indptr",c.indptr,true},
        {"data",c.coefficients,false},{"weights",c.weights,false},{"targets",c.targets,false},{"groups",c.groups,true}});
}
Quadratic load_quadratic(const Path& file) {
    const auto hash=file_hash(file);
    const auto dims=load_member(file,"shape",true);
    shape_of(dims,{2});
    auto c=members(file,true);
    check(dims.data[0]+1==c.indptr.data.size() && dims.data[1]>=0 && dims.data[1]<=0x1p53,
          "invalid CSR shape");
    Quadratic q{static_cast<Index>(dims.data[1]),std::move(c)};
    validate_csr(q);
    check(hash==file_hash(file),"CSR file changed");
    return q;
}
void save_stencils(const Path& file,Shape shape,const Constraints& c) {
    validate_stencils(shape,c);
    const Array dims{{3},Values(shape.begin(),shape.end()),"<i8"};
    save_archive(file,{{"shape_zyx",dims,true},{"nodes",c.nodes,true},{"coefficients",c.coefficients,false},
        {"weights",c.weights,false},{"targets",c.targets,false},{"groups",c.groups,true}});
}
Constraints load_stencils(const Path& file,Shape shape) {
    const auto hash=file_hash(file);
    const auto dims=load_member(file,"shape_zyx",true);
    shape_of(dims,{3});
    check(std::equal(shape.begin(),shape.end(),dims.data.begin()),"stencil grid mismatch");
    auto c=members(file,false);
    validate_stencils(shape,c);
    check(hash==file_hash(file),"stencil archive changed");
    return c;
}
} // namespace wf::flow::field_inputs
