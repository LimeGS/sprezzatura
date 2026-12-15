#include "wf/atlas.hpp"
#include "wf/arrays.hpp"
#include "wf/mesh.hpp"
#include "wf/pipeline.hpp"
#include "wf/render.hpp"
#include "render_detail.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <zlib.h>

namespace wf::flow {
namespace {
using Index=std::size_t;
using UV=std::array<double,2>;
using Object=Json::Object;
using List=Json::List;
using Bytes=std::vector<unsigned char>;
namespace fs=std::filesystem;
using transaction::require;

Json num(double x) {
    if (std::abs(x)<=0x1p53 && x==std::trunc(x))
        return Json(Json::Number{std::to_string(static_cast<std::int64_t>(x))});
    char text[64];
    auto [end,status]=std::to_chars(text,text+sizeof text,x);
    require(std::isfinite(x) && status==std::errc{},"invalid atlas number");
    return Json(Json::Number{std::string(text,end)});
}
Json pair(double a,double b) { return Json(List{num(a),num(b)}); }
void keys(const Json& obj,std::initializer_list<std::string_view> allowed) {
    for (const auto& item:obj.object())
        require(std::find(allowed.begin(),allowed.end(),item.first)!=allowed.end(),"unknown atlas setting");
}
template<Index N>
std::array<double,N> vector_of(const Json& item) {
    std::array<double,N> v;
    require(item.array().size()==N,"wrong atlas vector size");
    for (Index i=0;i<N;++i) v[i]=item.array()[i].number();
    return v;
}
struct Sources {
    Path base,destination;
    std::map<Path,std::string> pins;
    Path read(const Json& item) {
        if (!item.is_string()) keys(item,{"path","sha256"});
        const auto& name=(item.is_string()?item:item.at("path")).str();
        require(!name.empty() && name.find('\0')==std::string::npos,"invalid atlas path");
        auto path=fs::canonical(base/name);
        auto rel=destination.lexically_relative(path);
        require(!rel.empty() && *rel.begin()=="..","output inside atlas input");
        if (!pins.contains(path)) pins[path]=artifact_hash(path);
        if (!item.is_string()) require(pins.at(path)==item.at("sha256").str(),"atlas source hash differs");
        return path;
    }
};

struct Sheet {
    Path obj;
    UV anchor,low;
    double level,row;
    Index width,height,x=0,y=0;

    Sheet(Sources& src,const Json& item,double pitch,double z) {
        keys(item,{"mesh","w","anchor_uv"});
        obj=src.read(item.at("mesh"));
        level=item.at("w").number();
        anchor=vector_of<2>(item.at("anchor_uv"));
        auto mesh=read_obj(obj);
        require(!mesh.uv.empty(),"atlas needs per-vertex UV");
        low=mesh.uv.front();
        UV high=low;
        for (const auto& p:mesh.uv) for (Index d=0;d<2;++d) {
            low[d]=std::min(low[d],p[d]);
            high[d]=std::max(high[d],p[d]);
        }
        auto size=[&](Index d) {
            require(anchor[d]>=low[d] && anchor[d]<=high[d],"anchor outside atlas bounds");
            double n=std::ceil((high[d]-low[d])/pitch);
            require(n>=1 && n<65536,"invalid atlas extent");
            return Index(n)+1;
        };
        width=size(0);
        height=size(1);
        require(width<=16000000/height,"atlas sheet exceeds raster budget");
        row=height-1-(anchor[1]-low[1])/pitch;

        // An anchor in a chart gap must never set a sheet's vertical offset.
        auto cross=[](UV a,UV b,UV c) {
            return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
        };
        bool found=false;
        for (const auto& f:mesh.faces) {
            auto a=mesh.uv[f[0]],b=mesh.uv[f[1]],c=mesh.uv[f[2]];
            auto area=cross(a,b,c);
            if (!area) continue;
            double u=cross(a,anchor,c)/area,v=cross(a,b,anchor)/area;
            if (std::min({u,v,1-u-v}) < -1e-9) continue;
            double height_z=(1-u-v)*mesh.vertices[f[0]][2]+u*mesh.vertices[f[1]][2]+v*mesh.vertices[f[2]][2];
            require(std::abs(height_z-z)<=1e-6,"anchor differs from reference Z");
            found=true;
        }
        require(found,"anchor outside atlas triangles");
    }
};

struct Query {
    Index x,y;
    Object fields;
    explicit Query(const Json& pixel) {
        const auto& p=pixel.array();
        require(p.size()==2,"invalid atlas pixel");
        x=p[0].size_value();
        y=p[1].size_value();
        fields={{"atlas_pixel",pixel},{"mask",num(0)},{"w",Json()},{"uv",Json()},
                {"xyz_um",Json()},{"source_face_id",Json()},{"intensity",Json()}};
    }
};

// Stream one grayscale scanline at a time. The mask uses the exact codes
// stored in the pixel report. No temporary full-size PNG buffer is needed.
void image(const Path& path,const Bytes& bytes,Index width,Index height) {
    std::ofstream file(path,std::ios::binary);
    file.exceptions(std::ios::failbit|std::ios::badbit);
    file.write("\x89PNG\r\n\x1a\n",8);
    auto word=[](unsigned char* dst,unsigned n) {
        for (int i=0;i<4;++i) dst[i]=static_cast<unsigned char>(n>>(24-8*i));
    };
    auto put=[&](unsigned n) {
        unsigned char out[4];
        word(out,n);
        file.write(reinterpret_cast<const char*>(out),4);
    };
    auto chunk=[&](const char* tag,const unsigned char* data,Index size) {
        put(size);
        file.write(tag,4);
        auto crc=crc32(0,reinterpret_cast<const unsigned char*>(tag),4);
        if (size) {
            file.write(reinterpret_cast<const char*>(data),size);
            crc=crc32(crc,data,size);
        }
        put(crc);
    };
    unsigned char header[13]{};
    word(header,width);
    word(header+4,height);
    header[8]=8;
    chunk("IHDR",header,sizeof header);
    z_stream stream{};
    require(deflateInit(&stream,6)==Z_OK,"atlas compression initialization failed");
    struct End {
        z_stream& stream;
        ~End(){ deflateEnd(&stream); }
    } end{stream};
    Bytes block(65536);
    auto feed=[&](const unsigned char* data,Index size,int flush) {
        stream.next_in=const_cast<unsigned char*>(data);
        stream.avail_in=size;
        do {
            stream.next_out=block.data();
            stream.avail_out=block.size();
            auto code=deflate(&stream,flush);
            require(code==Z_OK || code==Z_STREAM_END,"atlas compression failed");
            auto used=block.size()-stream.avail_out;
            if (used) chunk("IDAT",block.data(),used);
            if (code==Z_STREAM_END) return;
        } while (stream.avail_in || flush==Z_FINISH);
    };
    unsigned char filter=0;
    for (Index y=0;y<height;++y) {
        feed(&filter,1,Z_NO_FLUSH);
        feed(bytes.data()+y*width,width,y+1==height?Z_FINISH:Z_NO_FLUSH);
    }
    chunk("IEND",nullptr,0);
    file.close();
}

struct Canvas {
    double pitch;
    Index width=0,height=0;
    double reference=0;
    Bytes pixels,mask;

    Canvas(std::vector<Sheet>& sheets,double spacing):pitch(spacing) {
        std::sort(sheets.begin(),sheets.end(),[](auto& a,auto& b){return a.level<b.level;});
        for (auto& s:sheets) reference=std::max(reference,s.row);
        double previous=-std::numeric_limits<double>::infinity();
        for (auto& s:sheets) {
            require(s.level>previous,"duplicate atlas W");
            previous=s.level;
            if (width) width+=32;
            s.x=width;
            s.y=Index(std::nearbyint(reference-s.row));
            width+=s.width;
            height=std::max(height,s.y+s.height);
        }
        require(width<=512000000/height,"atlas exceeds 512 million pixels");
        pixels.resize(width*height);
        mask.resize(width*height);
    }

    Json render(const Sheet& s,const Path& dir,const Geometry& geometry,const Path& ct,
                const std::string& digest) {
        auto mesh=read_obj(s.obj);
        Array faces;
        auto grid=rasterize_faces(mesh,pitch,faces);
        require(grid.mask.shape==std::vector<Index>{s.height,s.width},"atlas grid shape changed");
        fs::create_directory(dir);
        fs::copy_file(s.obj,dir/"uv.obj");
        require(file_hash(dir/"uv.obj")==digest,"mesh changed during atlas build");
        transaction::sync_path(dir/"uv.obj");
        save_array(dir/"face_rows.npy",faces,"<i8");
        auto product=dir/"tifxyz";
        export_tifxyz(product,grid,geometry,ct,{0.});
        grid={};
        grid=read_tifxyz(product);
        auto values=render_detail::intensity(product,grid,0);
        // OBJ raster rows increase with V. The image has high V at the top.
        auto index=[&](Index x,Index y){return (s.height-1-y)*s.width+x;};
        std::array<Index,3> counts{};
        for (Index y=0;y<s.height;++y) for (Index x=0;x<s.width;++x) {
            Index i=index(x,y),j=(s.y+y)*width+s.x+x;
            bool observed=std::isfinite(values[i]);
            mask[j]=observed?2:grid.mask.data[i]?1:0;
            ++counts[mask[j]];
            if (observed) pixels[j]=static_cast<unsigned char>(std::lround(std::clamp(values[i],0.f,255.f)));
        }
        double top=s.low[1]+(s.height-1)*pitch;
        return Json(Object{{"w",num(s.level)},{"offset_xy",pair(s.x,s.y)},{"shape_yx",pair(s.height,s.width)},
            {"uv_origin",pair(s.low[0],top)},{"anchor_uv",pair(s.anchor[0],s.anchor[1])},
            {"anchor_atlas_y",num(s.y+s.row)},{"anchor_rounding_error_pixels",num(s.y+s.row-reference)},
            {"mask_counts",Json(List{num(counts[0]),num(counts[1]),num(counts[2])})},
            {"directory",Json(dir.filename().string())},{"mesh_sha256",Json(digest)},
            {"sha256",Json(artifact_hash(dir))}});
    }
};
// Query both freshly rendered and archived sheets through the delivered
// files. No pre-quantization coordinate can leak into the result.
List lookup(const Path& dir,const Json& job) {
    if (!job.has("pixels_xy")) return {};
    std::vector<Query> queries;
    const auto& items=job.at("pixels_xy").array();
    require(items.size()<=16384,"too many atlas queries");
    for (auto& pixel:items) queries.emplace_back(pixel);
    auto layout=read_json(dir/"ATLAS.json");
    double pitch=layout.at("pitch_um").number();
    auto& sheets=layout.at("sheets").array();
    require(layout.at("schema").str()=="sprezzatura-atlas-layout-v1" &&
            pitch>0 && !sheets.empty() && sheets.size()<=1024,"invalid atlas layout");
    Index left=0;
    for (Index n=0;n<sheets.size();++n) {
        auto& entry=sheets[n];
        auto& offset=entry.at("offset_xy").array();
        auto& shape=entry.at("shape_yx").array();
        require(offset.size()==2 && shape.size()==2,"invalid atlas rectangle");
        Index x=offset[0].size_value(),y=offset[1].size_value();
        Index h=shape[0].size_value(),w=shape[1].size_value();
        require(x==left && y<=65536 && h>=2 && w>=2 && h<=65536 && w<=65536 &&
                w<=16000000/h,"invalid atlas sheet");
        left=x+w+32;
        auto inside=[&](const Query& q){return q.x>=x && q.x<x+w && q.y>=y && q.y<y+h;};
        if (std::none_of(queries.begin(),queries.end(),inside)) continue;
        auto sheet=dir/("sheet-"+std::to_string(n));
        require(sheet.filename()==entry.at("directory").str() &&
                artifact_hash(sheet)==entry.at("sha256").str(),"atlas sheet hash differs");
        auto origin=vector_of<2>(entry.at("uv_origin"));
        auto grid=read_tifxyz(sheet/"tifxyz");
        auto faces=load_array(sheet/"face_rows.npy");
        require(grid.mask.shape==std::vector<Index>{h,w} && faces.shape==grid.mask.shape &&
                faces.dtype=="<i8","atlas face map differs");
        auto values=render_detail::intensity(sheet/"tifxyz",grid,0);
        auto count=read_obj(sheet/"uv.obj").faces.size();
        for (auto& q:queries) if (inside(q)) {
            auto col=q.x-x,row=q.y-y,i=(h-1-row)*w+col;
            int m=std::isfinite(values[i])?2:grid.mask.data[i]?1:0;
            q.fields["w"]=entry.at("w");
            q.fields["uv"]=pair(origin[0]+col*pitch,origin[1]-row*pitch);
            q.fields["mask"]=num(m);
            if (m!=2) continue;
            require(faces.data[i]>=0 && faces.data[i]<count,"unbound atlas pixel");
            const auto* p=grid.xyz.data.data()+3*i;
            q.fields["xyz_um"]=Json(List{num(p[0]),num(p[1]),num(p[2])});
            q.fields["source_face_id"]=num(faces.data[i]);
            q.fields["intensity"]=num(values[i]);
        }
    }
    List answers;
    for (auto& q:queries) answers.emplace_back(std::move(q.fields));
    return answers;
}

void compose(const Json& job,Sources& sources,const Path& dir) {
    auto ct=sources.read(job.at("ct"));
    Geometry geometry{vector_of<3>(job.at("ct_origin_xyz_um")),vector_of<3>(job.at("ct_spacing_xyz_um"))};
    double pitch=job.at("pitch_um").number(),z=job.at("reference_z_um").number();
    auto& items=job.at("sheets").array();
    require(pitch>0 && !items.empty() && items.size()<=1024,"invalid atlas pitch or sheet count");
    std::vector<Sheet> sheets;
    for (const auto& item:items) sheets.emplace_back(sources,item,pitch,z);
    Canvas canvas(sheets,pitch);
    fs::create_directory(dir);
    List entries;
    for (auto& s:sheets) {
        auto path=dir/("sheet-"+std::to_string(entries.size()));
        entries.push_back(canvas.render(s,path,geometry,ct,sources.pins.at(s.obj)));
    }
    image(dir/"atlas.png",canvas.pixels,canvas.width,canvas.height);
    image(dir/"mask.png",canvas.mask,canvas.width,canvas.height);
    Object atlas{{"schema",Json(std::string("sprezzatura-atlas-layout-v1"))},
        {"shape_yx",pair(canvas.height,canvas.width)},{"pitch_um",num(pitch)},{"frame",job.at("frame")},
        {"ct_origin_xyz_um",job.at("ct_origin_xyz_um")},{"ct_spacing_xyz_um",job.at("ct_spacing_xyz_um")},
        {"ct_sha256",Json(sources.pins.at(ct))},{"reference_z_um",num(z)},{"separator_pixels",num(32)},
        {"physical_acceptance",Json(false)},{"physical_continuity_verified",Json(false)},
        {"sheets",Json(std::move(entries))},{"image_sha256",Json(file_hash(dir/"atlas.png"))},
        {"mask_sha256",Json(file_hash(dir/"mask.png"))}};
    transaction::save_json(dir/"ATLAS.json",Json(std::move(atlas)).dump());
}
} // namespace

std::string build_atlas(const Path& config,const Path& output) {
    auto file=fs::canonical(config);
    auto hash=file_hash(file);
    auto job=read_json(file);
    auto dest=fs::canonical(fs::absolute(output).parent_path())/output.filename();
    require(dest.has_filename() && !fs::exists(fs::symlink_status(dest)),"expected new atlas directory");
    Sources sources{file.parent_path(),dest,{}};
    transaction::Staging stage(dest.parent_path());
    Path dir,prior;
    if (job.at("schema").str()=="sprezzatura-atlas-query-v1") {
        keys(job,{"schema","atlas","pixels_xy"});
        require(job.at("atlas").is_object() && job.has("pixels_xy"),"query needs pinned atlas and pixels");
        dir=sources.read(job.at("atlas"));
    } else {
        keys(job,{"schema","ct","frame","ct_origin_xyz_um","ct_spacing_xyz_um","pitch_um","reference_z_um",
                  "sheets","pixels_xy","verify_against"});
        require(job.at("schema").str()=="sprezzatura-atlas-v1" && !job.at("frame").str().empty(),
                "expected native atlas recipe and frame");
        if (job.has("verify_against")) prior=sources.read(job.at("verify_against"));
        dir=stage.path()/"atlas";
        compose(job,sources,dir);
    }
    auto digest=artifact_hash(dir);
    if (!prior.empty()) require(sources.pins.at(prior)==digest,"atlas replay differs");
    auto answers=lookup(dir,job);
    auto report=Json(Object{{"schema",Json(std::string("sprezzatura-atlas-result-v1"))},
        {"config_sha256",Json(hash)},{"atlas_sha256",Json(digest)},{"replay_verified",Json(!prior.empty())},
        {"physical_acceptance",Json(false)},{"pixels",Json(std::move(answers))}}).dump();
    transaction::save_json(stage.path()/"RESULT.json",report);
    require(file_hash(file)==hash,"atlas recipe changed");
    for (auto& [path,sha]:sources.pins) require(artifact_hash(path)==sha,"atlas source changed");
    stage.publish(dest);
    return report;
}
} // namespace wf::flow
