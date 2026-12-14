#include "wf/orientation.hpp"
#include "wf/arrays.hpp"
#include "wf/mesh.hpp"
#include "wf/pipeline.hpp"
#include "wf/pyramid.hpp"
#include "transactions.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>
#include <sstream>

namespace wf::flow {
namespace {
using transaction::require;
namespace fs=std::filesystem;
using Index=std::size_t;
using Object=Json::Object;
using List=Json::List;
using Dimensions=std::vector<Index>;
constexpr Index none=std::numeric_limits<Index>::max();

Json number(Index n) { return Json(Json::Number{std::to_string(n)}); }
Json shape_json(Shape shape) { return Json(List{number(shape[0]),number(shape[1]),number(shape[2])}); }
Shape shape3(const Json& json) {
    auto& a=json.array();
    require(a.size()==3,"expected a ZYX triple");
    return {a[0].size_value(),a[1].size_value(),a[2].size_value()};
}
Index product(std::span<const Index> shape,Index limit=none) {
    Index n=1;
    for (auto d:shape) {
        require(d && d<=limit/n,"invalid shape or element limit exceeded");
        n*=d;
    }
    return n;
}
Index offset(Shape shape,Shape pos) {
    return (pos[0]*shape[1]+pos[1])*shape[2]+pos[2];
}
void geometry_check(const Geometry& geometry) {
    for (Index k=0;k<3;++k)
        require(std::isfinite(geometry.origin[k]) && geometry.spacing[k]>0 &&
                std::isfinite(geometry.spacing[k]),"invalid physical frame");
}
void triangle_check(const Mesh& mesh) {
    require(!mesh.faces.empty(),"empty mesh");
    for (auto& p:mesh.vertices) for (double x:p) require(std::isfinite(x),"invalid vertex");
    for (auto f:mesh.faces) {
        for (auto id:f) require(id<mesh.vertices.size(),"invalid vertex index");
        require(f[0]!=f[1] && f[0]!=f[2] && f[1]!=f[2],"repeated triangle vertex");
    }
}
Path parent(const Path& output) {
    require(!output.filename().empty() && !fs::exists(fs::symlink_status(output)),"new output required");
    auto dir=fs::absolute(output).parent_path();
    fs::create_directories(dir);
    return dir;
}
template<class Fn> void walk(Shape low,Shape high,Fn fn) {
    for (Index z=low[0];z<high[0];++z)
        for (Index y=low[1];y<high[1];++y)
            for (Index x=low[2];x<high[2];++x) fn(Shape{z,y,x});
}
} // namespace

GridLayout GridLayout::spiral() { return {}; }

GridLayout GridLayout::catalog(const std::string& sense,std::optional<bool> top) {
    require(sense=="CW" || sense=="ACW","invalid outward sense");
    return {sense=="CW",top==false};
}

GridLayout GridLayout::from_metadata(const Json& meta) {
    if (!meta.has("grid_orientation")) return spiral();
    const auto& raw=meta.at("grid_orientation");
    require(raw.is_object(),"invalid grid orientation");
    if (raw.has("reverse_columns") && raw.has("reverse_rows"))
        return {raw.at("reverse_columns").boolean(),raw.at("reverse_rows").boolean()};
    std::optional<bool> top;
    const std::string key="z_direction_is_top_to_bottom";
    if (raw.has(key) && !raw.at(key).is_null()) top=raw.at(key).boolean();
    return catalog(raw.has("spiral_outward_sense") ? raw.at("spiral_outward_sense").str() : "CW",top);
}

Json orientation_metadata(const std::string& sense,std::optional<bool> top,std::optional<bool> left) {
    auto layout=GridLayout::catalog(sense,top);
    Object meta{{"layout",Json(std::string("catalog"))},{"spiral_outward_sense",Json(sense)},
                {"z_direction_is_top_to_bottom",top ? Json(*top) : Json()},
                {"reverse_columns",Json(layout.reverse_columns)},{"reverse_rows",Json(layout.reverse_rows)}};
    if (left) meta["left_handed_coordinates"]=Json(*left);
    if (top && left) {
        std::string default_sense=*top==*left ? "CW" : "ACW";
        if (default_sense!=sense) {
            meta["catalog_spiral_outward_sense"]=Json(default_sense);
            meta["sense_override"]=Json(true);
        }
    }
    return Json(std::move(meta));
}

Array GridLayout::apply(const Array& grid) const {
    require(grid.shape.size()>=2 && product(grid.shape)==grid.data.size(),"invalid grid");
    auto h=grid.shape[0],w=grid.shape[1],channels=grid.data.size()/h/w;
    Array result{grid.shape,std::vector<double>(grid.data.size()),grid.dtype};
    for (Index r=0;r<h;++r) for (Index c=0;c<w;++c) {
        Index row=reverse_rows ? h-1-r : r,col=reverse_columns ? w-1-c : c;
        std::copy_n(grid.data.data()+(r*w+c)*channels,channels,result.data.data()+(row*w+col)*channels);
    }
    return result;
}

std::vector<ColumnRange> GridLayout::column_ranges(std::span<const ColumnRange> ranges,Index width) const {
    std::vector<ColumnRange> out;
    for (auto [a,b]:ranges) {
        require(a<=b && b<=width,"invalid column range");
        out.push_back(reverse_columns ? ColumnRange{width-b,width-a} : ColumnRange{a,b});
    }
    if (reverse_columns) std::reverse(out.begin(),out.end());
    return out;
}

PhysicalMesh micrometre_mesh(PhysicalMesh input,double voxel_um) {
    require(voxel_um>0 && std::isfinite(voxel_um),"invalid voxel size");
    triangle_check(input.mesh);
    auto convert=[&](Vec& v) {
        for (auto& value:v) {
            value*=voxel_um;
            require(std::isfinite(value),"unit conversion overflow");
        }
    };
    for (auto& p:input.mesh.vertices) convert(p);
    for (auto& p:input.umbilicus) convert(p);
    convert(input.geometry.origin);
    convert(input.geometry.spacing);
    geometry_check(input.geometry);
    return input;
}

std::vector<Shape> mesh_ct_chunks(const Mesh& mesh,const Geometry& volume,Shape shape,Shape chunks,Index margin) {
    geometry_check(volume);
    triangle_check(mesh);
    product(shape);
    product(chunks);
    std::set<Shape> keys;
    for (auto f:mesh.faces) {
        Shape low{},high{};
        for (Index k=0;k<3;++k) {
            Index axis=2-k;
            require(shape[k]<=Index{1}<<52,"CT axis exceeds exact coordinate range");
            double last=shape[k]-1;
            double lo=last,hi=0;
            for (auto id:f) {
                auto v=(mesh.vertices[id][axis]-volume.origin[axis])/volume.spacing[axis];
                lo=std::min(lo,std::floor(v)-margin);
                hi=std::max(hi,std::ceil(v)+margin);
            }
            low[k]=Index(std::max(0.,lo))/chunks[k];
            high[k]=Index(std::min(last,hi))/chunks[k]+1;
        }
        walk(low,high,[&](Shape key){
            keys.insert(key);
            require(keys.size()<=4'000'000,"CT chunk inventory exceeds limit");
        });
    }
    return {keys.begin(),keys.end()};
}

HumanSeed choose_human_seed(const Array& xyz,const Geometry& g,Shape shape) {
    geometry_check(g);
    product(shape);
    require(xyz.shape.size()==3 && xyz.shape[2]==3 && product(xyz.shape)==xyz.data.size(),"expected YX3 patch");
    auto h=xyz.shape[0],w=xyz.shape[1];
    HumanSeed seed{{},{},{},{{h,w},std::vector<double>(h*w),"|b1"}};
    for (Index k=0;k<3;++k) seed.center[k]=g.origin[k]+(shape[2-k]-1)*g.spacing[k]/2;
    double best=std::numeric_limits<double>::infinity();
    for (Index i=0;i<w*h;++i) {
        bool valid=true;
        Vec p{},d{};
        for (Index k=0;k<3;++k) {
            p[k]=xyz.data[3*i+k];
            double q=(p[k]-g.origin[k])/g.spacing[k];
            valid=valid && p[k]>=0 && std::isfinite(p[k]) && q>=16 && q<=double(shape[2-k])-17;
            d[k]=p[k]-seed.center[k];
        }
        double distance=std::hypot(d[0],d[1],d[2]);
        if (valid && distance<best) {
            best=distance;
            seed.row_column={i/w,i%w};
            seed.xyz=p;
        }
    }
    require(std::isfinite(best),"no valid interior human seed");
    auto [r,c]=seed.row_column;
    for (Index y=r>2?r-2:0;y<std::min(h,r+3);++y)
        for (Index x=c>2?c-2:0;x<std::min(w,c+3);++x) seed.excluded.data[y*w+x]=1;
    return seed;
}

Index save_cuts(const Mesh& mesh,std::span<const Index> owners,
                std::span<const std::string> directories,const Path& output) {
    triangle_check(mesh);
    require(owners.size()==mesh.faces.size(),"missing chart ownership");
    std::map<ColumnRange,ColumnRange> links;
    List names;
    for (auto& name:directories) names.emplace_back(name);
    // Match the historical slot-major edge order for each chart pair.
    for (Index slot=0;slot<3;++slot) for (Index i=0;i<owners.size();++i) {
        require(owners[i]<directories.size(),"invalid chart index");
        auto f=mesh.faces[i];
        ColumnRange edge{f[slot],f[(slot+1)%3]};
        std::sort(edge.begin(),edge.end());
        auto [it,first]=links.emplace(edge,ColumnRange{owners[i],none});
        if (!first) {
            require(it->second[1]==none,"nonmanifold atlas edge");
            it->second[1]=owners[i];
        }
    }
    List edges,pairs;
    for (auto [edge,pair]:links) if (pair[1]!=none && pair[0]!=pair[1]) {
        edges.emplace_back(List{number(edge[0]),number(edge[1])});
        pairs.emplace_back(List{number(pair[0]),number(pair[1])});
    }
    auto count=edges.size();
    transaction::Staging stage(parent(output));
    transaction::save_json(stage.path()/"CUTS.json",Json(Object{
        {"global_edges",Json(std::move(edges))},{"chart_pairs",Json(std::move(pairs))},
        {"chart_directories",Json(std::move(names))}}).dump());
    stage.publish(fs::absolute(output));
    return count;
}

void materialize_predictions(std::span<const ProbabilityTile> tiles,Shape shape,const Path& output) {
    Index count=product(shape,32U<<20);
    Array values{{2,shape[0],shape[1],shape[2]},std::vector<double>(2*count)};
    std::vector<bool> covered(count);
    for (const auto& tile:tiles) {
        const auto& support=tile.support;
        const auto& p=tile.probabilities;
        require(support.shape.size()==3 && product(support.shape)==support.data.size(),"invalid tile support");
        Shape extent{};
        for (Index k=0;k<3;++k) {
            extent[k]=support.shape[k];
            require(tile.offset_zyx[k]<shape[k] && extent[k]<=shape[k]-tile.offset_zyx[k],"tile exceeds frame");
        }
        require(p.shape==Dimensions{extent[0],extent[1],extent[2],2} &&
                p.data.size()==2*support.data.size(),"expected ZYX2 tile probabilities");
        walk({},extent,[&](Shape q) {
            Index i=offset(extent,q);
            for (Index k=0;k<3;++k) q[k]+=tile.offset_zyx[k];
            Index j=offset(shape,q);
            require(!covered[j],"overlapping prediction tiles");
            covered[j]=true;
            require(support.data[i]==0 || support.data[i]==1,"invalid support value");
            for (Index k=0;k<2;++k) {
                double v=p.data[2*i+k];
                require(v>=0 && v<=1,"invalid V/H probability");
                values.data[k*count+j]=support.data[i] ? v : 0;
            }
        });
    }
    require(std::find(covered.begin(),covered.end(),false)==covered.end(),"incomplete prediction tiles");
    transaction::Staging stage(parent(output));
    Path file=stage.path()/"probabilities.npy";
    save_array(file,values,"<f4");
    transaction::save_json(stage.path()/"PROBABILITIES.json",Json(Object{
        {"shape_zyx",shape_json(shape)},{"tiles",number(tiles.size())},
        {"sha256",Json(file_hash(file))},{"order",Json(std::string("V,H"))}}).dump());
    stage.publish(fs::absolute(output));
}

void MeshStore::add(const Mesh& part,std::span<const std::string> keys) {
    triangle_check(part);
    require(keys.size()==part.vertices.size() && part.uv.empty(),"expected vertex keys and untextured mesh");
    // Preflight the whole tile. A bad shared vertex cannot advance the store.
    std::set<std::string> seen;
    for (Index i=0;i<keys.size();++i) {
        require(!keys[i].empty() && seen.insert(keys[i]).second,"empty or repeated vertex key");
        auto old=ids.find(keys[i]);
        if (old!=ids.end()) require(combined.vertices[old->second]==part.vertices[i],"shared coordinates changed");
    }
    std::vector<Index> mapped(keys.size());
    for (Index i=0;i<keys.size();++i) {
        auto [it,added]=ids.emplace(keys[i],combined.vertices.size());
        if (added) combined.vertices.push_back(part.vertices[i]);
        mapped[i]=it->second;
    }
    for (auto f:part.faces) {
        for (auto& v:f) v=mapped[v];
        combined.faces.push_back(f);
    }
}

std::string MeshStore::finish(const Path& output) const {
    transaction::Staging stage(parent(output));
    auto dir=stage.path();
    write_obj(dir/"mesh.obj",combined);
    // Write the coordinate blocks individually. Keeping the keys in memory
    // preserves the shared vertex relation across tile boundaries.
    List blocks;
    constexpr Index batch=65536;
    for (Index i=0;i<combined.faces.size();i+=batch) {
        Index count=std::min(batch,combined.faces.size()-i);
        Array triangles{{count,3,3},{}};
        triangles.data.reserve(count*9);
        for (Index j=i;j<i+count;++j) for (auto id:combined.faces[j]) {
            auto p=combined.vertices[id];
            triangles.data.insert(triangles.data.end(),p.begin(),p.end());
        }
        auto path=dir/(std::to_string(i/batch)+".npy");
        save_array(path,triangles);
        blocks.emplace_back(file_hash(path));
    }
    transaction::save_json(dir/"MESH.json",Json(Object{
        {"schema",Json(std::string("sprezzatura-mesh-store-v1"))},{"faces",number(combined.faces.size())},
        {"vertices",number(ids.size())},{"obj_sha256",Json(file_hash(dir/"mesh.obj"))},
        {"blocks",Json(std::move(blocks))}}).dump());
    auto hash=file_hash(dir/"MESH.json");
    stage.publish(fs::absolute(output));
    return hash;
}

void stream_triangles(const Path& store,const std::string& digest,Index batch,
                      const std::function<void(const Array&)>& consumer) {
    require(batch>0 && batch<=65536 && consumer,"invalid triangle batch or callback");
    auto record=store/"MESH.json";
    require(file_hash(record)==digest,"mesh receipt changed");
    auto doc=read_json(record);
    require(doc.at("schema").str()=="sprezzatura-mesh-store-v1" && file_hash(record)==digest &&
            file_hash(store/"mesh.obj")==doc.at("obj_sha256").str(),"mesh store changed");
    Index remaining=doc.at("faces").size_value(),block=0;
    for (const auto& hash:doc.at("blocks").array()) {
        auto path=store/(std::to_string(block++)+".npy");
        require(file_hash(path)==hash.str(),"triangle block changed");
        Array triangles=load_array(path);
        Index count=std::min<Index>(65536,remaining);
        require(count && triangles.shape==Dimensions{count,3,3} && file_hash(path)==hash.str(),"invalid triangle block");
        for (Index i=0;i<count;i+=batch) {
            Index n=std::min(batch,count-i);
            auto it=triangles.data.begin()+9*i;
            consumer(Array{{n,3,3},std::vector<double>(it,it+9*n)});
        }
        remaining-=count;
    }
    require(!remaining && block && file_hash(record)==digest &&
            file_hash(store/"mesh.obj")==doc.at("obj_sha256").str(),"incomplete or changed mesh store");
    block=0;
    for (auto& hash:doc.at("blocks").array())
        require(file_hash(store/(std::to_string(block++)+".npy"))==hash.str(),
                "triangle block changed during traversal");
}

namespace {
Shape chunk_grid(Shape shape,Shape chunk) {
    product(shape);
    product(chunk,64U<<20);
    Shape counts{};
    for (Index k=0;k<3;++k) counts[k]=1+(shape[k]-1)/chunk[k];
    product(counts,(64U<<20)/3);
    return counts;
}

std::pair<Shape,Shape> crop_chunks(Shape shape,Shape chunk,Shape low,Shape high) {
    chunk_grid(shape,chunk);
    for (Index k=0;k<3;++k) {
        require(low[k]<high[k] && high[k]<=shape[k],"crop outside indexed field");
        low[k]/=chunk[k];
        high[k]=(high[k]-1)/chunk[k]+1;
    }
    return {low,high};
}

std::string optional_hash(const Path& path) { return path.empty() ? "" : artifact_hash(path); }

void require_separate(const Path& output,const Path& input) {
    if (input.empty()) return;
    auto rel=fs::weakly_canonical(fs::absolute(output)).lexically_relative(fs::canonical(input));
    require(!rel.empty() && *rel.begin()=="..","output is inside a source");
}
} // namespace

void FieldRanges::validate_region(const Path& field,const Path& mask,Shape low,Shape high) const {
    crop_chunks(shape,chunk,low,high);
    require(artifact_hash(field)==field_hash && optional_hash(mask)==mask_hash,"indexed sources changed");
}

std::optional<std::array<double,2>> FieldRanges::tile_bounds(Shape lower,Shape upper) const {
    auto [first,end]=crop_chunks(shape,chunk,lower,upper);
    auto grid=chunk_grid(shape,chunk);
    require(limits.shape==Dimensions{grid[0],grid[1],grid[2],3} && limits.data.size()==3*product(grid),
            "invalid range geometry");
    std::optional<std::array<double,2>> result;
    walk(first,end,[&](Shape pos) {
        Index i=3*offset(grid,pos);
        if (!limits.data[i]) return;
        auto lo=limits.data[i+1],hi=limits.data[i+2];
        require(limits.data[i]==1 && std::isfinite(lo) && std::isfinite(hi) && lo<=hi,"invalid range entry");
        if (!result) result=std::array{lo,hi};
        else {
            (*result)[0]=std::min((*result)[0],lo);
            (*result)[1]=std::max((*result)[1],hi);
        }
    });
    return result;
}

std::string build_ranges(const Path& field,const Path& mask,Shape chunk,const Path& output) {
    require_separate(output,field);
    require_separate(output,mask);
    auto source=artifact_hash(field),support=optional_hash(mask);
    ArrayReader reader(field);
    std::optional<ArrayReader> valid;
    if (!mask.empty()) valid.emplace(mask);
    auto dims=reader.shape();
    require(dims.size()==3 && (!valid || valid->shape()==dims),"invalid field or mask shape");
    Shape shape{dims[0],dims[1],dims[2]};
    auto grid=chunk_grid(shape,chunk);
    Array ranges{{grid[0],grid[1],grid[2],3},std::vector<double>(3*product(grid))};
    walk({},grid,[&](Shape tile) {
        Shape lo{},hi{};
        for (Index k=0;k<3;++k) {
            lo[k]=tile[k]*chunk[k];
            hi[k]=lo[k]+std::min(shape[k]-lo[k],chunk[k]);
        }
        auto data=reader.crop(lo,hi);
        Array mask_values;
        if (valid) mask_values=valid->crop(lo,hi);
        Index pos=3*offset(grid,tile);
        auto& row=ranges.data;
        for (Index i=0;i<data.data.size();++i) {
            if (valid) {
                double value=mask_values.data[i];
                require(value==0 || value==1,"invalid binary mask value");
                if (!value) continue;
            }
            double x=data.data[i];
            require(std::isfinite(x),"nonfinite supported field value");
            if (!row[pos]) {
                row[pos]=1;
                row[pos+1]=row[pos+2]=x;
            } else {
                row[pos+1]=std::min(row[pos+1],x);
                row[pos+2]=std::max(row[pos+2],x);
            }
        }
    });
    transaction::Staging stage(parent(output));
    auto table=stage.path()/"ranges.npy",record=stage.path()/"RANGES.json";
    save_array(table,ranges);
    transaction::save_json(record,Json(Object{
        {"schema",Json(std::string("sprezzatura-field-ranges-v1"))},{"shape_zyx",shape_json(shape)},
        {"chunk_zyx",shape_json(chunk)},{"field_sha256",Json(source)},{"mask_sha256",Json(support)},
        {"table_sha256",Json(file_hash(table))}}).dump());
    auto hash=file_hash(record);
    require(source==artifact_hash(field) && support==optional_hash(mask),"source changed during indexing");
    stage.publish(fs::absolute(output));
    return hash;
}

FieldRanges load_ranges(const Path& directory,const std::string& digest,const Path& field,const Path& mask) {
    auto record=directory/"RANGES.json",table=directory/"ranges.npy";
    require(file_hash(record)==digest,"range index changed");
    auto doc=read_json(record);
    require(doc.at("schema").str()=="sprezzatura-field-ranges-v1" && file_hash(record)==digest,
            "invalid range index");
    auto hash=doc.at("table_sha256").str();
    require(file_hash(table)==hash,"range table changed");
    FieldRanges result{shape3(doc.at("shape_zyx")),shape3(doc.at("chunk_zyx")),load_array(table),
                       doc.at("field_sha256").str(),doc.at("mask_sha256").str()};
    require(file_hash(table)==hash,"range table changed during read");
    result.validate_region(field,mask,{},result.shape);
    result.tile_bounds({},result.shape);
    return result;
}

namespace {
std::string html(const std::string& text) {
    std::string out;
    for (char c:text) {
        if (c=='&') out+="&amp;";
        else if (c=='<') out+="&lt;";
        else if (c=='>') out+="&gt;";
        else if (c=='"') out+="&quot;";
        else out+=c;
    }
    return out;
}

Json optional_record(const Path& file) {
    const auto type=fs::symlink_status(file);
    if (!fs::exists(type)) return Json(Object{});
    require(fs::is_regular_file(type),"linked render metadata");
    return read_json(file);
}

// The generated page opens local files without a network dependency. Only
// numeric dimensions and generated component numbers enter HTML attributes.
constexpr auto viewer=R"PAGE(
</select></label><button id="fit">Fit</button>
<button id="minus" aria-label="Zoom out">−</button>
<button id="plus" aria-label="Zoom in">+</button></header>
<main id="image" aria-label="Scroll image"></main>
<script>
const view = document.querySelector('#image'), levels = document.querySelector('select');
let w, h, tile, topLevel, id, zoom, x, y;
function paint() {
  const level = Math.max(0, Math.min(topLevel, topLevel + Math.ceil(Math.log2(zoom))));
  const factor = 2 ** (topLevel - level), scale = zoom * factor;
  const side = scale * tile, keep = new Set();
  const columns = Math.min(Math.ceil(w / factor / tile), Math.ceil((view.clientWidth - x) / side));
  const rows = Math.min(Math.ceil(h / factor / tile), Math.ceil((view.clientHeight - y) / side));
  for (let c = Math.max(0, Math.floor(-x / side)); c < columns; c++) {
    for (let r = Math.max(0, Math.floor(-y / side)); r < rows; r++) {
      const key = 'tile-' + [id, level, c, r].join('-');
      let image = document.getElementById(key);
      if (!image) {
        image = new Image();
        image.alt = '';
        image.id = key;
        image.draggable = false;
        image.onerror = () => { image.hidden = true; };
        image.src = 'dzi/' + id + '/w_files/' + level + '/' + c + '_' + r + '.png';
        view.append(image);
      }
      keep.add(key);
      const left = Math.round(x + c * side), upper = Math.round(y + r * side);
      image.style.left = left + 'px';
      image.style.top = upper + 'px';
      image.width = Math.round(x + Math.min((c+1) * side, w * zoom)) - left;
      image.height = Math.round(y + Math.min((r+1) * side, h * zoom)) - upper;
    }
  }
  for (const img of Array.from(view.children)) if (!keep.has(img.id)) img.remove();
}
function fit() {
  [id,w,h,tile] = levels.value.split(',').map(Number);
  topLevel = Math.ceil(Math.log2(Math.max(w,h)));
  zoom = Math.min(view.clientWidth/w, view.clientHeight/h, 1);
  x = (view.clientWidth - w * zoom) / 2;
  y = (view.clientHeight - h * zoom) / 2;
  paint();
}
function magnify(factor,cx=view.clientWidth/2,cy=view.clientHeight/2) {
  const next = Math.max(1 / 2 ** topLevel, Math.min(32, zoom * factor));
  x = cx - (cx-x) * next/zoom;
  y = cy - (cy-y) * next/zoom;
  zoom = next;
  paint();
}
levels.onchange = fit;
document.querySelector('#fit').onclick = fit;
document.querySelector('#plus').onclick = () => magnify(2);
document.querySelector('#minus').onclick = () => magnify(.5);
view.onwheel = event => {
  event.preventDefault();
  const box = view.getBoundingClientRect();
  magnify(event.deltaY < 0 ? 1.25 : .8, event.clientX-box.left, event.clientY-box.top);
};
view.onpointerdown = event => view.setPointerCapture(event.pointerId);
view.onpointermove = event => {
  if (!view.hasPointerCapture(event.pointerId)) return;
  x += event.movementX;
  y += event.movementY;
  paint();
};
window.onresize = fit;
fit();
</script>
)PAGE";
} // namespace

std::string scroll_site(const Path& renders,const Path& output,const std::string& title) {
    require_separate(output,renders);
    transaction::Staging stage(parent(output));
    auto sheets=optional_record(renders/"SHEETS.json");
    std::set<Path> folders;
    for (auto& entry:fs::directory_iterator(renders))
        if (fs::is_directory(entry.symlink_status()) && fs::exists(entry.path()/"LEVEL.json"))
            folders.insert(entry.path());
    List entries;
    for (const auto& folder:folders) {
        auto record=optional_record(folder/"LEVEL.json");
        if (!record.has("components") || record.at("components").array().empty()) continue;
        const auto& parts=record.at("components").array();
        auto extra=optional_record(folder/"SCROLL-RENDER.json");
        const std::string name=folder.filename().string();
        Json spiral;
        if (extra.has("spiral")) spiral=extra.at("spiral");
        if (spiral.is_null() && sheets.has("levels") && sheets.at("levels").has(name)) {
            const auto& item=sheets.at("levels").at(name);
            if (item.has("piece")) spiral=item.at("piece");
        }
        Json level;
        std::string label;
        if (spiral.is_object() && spiral.has("level_s") && !spiral.at("level_s").is_null()) {
            level=spiral.at("level_s");
            if (spiral.has("turn") && !spiral.at("turn").is_null())
                label="Turn "+spiral.at("turn").dump()+" ";
            label+="s "+level.dump();
        } else if (extra.has("decimation") && extra.at("decimation").has("source_level"))
            level=extra.at("decimation").at("source_level");
        else level=parts.front().at("grid").at("level");
        require(std::isfinite(level.number()),"invalid scroll level");
        if (label.empty()) label="W "+level.dump();
        for (const auto& part:parts) {
            Path rel=part.at("path").str();
            require(!rel.empty() && rel.is_relative() && rel.string().find('\0')==std::string::npos,
                    "invalid render component path");
            Path component=folder;
            for (auto& token:rel) {
                require(token!=".." && token!=".","render component outside level");
                component/=token;
                require(fs::is_directory(fs::symlink_status(component)),"invalid render component");
            }
            if (!fs::is_directory(fs::symlink_status(component/"png"))) continue;
            std::string subdir="dzi/"+std::to_string(entries.size());
            auto info=parse_json(build_pyramid(component,stage.path()/subdir)).object();
            info["id"]=number(entries.size());
            info["dzi"]=Json(subdir+"/w.dzi");
            info["w"]=level;
            info["source"]=Json(name);
            info["component"]=Json(rel.generic_string());
            info["label"]=Json(label);
            info["status"]=Json(record.at("status").str());
            info["coverage"]=record.has("coverage_fraction") ? record.at("coverage_fraction") : number(0);
            double fraction=info.at("coverage").number();
            require(fraction>=0 && fraction<=1,"invalid render coverage");
            entries.emplace_back(std::move(info));
        }
    }
    require(!entries.empty(),"no rendered components");
    std::stable_sort(entries.begin(),entries.end(),[](const Json& a,const Json& b) {
        return a.at("w").number()<b.at("w").number();
    });
    std::ofstream page(stage.path()/"index.html");
    page.exceptions(std::ios::failbit|std::ios::badbit);
    page<<R"PAGE(<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>)PAGE"<<html(title)<<R"PAGE(</title>
<style>
body{margin:0;background:#10151b;color:#eef2f6;font:16px system-ui;display:flex;flex-direction:column;height:100dvh}
header{display:flex;align-items:center;gap:.6rem;padding:1rem;flex-wrap:wrap}
select,button{font:inherit;max-width:65vw;padding:.25rem}
main{position:relative;overflow:hidden;flex:1;touch-action:none;cursor:grab}
img{position:absolute}
</style><header><strong>)PAGE"<<html(title)<<R"PAGE(</strong><label>Level <select>)PAGE";
    for (auto& row:entries) {
        page<<"<option value=\""<<row.at("id").dump()<<','<<row.at("width").dump()<<','
            <<row.at("height").dump()<<','<<row.at("tile").dump()<<"\">"
            <<html(row.at("label").str())<<" · "<<html(row.at("component").str())<<" · "
            <<html(row.at("status").str())<<" · "<<100*row.at("coverage").number()<<"%</option>\n";
    }
    page<<viewer;
    page.close();
    auto count=entries.size();
    transaction::save_json(stage.path()/"levels.json",Json(std::move(entries)).dump());
    stage.publish(fs::absolute(output));
    return Json(Object{{"status",Json(std::string("SITE_READY"))},{"levels",number(count)}}).dump();
}
} // namespace wf::flow
