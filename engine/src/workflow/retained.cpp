#include "wf/retained.hpp"
#include "wf/pipeline.hpp"
#include "wf/session.hpp"
#include "afv_detail.hpp"

#include <charconv>

namespace wf::flow {
namespace {
using namespace afv_detail;
namespace fs=std::filesystem;
using Id=std::int64_t;

bool present(const Path& p) {
    const auto status=fs::symlink_status(p);
    require(!fs::is_symlink(status),"unexpected retained symlink");
    return fs::exists(status);
}
Path local(const Path& base,const std::string& path) {
    require(!path.empty() && path.find('\0')==std::string::npos,"invalid retained path");
    return fs::canonical(base/path);
}

void check_sources(const Json& config,const Path& base) {
    if (!config.has("input_recipe_sources")) return;
    for (const auto& [path,hash]:config.at("input_recipe_sources").object()) {
        if (path.starts_with("http://") || path.starts_with("https://")) {
            require(config.has("offline") && config.at("offline").boolean(),"online source pin unavailable");
            continue;
        }
        require(file_hash(local(base,path))==hash.str(),"recipe source changed");
    }
}

void verify_source(const Json& input,const Json& config,const Json& source,const Path& base) {
    const auto path=local(base,config.at("fibres").str());
    checkpointed(path);
    require(input.object().size()==9 && input.at("path").str()==path.string() &&
            input.at("sha256").str()==file_hash(path),"AFV source identity changed");
    const auto db=open_database(path);
    const auto h=header(db.get());
    require(input.at("input_count").size_value()==h.at("fiber_count").size_value() &&
            input.at("block_count").size_value()==h.at("block_count").size_value(),"AFV counts changed");
    const auto& name=input.at("source").str();
    const auto origin=vector3(input.at("origin_xyz_um")),spacing=vector3(input.at("spacing_xyz_um"));
    require(identity(name)==identity(source.at("source").str()) &&
            std::all_of(spacing.begin(),spacing.end(),[](double x){return x>0;}),"AFV frame mismatch");

    const bool embedded=h.has("frame") && h.at("frame").has("source");
    if (embedded) {
        const auto geo=calibration(h,{});
        const auto& original=h.at("frame").at("source");
        require(original.at("source").str()==name && geo.origin==origin && geo.spacing==spacing,
                "AFV embedded geometry changed");
        if (source.has("level") && source.at("level").size_value()==original.at("level").size_value())
            require(shape3(source.at("shape"))==shape3(original.at("shape")) &&
                    vector3(source.at("origin_xyz"))==origin && vector3(source.at("spacing_xyz"))==spacing,
                    "selected AFV level differs");
    }
    Path descriptor;
    if (config.has("fibres_geometry") && !config.at("fibres_geometry").is_null()) {
        const auto& spec=config.at("fibres_geometry");
        const auto& pin=input.at("geometry_sha256").str();
        Json geometry;
        if (spec.is_object()) {
            const auto text=spec.dump();
            require(text.size()<=65536 && text==input.at("geometry_path").dump() &&
                    wf::sha256(text)==pin,"inline AFV descriptor changed");
            geometry=spec;
        } else {
            descriptor=local(base,spec.str());
            require(input.at("geometry_path").str()==descriptor.string() &&
                    fs::file_size(descriptor)<=65536 && file_hash(descriptor)==pin,"AFV descriptor changed");
            geometry=read_json(descriptor);
        }
        require(geometry.object().size()==3 && geometry.at("source").str()==name &&
                vector3(geometry.at("origin_xyz_um"))==origin && vector3(geometry.at("spacing_xyz_um"))==spacing,
                "AFV declaration differs from import");
    } else require(embedded && input.at("geometry_path").is_null() && input.at("geometry_sha256").is_null(),
                   "missing AFV geometry");
    read_blocks(db.get(),h,Geometry{},PhysicalGrid{{},{},{1,1,1}},[](Vec,Vec){},[](Id){});
    checkpointed(path);
    require(file_hash(path)==input.at("sha256").str() &&
            (descriptor.empty() || file_hash(descriptor)==input.at("geometry_sha256").str()),
            "AFV inputs changed during validation");
}

// Python json.dumps on the original binary32 R-tree bounds uses the
// shortest decimal of the promoted double and preserves the .0 suffix.
std::string coordinate(double x) {
    require(std::isfinite(x),"nonfinite journal bound");
    const double magnitude=std::abs(x);
    const bool scientific=magnitude>=1.e16 || (x!=0 && magnitude<1.e-4);
    char text[64];
    const auto [p,error]=std::to_chars(text,text+sizeof text,x,
        scientific?std::chars_format::scientific:std::chars_format::fixed);
    require(error==std::errc{},"invalid journal bound");
    std::string out(text,p);
    if (!scientific && out.find('.')==std::string::npos) out+=".0";
    return out;
}

class SeedHash {
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> hash{EVP_MD_CTX_new(),EVP_MD_CTX_free};
public:
    SeedHash(Id family,Id seed) {
        require(hash && EVP_DigestInit_ex(hash.get(),EVP_sha256(),nullptr)==1,"cannot hash journal");
        add("["+std::to_string(family)+", "+std::to_string(seed)+"]");
    }
    void add(const std::string& s) {
        require(EVP_DigestUpdate(hash.get(),s.data(),s.size())==1,"cannot update journal digest");
    }
    std::string finish() {
        Digest bytes{};
        unsigned n=0;
        require(EVP_DigestFinal_ex(hash.get(),bytes.data(),&n)==1 && n==bytes.size(),"cannot finish seed digest");
        std::string hex;
        constexpr auto digits="0123456789abcdef";
        for (auto b:bytes) { hex+=digits[b>>4]; hex+=digits[b&15]; }
        return hex;
    }
};

// AFV blocks contain binary64 triples. The curve journal has independent,
// variable-length binary32 point and tangent columns.
class Curves {
    std::unique_ptr<sqlite3_stmt,decltype(&sqlite3_finalize)> stmt{nullptr,api().finalize};
    using Real=double(*)(sqlite3_stmt*,int);
    Real real=api().lib.symbol<Real>("sqlite3_column_double");
    std::string bytes(int column) const {
        require(api().column_type(stmt.get(),column)==4,"expected raw curve blob");
        const auto* ptr=static_cast<const char*>(api().column_blob(stmt.get(),column));
        const int size=api().column_bytes(stmt.get(),column);
        require(ptr && size>=24 && size%12==0,"invalid raw XYZ curve length");
        return {ptr,static_cast<Index>(size)};
    }
    Id integer(int column) const {
        require(api().column_type(stmt.get(),column)==1,"bad journal integer");
        return api().column_int64(stmt.get(),column);
    }
public:
    explicit Curves(sqlite3* db) {
        sqlite3_stmt* raw=nullptr;
        const int rc=api().prepare_v2(db,
            "SELECT c.family,c.seed,c.id,c.points,c.tangents,c.digest,b.x0,b.x1,b.y0,b.y1,b.z0,b.z1 "
            "FROM curves c LEFT JOIN bounds b ON c.id=b.id ORDER BY c.family,c.seed,c.id",
            -1,&raw,nullptr);
        stmt.reset(raw);
        require(rc==0 && raw,"invalid curve journal schema");
    }
    bool next() {
        const int rc=api().step(stmt.get());
        require(rc==100 || rc==101,"cannot scan raw curves");
        return rc==100;
    }
    bool matches(Id family,Id seed) const { return integer(0)==family && integer(1)==seed; }

    void inspect(SeedHash& hash,bool selected,Vec lo,Vec hi,Index& remaining,CurveSelection& result) {
        const auto id=integer(2);
        auto p=bytes(3),t=bytes(4);
        require(p.size()==t.size() && api().column_type(stmt.get(),5)==3 &&
                api().column_bytes(stmt.get(),5)==64,"invalid raw curve inventory");
        const auto* text=reinterpret_cast<const char*>(api().column_text(stmt.get(),5));
        const auto digest=wf::sha256(p+t);
        require(text && digest==std::string_view(text,64),"raw curve checksum mismatch");
        std::string description="["+std::to_string(id)+", \""+digest+"\", [";
        std::array<double,6> box{};
        for (std::size_t j=0;j<6;++j) {
            const int col=6+static_cast<int>(j);
            require(api().column_type(stmt.get(),col)==2,"missing curve R-tree bounds");
            box[j]=real(stmt.get(),col);
            description+=(j?", ":"")+coordinate(box[j]);
        }
        hash.add(description+"]]");
        for (Index k=0;k<3;++k)
            selected&=box[2*k+1]>=lo[2-k] && box[2*k]<=hi[2-k];
        const auto count=p.size()/12;
        if (selected) {
            require(count<=remaining,"raw curve selection exceeds point budget");
            remaining-=count;
        }
        RawCurve curve{id,integer(1),{},{}};
        auto unpack=[&](const std::string& raw,std::vector<Vec>& output,bool points) {
            for (Index i=0;i<count;++i) {
                Vec v{};
                for (Index k=0;k<3;++k) {
                    std::uint32_t bits=0;
                    for (Index j=0;j<4;++j)
                        bits|=std::uint32_t(static_cast<unsigned char>(raw[12*i+4*k+j]))<<(8*j);
                    v[k]=checked(std::bit_cast<float>(bits));
                    if (points) require(v[k]>=box[2*k] && v[k]<=box[2*k+1],"curve outside indexed bounds");
                }
                if (selected) output.push_back(v);
            }
        };
        unpack(p,curve.points_xyz,true);
        unpack(t,curve.tangents_xyz,false);
        if (selected) result.curves.push_back(std::move(curve));
    }
};
} // namespace

RetainedStatus validate_retained(const Path& run,const Json& config,const Path& base) {
    const Path root=run/"fibres",binding=root/"IMPORT.json",meta=run/"PREPARED.json";
    const Path receipt=run/"FIBRES.json",payload=root/"fibres.sqlite";
    require(!fs::is_symlink(fs::symlink_status(root)),"linked import directory");
    if (!present(binding)) return RetainedStatus::absent;
    check_sources(config,base);
    const auto prepared=read_json(meta),inventory=read_json(binding);
    verify_source(inventory.at("input"),config,prepared.at("source"),base);
    require(inventory.at("maps").str()==prepared.at("tiles_sha256").str(),"AFV maps changed");
    const bool complete=present(receipt);
    if (complete) {
        const auto saved=read_json(receipt);
        checkpointed(payload);
        require(saved.at("identity").dump()==inventory.dump() &&
                file_hash(payload)==saved.at("sha256").str(),"retained AFV payload or identity changed");
    }
    require(read_json(meta).dump()==prepared.dump() && read_json(binding).dump()==inventory.dump() &&
            present(receipt)==complete,"import metadata changed during validation");
    check_sources(config,base);
    return complete?RetainedStatus::complete:RetainedStatus::importing;
}

CurveSelection journal_curves(const Path& file,const Json& identity,int family,
                              Vec lo,Vec hi,Index max_points) {
    require(family==1 || family==2,"invalid curve family");
    for (Index k=0;k<3;++k)
        require(std::isfinite(lo[k]) && std::isfinite(hi[k]) && hi[k]>lo[k],"invalid ZYX curve bounds");
    const auto path=fs::canonical(file);
    checkpointed(path);
    const auto pin=file_hash(path);
    auto db=open_database(path);
    auto raw=db.get();
    api().limit(raw,0,64<<20);
    Query(raw,"PRAGMA trusted_schema=OFF").execute();
    Query(raw,"PRAGMA query_only=ON").execute();
    {
        Query meta(raw,"SELECT identity FROM metadata");
        require(meta.next() && parse_json(meta.text(0)).dump()==identity.dump() && !meta.next(),
                "journal identity mismatch");
        for (const auto* sql:{"PRAGMA integrity_check","SELECT rtreecheck('bounds')"}) {
            Query check(raw,sql);
            require(check.next() && check.text(0)=="ok" && !check.next(),"damaged curve journal");
        }
        require(!Query(raw,"SELECT 1 FROM bounds b LEFT JOIN curves c ON b.id=c.id WHERE c.id IS NULL LIMIT 1").next(),
                "orphan curve bound");
    }
    CurveSelection out;
    std::map<Id,Id> totals;
    Curves curves(raw);
    bool more=curves.next();
    Query commits(raw,"SELECT family,seed,digest FROM commits ORDER BY family,seed");
    while (commits.next()) {
        const auto f=commits.integer(0),seed=commits.integer(1);
        require((f==1 || f==2) && seed==totals[f] && seed<INT64_MAX,"noncontiguous journal seeds");
        SeedHash hash(f,seed);
        while (more && curves.matches(f,seed)) {
            curves.inspect(hash,f==family,lo,hi,max_points,out);
            more=curves.next();
        }
        require(hash.finish()==commits.text(2),"raw curve commit mismatch");
        ++totals[f];
    }
    require(!more,"uncommitted journal rows");
    std::map<Id,Id> progress;
    Query rows(raw,"SELECT family,next_seed FROM progress");
    while (rows.next()) require(progress.emplace(rows.integer(0),rows.integer(1)).second,"duplicate progress");
    require(progress==totals,"journal cursor mismatch");
    out.next_seed=static_cast<Index>(totals[family]);
    std::sort(out.curves.begin(),out.curves.end(),[](const RawCurve& a,const RawCurve& b){return a.id<b.id;});
    checkpointed(path);
    require(file_hash(path)==pin,"curve journal changed during read");
    return out;
}
} // namespace wf::flow
