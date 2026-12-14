#include "wf/chunk_ledger.hpp"
#include "wf/session.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <dlfcn.h>
#include <stdexcept>

struct sqlite3;
struct sqlite3_stmt;

namespace wf::flow {
namespace {
namespace fs=std::filesystem;
using Id=std::size_t;
using Clock=std::chrono::steady_clock;
constexpr Id cap=16U<<20;
constexpr int row=100, done=101;

void require(bool ok,const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

// Load the stable SQLite 3 C ABI on first use. Other workflows do not
// require a SQLite installation or development headers.
struct Library {
#ifdef __APPLE__
    void* handle=dlopen("/usr/lib/libsqlite3.dylib",RTLD_NOW|RTLD_LOCAL);
#else
    void* handle=dlopen("libsqlite3.so.0",RTLD_NOW|RTLD_LOCAL);
#endif
    Library() {require(handle,"chunk ledger needs SQLite 3");}
    ~Library() {dlclose(handle);}
    Library(const Library&)=delete;
    template<typename T> T* symbol(const char* name) {
        auto p=dlsym(handle,name);
        require(p,std::string("missing SQLite function ")+name);
        return reinterpret_cast<T*>(p);
    }
};
struct API {
    Library lib;
    using Statement=sqlite3_stmt*;
    using DB=sqlite3*;
    int (*open)(const char*,DB*,int,const char*)=lib.symbol<int(const char*,DB*,int,const char*)>("sqlite3_open_v2");
    int (*close)(DB)=lib.symbol<int(DB)>("sqlite3_close_v2");
    int (*timeout)(DB,int)=lib.symbol<int(DB,int)>("sqlite3_busy_timeout");
    const char* (*error)(DB)=lib.symbol<const char*(DB)>("sqlite3_errmsg");
    using Prepare=int(DB,const char*,int,Statement*,const char**);
    Prepare* prepare=lib.symbol<Prepare>("sqlite3_prepare_v2");
    using Bind=int(Statement,int,const char*,int,void(*)(void*));
    Bind* bind=lib.symbol<Bind>("sqlite3_bind_text");
    int (*step)(Statement)=lib.symbol<int(Statement)>("sqlite3_step");
    int (*finalize)(Statement)=lib.symbol<int(Statement)>("sqlite3_finalize");
    const unsigned char* (*text)(Statement,int)=lib.symbol<const unsigned char*(Statement,int)>("sqlite3_column_text");
    int (*bytes)(Statement,int)=lib.symbol<int(Statement,int)>("sqlite3_column_bytes");
    long long (*integer)(Statement,int)=lib.symbol<long long(Statement,int)>("sqlite3_column_int64");
    int (*autocommit)(DB)=lib.symbol<int(DB)>("sqlite3_get_autocommit");
    int (*changes)(DB)=lib.symbol<int(DB)>("sqlite3_changes");
};
const API& sql() {static const API api;return api;}

struct Query {
    sqlite3* db;
    std::unique_ptr<sqlite3_stmt,decltype(API::finalize)> stmt{nullptr,sql().finalize};
    Query(sqlite3* db,const std::string& command):db(db) {
        sqlite3_stmt* raw=nullptr;
        int rc=sql().prepare(db,command.c_str(),-1,&raw,nullptr);
        stmt.reset(raw);
        if (rc || !raw) throw std::runtime_error(sql().error(db));
    }
    // Bound strings must outlive this statement (SQLITE_STATIC).
    void bind(int i,const std::string& value) {
        require(value.size()<=cap && !sql().bind(stmt.get(),i,value.data(),int(value.size()),nullptr),
                "cannot bind ledger key");
    }
    bool next() {
        int rc=sql().step(stmt.get());
        if (rc!=row && rc!=done) throw std::runtime_error(sql().error(db));
        return rc==row;
    }
    std::string text(int i) {
        auto p=sql().text(stmt.get(),i);
        require(p,"null ledger text");
        return {reinterpret_cast<const char*>(p),Id(sql().bytes(stmt.get(),i))};
    }
};
struct Store {
    std::unique_ptr<sqlite3,decltype(API::close)> db{nullptr,sql().close};
    explicit Store(const Path& path,bool create) {
        require(!path.empty() && path.native().find('\0')==std::string::npos &&
                !fs::is_symlink(path) && (!fs::exists(path) || fs::is_regular_file(path)),
                "expected a local SQLite file");
        auto file=fs::absolute(path).string();
        sqlite3* raw=nullptr;
        constexpr int read_write=2,allow_create=4,no_follow=0x01000000;
        int rc=sql().open(file.c_str(),&raw,read_write|no_follow|(create?allow_create:0),nullptr);
        db.reset(raw);
        require(!rc && raw && !sql().timeout(raw,5000),"cannot open chunk ledger");
        exec("PRAGMA trusted_schema=OFF");
    }
    void exec(const std::string& cmd) {
        Query q(db.get(),cmd);
        while (q.next()) {}
    }
    Id scalar(const std::string& cmd) {
        Query q(db.get(),cmd);
        require(q.next(),"missing SQLite setting");
        auto n=sql().integer(q.stmt.get(),0);
        require(n>=0 && !q.next(),"invalid SQLite setting");
        return static_cast<Id>(n);
    }
    void rollback() {
        if (!sql().autocommit(db.get())) exec("ROLLBACK");
    }
};

void valid_hash(const std::string& sha) {
    require(sha.size()==64 && sha.find_first_not_of("0123456789abcdef")==std::string::npos,
            "invalid encoded chunk digest");
}
std::string hash_bytes(std::optional<std::string_view> bytes) {
    // Historical digest("authoritative-zarr-fill") uses compact JSON.
    return wf::sha256(bytes.value_or(R"("authoritative-zarr-fill")"));
}
void charge(Id& remaining,const std::string& key) {
    const auto cost=key.size()+64+128;
    require(cost<=remaining,"worker source-pin budget exhausted");
    remaining-=cost;
}
} // namespace

struct ChunkLedger::Impl {
    Shape counts;
    std::string prefix;
    char separator;
    std::unique_ptr<Store> store;
    bool batching=false,checking=false;
    Id pending=0,remaining=0;
    Clock::time_point started;
    ChunkPins* capture=nullptr;

    explicit Impl(Shape shape,Shape chunks,std::string path,char sep):separator(sep) {
        require(sep=='.' || sep=='/',"invalid Zarr separator");
        for (Id d=0;d<3;++d) {
            require(shape[d] && chunks[d],"invalid chunk lattice");
            counts[d]=1+(shape[d]-1)/chunks[d];
        }
        if (!path.empty()) {
            require(path.size()<=4096 && path.find('\0')==std::string::npos && path.front()!='/' &&
                    path.back()!='/' && path.find("//")==std::string::npos,"invalid array path");
            for (const auto& part:Path(path)) require(part!=".." && part!=".","invalid array path");
            prefix=path+"/";
        }
    }
    void validate(const std::string& key) const {
        require(key.size()<=8192 && key.starts_with(prefix),"invalid source pin prefix");
        auto current=key.data()+prefix.size(),end=key.data()+key.size();
        for (Id d=0;d<3;++d) {
            Id coordinate=0;
            auto [p,ec]=std::from_chars(current,end,coordinate);
            require(ec==std::errc{} && coordinate<counts[d] && (p-current==1 || *current!='0'),
                    "source pin outside canonical chunk grid");
            if (d<2) {
                require(p!=end && *p==separator,"invalid source pin separator");
                current=p+1;
            } else require(p==end,"invalid source pin suffix");
        }
    }
    Store& bound() const {
        require(bool(store),"chunk ledger is not bound");
        return *store;
    }
    std::optional<std::string> lookup(const std::string& key) const {
        Query q(bound().db.get(),"SELECT sha FROM chunks WHERE key=?1");
        q.bind(1,key);
        if (!q.next()) return {};
        auto sha=q.text(0);
        valid_hash(sha);
        require(!q.next(),"duplicate chunk pin");
        return sha;
    }
    void flush() {
        if (pending) bound().exec("COMMIT");
        pending=0;
    }
    void record_sha(const std::string& key,const std::string& sha) {
        require(!checking,"cannot change pins during validation");
        validate(key);
        valid_hash(sha);
        auto& db=bound();
        auto old=lookup(key);
        require(!old || *old==sha,"source chunk changed: "+key);
        if (capture && !capture->contains(key)) {
            charge(remaining,key);
            capture->emplace(key,sha);
        }
        if (old) return;
        if (!pending) {
            db.exec("BEGIN IMMEDIATE");
            started=Clock::now();
        }
        try {
            // A second worker can win the write lock between the initial
            // lookup and BEGIN. Re-read before accepting either result.
            Query insert(db.db.get(),"INSERT OR IGNORE INTO chunks(key,sha) VALUES(?1,?2)");
            insert.bind(1,key);
            insert.bind(2,sha);
            require(!insert.next() && lookup(key)==sha,"source chunk changed: "+key);
            ++pending;
            if (!batching || pending>=128 || Clock::now()-started>=std::chrono::seconds(2)) flush();
        } catch (...) {
            pending=0;
            db.rollback();
            throw;
        }
    }
};

ChunkLedger::ChunkLedger(Shape shape,Shape chunks,std::string path,char sep)
    :impl_(std::make_unique<Impl>(shape,chunks,std::move(path),sep)) {}
ChunkLedger::~ChunkLedger()=default;

void ChunkLedger::bind_ledger(const Path& path,std::optional<Id> quota) {
    auto& impl=*impl_;
    require(!impl.batching && !impl.capture && !impl.checking,"cannot switch active ledger");
    auto db=std::make_unique<Store>(path,true);
    if (quota) {
        auto page=db->scalar("PRAGMA page_size");
        require(page && *quota>65536,"SQLite quota exhausted");
        auto pages=std::min<Id>((*quota-65536)/(2*page+512),2147483646);
        require(pages && db->scalar("PRAGMA page_count")<=pages,"SQLite quota exhausted");
        db->exec("PRAGMA journal_mode=DELETE");
        db->exec("PRAGMA temp_store=MEMORY");
        require(db->scalar("PRAGMA max_page_count="+std::to_string(pages))<=pages,"SQLite quota exhausted");
    }
    db->exec("CREATE TABLE IF NOT EXISTS chunks(key TEXT PRIMARY KEY,sha TEXT NOT NULL)");
    require(db->scalar("SELECT count(*) FROM pragma_table_info('chunks')")==2 &&
            db->scalar("SELECT count(*) FROM pragma_table_info('chunks') "
                       "WHERE upper(type)='TEXT' AND ((name='key' AND pk=1) OR "
                       "(name='sha' AND [notnull]=1 AND pk=0))")==2 &&
            !db->scalar("SELECT count(*) FROM sqlite_master WHERE tbl_name='chunks' AND type='trigger'"),
            "unexpected chunk ledger schema");
    impl.store=std::move(db);
}

std::optional<std::string> ChunkLedger::read_chunk(const std::string& key,const EncodedReader& read) {
    impl_->bound();
    impl_->validate(key);
    auto bytes=read(key);
    record(key,bytes);
    return bytes;
}

void ChunkLedger::record(const std::string& key,std::optional<std::string_view> bytes) {
    impl_->record_sha(key,hash_bytes(bytes));
}
std::optional<std::string> ChunkLedger::digest(const std::string& key) const {
    impl_->validate(key);
    return impl_->lookup(key);
}

ChunkPins ChunkLedger::capture_pins(const std::function<void()>& consume,Id budget) {
    auto& impl=*impl_;
    impl.bound();
    require(!impl.capture && !impl.checking && budget<=cap,"invalid or nested capture");
    ChunkPins pins;
    impl.capture=&pins;
    impl.remaining=budget;
    try {consume();}
    catch (...) {impl.capture=nullptr;throw;}
    impl.capture=nullptr;
    return pins;
}

void ChunkLedger::chunk_batch(const std::function<void()>& consume) {
    auto& impl=*impl_;
    auto& db=impl.bound();
    require(!impl.batching && !impl.checking,"nested chunk batch");
    impl.batching=true;
    try {
        consume();
        impl.flush();
        impl.batching=false;
    } catch (...) {
        impl.batching=false;
        impl.pending=0;
        db.rollback();
        throw;
    }
}
void ChunkLedger::merge_pins(const ChunkPins& pins) {
    Id remaining=cap;
    for (const auto& [key,sha]:pins) {
        impl_->validate(key);
        valid_hash(sha);
        charge(remaining,key);
    }
    chunk_batch([&]{for (const auto& [key,sha]:pins) impl_->record_sha(key,sha);});
}

void ChunkLedger::validate_used(const EncodedReader& read) const {
    auto& impl=*impl_;
    auto& db=impl.bound();
    require(!impl.batching && !impl.checking && !impl.capture,"active chunk operation");
    impl.checking=true;
    try {
        Query q(db.db.get(),"SELECT key,sha FROM chunks ORDER BY key");
        while (q.next()) {
            auto key=q.text(0);
            impl.validate(key);
            auto bytes=read(key);
            require(hash_bytes(bytes)==q.text(1),"source chunk changed: "+key);
        }
    } catch (...) {impl.checking=false;throw;}
    impl.checking=false;
}
void ChunkLedger::verify_missing_ct(const Json& receipt,const EncodedReader& read) const {
    (void)receipt.object();
    if (!receipt.has("unavailable_ct_chunks")) return;
    for (const auto& item:receipt.at("unavailable_ct_chunks").array()) {
        const auto& key=item.str();
        impl_->validate(key);
        try {
            require(!read(key),"CT availability changed: "+key);
        } catch (const std::system_error& e) {
            if (e.code()!=std::errc::no_such_file_or_directory) throw;
        }
    }
}

void ChunkLedger::keep_cached(const Path& root,const std::string& source,
                              std::span<const std::string> keys) const {
    require(!source.empty() && !root.empty(),"missing cache root or source");
    for (auto& key:keys) impl_->validate(key);
    if (!fs::exists(root)) return;
    auto dir=fs::canonical(root);
    auto file=dir/".vc_reader_cache.sqlite3";
    if (!fs::exists(file)) return;
    Store db(file,false);
    db.exec("BEGIN IMMEDIATE");
    try {
        db.exec("UPDATE budget SET clock=clock+1 WHERE id=1");
        require(sql().changes(db.db.get())==1,"missing cache budget");
        for (auto& key:keys) {
            auto path=(dir/"encoded"/(wf::sha256(source+"/"+key)+".blob")).string();
            Query q(db.db.get(),"UPDATE chunks SET age=(SELECT clock FROM budget WHERE id=1) WHERE path=?1");
            q.bind(1,path);
            require(!q.next(),"cannot promote cache entry");
        }
        db.exec("COMMIT");
    } catch (...) {db.rollback();throw;}
}
} // namespace wf::flow
