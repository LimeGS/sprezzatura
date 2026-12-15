#include "wf/chunk_ledger.hpp"
#include "wf/session.hpp"

#include <atomic>
#include <cstdlib>
#include <dlfcn.h>
#include <iostream>
#include <stdexcept>
#include <thread>

struct sqlite3;
namespace {
using namespace wf::flow;
namespace fs=std::filesystem;

void check(bool ok,const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
template<class F> void reject(F f) {
    try {f();}
    catch (const std::exception&) {return;}
    throw std::runtime_error("accepted invalid chunk ledger operation");
}

void pins(const Path& dir) {
    auto file=dir/"chunks.sqlite";
    const std::string a="0/0.0.0",b="0/0.0.1",c="0/0.0.2";
    const std::string data("encoded\0bytes",13);
    ChunkLedger writer({2,2,260},{2,2,2},"0");
    reject([&]{writer.record(a,data);});
    reject([&]{writer.bind_ledger(file,512);});
    writer.bind_ledger(file,1U<<20);
    std::map<std::string,std::optional<std::string>> source{{a,data},{b,{}},{c,"next"}};
    auto reader=[&](const auto& key){return source.at(key);};
    auto imported=writer.capture_pins([&] {
        writer.chunk_batch([&] {
            check(writer.read_chunk(a,reader)==data,"wrong encoded read");
            writer.record(a,data);
            check(!writer.read_chunk(b,reader),"authoritative miss changed");
        });
    },2*(a.size()+192));
    check(imported.size()==2 && imported.at(a)==wf::sha256(data),"wrong encoded digest");
    check(imported.at(b)==wf::sha256(R"("authoritative-zarr-fill")"),"wrong missing digest");
    auto repeated=writer.capture_pins([&]{writer.record(a,data);},a.size()+192);
    check(repeated.size()==1 && repeated.at(a)==imported.at(a),"lost existing capture");
    reject([&]{writer.capture_pins([&]{writer.record(c,"next");},c.size()+191);});
    check(!writer.digest(c),"published over-budget source");
    reject([&]{writer.capture_pins([&]{writer.capture_pins([]{});});});
    reject([&]{writer.capture_pins([&]{writer.bind_ledger(file);});});
    reject([&]{writer.chunk_batch([&]{writer.chunk_batch([]{});});});
    reject([&]{writer.chunk_batch([&]{
        writer.record(c,"next");
        writer.record(a,"changed");
    });});
    check(!writer.digest(c),"committed failed batch");
    writer.validate_used(reader);
    source[b]="present";
    reject([&]{writer.validate_used(reader);});
    auto missing=parse_json(R"({"unavailable_ct_chunks":["0/0.0.1"]})");
    reject([&]{writer.verify_missing_ct(missing,reader);});
    source[b].reset();
    writer.verify_missing_ct(missing,reader);
    auto failure=[](std::errc code) {
        return [code](const std::string&)->std::optional<std::string>{
            throw std::system_error(std::make_error_code(code));
        };
    };
    writer.verify_missing_ct(missing,failure(std::errc::no_such_file_or_directory));
    reject([&]{writer.verify_missing_ct(missing,failure(std::errc::permission_denied));});
    source[b]="";
    reject([&]{writer.verify_missing_ct(missing,reader);});
    source[b].reset();
    reject([&]{writer.record(b,std::string_view{});});
    reject([&]{writer.validate_used([&](const auto& key){
        writer.bind_ledger(file);
        return reader(key);
    });});
    writer.validate_used(reader);

    ChunkLedger target({2,2,260},{2,2,2},"0");
    target.bind_ledger(dir/"merged.sqlite");
    target.merge_pins(imported);
    target.merge_pins(imported);
    check(target.digest(a)==imported.at(a),"failed merge");
    for (const char* key:{"1/0.0.0","0/1.0.0","0/0.0.130","0/0.0","0/0/0/1","0/../1","0/00.0.1"})
        reject([&]{target.merge_pins({{key,imported.at(a)}});});
    reject([&]{target.merge_pins({{c,imported.at(a)},{"0/0.0.9",std::string(64,'G')}});});
    check(!target.digest(c),"invalid merge had a partial effect");
    reject([&]{target.merge_pins({{b,imported.at(a)}});});
    target.validate_used(reader);
    ChunkLedger reopened({2,2,260},{2,2,2},"0");
    reopened.bind_ledger(file);
    check(reopened.digest(a)==writer.digest(a),"pin not durable");
    reject([&]{reopened.record(a,"different");});
    fs::create_symlink(file,dir/"link");
    reject([&]{target.bind_ledger(dir/"link");});
}

void batches(const Path& dir) {
    auto path=dir/"batch.db";
    ChunkLedger a({1,1,130},{1,1,1},"",'/'),b({1,1,130},{1,1,1},"",'/');
    a.bind_ledger(path);
    b.bind_ledger(path);
    reject([&]{a.chunk_batch([&]{
        for (int i=0;i<129;++i) a.record("0/0/"+std::to_string(i),"v");
        throw std::runtime_error("interrupted");
    });});
    check(b.digest("0/0/127")==wf::sha256("v") && !b.digest("0/0/128"),"bad block rollback");
    std::atomic<int> ready=0,success=0;
    auto writer=[&](ChunkLedger& store,const char* payload) {
        ++ready;
        while (ready.load()<2) std::this_thread::yield();
        try {store.record("0/0/129",payload);++success;}
        catch (const std::exception&) {}
    };
    std::thread first(writer,std::ref(a),"left"),second(writer,std::ref(b),"right");
    first.join();
    second.join();
    check(success==1 && a.digest("0/0/129")==b.digest("0/0/129"),"conflicting workers");
    a.record("0/0/128","same");
    b.record("0/0/128","same");
}

// Use a separate SQLite connection to reproduce the encoded cache schema
// and check the side effects without inspecting the ledger implementation.
void cache(const Path& dir) {
#ifdef __APPLE__
    auto lib=dlopen("/usr/lib/libsqlite3.dylib",RTLD_NOW|RTLD_LOCAL);
#else
    auto lib=dlopen("libsqlite3.so.0",RTLD_NOW|RTLD_LOCAL);
#endif
    check(lib,"no SQLite");
    using Callback=int(*)(void*,int,char**,char**);
    auto open=reinterpret_cast<int(*)(const char*,sqlite3**)>(dlsym(lib,"sqlite3_open"));
    auto exec=reinterpret_cast<int(*)(sqlite3*,const char*,Callback,void*,char**)>(dlsym(lib,"sqlite3_exec"));
    auto close=reinterpret_cast<int(*)(sqlite3*)>(dlsym(lib,"sqlite3_close"));
    sqlite3* db=nullptr;
    auto file=dir/".vc_reader_cache.sqlite3";
    ChunkLedger ledger({1,1,4},{1,1,1});
    std::vector<std::string> keys{"0.0.1","0.0.2"};
    ledger.keep_cached(dir,"volume",keys);
    check(!fs::exists(file),"unexpected cache creation");
    check(open && exec && close && !open(file.c_str(),&db),"cannot prepare cache");
    auto path=(fs::canonical(dir)/"encoded"/(wf::sha256("volume/0.0.1")+".blob")).string();
    auto init="CREATE TABLE budget(id INTEGER PRIMARY KEY,clock INTEGER);"
              "INSERT INTO budget VALUES(1,7);"
              "CREATE TABLE chunks(path TEXT PRIMARY KEY,age INTEGER);"
              "INSERT INTO chunks VALUES('other',2),('"+path+"',1);";
    check(!exec(db,init.c_str(),nullptr,nullptr,nullptr),"cannot create fixture");
    ledger.keep_cached(dir,"volume",keys);
    reject([&]{ledger.keep_cached(dir,"volume",std::vector<std::string>{"0.0.4"});});
    std::string ages;
    auto append=[](void* out,int,char** v,char**){*static_cast<std::string*>(out)+=v[0];return 0;};
    check(!exec(db,"SELECT age FROM chunks ORDER BY age",append,&ages,nullptr) && ages=="28",
          "cache missing or wrong promotion");
    check(!close(db),"cannot close fixture");
    reject([&]{ledger.bind_ledger(file);});
    dlclose(lib);
}
} // namespace

int main() {
    char pattern[]="/tmp/wf-ledger-XXXXXX";
    if (!::mkdtemp(pattern)) return 2;
    try {pins(pattern);batches(pattern);cache(pattern);}
    catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        fs::remove_all(pattern);
        return 1;
    }
    fs::remove_all(pattern);
}
