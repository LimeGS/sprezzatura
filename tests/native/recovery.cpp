#include "wf/recovery.hpp"
#include "wf/arrays.hpp"
#include "wf/sweeps.hpp"
#include "wf/session.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <sys/file.h>
#include <unistd.h>
#include <zlib.h>

namespace {
using namespace wf::flow;
namespace fs=std::filesystem;
using Object=Json::Object;
using Index=std::size_t;
void check(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
Json word(const std::string& text) { return Json(text); }
Json num(Index value) { return Json(Json::Number{std::to_string(value)}); }

void write(const Path& path,const std::string& bytes) {
    std::ofstream out(path,std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out<<bytes;
    out.close();
}

std::string little(std::uint64_t value,unsigned bytes) {
    std::string result;
    for (unsigned i=0;i<bytes;++i) result+=char((value>>(8*i))&255);
    return result;
}

// The same three NPY members as field_store.BlockStore. Use one quantized
// core and one lossless, partial-width core. The mask uses network bit order.
void chunk(const Path& path,bool partial,double offset,double bits) {
    std::string body,central;
    auto add=[&](std::string name,const Array& member,const char* type) {
        name+=".npy";
        auto file=path.parent_path()/name;
        save_array(file,member,type);
        std::ifstream stream(file,std::ios::binary);
        std::string data(std::istreambuf_iterator<char>(stream),{});
        fs::remove(file);
        auto crc=crc32(0,reinterpret_cast<const Bytef*>(data.data()),static_cast<uInt>(data.size()));
        auto fields=little(20,2)+little(0,8)+little(crc,4)+little(data.size(),4)+little(data.size(),4)
                   +little(name.size(),2)+little(0,2);
        central+=little(0x02014b50,4)+little(20,2)+fields+std::string(10,'\0')+little(body.size(),4)+name;
        body+=little(0x04034b50,4)+fields+name+data;
    };
    if (partial) add("delta",{{2,2,1},{2,2,2,2}},"<f8");
    else add("delta",{{2,2,2},{-.5,.5,-.5,.5,-.5,.5,-.5,.5}},"<f4");
    add("offset",{{},{offset}},"<f8");
    add("observed",{{1},{bits}},"|u1");
    write(path,body+central+little(0x06054b50,4)+little(0,4)+little(3,2)+little(3,2)
               +little(central.size(),4)+little(body.size(),4)+little(0,2));
}

struct Fixture {
    Path base,source,config;
    Object manifest,identity,progress,request,historical,run,inputs,receipts;
    const std::string sha=std::string(64,'a');

    Fixture() {
        auto pattern=(fs::temp_directory_path()/"recovery-XXXXXX").string();
        check(::mkdtemp(pattern.data()),"fixture directory");
        base=pattern;
        source=base/"old";
        config=base/"recover.json";
        fs::create_directory(source);
        write(source/".writer.lock","");
        write(source/".supervisor.lock","");
        write(source/"orphan.npz","pending payload");
        const auto grid=parse_json(R"({"shape_zyx":[2,2,3],"origin_xyz":[10,-2,1],"spacing_xyz":[1,1,1]})");
        Object libraries,versions,observations;
        for (auto name:{"block_solver.py","field_store.py","field_workflow.py"}) libraries[name]=word(sha);
        for (auto name:{"numpy","scipy","torch"}) versions[name]=word("test");
        Array target{{2,2,3,3},std::vector<double>(36)},weights{{2,2,3},std::vector<double>(12,1)};
        Array mask=weights;
        mask.data[1]=0;
        for (Index i=0;i<12;++i) target.data[i*3]=1;
        auto asset=[&](const std::string& name,const Array& a,bool boolean) {
            const auto filename=name+".npy",old="/unavailable/"+filename;
            save_array(base/filename,a,boolean?"|b1":"<f8");
            auto hash=word(file_hash(base/filename));
            inputs[name]=word(filename);
            observations[name]=Json(Object{{"path",word(old)},{"sha256",hash}});
            receipts[old]=hash;
            std::string raw;
            for (auto x:a.data) raw+=boolean?little(unsigned(x),1):little(std::bit_cast<std::uint64_t>(x),8);
            receipts[old+"#crop:0,0,0:2,2,3"]=word(wf::sha256(raw));
        };
        asset("target",target,false);
        asset("weights",weights,false);
        asset("observed",mask,true);
        historical={{"frame",word("analytic")},{"sheet_step",num(1)},{"voxel_um",num(2)},
                    {"calibration",word("ramp")},{"grid",grid}};
        run=historical;
        run["schema"]=word("winding-field-construction-v1");
        run["config_sha256"]=word(sha);
        historical["library_sha256"]=Json(libraries);
        historical["numeric_versions"]=Json(versions);
        historical["observations"]=Json(observations);
        historical["execution"]=parse_json(R"({"halo":2,"chunk":2,"sweeps":1})");
        run["identity"]=Json(historical);
        identity={{"schema",word("winding-block-solve-v1")},{"shape",grid.at("shape_zyx")},
                  {"chunk",num(2)},{"sweeps",num(1)},{"halo",num(2)},{"origin_xyz",grid.at("origin_xyz")},
                  {"spacing_xyz",grid.at("spacing_xyz")},{"boundary",word("natural-zero-gauge")},
                  {"constraints",Json{}},{"checkpoint_codec_revision",num(2)},
                  {"source_identity",Json(historical)}};
        progress={{"sweep",num(1)},{"next_block",num(2)},{"source_receipts",Json(receipts)},
                  {"completed_sweeps",parse_json(R"([{"sweep":1,"cores":2,"max_core_update":2}])")}};
        manifest={{"chunk",num(2)},{"shape",grid.at("shape_zyx")}};
        chunk(source/"0-0-0.gabc.npz",false,.5,191);
        chunk(source/"0-0-1.gdef.npz",true,0,240);
        request={{"schema",word("sprezzatura-recover-field-v1")},{"source",word("old")},
                 {"inputs",Json(inputs)}};
        save();
    }
    ~Fixture() { std::error_code ec; fs::remove_all(base,ec); }

    void save() {
        Object chunks;
        for (std::string name:{"0-0-0.gabc.npz","0-0-1.gdef.npz"}) {
            const Path p=source/name;
            chunks[name.substr(0,5)]=Json(Object{{"bytes",num(fs::file_size(p))},{"sha256",word(file_hash(p))},
                                                {"path",word(name)},{"quantization_max",num(0)}});
        }
        manifest["chunks"]=Json(chunks);
        manifest["progress"]=Json(progress);
        manifest["identity"]=Json(identity);
        write(source/"RUN.json",Json(run).dump());
        write(source/"CHECKPOINT.json",Json(manifest).dump());
        request["run_sha256"]=word(file_hash(source/"RUN.json"));
        request["checkpoint_sha256"]=word(file_hash(source/"CHECKPOINT.json"));
    }

    struct Mutation : std::runtime_error { using std::runtime_error::runtime_error; };
    Json call(const Path& out) {
        write(config,Json(request).dump());
        auto before=artifact_hash(source);
        std::string response;
        try { response=recover_field(config,out,sha); }
        catch (...) {
            if (before!=artifact_hash(source)) throw Mutation("changed refused historical source");
            throw;
        }
        if (before!=artifact_hash(source)) throw Mutation("changed accepted historical source");
        if (read_json(out/"RECOVERY.json").dump()!=response) throw Mutation("recovery ledger mismatch");
        return parse_json(response);
    }

    void reject() {
        auto out=base/"bad";
        try { call(out); }
        catch (const Mutation&) { throw; }
        catch (const std::exception&) {
            check(!fs::exists(out),"published invalid transfer");
            return;
        }
        throw std::runtime_error("accepted invalid transfer");
    }
};

void exercise() {
    Fixture f;
    const auto out=f.base/"output";
    auto result=f.call(out);
    auto values=load_array(out/"field.npy"),support=load_array(out/"observed.npy");
    check(values.shape==std::vector<Index>{2,2,3} && values.shape==support.shape,"wrong output shape");
    for (Index i=0;i<12;++i)
        check(values.data[i]==double(i%3) && support.data[i]==(i!=1),"decoded field differs");
    check(!result.at("physical_acceptance").boolean() &&
          result.at("restart").at("zero_sweep_converged").boolean(),"unexpected restart status");
    RunOptions opt;
    opt.output=f.base/"replay";
    opt.binary_sha256=f.sha;
    auto run=parse_json(scroll_solve(out/"solve.json",opt));
    check(run.at("global_converged").boolean() && run.at("sweeps").size_value()==0,
          "did not transfer seed");
    auto digest=artifact_hash(out);
    bool refused=false;
    try { f.call(out); } catch (const std::exception&) { refused=true; }
    check(refused && artifact_hash(out)==digest,"overwrote recovered output");
    for (const auto* name:{".writer.lock",".supervisor.lock"}) {
        auto fd=open((f.source/name).c_str(),O_RDONLY);
        check(fd>=0 && !flock(fd,LOCK_EX|LOCK_NB),"test lease unavailable");
        f.reject();
        close(fd);
    }
    fs::remove(f.source/".writer.lock");
    f.reject();
    write(f.source/".writer.lock","");
    f.request["run_sha256"]=word(f.sha);
    f.reject();
    f.save();
    f.request["checkpoint_sha256"]=word(f.sha);
    f.reject();
    f.progress["next_block"]=num(1);
    f.save();
    f.reject();
    f.progress["next_block"]=num(2);
    f.progress["coarse"]=Json(true);
    f.save();
    f.reject();
    f.progress.erase("coarse");
    for (const auto* key:{"coarse","order_scope"}) {
        f.identity[key]=word("partial");
        f.save();
        f.reject();
        f.identity.erase(key);
    }
    for (const auto* boundary:{"natural-constraint-offset","caller-fixed-auto-zero-gauge","unknown"}) {
        f.identity["boundary"]=word(boundary);
        f.save();
        f.reject();
    }
    f.identity["boundary"]=word("natural-zero-gauge");
    f.identity["checkpoint_codec_revision"]=num(99);
    f.save();
    f.reject();
    f.identity["checkpoint_codec_revision"]=num(1);
    f.save();
    f.call(f.base/"revision1");
    f.progress["source_receipts"]=Json(Object{});
    f.save();
    f.reject();
    auto wrong=f.receipts;
    wrong["/unavailable/target.npy#crop:0,0,0:2,2,3"]=word(f.sha);
    f.progress["source_receipts"]=Json(wrong);
    f.save();
    f.reject();
    f.progress["source_receipts"]=Json(f.receipts);
    f.run["sheet_step"]=num(2);
    f.save();
    f.reject();
    f.run["sheet_step"]=num(1);
    f.save();
    auto payloads=f.manifest.at("chunks").object();
    auto item=payloads.at("0-0-1").object();
    item["path"]=word("../old/0-0-1.gdef.npz");
    payloads["0-0-1"]=Json(item);
    f.manifest["chunks"]=Json(payloads);
    write(f.source/"CHECKPOINT.json",Json(f.manifest).dump());
    f.request["checkpoint_sha256"]=word(file_hash(f.source/"CHECKPOINT.json"));
    f.reject();
    const auto right=f.source/"0-0-1.gdef.npz";
    for (auto [offset,bits]:{std::pair{1.,240.},std::pair{0.,241.},std::pair{0.,224.}}) {
        chunk(right,true,offset,bits);
        f.save();
        f.reject();
    }
    chunk(right,true,0,240);
    f.save();
    write(right,"corrupted");
    f.reject();
    chunk(right,true,0,240);
    f.save();
    fs::rename(right,f.base/"moved");
    fs::create_symlink(f.base/"moved",right);
    write(f.config,Json(f.request).dump());
    bool rejected=false;
    try { recover_field(f.config,f.base/"link",f.sha); } catch (...) { rejected=true; }
    check(rejected && !fs::exists(f.base/"link"),"accepted linked payload");
    fs::remove(right);
    fs::rename(f.base/"moved",right);
    write(f.base/"target.npy","stale source");
    f.reject();
    f.request.erase("inputs");
    f.request["restart_solver"]=parse_json(R"({"spill_rows":true})");
    f.reject();
    f.request.erase("restart_solver");
    auto report=f.call(f.base/"field-only");
    check(!report.has("restart") && !fs::exists(f.base/"field-only/solve.json"),"inferred restart");
}

// For a stopped sweep the prior field is only a seed. Each unvisited
// first-sweep core starts at zero with the pinned observation support.
void committed_seed() {
    Fixture f;
    f.identity["order_sha256"]=word(wf::sha256(std::string(40,'\0')+little(1,8)));
    f.progress["sweep_max_update"]=num(2);
    f.progress["completed_sweeps"]=Json(Json::List{});
    f.progress["next_block"]=num(1);
    auto prefix=[&](bool reverse=false) {
        f.save();
        auto entries=f.manifest.at("chunks").object();
        entries.erase(reverse?"0-0-0":"0-0-1");
        f.manifest["chunks"]=Json(entries);
        write(f.source/"CHECKPOINT.json",Json(f.manifest).dump());
        f.request["checkpoint_sha256"]=word(file_hash(f.source/"CHECKPOINT.json"));
    };
    prefix();
    f.reject(); // No implicit repair.
    f.request["committed_seed"]=Json(true);
    f.request.erase("inputs");
    f.reject();
    f.request["inputs"]=Json(f.inputs);
    prefix(true);
    f.reject();
    f.identity["order_sha256"]=word(f.sha);
    prefix();
    f.reject();
    f.identity["order_sha256"]=word(wf::sha256(std::string(40,'\0')+little(1,8)));
    prefix();
    auto out=f.base/"partial";
    auto receipt=f.call(out);
    check(receipt.at("status").str()=="SEED_RECOVERED" &&
          receipt.at("source_sweeps").size_value()==0 && receipt.at("source_next_block").size_value()==1 &&
          receipt.at("initialized_cores").size_value()==1 && !receipt.at("source_coarse").boolean(),
          "wrong partial receipt");
    auto seed=load_array(out/"field.npy"),support=load_array(out/"observed.npy");
    for (Index i=0;i<12;++i)
        check(seed.data[i]==double(i%3==1) && support.data[i]==double(i!=1),"invalid cold-start core");
    RunOptions options;
    options.output=f.base/"new-solve";
    options.binary_sha256=f.sha;
    auto replay=parse_json(scroll_solve(out/"solve.json",options));
    check(replay.at("global_converged").boolean(),"restart from partial sweep did not converge");

    for (const auto* invalid:{R"({"chunk":1})",R"({"spill_rows":"true"})",
                              R"({"device":"cuda:0","preconditioner":"amg"})"}) {
        f.request["restart_solver"]=parse_json(invalid);
        f.reject();
    }
    f.request["restart_solver"]=parse_json(R"({"spill_rows":true,"preconditioner":"amg","workers":2})");
    auto paged=f.base/"paged";
    const auto recovered=f.call(paged);
    check(recovered.at("field_sha256").str()==receipt.at("field_sha256").str() &&
          recovered.at("restart").at("residual").number()==receipt.at("restart").at("residual").number(),
          "paging altered the zero-sweep check");
    options.output=f.base/"paged-solve";
    options.iterations=0;
    check(!parse_json(scroll_solve(paged/"solve.json",options)).at("global_converged").boolean(),
          "incomplete seed passed the zero-sweep check");
    options.iterations.reset();
    const auto solved=parse_json(scroll_solve(paged/"solve.json",options));
    check(solved.at("spill_rows").boolean() && solved.at("preconditioner").str()=="amg" &&
          solved.at("global_converged").boolean() && solved.at("lanes").array().size()==2 &&
          solved.at("chunk").size_value()==2 && solved.at("sweeps").size_value()==1 &&
          solved.dump()==scroll_solve(paged/"solve.json",options),
          "paged recovery did not preserve controls");
    f.request.erase("restart_solver");

    // A pending trilinear step is not applied twice. Names and digests
    // are checked even though the new recurrence never loads the operator.
    write(f.source/"COARSE_OPERATOR.npz","unused operator");
    auto hash=wf::sha256("unused correction");
    auto name="COARSE_CORRECTION."+hash+".npy";
    write(f.source/name,"unused correction");
    f.identity["coarse"]=parse_json(R"({"kind":"trilinear","revision":2,"factor":2,"floor":0.001,"step":"energy"})");
    f.progress["coarse_operator"]=Json(Object{{"sha256",word(wf::sha256("unused operator"))}});
    Object state{{"sweep",num(1)},{"stage",word("apply")},{"correction_sha256",word(hash)},
                 {"correction_file",word("../"+name)}};
    f.progress["coarse"]=Json(state);
    prefix();
    f.reject();
    state["correction_file"]=word(name);
    f.progress["coarse"]=Json(state);
    prefix();
    auto coarse=f.call(f.base/"coarse");
    check(coarse.at("discarded_pending_correction").boolean() &&
          coarse.at("field_sha256").str()==receipt.at("field_sha256").str(),"changed committed seed");
    write(f.source/name,"changed");
    f.reject();
    write(f.source/name,"unused correction");
    write(f.source/"COARSE_OPERATOR.npz","changed");
    f.reject();
    write(f.source/"COARSE_OPERATOR.npz","unused operator");
    f.progress["completed_sweeps"]=parse_json(R"([{"sweep":1,"cores":2,"max_core_update":2}])");
    f.progress["next_block"]=num(2);
    f.save();
    auto complete=f.call(f.base/"coarse-complete");
    check(!complete.at("discarded_pending_correction").boolean() &&
          complete.at("source_sweeps").size_value()==1,"wrong completed coarse state");

    // Later sweeps cannot synthesize missing cores.
    f.historical["execution"]=parse_json(R"({"chunk":2,"halo":2,"sweeps":2})");
    f.run["identity"]=f.identity["source_identity"]=Json(f.historical);
    f.identity["sweeps"]=state["sweep"]=num(2);
    f.progress["coarse"]=Json(state);
    f.save();
    auto upcoming=f.call(f.base/"upcoming");
    check(upcoming.at("discarded_pending_correction").boolean() &&
          upcoming.at("field_sha256").str()==complete.at("field_sha256").str(),
          "lost cores before first write of next coarse sweep");
    f.progress["next_block"]=num(1);
    f.progress["completed_sweeps"]=Json(Json::List{});
    prefix();
    f.reject();
    f.progress["completed_sweeps"]=parse_json(R"([{"sweep":1,"cores":2,"max_core_update":2}])");
    f.progress["sweep"]=num(2);
    f.progress["next_block"]=num(1);
    prefix();
    f.reject();
    f.save();
    auto later=f.call(f.base/"later");
    check(later.at("field_sha256").str()==complete.at("field_sha256").str() &&
          later.at("initialized_cores").size_value()==0,"overwrote earlier committed cores");
}

void tile() {
    Fixture f;
    auto geometry=f.historical.at("grid").object();
    for (auto key:{"frame","sheet_step","voxel_um"}) geometry[key]=f.historical.at(key);
    f.identity["source_identity"]=Json(Object{{"geometry",Json(geometry)}});
    f.identity.erase("checkpoint_codec_revision");
    f.save();
    f.request["detached_tile"]=Json(true);
    f.request.erase("run_sha256");
    f.request.erase("inputs");
    f.reject(); // A managed RUN.json is still present.
    for (auto file:{"RUN.json",".supervisor.lock",".writer.lock"}) fs::remove(f.source/file);
    auto report=f.call(f.base/"tile");
    check(!report.has("restart") && report.at("geometry").dump()==Json(geometry).dump(),
          "detached tile geometry differs");
    f.request["inputs"]=Json(f.inputs);
    f.reject();
}
} // namespace

int main() try { exercise(); committed_seed(); tile(); }
catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
