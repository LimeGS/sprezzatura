#include "worker_queue.hpp"
#include "worker.hpp"
#include "safe_io.hpp"
#include "wf/pipeline.hpp"
#include "wf/stream_verify.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <chrono>
#include <optional>
#include <sys/stat.h>
#include <thread>

namespace wf::flow {
namespace {
namespace fs=std::filesystem;
using Outcome=std::pair<std::string,int>;
using Object=Json::Object;
using transaction::require;
using transaction::sync_path;

bool present(const Path& path) {
    return fs::exists(fs::symlink_status(path));
}

Path absolute_clean(const Path& path) {
    require(!path.empty() && path.native().find('\0')==std::string::npos &&
            std::find(path.begin(),path.end(),"..")==path.end(),"queue: invalid path");
    auto result=fs::absolute(path).lexically_normal();
    if (!result.has_filename()) result=result.parent_path();
    return result;
}

void private_directory(const Path& path, bool create=false) {
    if (create && mkdir(path.c_str(),0700)!=0 && errno!=EEXIST)
        throw std::runtime_error("queue: cannot create private directory");
    struct stat st{};
    require(lstat(path.c_str(),&st)==0 && S_ISDIR(st.st_mode) && st.st_uid==geteuid() &&
            (st.st_mode&07777)==0700,"queue: expected an owned 0700 directory");
    if (create) sync_path(path.parent_path());
}

void private_file(const Path& path) {
    struct stat st{};
    require(lstat(path.c_str(),&st)==0 && S_ISREG(st.st_mode) && st.st_nlink==1 &&
            st.st_uid==geteuid() && (st.st_mode&07777)==0600,
            "queue: expected an owned 0600 regular file without links");
}

void write_record(const Path& file,const std::string& record) {
    // Staging::publish syncs all files before publishing the directory.
    std::string payload;
    payload.reserve(record.size()+1);
    payload.append(record);
    payload.push_back('\n');
    safe_io::write_new_file_confined(file.parent_path(),file.filename().string(),payload,0600,false);
}

bool valid_id(const std::string& name,const std::string& id) {
    return name==id+".json" && !id.empty() && id.size()<=128 && id.find_first_not_of(
        "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_.-")==std::string::npos;
}

// Names that fail the ID rule are returned in invalid when the caller can
// quarantine them. Otherwise they are a queue integrity error.
std::vector<std::string> pending(const Path& directory,std::vector<std::string>* invalid=nullptr) {
    std::vector<std::string> ids;
    for (const auto& item : fs::directory_iterator(directory)) {
        const auto name=item.path().filename().string();
        if (name.starts_with('.')) continue; // Producer still staging.
        const auto id=item.path().stem().string();
        if (!valid_id(name,id)) {
            require(invalid!=nullptr,"queue: invalid assignment filename");
            invalid->push_back(name);
            continue;
        }
        ids.push_back(id);
    }
    std::sort(ids.begin(),ids.end());
    if (invalid) std::sort(invalid->begin(),invalid->end());
    return ids;
}

Object event(const std::string& id,const std::string& digest,const std::string& status) {
    return {{"schema",Json(std::string("sprezzatura-queue-event-v1"))},
            {"attempt_id",Json(id)},{"assignment_sha256",Json(digest)},{"status",Json(status)}};
}

std::string completed_status(int code) {
    require(code==0 || code==3 || code==4,"queue: invalid completion code");
    return code==0 ? "SUCCEEDED" : code==3 ? "PAUSED" : "AUDIT_FAILED";
}

// Move one unusable inbox entry aside with its reason, so a single bad
// file cannot stop the consumer. The entry itself is moved, never followed.
std::string printable(std::string text,std::size_t limit) {
    if (text.size()>limit) text.resize(limit);
    for (char& c : text) if (c<' ' || c>'~') c='?';
    return text;
}

Outcome reject(const Path& queue,const std::string& name,const std::string& reason) {
    const auto rejected=queue/"rejected";
    std::string base;
    const auto stem=name.ends_with(".json") ? name.substr(0,name.size()-5) : name;
    for (char c : stem.substr(0,96))
        base+=std::isalnum(static_cast<unsigned char>(c)) || c=='_' || c=='-' ? c : '_';
    if (base.empty()) base="entry";
    const auto source=queue/"inbox"/name;
    Object record{{"schema",Json(std::string("sprezzatura-queue-event-v1"))},
                  {"entry",Json(printable(name,256))},{"status",Json(std::string("REJECTED"))},
                  {"exit_code",Json(Json::Number{"6"})},{"error",Json(printable(reason,1024))}};
    const auto dump=Json(std::move(record)).dump();
    Path target;
    for (int n=0;;++n) {
        target=rejected/(n ? base+"-"+std::to_string(n) : base);
        if (!present(target)) break;
        require(n<100000,"queue: too many rejected entries with one name");
    }
    {
        transaction::Staging stage(rejected);
        write_record(stage.path()/"event.json",dump);
        stage.publish(target);
    }
    // Move the entry after the record. A loss in between leaves the entry in
    // the inbox, where the next poll rejects it again.
#ifdef __linux__
    require(renameat2(AT_FDCWD,source.c_str(),AT_FDCWD,(target/"entry").c_str(),RENAME_NOREPLACE)==0,
            "queue: cannot move rejected entry");
#elif defined(__APPLE__)
    require(renamex_np(source.c_str(),(target/"entry").c_str(),RENAME_EXCL)==0,
            "queue: cannot move rejected entry");
#else
    throw std::runtime_error("queue: atomic no-replace rename unavailable");
#endif
    sync_path(target);
    sync_path(source.parent_path());
    return {dump,6};
}

struct Attempt {
    Path file,claimed,events,results;
    std::string id,digest;

    Attempt(const Path& queue,const std::string& name,bool recover)
        : file(queue/"inbox"/(name+".json")),claimed(queue/"claimed"/(name+".json")),
          events(queue/"events"/name),results(queue/"results"/name),id(name) {
        if (!recover)
            require(!present(claimed) && !present(events) && !present(results),
                    "queue: duplicate attempt ID, inspect inbox");
        const auto& source=recover ? claimed : file;
        private_file(source);
        require(fs::file_size(source)<=1048576,"queue: assignment exceeds one MiB");
        digest=file_hash(source);
    }

    void claim() const {
        sync_path(file);
#ifdef __linux__
        require(renameat2(AT_FDCWD,file.c_str(),AT_FDCWD,claimed.c_str(),RENAME_NOREPLACE)==0,
                "queue: cannot claim without overwriting");
#elif defined(__APPLE__)
        require(renamex_np(file.c_str(),claimed.c_str(),RENAME_EXCL)==0,"queue: cannot claim");
#else
        throw std::runtime_error("queue: atomic no-replace rename unavailable");
#endif
        sync_path(claimed.parent_path());
        sync_path(file.parent_path());
        require(file_hash(claimed)==digest,"queue: assignment changed during claim");
        publish_claim("CLAIMED");
    }

    void publish_claim(const std::string& state) const {
        transaction::Staging stage(events.parent_path());
        write_record(stage.path()/"event.json",Json(event(id,digest,state)).dump());
        stage.publish(events);
    }

    Json checked_event(const Path& directory) const {
        private_directory(directory);
        private_file(directory/"event.json");
        const auto log=read_json(directory/"event.json");
        require(log.at("schema").str()=="sprezzatura-queue-event-v1" &&
                log.at("attempt_id").str()==id && log.at("assignment_sha256").str()==digest,
                "queue: invalid event or changed claim");
        return log;
    }

    // An interrupted operation may already have changed a workspace. A new
    // identity and explicit supervisor reconciliation are required to retry.
    bool finished() const {
        if (!present(events)) {
            require(!present(results),"queue: missing claim event");
            publish_claim("RECOVERED");
        }
        const auto origin=checked_event(events).at("status").str();
        require(origin=="CLAIMED" || origin=="RECOVERED","queue: invalid claim event");
        if (!present(results)) return false;
        const auto final=checked_event(results);
        const auto path=results/"result.json";
        private_file(path);
        require(file_hash(path)==final.at("result_sha256").str(),"queue: changed result");
        const auto record=read_json(path);
        const auto code=final.at("exit_code").integer();
        const auto& status=final.at("status").str();
        require(record.at("attempt_id").str()==id && record.at("assignment_sha256").str()==digest,
                "queue: result identity mismatch");
        if (code==1 || code==5) {
            require(record.at("schema").str()=="sprezzatura-queue-event-v1" &&
                    status==(code==1 ? "FAILED" : "RECONCILIATION_REQUIRED") &&
                    status==record.at("status").str() && record.at("error").is_string(),
                    "queue: invalid failure event");
        } else {
            require(record.at("schema").str()=="sprezzatura-completion-v1" &&
                    record.at("exit_code").integer()==code &&
                    (code==0 || code==3 || code==4) && completed_status(static_cast<int>(code))==status,
                    "queue: event and result disagree");
        }
        return true;
    }

    Outcome publish(const std::string& status,int code,std::string result) const {
        transaction::Staging stage(results.parent_path());
        write_record(stage.path()/"result.json",result);
        auto log=event(id,digest,status);
        log["exit_code"]=Json(Json::Number{std::to_string(code)});
        log["result_sha256"]=Json(file_hash(stage.path()/"result.json"));
        const auto record=Json(std::move(log)).dump();
        write_record(stage.path()/"event.json",record);
        stage.publish(results);
        return {record,code};
    }

    Outcome failure(const std::string& status,int code,std::string message,bool refused=false) const {
        message=printable(std::move(message),1024);
        auto error=event(id,digest,status);
        if (refused) error["verification_refused"]=Json(true);
        error["error"]=Json(std::move(message));
        return publish(status,code,Json(std::move(error)).dump());
    }

    Outcome run(const Path& root,const Path& queue,const std::string& binary,
                const std::function<bool()>& stop,const Json& policy) const {
        Outcome result;
        try {
            const auto job=read_json(claimed);
            require(job.at("attempt_id").str()==id,"queue: ID must match filename");
            const auto workspace=absolute_clean(root/job.at("workspace").str());
            const auto relative=workspace.lexically_relative(root);
            require(!relative.empty() && *relative.begin()!=".." && workspace!=root &&
                    *relative.begin()!=queue.filename(),"queue: choose a workspace outside queue");
            result=workflow_worker(root,claimed,binary,stop,&policy);
        } catch (const VerificationRefused& error) {
            return failure("FAILED",1,error.what(),true);
        } catch (const std::exception& error) {
            return failure("FAILED",1,error.what());
        }
        const auto code=result.second;
        return publish(completed_status(code),code,std::move(result.first));
    }
};

} // namespace

Outcome workflow_queue(const Path& root_arg,const Path& queue_arg,bool once,
                       const std::string& binary,const std::function<bool()>& stop) {
    const auto root=absolute_clean(root_arg);
    require(root!=root.root_path() && fs::canonical(root)==root,"queue: choose a dedicated local root");
    private_directory(root);
    const auto queue=absolute_clean(root/queue_arg);
    require(!queue_arg.empty() && queue.parent_path()==root,"queue: expected a direct child of root");
    private_directory(queue,true);
    transaction::Lease owner(queue,false);
    for (const auto& name : {"inbox","claimed","events","results","rejected"}) private_directory(queue/name,true);
    // Publish the identity under the consumer lease, before accepting work.
    const auto cuda=queue_cuda_probe(root);
    const auto surface_cuda=queue_surface_cuda_probe(root);
    const auto policy=queue_policy(root);
    const auto identity=Json(Object{
        {"schema",Json(std::string("sprezzatura-queue-runtime-v1"))},
        {"binary_sha256",Json(binary)},
        {"catalogue_sha256",Json(std::string(WF_CATALOGUE_SHA256))},
        {"online_fetch_compiled",Json(bool(WF_ONLINE_FETCH))},
        {"policy",policy},
        {"cuda_probe_sha256",cuda.empty() ? Json() : Json(cuda)},
        {"surface_cuda_probe_sha256",surface_cuda.empty() ? Json() : Json(surface_cuda)}
    });
    {
        transaction::Staging stage(queue);
        write_record(stage.path()/"runtime.json",identity.dump());
        sync_path(stage.path()/"runtime.json");
        fs::rename(stage.path()/"runtime.json",queue/"runtime.json");
        sync_path(queue);
    }
    auto stopping=[&]{ return (stop && stop()) || present(queue/"STOP"); };
    if (stopping()) return {R"({"status":"STOPPED"})",0};
    const auto ids_claimed=pending(queue/"claimed");
    for (const auto& name : {"events","results"}) {
        for (const auto& entry:fs::directory_iterator(queue/name)) {
            const auto id=entry.path().filename().string();
            if (id.starts_with('.')) continue;
            require(std::binary_search(ids_claimed.begin(),ids_claimed.end(),id),
                    "queue: orphan event or result");
        }
    }
    for (const auto& id : ids_claimed) {
        if (stopping()) return {R"({"status":"STOPPED"})",0};
        const Attempt attempt(queue,id,true);
        if (attempt.finished()) continue;
        auto result=attempt.failure("RECONCILIATION_REQUIRED",5,
            "Interrupted claim. Inspect the workspace and manifest before issuing a new attempt ID.");
        if (once) return result;
    }
    while (!stopping()) {
        std::vector<std::string> invalid;
        const auto ids=pending(queue/"inbox",&invalid);
        for (const auto& name : invalid) {
            auto result=reject(queue,name,"queue: invalid assignment filename");
            if (once) return result;
        }
        if (ids.empty()) {
            if (once) return {R"({"status":"IDLE"})",0};
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            continue;
        }
        for (const auto& id : ids) {
            if (stopping()) return {R"({"status":"STOPPED"})",0};
            std::optional<Attempt> checked;
            try {
                checked.emplace(queue,id,false);
            } catch (const std::exception& error) {
                // A linked, shared, oversized or duplicate entry never
                // reaches claimed/. Earlier records stay untouched.
                auto result=reject(queue,id+".json",error.what());
                if (once) return result;
                continue;
            }
            const auto& attempt=*checked;
            attempt.claim();
            auto result=attempt.run(root,queue,binary,stopping,policy);
            if (once) return result;
        }
    }
    return {R"({"status":"STOPPED"})",0};
}
} // namespace wf::flow
