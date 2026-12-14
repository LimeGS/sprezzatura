#pragma once
#include "wf/json.hpp"
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <sys/file.h>
#include <unistd.h>

namespace wf::flow::transaction {
namespace fs=std::filesystem;
using Failure=std::runtime_error;
inline void require(bool valid,const char* reason) {
    if (!valid) throw Failure(reason);
}

inline void sync_path(const Path& path) {
    const int fd = open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
    require(fd>=0,"cannot open for synchronization");
    int synced=fsync(fd);
    int closed=close(fd);
    require(!synced && !closed,"cannot sync workflow transaction");
}

inline void save_json(const Path& path, const std::string& json) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit|std::ios::badbit);
    file << parse_json(json).dump() << '\n';
    file.close();
    sync_path(path);
}

struct Lease {
    int fd;
    Lease(const Path& path,bool reader) : fd(open(path.c_str(),O_RDONLY|O_CLOEXEC|O_DIRECTORY|O_NOFOLLOW)) {
        if (fd<0) throw Failure("cannot open workflow directory");
        if (flock(fd,(reader?LOCK_SH:LOCK_EX)|LOCK_NB)) {
            close(fd);
            throw Failure("workflow is busy");
        }
    }
    ~Lease() { close(fd); }
    Lease(const Lease&)=delete;
    Lease& operator=(const Lease&)=delete;
};

// A receipt and all payloads become visible together via a single directory
// rename. A stopped writer may leave a hidden temporary directory, never a
// partially accepted stage. Use only private local POSIX workspaces.
class Staging {
    Path path_;
public:
    explicit Staging(const Path& parent) {
        std::string name=(parent/".flow-XXXXXX").string();
        if (!::mkdtemp(name.data())) throw Failure("cannot stage workflow");
        path_=name;
    }
    ~Staging() {
        std::error_code ec;
        if (!path_.empty()) fs::remove_all(path_,ec);
    }
    Staging(const Staging&)=delete;
    Staging& operator=(const Staging&)=delete;
    const Path& path() const { return path_; }
    void publish(const Path& final_path) {
        std::vector<Path> dirs{path_};
        for (const auto& v:fs::recursive_directory_iterator(path_)) {
            require(!v.is_symlink(),"invalid staged link");
            if (v.is_directory()) dirs.push_back(v.path());
            else {
                require(v.is_regular_file(),"invalid staged file");
                sync_path(v.path());
            }
        }
        for (auto i=dirs.rbegin();i!=dirs.rend();++i) sync_path(*i);
#ifdef __linux__
        require(renameat2(AT_FDCWD,path_.c_str(),AT_FDCWD,final_path.c_str(),RENAME_NOREPLACE)==0,
                "cannot publish workflow directory without replacing existing data");
#elif defined(__APPLE__)
        require(renamex_np(path_.c_str(),final_path.c_str(),RENAME_EXCL)==0,"cannot publish workflow directory");
#else
        throw Failure("atomic no-replace directory publication unavailable");
#endif
        path_.clear();
        sync_path(final_path.parent_path());
    }
};

} // namespace wf::flow::transaction
