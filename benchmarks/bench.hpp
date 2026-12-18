#pragma once

#include <nlohmann/json.hpp>
#include <openssl/evp.h>

#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>

#include <fcntl.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>

namespace bench {
namespace fs = std::filesystem;
using Path = fs::path;
using Json = nlohmann::json;
using Strings = std::vector<std::string>;
using Clock = std::chrono::steady_clock;

inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

inline void mkdir_new(const Path& path) {
    require(fs::create_directory(path), "directory already exists: " + path.string());
}

inline std::string read(const Path& path) {
    std::ifstream in(path, std::ios::binary);
    require(in.good(), "cannot read " + path.string());
    return {std::istreambuf_iterator<char>(in), {}};
}

inline Json load(const Path& path) {
    std::ifstream in(path);
    require(in.good(), "cannot read " + path.string());
    auto value = Json::parse(in);
    require(value.is_object(), "expected JSON object: " + path.string());
    return value;
}

inline std::string sha256(std::istream& in) {
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(ctx && EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr), "SHA-256 init");
    char buf[65536];
    while (in.read(buf, sizeof buf) || in.gcount())
        require(EVP_DigestUpdate(ctx.get(), buf, in.gcount()), "SHA-256 update");
    unsigned char hash[32];
    require(in.eof() && !in.bad() && EVP_DigestFinal_ex(ctx.get(), hash, nullptr), "SHA-256 read");
    std::ostringstream hex;
    for (unsigned c : hash) hex << std::hex << std::setfill('0') << std::setw(2) << c;
    return hex.str();
}

inline std::string digest(const Path& path) {
    std::ifstream source(path, std::ios::binary);
    require(source.good(), "cannot hash " + path.string());
    return sha256(source);
}

inline bool hex_digest(const std::string& s) {
    return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
}

struct File {
    int fd;
    explicit File(const Path& path, int mode = 0644)
        : fd(open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, mode)) {
        require(fd >= 0, "cannot create " + path.string());
    }
    File(const File&) = delete;
    ~File() { close(fd); }
};

inline void write_new(const Path& path, std::string_view bytes, int mode = 0644) {
    File file(path, mode);
    while (!bytes.empty()) {
        auto count = write(file.fd, bytes.data(), bytes.size());
        if (count < 0 && errno == EINTR) continue;
        require(count > 0, "cannot write " + path.string());
        bytes.remove_prefix(count);
    }
    require(fsync(file.fd) == 0, "cannot sync " + path.string());
}

inline void publish(const Path& path, const Json& data) {
    write_new(path, data.dump(-1, ' ', true) + "\n", 0444);
}

inline auto elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

struct Process {
    int code;
    int64_t ns;
    long peak;
    bool expired;
};

inline std::vector<char*> pointers(const Strings& values) {
    std::vector<char*> result;
    for (auto& value : values) {
        require(value.find('\0') == std::string::npos, "embedded null");
        result.push_back(const_cast<char*>(value.c_str()));
    }
    result.push_back(nullptr);
    return result;
}

// The blocking wait owns the child. A watchdog kills its process group on timeout.
inline Process execute(const Strings& command, const Path& cwd, int out, int err,
                       int timeout = 0, const Strings& env = {}, rlim_t limit = 0) {
    auto args = pointers(command), vars = pointers(env);
    std::mutex mutex;
    std::condition_variable done;
    bool finished = false, expired = false;
    std::thread timer;
    auto start = Clock::now();
    pid_t pid = fork();
    if (pid == 0) {
        struct rlimit cap{limit, limit};
        int input = open("/dev/null", O_RDONLY);
        if (setsid() < 0 || chdir(cwd.c_str()) || dup2(input, 0) < 0 ||
            dup2(out, 1) < 0 || dup2(err, 2) < 0 || (limit && setrlimit(RLIMIT_AS, &cap)))
            _exit(127);
        if (input > 2) close(input);
        if (env.empty()) execvp(args[0], args.data());
        else execve(args[0], args.data(), vars.data());
        _exit(127);
    }
    require(pid > 0, "fork failed");
    if (timeout) {
        timer = std::thread([&] {
            std::unique_lock lock(mutex);
            if (!done.wait_for(lock, std::chrono::seconds(timeout), [&] { return finished; })) {
                expired = true;
                kill(-pid, SIGKILL);
            }
        });
    }
    int status = 0;
    struct rusage usage{};
    pid_t child;
    do child = wait4(pid, &status, 0, &usage); while (child < 0 && errno == EINTR);
    auto ns = elapsed(start);
    if (timer.joinable()) {
        {
            std::lock_guard lock(mutex);
            finished = true;
        }
        done.notify_one();
        timer.join();
    }
    require(child == pid, "wait4 failed");
    return {WIFEXITED(status) ? WEXITSTATUS(status) : -WTERMSIG(status), ns, usage.ru_maxrss, expired};
}

inline Json timed(const Strings& command, const Path& folder, const std::string& name,
                  int timeout, const Strings& env = {}) {
    File out(folder / (name + ".stdout")), err(folder / (name + ".stderr"));
    auto p = execute(command, folder, out.fd, err.fd, timeout, env);
    return {{"command", command}, {"returncode", p.code}, {"elapsed_ns", p.ns}, {"timeout", p.expired}};
}

inline utsname system_info() {
    utsname info{};
    require(uname(&info) == 0, "uname failed");
    return info;
}

inline std::string platform() {
    auto info = system_info();
    return std::string(info.sysname) + "-" + info.release + "-" + info.machine;
}

inline int fail(const std::exception& e) {
    std::cerr << Json{{"status", "FAIL"}, {"error", e.what()}} << '\n';
    return 1;
}
} // namespace bench
