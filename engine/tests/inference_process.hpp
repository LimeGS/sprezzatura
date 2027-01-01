#pragma once

#include <openssl/evp.h>
#include <array>
#include <bit>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __linux__
#include <dlfcn.h>
#include <linux/seccomp.h>
#include <poll.h>
#endif

namespace inference {
namespace fs = std::filesystem;
using Path = fs::path;
using Bytes = std::string;
using Args = std::vector<std::string>;

inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

struct Workspace {
    Path original = fs::current_path(), root;
    Workspace() {
        auto pattern = (fs::absolute(fs::temp_directory_path()) / "native-inference-XXXXXX").string();
        require(::mkdtemp(pattern.data()), "cannot create private workspace");
        root = pattern;
        fs::current_path(root);
    }
    ~Workspace() {
        std::error_code ec;
        fs::current_path(original, ec);
        fs::remove_all(root, ec);
    }
};

inline void write_file(const Path& file, const Bytes& data) {
    std::ofstream out(file, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << data;
    out.close();
}

inline Bytes read_file(const Path& file) {
    Bytes data(fs::file_size(file), '\0');
    std::ifstream in(file, std::ios::binary);
    require(bool(in.read(data.data(), std::streamsize(data.size()))), "cannot read " + file.string());
    return data;
}

inline std::string digest(const Path& file) {
    const auto data = read_file(file);
    std::array<unsigned char, 32> hash{};
    unsigned count = 0;
    require(EVP_Digest(data.data(), data.size(), hash.data(), &count, EVP_sha256(), nullptr) == 1 &&
            count == hash.size(), "SHA-256");
    constexpr char hex[] = "0123456789abcdef";
    std::string result;
    result.reserve(64);
    for (auto b : hash) {
        result += hex[b >> 4];
        result += hex[b & 15];
    }
    return result;
}

static_assert(std::endian::native == std::endian::little);

template<class T> T sample(std::string_view data, std::size_t offset) {
    T value;
    require(offset <= data.size() && sizeof(T) <= data.size() - offset, "truncated binary record");
    std::memcpy(&value, data.data() + offset, sizeof value);
    return value;
}

template<class T> Bytes pack(T value) {
    return Bytes(reinterpret_cast<const char*>(&value), sizeof value);
}

#ifdef __linux__
inline int isolate() {
    const rlimit limit{0, 0};
    require(::setrlimit(RLIMIT_CORE, &limit) == 0, "cannot disable core dumps");
    // SDK-055 uses the same runtime library as the original guard, without development headers.
    auto* lib = ::dlopen("libseccomp.so.2", RTLD_NOW | RTLD_LOCAL);
    require(lib, "cannot load libseccomp.so.2");
    auto init = reinterpret_cast<void*(*)(uint32_t)>(::dlsym(lib, "seccomp_init"));
    auto resolve = reinterpret_cast<int(*)(const char*)>(::dlsym(lib, "seccomp_syscall_resolve_name"));
    auto add = reinterpret_cast<int(*)(void*, uint32_t, int, unsigned, ...)>(::dlsym(lib, "seccomp_rule_add"));
    auto load = reinterpret_cast<int(*)(void*)>(::dlsym(lib, "seccomp_load"));
    auto listener = reinterpret_cast<int(*)(void*)>(::dlsym(lib, "seccomp_notify_fd"));
    auto release = reinterpret_cast<void(*)(void*)>(::dlsym(lib, "seccomp_release"));
    require(init && resolve && add && load && listener && release, "SDK-055 requires seccomp user notification");
    auto* context = init(SECCOMP_RET_ALLOW);
    require(context, "cannot initialize seccomp");
    for (const char* name : {"connect", "socket"}) {
        const auto nr = resolve(name);
        require(nr >= 0 && !add(context, SECCOMP_RET_USER_NOTIF, nr, 0), std::string("cannot deny ") + name);
    }
    require(!load(context), "cannot install offline filter");
    const int fd = listener(context);
    require(fd >= 0, "missing seccomp listener");
    release(context);
    ::dlclose(lib);
    return fd;
}

// Only the unfiltered supervisor holds the listener. POLLHUP means that the last
// filtered task has exited, even if the worker detached or reaped its own helpers.
inline bool offline(auto action) {
    int pair[2];
    require(!::socketpair(AF_UNIX, SOCK_STREAM, 0, pair), "cannot create supervisor channel");
    char byte = 0;
    iovec payload{&byte, 1};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
    msghdr message{};
    message.msg_iov = &payload;
    message.msg_iovlen = 1;
    message.msg_control = control;
    message.msg_controllen = sizeof control;
    const auto pid = ::fork();
    require(pid >= 0, "cannot start offline test");
    if (!pid) {
        ::close(pair[0]);
        try {
            const int fd = isolate();
            auto* header = CMSG_FIRSTHDR(&message);
            header->cmsg_level = SOL_SOCKET;
            header->cmsg_type = SCM_RIGHTS;
            header->cmsg_len = CMSG_LEN(sizeof fd);
            std::memcpy(CMSG_DATA(header), &fd, sizeof fd);
            require(::sendmsg(pair[1], &message, MSG_NOSIGNAL) == 1, "cannot send seccomp listener");
            ::close(fd);
            ::close(pair[1]);
            action();
            ::_exit(0);
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n';
            ::_exit(1);
        }
    }
    ::close(pair[1]);
    const auto received = ::recvmsg(pair[0], &message, 0);
    ::close(pair[0]);
    auto* header = CMSG_FIRSTHDR(&message);
    int fd = -1;
    if (received == 1 && header && header->cmsg_level == SOL_SOCKET && header->cmsg_type == SCM_RIGHTS &&
        header->cmsg_len == CMSG_LEN(sizeof fd)) std::memcpy(&fd, CMSG_DATA(header), sizeof fd);
    pollfd event{fd, POLLIN, 0};
    // Bound the wait if a worker leaves a filtered helper behind.
    const int ready = fd < 0 ? -1 : ::poll(&event, 1, 300000);
    // Never resume a forbidden syscall. Closing the last listener denies it with ENOSYS.
    if (fd >= 0) ::close(fd);
    int status;
    require(::waitpid(pid, &status, 0) == pid && WIFEXITED(status) && !WEXITSTATUS(status),
            "offline test failed");
    require(ready == 1 && (event.revents & (POLLIN | POLLHUP)) && !(event.revents & (POLLERR | POLLNVAL)),
            "invalid seccomp supervision");
    return !(event.revents & POLLIN);
}
#endif

struct Child {
    pid_t pid;
    std::string command;

    Child(Args args, const std::string& pin, const Path& cwd, int stream = -1, int host = -1) {
        command = args.at(0) + " " + args.at(1);
        std::vector<char*> argv;
        for (auto& arg : args) argv.push_back(arg.data());
        argv.push_back(nullptr);
        char path[] = "PATH=/nonexistent";
        std::string checksum = "SPREZZATURA_NN_CHECKPOINT_SHA256=" + pin;
        char* env[] = {path, pin.empty() ? nullptr : checksum.data(), nullptr};
        pid = ::fork();
        require(pid >= 0, "cannot start " + command);
        if (!pid) {
            if (host >= 0) ::close(host);
            const int input = stream >= 0 ? stream : ::open("stdin", O_RDONLY);
            const int output = ::open("stdout", O_WRONLY | O_CREAT | O_TRUNC, 0600);
            const int error = ::open("stderr", O_WRONLY | O_CREAT | O_TRUNC, 0600);
            if (::dup2(input, 0) < 0 || ::dup2(output, 1) < 0 || ::dup2(error, 2) < 0 ||
                ::chdir(cwd.c_str()) || ::setpgid(0, 0)) ::_exit(126);
            for (int fd : {input, output, error}) if (fd > 2) ::close(fd);
            ::execve(argv[0], argv.data(), env);
            ::_exit(127);
        }
    }

    Child(const Child&) = delete;
    ~Child() {
        if (pid > 0) {
            ::kill(-pid, SIGKILL);
            ::kill(pid, SIGKILL);
            ::waitpid(pid, nullptr, 0);
        }
    }

    void finish(unsigned seconds, const std::string& rejection = {}) {
        struct sigaction action{};
        action.sa_handler = [](int) {};
        require(::sigaction(SIGALRM, &action, nullptr) == 0, "cannot set timeout");
        ::alarm(seconds);
        int status;
        const auto result = ::waitpid(pid, &status, 0);
        ::alarm(0);
        require(result == pid, command + " timed out or interrupted");
        pid = -1;
        check_exit(status, command, rejection);
    }

    static void check_exit(int status, const std::string& command, const std::string& rejection) {
        const auto error = read_file("stderr");
        require(WIFEXITED(status), command + " terminated by signal: " + error);
        if (rejection.empty()) require(!WEXITSTATUS(status), command + " failed: " + error);
        else require(WEXITSTATUS(status) && error.find(rejection) != Bytes::npos,
                     command + " expected rejection: " + rejection + "; got: " + error);
    }
};

#ifdef __linux__
inline void check_supervisor() {
    for (bool connect : {false, true}) {
        const bool clean = offline([&] {
            const auto worker = ::fork();
            require(worker >= 0, "cannot launch stand-in worker");
            if (!worker) {
                const auto helper = ::fork();
                if (!helper) {
                    if (connect) ::connect(-1, nullptr, 0);
                    else ::socket(AF_INET, SOCK_STREAM, 0);
                    ::_exit(0);
                }
                // The worker deliberately ignores its helper's failure.
                if (helper < 0 || ::waitpid(helper, nullptr, 0) != helper) ::_exit(2);
                write_file("stderr", "cannot open the file\n");
                ::_exit(1);
            }
            int status;
            require(::waitpid(worker, &status, 0) == worker, "cannot wait for stand-in worker");
            Child::check_exit(status, "stand-in worker", "cannot open the file");
        });
        require(!clean, "SDK-055 accepted a nested network attempt");
    }
}
#endif

inline Bytes run(const Args& args, const std::string& pin = {}, const Bytes& input = {},
                 unsigned timeout = 120, const std::string& rejection = {}, const Path& cwd = ".") {
    write_file("stdin", input);
    Child(args, pin, cwd).finish(timeout, rejection);
    return read_file("stdout");
}
} // namespace inference
