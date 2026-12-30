#pragma once
// Shared by the model streams (`sprezzatura fibres`, `sprezzatura winding`):
// a bounded channel between pipeline stages and the transport to one trusted
// model worker per device over a private duplex socket at the child's fd 0.
#include "arrays_detail.hpp"
#include "stream_devices.hpp"
#include "subprocess_log.hpp"
#include "unique_fd.hpp"
#include "wf/events.hpp"
#include <cstdlib>

#include <cerrno>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <fcntl.h>
#include <functional>
#include <map>
#include <mutex>
#include <poll.h>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern char** environ;

namespace wf::flow::stream {

inline Path precision_profile(Path path) {
    if (path.empty()) {
        const char* inherited = std::getenv("SPREZZATURA_NN_PRECISION_PROFILE");
        if (!inherited || !*inherited) return {};
        path = inherited;
    }
    arrays::require(path.native().find('\0') == std::string::npos && std::filesystem::is_regular_file(path) &&
                    std::filesystem::file_size(path) <= (16U << 20), "expected a precision profile file up to 16 MiB");
    return std::filesystem::absolute(path);
}

// A bounded queue. abort() wakes every waiter with an error; close() ends pops.
template<class T> class Channel {
    std::mutex guard;
    std::condition_variable space, items;
    std::deque<T> queue;
    std::size_t limit;
    bool closed = false, broken = false;
    std::string name;
public:
    Channel(std::size_t capacity, std::string what) : limit(capacity), name(std::move(what)) {}
    void push(T value) {
        std::unique_lock lock(guard);
        space.wait(lock, [&] { return queue.size() < limit || broken; });
        if (broken) throw std::runtime_error(name + " interrupted");
        queue.push_back(std::move(value));
        items.notify_one();
    }
    // Moves up to `most` items into `out`. False once closed and drained.
    bool pop(std::vector<T>& out, std::size_t most) {
        std::unique_lock lock(guard);
        items.wait(lock, [&] { return !queue.empty() || closed || broken; });
        if (broken) throw std::runtime_error(name + " interrupted");
        if (queue.empty()) return false;
        while (!queue.empty() && out.size() < most) {
            out.push_back(std::move(queue.front()));
            queue.pop_front();
        }
        space.notify_all();
        return true;
    }
    bool pop(T& out) {
        std::vector<T> one;
        if (!pop(one, 1)) return false;
        out = std::move(one.front());
        return true;
    }
    void close() {
        std::lock_guard lock(guard);
        closed = true;
        items.notify_all();
    }
    void abort() {
        std::lock_guard lock(guard);
        broken = true;
        items.notify_all();
        space.notify_all();
    }
};

using wf::flow::UniqueFd;

// The worker reports 'R' once after it has loaded and checked the weights.
// Every blocking step polls `stop` at least every 100 ms.
class Worker {
    int fd = -1;
    pid_t pid = -1;
    std::function<bool()> stop;
    std::string name;
    SubprocessLogPipe log_pipe;
protected:
    pid_t process_id() const { return pid; }
    void fail(bool ok, const char* what) const {
        if (!ok) {
            const auto detail = log_pipe.tail();
            if (!detail.empty())
                events::log_error("stream.worker", name + " " + what + " (stderr tail: " + detail + ")");
            arrays::require(false, name + " " + what);
        }
    }
public:
    Worker(std::vector<std::string> argv, std::function<bool()> interrupted, std::string what,
           bool tune = false, const Path& profile = {}, const std::string& checkpoint_sha256 = {},
           const std::map<std::string, std::string>& env_overrides = {})
        : stop(std::move(interrupted)), name(std::move(what)), log_pipe("nn.worker", true) {
        const bool override_pin = !checkpoint_sha256.empty();
        if (override_pin)
            arrays::require(checkpoint_sha256.size() == 64 &&
                            checkpoint_sha256.find_first_not_of("0123456789abcdef") == std::string::npos,
                            "invalid checkpoint SHA-256 override");
        std::vector<char*> args;
        for (auto& text : argv) args.push_back(text.data());
        args.push_back(nullptr);
        int pair[2]{-1, -1};
#ifdef SOCK_CLOEXEC
        fail(!socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair), "socket cannot open");
        UniqueFd parent(pair[0]), child(pair[1]);
#else
        fail(!socketpair(AF_UNIX, SOCK_STREAM, 0, pair), "socket cannot open");
        UniqueFd parent(pair[0]), child(pair[1]);
        // Later workers must not inherit this end, or the first never sees it close.
        fail(fcntl(parent.get(), F_SETFD, FD_CLOEXEC) == 0 && fcntl(child.get(), F_SETFD, FD_CLOEXEC) == 0,
             "socket options failed");
#endif
#ifndef MSG_NOSIGNAL
        int yes = 1;
        fail(!setsockopt(parent.get(), SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof yes), "socket options failed");
#endif
        // Set overrides only in the child, never in the embedding process.
        std::vector<char*> environment;
        std::vector<std::string> extra_env;
        std::string selected = "SPREZZATURA_NN_PRECISION_PROFILE=";
        std::string pin_entry;
        char adaptive[] = "SPREZZATURA_NN_ADAPTIVE=1";
        const bool set_adaptive = tune && !std::getenv("SPREZZATURA_NN_ADAPTIVE") &&
                                  !env_overrides.contains("SPREZZATURA_NN_ADAPTIVE");
        if (set_adaptive || !profile.empty() || override_pin || !env_overrides.empty()) {
            constexpr std::string_view pin_prefix = "SPREZZATURA_NN_CHECKPOINT_SHA256=";
            constexpr std::string_view pin_key = "SPREZZATURA_NN_CHECKPOINT_SHA256";
            constexpr std::string_view profile_key = "SPREZZATURA_NN_PRECISION_PROFILE";
            for (const auto& [k, v] : env_overrides) {
                arrays::require(!k.empty() && k.find('=') == std::string::npos &&
                                k.find('\0') == std::string::npos && v.find('\0') == std::string::npos,
                                "invalid worker environment override");
            }
            extra_env.reserve(env_overrides.size());
            for (const auto& [k, v] : env_overrides) {
                if (override_pin && k == pin_key) continue;
                if (!profile.empty() && k == profile_key) continue;
                extra_env.push_back(k + "=" + v);
            }
            for (auto p=environ; p && *p; ++p) {
                const std::string_view entry(*p);
                if (!profile.empty() && entry.starts_with(selected)) continue;
                if (override_pin && entry.starts_with(pin_prefix)) continue;
                bool overridden = false;
                for (const auto& [k, v] : env_overrides) {
                    (void)v;
                    if (entry.size() > k.size() && entry.starts_with(k) && entry[k.size()] == '=') {
                        overridden = true;
                        break;
                    }
                }
                if (overridden) continue;
                environment.push_back(*p);
            }
            for (auto& kv : extra_env) environment.push_back(kv.data());
            if (set_adaptive) environment.push_back(adaptive);
            if (!profile.empty()) {
                selected += profile.string();
                environment.push_back(selected.data());
            }
            if (override_pin) {
                pin_entry = std::string(pin_prefix) + checkpoint_sha256;
                environment.push_back(pin_entry.data());
            }
            environment.push_back(nullptr);
        }
        posix_spawn_file_actions_t actions;
        int rc = posix_spawn_file_actions_init(&actions);
        if (!rc) {
            rc = posix_spawn_file_actions_addclose(&actions, parent.get());
            if (!rc) rc = posix_spawn_file_actions_adddup2(&actions, child.get(), STDIN_FILENO);
            if (!rc) rc = posix_spawn_file_actions_addclose(&actions, child.get());
            if (!rc) rc = log_pipe.attach(actions);
            if (!rc) rc = posix_spawn(&pid, args[0], &actions, nullptr, args.data(),
                                      environment.empty() ? environ : environment.data());
            posix_spawn_file_actions_destroy(&actions);
        }
        child.reset();
        if (rc) {
            log_pipe.cancel();
            throw std::runtime_error("cannot launch " + name);
        }
        log_pipe.start();
        fd = parent.release();
        events::log_debug("stream.worker", "spawned " + name + " pid=" + std::to_string(pid));
    }
    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;
    Worker(Worker&&) = delete;
    Worker& operator=(Worker&&) = delete;
    ~Worker() {
        if (fd >= 0) close(fd);
        if (pid > 0) {
            kill(pid, SIGKILL);
            while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
        }
        log_pipe.finish();
    }
    void receive(unsigned char* data, std::size_t count) {
        for (std::size_t done = 0; done < count;) {
            if (stop()) throw std::runtime_error(name + " interrupted");
            pollfd p{fd, POLLIN, 0};
            const int rc = poll(&p, 1, 100);
            if (!rc || (rc < 0 && errno == EINTR)) continue;
            fail(rc > 0, "socket failed");
            const auto n = recv(fd, data+done, count-done, 0);
            if (n < 0 && errno == EINTR) continue;
            fail(n > 0, "failed");
            done += std::size_t(n);
        }
    }
    void transmit(const unsigned char* data, std::size_t count) {
#ifdef MSG_NOSIGNAL
        constexpr int flags = MSG_NOSIGNAL;
#else
        constexpr int flags = 0;
#endif
        for (std::size_t done = 0; done < count;) {
            if (stop()) throw std::runtime_error(name + " interrupted");
            pollfd p{fd, POLLOUT, 0};
            const int rc = poll(&p, 1, 100);
            if (!rc || (rc < 0 && errno == EINTR)) continue;
            fail(rc > 0, "socket failed");
            const auto n = send(fd, data+done, count-done, flags|MSG_DONTWAIT);
            if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            fail(n > 0, "unavailable");
            done += std::size_t(n);
        }
    }
    void ready() {
        unsigned char mark = 0;
        receive(&mark, 1);
        fail(mark == 'R', "did not start");
    }
    // Waits for the reply mark of one batch.
    void answered() {
        unsigned char mark = 0;
        receive(&mark, 1);
        fail(mark == 'Y', "rejected a batch");
    }
    // A request head: 'B' and a little-endian uint32 count.
    void request(std::size_t count) {
        const auto n = std::uint32_t(count);
        const unsigned char head[5]{'B', (unsigned char)n, (unsigned char)(n >> 8),
                                    (unsigned char)(n >> 16), (unsigned char)(n >> 24)};
        transmit(head, 5);
    }
    void finish() {
        close(fd);
        fd = -1;
        int status = 0;
        for (int i = 0; i < 600; ++i) {
            const auto child = waitpid(pid, &status, WNOHANG);
            if (child == pid) {
                pid = -1;
                log_pipe.finish();
                const bool ok = WIFEXITED(status) && !WEXITSTATUS(status);
                if (!ok) {
                    const std::string detail = WIFEXITED(status)
                        ? ("exit_code=" + std::to_string(WEXITSTATUS(status)))
                        : (WIFSIGNALED(status) ? ("signal=" + std::to_string(WTERMSIG(status))) : "abnormal exit");
                    events::log_error("stream.worker", name + " failed on shutdown: " + detail);
                }
                fail(ok, "failed on shutdown");
                return;
            }
            fail(child == 0 || errno == EINTR, "cannot be reaped");
            usleep(50000);
        }
        throw std::runtime_error(name + " shutdown timeout");
    }
};

} // namespace wf::flow::stream
