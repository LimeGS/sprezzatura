#pragma once
// Synchronous POSIX subprocess runner with O_CLOEXEC non-blocking pipe capture,
// optional live line streaming to wf::flow::events, and EINTR-safe SIGTERM->SIGKILL cancellation.

#include "unique_fd.hpp"
#include "wf/events.hpp"

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <fcntl.h>
#include <functional>
#include <poll.h>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern char** environ;

namespace wf::flow {

enum class SubprocessCaptureMode {
    Head,
    RollingTail,
};

struct SubprocessExecOptions {
    std::function<bool()> stop;
    std::string error_prefix = "subprocess";
    std::size_t max_capture_bytes = 1024ULL * 1024ULL;
    SubprocessCaptureMode capture_mode = SubprocessCaptureMode::Head;
    std::string stream_log_component;
};

struct SubprocessResult {
    std::string output;
    int exit_code = -1;
    bool cancelled = false;
};

inline SubprocessResult run_subprocess_capture(const Path& exe,
                                               const std::vector<std::string>& args,
                                               const SubprocessExecOptions& options = {}) {
    int raw_pipe[2]{-1, -1};
#if defined(__linux__)
    if (::pipe2(raw_pipe, O_CLOEXEC) != 0) {
        throw std::runtime_error(options.error_prefix + ": pipe2() failed");
    }
#else
    if (::pipe(raw_pipe) != 0) {
        throw std::runtime_error(options.error_prefix + ": pipe() failed");
    }
    (void)::fcntl(raw_pipe[0], F_SETFD, FD_CLOEXEC);
    (void)::fcntl(raw_pipe[1], F_SETFD, FD_CLOEXEC);
#endif
    UniqueFd read_fd(raw_pipe[0]);
    UniqueFd write_fd(raw_pipe[1]);
    const int flags = ::fcntl(read_fd.get(), F_GETFL, 0);
    if (flags >= 0) (void)::fcntl(read_fd.get(), F_SETFL, flags | O_NONBLOCK);

    std::string exe_s = exe.string();
    std::vector<std::string> owned;
    owned.reserve(args.size() + 1);
    owned.push_back(exe_s);
    for (const auto& a : args) owned.push_back(a);
    std::vector<char*> argv;
    argv.reserve(owned.size() + 1);
    for (auto& s : owned) argv.push_back(s.data());
    argv.push_back(nullptr);

    posix_spawn_file_actions_t actions;
    int rc = ::posix_spawn_file_actions_init(&actions);
    if (rc != 0) {
        throw std::runtime_error(options.error_prefix + ": posix_spawn_file_actions_init() failed");
    }
    pid_t pid = -1;
    if (!rc && write_fd.get() != STDOUT_FILENO) {
        rc = ::posix_spawn_file_actions_adddup2(&actions, write_fd.get(), STDOUT_FILENO);
    }
    if (!rc && write_fd.get() != STDERR_FILENO) {
        rc = ::posix_spawn_file_actions_adddup2(&actions, write_fd.get(), STDERR_FILENO);
    }
    if (!rc && write_fd.get() != STDOUT_FILENO && write_fd.get() != STDERR_FILENO) {
        rc = ::posix_spawn_file_actions_addclose(&actions, write_fd.get());
    }
    if (!rc && read_fd.get() != STDIN_FILENO) {
        rc = ::posix_spawn_file_actions_addclose(&actions, read_fd.get());
    }
    if (!rc) {
        rc = ::posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    }
    if (!rc) {
        rc = ::posix_spawn(&pid, exe_s.c_str(), &actions, nullptr, argv.data(), environ);
    }
    ::posix_spawn_file_actions_destroy(&actions);
    write_fd.reset();
    if (rc != 0) {
        throw std::runtime_error(options.error_prefix + ": posix_spawn() failed for " + exe_s);
    }

    SubprocessResult res;
    const bool stream_lines = !options.stream_log_component.empty();
    std::string pending;
    char buf[4096];
    bool eof = false;

    const auto flush_lines = [&](bool final_chunk) {
        if (!stream_lines) return;
        std::size_t pos = 0;
        while (pos < pending.size()) {
            const std::size_t nl = pending.find('\n', pos);
            if (nl == std::string::npos) break;
            if (nl > pos) {
                events::log_subprocess_line(options.stream_log_component,
                                            std::string_view(pending).substr(pos, nl - pos), false);
            }
            pos = nl + 1;
        }
        if (pos > 0) pending.erase(0, pos);
        if (final_chunk && !pending.empty()) {
            events::log_subprocess_line(options.stream_log_component, pending, false);
            pending.clear();
        }
    };

    while (!eof) {
        if (options.stop && options.stop()) {
            res.cancelled = true;
            (void)::kill(pid, SIGTERM);
            for (int i = 0; i < 10; ++i) {
                int st = 0;
                pid_t w = -1;
                do {
                    w = ::waitpid(pid, &st, WNOHANG);
                } while (w < 0 && errno == EINTR);
                if (w == pid || w < 0) {
                    pid = -1;
                    break;
                }
                ::poll(nullptr, 0, 20);
            }
            if (pid > 0) {
                (void)::kill(pid, SIGKILL);
                while (::waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
                pid = -1;
            }
            break;
        }
        pollfd pfd{read_fd.get(), POLLIN, 0};
        const int prc = ::poll(&pfd, 1, 100);
        if (prc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (prc == 0) continue;
        for (;;) {
            const ssize_t n = ::read(read_fd.get(), buf, sizeof buf);
            if (n > 0) {
                const auto count = static_cast<std::size_t>(n);
                if (stream_lines) {
                    pending.append(buf, count);
                    flush_lines(false);
                }
                if (options.max_capture_bytes > 0) {
                    if (options.capture_mode == SubprocessCaptureMode::Head) {
                        if (res.output.size() < options.max_capture_bytes) {
                            const std::size_t keep =
                                std::min(count, options.max_capture_bytes - res.output.size());
                            res.output.append(buf, keep);
                        }
                    } else if (count >= options.max_capture_bytes) {
                        res.output.assign(buf + (count - options.max_capture_bytes),
                                          options.max_capture_bytes);
                    } else {
                        const std::size_t overflow =
                            (res.output.size() + count > options.max_capture_bytes)
                                ? (res.output.size() + count - options.max_capture_bytes)
                                : 0;
                        if (overflow > 0) res.output.erase(0, overflow);
                        res.output.append(buf, count);
                    }
                }
            } else if (n == 0) {
                eof = true;
                break;
            } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
                break;
            } else if (errno != EINTR) {
                eof = true;
                break;
            }
        }
    }

    read_fd.reset();
    flush_lines(true);
    if (res.cancelled) {
        return res;
    }

    int status = 0;
    pid_t w = -1;
    do {
        w = ::waitpid(pid, &status, 0);
    } while (w < 0 && errno == EINTR);
    if (w != pid) {
        res.exit_code = -1;
    } else if (WIFEXITED(status)) {
        res.exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        res.exit_code = 128 + WTERMSIG(status);
    } else {
        res.exit_code = -1;
    }
    return res;
}

}  // namespace wf::flow
