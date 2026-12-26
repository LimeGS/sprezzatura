#pragma once
// Captures stdout/stderr of child processes (e.g., sprezzatura-nn, inference providers)
// over an O_CLOEXEC pipe, tees each line to parent stderr, and records every line into
// the active output log (wf::flow::events) with level/component attribution.

#include "unique_fd.hpp"
#include "wf/events.hpp"

#include <atomic>
#include <cerrno>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <poll.h>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>

namespace wf::flow {

class SubprocessLogPipe {
    UniqueFd read_fd_;
    UniqueFd write_fd_;
    std::thread reader_;
    std::atomic<bool> stop_after_drain_{false};
    std::string component_;
    bool forward_to_stderr_ = true;
    mutable std::mutex tail_mu_;
    std::deque<std::string> tail_;
    std::size_t tail_bytes_ = 0;

    void record_line(const std::string& line) {
        if (line.empty()) return;
        events::log_subprocess_line(component_, line, forward_to_stderr_);
        std::lock_guard lock(tail_mu_);
        constexpr std::size_t kMaxLines = 8;
        constexpr std::size_t kMaxBytes = 2048;
        tail_.push_back(line);
        tail_bytes_ += line.size();
        while (tail_.size() > kMaxLines || (tail_bytes_ > kMaxBytes && tail_.size() > 1)) {
            tail_bytes_ -= tail_.front().size();
            tail_.pop_front();
        }
    }

    void run(int fd) {
        std::string pending;
        char buf[4096];
        for (;;) {
            pollfd pfd{fd, POLLIN, 0};
            const int rc = ::poll(&pfd, 1, stop_after_drain_.load(std::memory_order_acquire) ? 20 : 100);
            if (rc < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (rc == 0) {
                if (stop_after_drain_.load(std::memory_order_acquire)) break;
                continue;
            }
            const ssize_t n = ::read(fd, buf, sizeof buf);
            if (n < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                break;
            }
            if (n == 0) break;
            std::size_t start = 0;
            const std::size_t count = static_cast<std::size_t>(n);
            for (std::size_t i = 0; i < count; ++i) {
                if (buf[i] == '\n') {
                    pending.append(buf + start, i - start);
                    if (!pending.empty() && pending.back() == '\r') pending.pop_back();
                    record_line(pending);
                    pending.clear();
                    start = i + 1;
                }
            }
            if (start < count) {
                constexpr std::size_t kMaxLine = 16384;
                const std::size_t avail = count - start;
                if (pending.size() + avail > kMaxLine) {
                    pending.append(buf + start, std::min(avail, kMaxLine - pending.size()));
                    record_line(pending);
                    pending.clear();
                } else {
                    pending.append(buf + start, avail);
                }
            }
        }
        if (!pending.empty()) {
            if (pending.back() == '\r') pending.pop_back();
            record_line(pending);
        }
    }

public:
    SubprocessLogPipe(std::string component, bool forward_to_stderr = true)
        : component_(std::move(component)), forward_to_stderr_(forward_to_stderr) {
        int fds[2]{-1, -1};
#if defined(__linux__)
        if (::pipe2(fds, O_CLOEXEC) != 0) throw std::runtime_error("cannot create subprocess log pipe");
#else
        if (::pipe(fds) != 0) throw std::runtime_error("cannot create subprocess log pipe");
        if (::fcntl(fds[0], F_SETFD, FD_CLOEXEC) != 0 || ::fcntl(fds[1], F_SETFD, FD_CLOEXEC) != 0) {
            ::close(fds[0]);
            ::close(fds[1]);
            throw std::runtime_error("cannot configure subprocess log pipe");
        }
#endif
        const int fl = ::fcntl(fds[0], F_GETFL, 0);
        if (fl >= 0) (void)::fcntl(fds[0], F_SETFL, fl | O_NONBLOCK);
        read_fd_.reset(fds[0]);
        write_fd_.reset(fds[1]);
    }

    SubprocessLogPipe(const SubprocessLogPipe&) = delete;
    SubprocessLogPipe& operator=(const SubprocessLogPipe&) = delete;
    ~SubprocessLogPipe() { finish(); }

    // Wire both child stdout and stderr to the pipe's write end.
    int attach(posix_spawn_file_actions_t& actions) const {
        int rc = posix_spawn_file_actions_addclose(&actions, read_fd_.get());
        if (!rc) rc = posix_spawn_file_actions_adddup2(&actions, write_fd_.get(), STDOUT_FILENO);
        if (!rc) rc = posix_spawn_file_actions_adddup2(&actions, write_fd_.get(), STDERR_FILENO);
        if (!rc) rc = posix_spawn_file_actions_addclose(&actions, write_fd_.get());
        return rc;
    }

    // Call in the parent immediately after posix_spawn() succeeds.
    void start() {
        write_fd_.reset();
        const int fd = read_fd_.get();
        if (fd >= 0) reader_ = std::thread(&SubprocessLogPipe::run, this, fd);
    }

    // Close write end if posix_spawn() failed so nothing leaks.
    void cancel() {
        write_fd_.reset();
        read_fd_.reset();
    }

    // Drain remaining output after child exit and join reader thread.
    void finish() {
        write_fd_.reset();
        stop_after_drain_.store(true, std::memory_order_release);
        if (reader_.joinable()) reader_.join();
        read_fd_.reset();
    }

    std::string tail() const {
        std::lock_guard lock(tail_mu_);
        std::string out;
        for (std::size_t i = 0; i < tail_.size(); ++i) {
            if (i) out += " | ";
            out += tail_[i];
        }
        return out;
    }
};

}  // namespace wf::flow
