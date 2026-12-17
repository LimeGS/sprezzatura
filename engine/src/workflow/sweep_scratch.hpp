// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fcntl.h>
#include <system_error>
#include <unistd.h>

namespace wf::flow::disk {
// The scratch directory belongs to this solve. Unlink immediately so that
// a stopped process cannot leave an incomplete page for a later run.
class Scratch {
    int fd;
public:
    explicit Scratch(const std::filesystem::path& dir) {
        auto name=(dir/"sweep-XXXXXX").string();
#if defined(__linux__)
        fd=::mkostemp(name.data(),O_CLOEXEC);
#else
        fd=::mkstemp(name.data());
#endif
        if (fd<0) throw std::system_error(errno,std::generic_category(),"create sweep scratch");
        if (::unlink(name.c_str())) {
            const int code=errno;
            ::close(fd);
            throw std::system_error(code,std::generic_category(),"unlink sweep scratch");
        }
    }
    Scratch(const Scratch&)=delete;
    Scratch& operator=(const Scratch&)=delete;
    ~Scratch() { ::close(fd); }

    void size(off_t n) {
        if (::ftruncate(fd,n)) throw std::system_error(errno,std::generic_category(),"size sweep scratch");
    }
    void transfer(bool write, off_t offset, void* data, std::size_t bytes) {
        auto p=static_cast<char*>(data);
        while (bytes) {
            const auto n=write ? ::pwrite(fd,p,bytes,offset) : ::pread(fd,p,bytes,offset);
            if (n<0 && errno==EINTR) continue;
            if (n<=0) throw std::system_error(n<0?errno:EIO,std::generic_category(),
                                              write?"write sweep scratch":"read sweep scratch");
            bytes-=static_cast<std::size_t>(n);
            p+=n;
            offset+=n;
        }
    }
};
} // namespace wf::flow::disk
