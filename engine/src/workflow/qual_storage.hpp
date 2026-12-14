// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fcntl.h>
#include <queue>
#include <stdexcept>
#include <system_error>
#include <vector>
#include <unistd.h>

namespace wf::flow::disk::qual {

// The scratch directory belongs to this solve. Unlink immediately so that
// a stopped process cannot leave an incomplete lattice for a later run.
class Scratch {
    int fd;
public:
    explicit Scratch(const std::filesystem::path& dir) {
        auto name=(dir/"qual-XXXXXX").string();
#if defined(__linux__)
        fd=::mkostemp(name.data(),O_CLOEXEC);
#else
        fd=::mkstemp(name.data());
#endif
        if (fd<0) throw std::system_error(errno,std::generic_category(),"create Qual scratch");
        if (::unlink(name.c_str())) {
            const int code=errno;
            ::close(fd);
            throw std::system_error(code,std::generic_category(),"unlink Qual scratch");
        }
    }
    Scratch(const Scratch&)=delete;
    Scratch& operator=(const Scratch&)=delete;
    ~Scratch() { ::close(fd); }

    void size(off_t n) {
        if (::ftruncate(fd,n)) throw std::system_error(errno,std::generic_category(),"size Qual scratch");
    }
    void transfer(bool write, off_t offset, void* data, std::size_t bytes) {
        auto p=static_cast<char*>(data);
        while (bytes) {
            const auto n=write ? ::pwrite(fd,p,bytes,offset) : ::pread(fd,p,bytes,offset);
            if (n<0 && errno==EINTR) continue;
            if (n<=0) throw std::system_error(n<0?errno:EIO,std::generic_category(),
                                              write?"write Qual scratch":"read Qual scratch");
            bytes-=n;
            p+=n;
            offset+=n;
        }
    }
};

using Coord=std::array<int,3>;
constexpr int edge=32;

inline Coord extent(Coord shape,Coord lo) {
    for (int d=0;d<3;++d) shape[d]=std::min(edge,shape[d]-lo[d]);
    return shape;
}

// Pack each clipped tile in ZYX order. A separate eight-slot cache per
// field keeps all trilinear neighbours alive, even at a three-axis seam.
// The last contents of each cache can be discarded when the trace ends.
template<class T,int channels=1>
class Pages {
    struct Slot {
        Coord start{-1,-1,-1};
        std::vector<T> data;
        bool dirty=false;
    };
    Scratch file;
    Coord shape;
    std::array<Slot,8> cache;

    void transfer(Slot& s,bool write) {
        const auto& p=s.start;
        auto n=extent(shape,p);
        const off_t base=off_t(p[0])*shape[1]*shape[2]+off_t(n[0])*(off_t(p[1])*shape[2]+off_t(n[1])*p[2]);
        file.transfer(write,base*channels*sizeof(T),s.data.data(),s.data.size()*sizeof(T));
    }
public:
    Pages(const std::filesystem::path& dir,Coord dims):file(dir),shape(dims) { reset(); }
    void reset() {
        for (auto& s:cache) s=Slot{};
        file.size(0);
        file.size(off_t(shape[0])*shape[1]*shape[2]*channels*sizeof(T));
    }
    T* tile(Coord lo,bool write=false) {
        auto& s=cache[4*(lo[0]/edge%2)+2*(lo[1]/edge%2)+lo[2]/edge%2];
        if (s.start!=lo) {
            if (s.dirty) transfer(s,true);
            s.start=lo;
            const auto n=extent(shape,lo);
            s.data.resize(channels*n[0]*n[1]*n[2]);
            transfer(s,false);
            s.dirty=false;
        }
        s.dirty|=write;
        return s.data.data();
    }
    template<class F> void visit(Coord start,Coord length,F visit_tile) {
        Coord stop,lo;
        for (int d=0;d<3;++d) {
            lo[d]=start[d]/edge*edge;
            stop[d]=start[d]+length[d];
        }
        for (int z=lo[0];z<stop[0];z+=edge)
            for (int y=lo[1];y<stop[1];y+=edge)
                for (int x=lo[2];x<stop[2];x+=edge) {
                    const Coord p{z,y,x}, n=extent(shape,p);
                    Coord from,to,span;
                    for (int d=0;d<3;++d) {
                        const int a=std::max(start[d],p[d]);
                        from[d]=a-p[d];
                        to[d]=a-start[d];
                        span[d]=std::min(stop[d],p[d]+n[d])-a;
                    }
                    visit_tile(tile(p),n,from,to,span);
                }
    }
};

// Descending priority and centrality, then ascending global flat index.
// Pack the keys into an unsigned word so disk runs have the exact same
// total order regardless of the tile traversal or merge boundaries.
class Seeds {
    using Key=std::uint64_t;
    static constexpr std::size_t limit=262144;
    struct Run {
        std::size_t next,end;
        std::array<Key,128> buffer;
        std::size_t cursor=0,count=0;
        bool advance(Scratch& file,Key& value) {
            if (cursor==count) {
                if (next==end) return false;
                count=std::min(end-next,buffer.size());
                file.transfer(false,next*sizeof(Key),buffer.data(),count*sizeof(Key));
                next+=count;
                cursor=0;
            }
            value=buffer[cursor++];
            return true;
        }
    };
    Scratch file;
    std::vector<Key> pending;
    std::vector<Run> runs;
    std::size_t written=0;
    void flush() {
        std::sort(pending.begin(),pending.end());
        file.transfer(true,written*sizeof(Key),pending.data(),pending.size()*sizeof(Key));
        runs.push_back({written,written+pending.size(),{}});
        written+=pending.size();
        pending.clear();
    }
public:
    explicit Seeds(const std::filesystem::path& dir):file(dir) {}
    void add(int i,int priority,std::uint16_t centrality) {
        if (pending.size()==limit) flush();
        pending.push_back((Key(2-priority)<<48) | (Key(65535-centrality)<<32) | Key(i));
    }
    std::size_t size() const { return written+pending.size(); }
    template<class F> void each(F consume) {
        auto call=[&](Key k){ consume(int(k&0xffffffff),int(2-(k>>48))); };
        if (runs.empty()) {
            std::sort(pending.begin(),pending.end());
            for (Key k:pending) call(k);
            return;
        }
        if (!pending.empty()) flush();
        using Item=std::pair<Key,std::size_t>;
        std::priority_queue<Item,std::vector<Item>,std::greater<Item>> queue;
        auto refill=[&](std::size_t i){
            Key k;
            if (runs[i].advance(file,k)) queue.emplace(k,i);
        };
        for (std::size_t i=0;i<runs.size();++i) refill(i);
        while (!queue.empty()) {
            auto [k,i]=queue.top();
            queue.pop();
            call(k);
            refill(i);
        }
    }
};

} // namespace wf::flow::disk::qual
