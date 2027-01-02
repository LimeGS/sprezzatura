#pragma once
#include "wf/arrays.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <stdexcept>

namespace wf::flow::arrays {

using Bytes = std::vector<unsigned char>;
using View = std::span<const unsigned char>;
using Dims = std::vector<std::size_t>;
using Span = std::span<const std::size_t>;
// Fixed ceiling for bounded containers: NPZ members and streamed windows.
constexpr std::size_t max_values = 64u << 20;
// Hard ceiling of the resident limit. It keeps every node index of a scalar
// grid inside 32 bits and admits XYZ targets of up to 1,431,655,765 nodes.
constexpr std::size_t resident_ceiling = std::size_t{1} << 32;
// Physical memory, reduced to the control-group limit when one applies (zero when unknown).
std::size_t usable_memory();
// Byte budget for an ArrayReader's decoded Zarr chunk LRU cache.
std::size_t zarr_cache_budget(Span shape, Span chunks, std::size_t chunk_bytes,
                              std::size_t memory_bytes, bool address_constrained,
                              const char* override_text);
// Values one resident array or crop may hold on this machine. It is a quarter
// of the usable memory in binary64 values, never below max_values and never
// above resident_ceiling. WF_MAX_ARRAY_VALUES replaces the memory rule with an
// explicit count inside the same two bounds. The value is fixed per process.
std::size_t resident_values();
// The pure rule behind resident_values, for tests: memory in bytes (zero when
// unknown) and the optional override text.
std::size_t resident_values(std::size_t memory_bytes, const char* override_text);
constexpr std::size_t max_rank = 8;
constexpr std::size_t max_header = 10000;
constexpr std::size_t max_payload = max_values * 8 + max_header + 12;

inline void require(bool valid, const std::string& message) {
    if (!valid) throw std::runtime_error(message);
}

inline std::size_t pair_count(const Path& path) {
    const auto shape=array_shape(path);
    require(shape==Dims{0} || (shape.size()==2 && shape[1]==2),"expected [pairs,2]");
    const auto first=shape.front() ? load_crop(path,Dims{0,0},Dims{1,2}) : load_array(path);
    require(first.dtype.find_first_of("iu")!=std::string::npos,"integer pair indices required");
    return shape.front();
}

class File {
public:
    explicit File(const Path& path);
    ~File();
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    [[nodiscard]] std::size_t size() const { return size_; }
    void read_into(std::size_t offset, unsigned char* dst, std::size_t count) const;
    [[nodiscard]] Bytes read(std::size_t offset, std::size_t count) const;
private:
    int fd_;
    std::size_t size_;
};

struct Type {
    std::string name;
    char kind;
    std::size_t width;
    bool big;
    explicit Type(const std::string& descriptor);
    [[nodiscard]] double decode(const unsigned char* ptr) const;
    void encode(double value, unsigned char* ptr) const;
};

struct Box {
    Dims lo, hi, shape;
    std::size_t count;
    Box(const Dims& extent, Span lower, Span upper);
};

std::size_t product(Span shape, std::size_t maximum);
Dims strides(Span shape, bool fortran);
Array bounded_npz(const Path& path, const std::string& key, std::size_t limit);
// Bounded reads of validated solver members on an unlinked scratch file.
struct PagedMember {
    Dims shape;
    std::function<Array(Span, Span)> crop;
};
using PagedArchive = std::map<std::string, PagedMember>;
PagedArchive unpack_npz(const Path& path, const Path& parent, std::initializer_list<std::string> names);
Bytes inflate_exact(View input, std::size_t expected, int window);
// Channel-first or channel-last NPZ field with finite FP32-range components.
std::function<std::vector<double>(std::size_t)> npz_vectors(
    const Path& path, const std::string& key, Shape shape);
Dims zarr_shape(const Path& path);
Array zarr_crop(const Path& path, Span lo, Span hi);
// Rank-three C-order uint8 crop into caller storage, without the FP64 copy.
void npy_bytes(const Path& path, Span lo, Span hi, unsigned char* output);

} // namespace wf::flow::arrays
