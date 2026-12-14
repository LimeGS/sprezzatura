#pragma once
#include "wf/arrays.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <stdexcept>

namespace wf::flow::arrays {

using Bytes = std::vector<unsigned char>;
using View = std::span<const unsigned char>;
using Dims = std::vector<std::size_t>;
using Span = std::span<const std::size_t>;
constexpr std::size_t max_values = 64u << 20;
constexpr std::size_t max_rank = 8;
constexpr std::size_t max_header = 10000;
constexpr std::size_t max_payload = max_values * 8 + max_header + 12;

inline void require(bool valid, const std::string& message) {
    if (!valid) throw std::runtime_error(message);
}

class File {
public:
    explicit File(const Path& path);
    ~File();
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    [[nodiscard]] std::size_t size() const { return size_; }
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
// Decode the named members into an empty private directory, with bounded buffers.
void unpack_npz(const Path& path, const Path& root, std::initializer_list<std::string> names);
Bytes inflate_exact(View input, std::size_t expected, int window);
// Channel-first or channel-last NPZ field with finite FP32-range components.
std::function<std::vector<double>(std::size_t)> npz_vectors(
    const Path& path, const std::string& key, Shape shape);
Dims zarr_shape(const Path& path);
Array zarr_crop(const Path& path, Span lo, Span hi);
// Rank-three C-order uint8 crop into caller storage, without the FP64 copy.
void npy_bytes(const Path& path, Span lo, Span hi, unsigned char* output);

} // namespace wf::flow::arrays
