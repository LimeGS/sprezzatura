#include "quality.hpp"

#include <bit>
#include <charconv>
#include <memory>

#if __has_include(<minizip/unzip.h>)
#include <minizip/unzip.h>
#else
// Classic MiniZip ABI on machines with only the runtime package.
extern "C" {
using unzFile = void*;
unzFile unzOpen64(const void*);
int unzClose(unzFile);
int unzLocateFile(unzFile, const char*, int);
int unzOpenCurrentFile(unzFile);
int unzReadCurrentFile(unzFile, void*, unsigned);
int unzCloseCurrentFile(unzFile);
}
#endif

namespace fq {
// The workflow array reader accepts numeric arrays only. NumPy saves string
// identifiers and family tags as fixed-width Unicode, one code point per u32.
std::optional<std::vector<std::string>> npz_text(const Path& path, const std::string& key, size_t count) {
    std::unique_ptr<std::remove_pointer_t<unzFile>, decltype(&unzClose)> file(unzOpen64(path.c_str()),unzClose);
    require(file && unzLocateFile(file.get(),(key+".npy").c_str(),1) == 0 &&
            unzOpenCurrentFile(file.get()) == 0,"cannot open NPZ "+key);
    auto read = [&](char* dst, size_t n) {
        while (n) {
            int got = unzReadCurrentFile(file.get(),dst,static_cast<unsigned>(n));
            require(got > 0,"truncated NPZ "+key);
            n -= got;
            dst += got;
        }
    };
    char prefix[12];
    read(prefix,10);
    require(std::string_view(prefix,6) == "\x93NUMPY" && prefix[6] >= 1 && prefix[6] <= 3 && !prefix[7],
            "invalid NPY metadata header");
    if (prefix[6] > 1) {
        read(prefix+10,2);
        require(!prefix[10] && !prefix[11],"oversized NPY metadata header");
    }
    const size_t size = uint8_t(prefix[8]) + 256u*uint8_t(prefix[9]);
    require(size <= 10000,"oversized NPY metadata header");
    std::string header(size,' ');
    read(header.data(),size);
    constexpr std::string_view lead = "{'descr': '";
    require(header.starts_with(lead) && header.size() > lead.size()+2,"invalid NPY metadata header");
    const auto type = header.substr(lead.size(),2);
    const bool integer64 = (type == "<i" || type == ">i" || type == "<u" || type == ">u")
                           && header[lead.size()+2] == '8';
    if (type != "<U" && type != ">U" && !integer64) return std::nullopt;
    size_t width = 0;
    const auto end = header.data()+size;
    auto parsed = std::from_chars(header.data()+lead.size()+2,end,width);
    const size_t limit = integer64 ? 1u<<29 : 1u<<27;
    require(parsed.ec == std::errc{} && width && width <= limit/std::max<size_t>(1,count),
            "invalid NPY metadata width");
    const std::string_view rest(parsed.ptr,end);
    const auto shape = "'shape': ("+std::to_string(count)+",), }";
    require(rest.starts_with("', 'fortran_order': ") && rest.find(shape) != rest.npos,"invalid NPZ "+key);
    std::vector<std::string> values(count);
    require(!integer64 || width == 8,"invalid NPZ integer width");
    std::string row(integer64 ? width : width*4,'\0');
    for (auto& value : values) {
        read(row.data(),row.size());
        if (integer64) {
            // Integer identifiers must not pass through binary64.
            uint64_t bits = 0;
            for (size_t i = 0; i < 8; ++i) bits = (bits << 8) | uint8_t(row[type[0] == '<' ? 7-i : i]);
            value = type[1] == 'i' ? std::to_string(std::bit_cast<int64_t>(bits)) : std::to_string(bits);
            continue;
        }
        for (size_t i = 0; i < row.size(); i += 4) {
            uint32_t c = 0;
            for (size_t d = 0; d < 4; ++d)
                c = (c << 8) | uint8_t(row[i+(type == "<U" ? 3-d : d)]);
            require(c <= 0x10ffff && (c < 0xd800 || c > 0xdfff),"invalid Unicode identifier");
            if (c < 128) value += static_cast<char>(c);
            else {
                const unsigned extra = c < 2048 ? 1 : c < 65536 ? 2 : 3;
                value += static_cast<char>((extra == 1 ? 0xc0 : extra == 2 ? 0xe0 : 0xf0) | (c >> (6*extra)));
                for (auto j = extra; j; --j) value += static_cast<char>(0x80 | ((c >> (6*(j-1))) & 63));
            }
        }
        while (!value.empty() && value.back() == '\0') value.pop_back();
    }
    char extra;
    require(unzReadCurrentFile(file.get(),&extra,1) == 0 && unzCloseCurrentFile(file.get()) == 0,
            "invalid NPZ metadata size or checksum");
    return values;
}
} // namespace fq
